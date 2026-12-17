"""按当前 ESP8285 报文格式模拟握手、拼包和界面数据入口。"""
import os
import random
import struct
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

import device_frame
from source import make_source


class FakeSocket:
    def __init__(self):
        self.sent = []

    def sendto(self, data, target):
        self.sent.append((data, target))
        return len(data)

    def close(self):
        pass


def feed_firmware_datagrams(src):
    """测试包 48B，然后 3 个 UDP 包，每包 10 个 100B 帧，其中 1 帧 CRC 错。"""
    rx = src._rx
    rx._sk = FakeSocket()
    rx.running = True
    rx.local_port = 57078
    rx._hello()
    assert rx._sk.sent == [(b"HELLO", rx.target)]
    origin = (rx.target_ip, rx.port + 1)  # 模组回包源端口不一定等于监听端口。
    for seq in range(10):
        packet = struct.pack("<4sIII", b"RY\x01\x01", seq,
                             1000 + seq, 0xA55A3CC3)
        packet += struct.pack("<IIII", 2, 4, 1, 3) + bytes(16)
        rx._handle_datagram(packet, origin)
    assert (b"START", rx.target) in rx._sk.sent
    for batch in range(3):
        frames = []
        for i in range(10):
            seq = batch * 10 + i
            raw = device_frame.pack_frame(
                dev=1, seq=seq, ts=2000 + seq * 2,
                eeg=[10000 + seq, -20000, 30000, -40000],
                fnirs=[[0, 0] for _ in range(10)],
                layout=device_frame.LAYOUT_FW100)
            if seq == 10:
                bad = bytearray(raw)
                bad[21] ^= 1
                raw = bytes(bad)
            frames.append(raw)
        rx._handle_datagram(b"".join(frames), origin)


class UdpEegSourceTest(unittest.TestCase):
    def setUp(self):
        device_frame.configure(layout="fw100", gain=24, vref=4.5, preamp_gain=1000)

    def tearDown(self):
        device_frame.configure(layout="v1")

    def test_handshake_batch_decode_and_crc(self):
        src = make_source("udp", target_ip="127.0.0.1", port=5000,
                          protocol="fw100", udp_replay=False)
        try:
            feed_firmware_datagrams(src)
            frames = src.poll_frames()
            self.assertEqual(len(frames), 29)
            self.assertEqual([f["seq"] for f in frames],
                             list(range(10)) + list(range(11, 30)))
            self.assertEqual(len(frames[0]["eeg_uv"]), 4)
            # 用户指定 dod_direct：bit0=0 也透传两路字段（本向量为全零）。
            self.assertIsNotNone(frames[0]["raw"])
            self.assertEqual(frames[0]["raw"], [0.0] * 20)
            self.assertEqual(frames[0]["fnirs_version"], 1)
            self.assertEqual(src.n_crc_bad, 1)
            self.assertAlmostEqual(src.measured_fps(), 500.0, delta=1.0)
            stats = src.stats()
            self.assertEqual(stats["tests"], 10)
            self.assertEqual(stats["packets"], 3)
            self.assertEqual(stats["mcu_send_fail"], 2)
            self.assertEqual(stats["phase"], "接收 EEG")
            self.assertEqual(stats["local_port"], 57078)
        finally:
            sk = src._rx._sk
            src.stop()
            self.assertIn((b"STOP", ("127.0.0.1", 5000)), sk.sent)

    def test_nack_replay_restores_gap_in_order(self):
        """固件穿插重传时，缺口应先发 NACK，补帧按 seq 插回且不算重复。"""
        src = make_source("udp", target_ip="127.0.0.1", port=5000,
                          protocol="fw100")
        try:
            # 这条用例只验"按序插回/去重"本身，把抖动缓冲压到 1 帧，
            # 恒定延迟的行为由 test_jitter_buffer_keeps_steady_cadence 单独覆盖。
            src._replay._latency = 1
            feed_firmware_datagrams(src)  # seq10 故意 CRC 坏，等价于空中丢帧
            rx = src._rx
            origin = (rx.target_ip, rx.port + 1)
            # 固件缓存里的 seq10 好帧，穿插在实时帧之后重发
            replay = device_frame.pack_frame(
                dev=1, seq=10, ts=2020,
                eeg=[10010, -20000, 30000, -40000],
                fnirs=[[0, 0] for _ in range(10)],
                layout=device_frame.LAYOUT_FW100)
            rx._handle_datagram(replay, origin)

            frames = src.poll_frames()
            self.assertEqual([f["seq"] for f in frames], list(range(30)))
            self.assertTrue(any(data == b"NACK,10,10" for data, _ in rx._sk.sent),
                            rx._sk.sent)
            st = src.stats()
            self.assertEqual(st["nack_sent"], 1)
            self.assertEqual(st["nack_recovered"], 1)
            self.assertEqual(st["nack_late"], 0)
            self.assertEqual(st["nack_resets"], 0)
        finally:
            sk = src._rx._sk
            src.stop()
            self.assertIn((b"STOP", ("127.0.0.1", 5000)), sk.sent)

    def test_stalled_stream_releases_buffered_frames(self):
        """板子刚好停在缺口处时不能永久扣帧：停发超过 hold_s 必须把已收帧放出去。"""
        from source import UdpReplayBuffer

        buf = UdpReplayBuffer(send_nack=None, latency_frames=10 ** 6, hold_s=0.02)
        self.assertEqual(buf.feed([{"seq": s} for s in range(10)]), [])
        self.assertEqual(buf.feed([{"seq": s} for s in range(11, 30)]), [])
        time.sleep(0.10)  # 全量并发负载下 30ms/20ms 会抖动，留足兜底窗口
        out = buf.feed([])                     # 停发兜底：整段按序放行
        self.assertEqual([f["seq"] for f in out],
                         list(range(10)) + list(range(11, 30)))
        self.assertEqual(buf.nack_timeout, 1)
        self.assertEqual(buf.nack_giveup_frames, 1)

    def test_jitter_buffer_keeps_steady_cadence(self):
        """回归：500 SPS + 0.6% 丢帧 + 40 ms 取帧，不能出现"冻住再猛跳"。

        旧实现一遇缺口就把后续帧全扣住，等 250 ms 超时才一次性放出：
        实测 87% 的节拍拿到 0 帧、单拍最多灌 641 帧，现场就是"一卡一卡"。
        现在要求：除启动第一拍外，每拍都出帧，且单拍不超过 2 拍的量。
        """
        from source import UdpReplayBuffer

        clock = [1000.0]
        with mock.patch("time.monotonic", lambda: clock[0]):
            buf = UdpReplayBuffer(send_nack=None, latency_frames=30)
            rng = random.Random(7)
            seq = 0
            arrive = []
            for k in range(600):                # 600 个数据报 x 10 帧
                frames = [{"seq": s} for s in range(seq, seq + 10)
                          if rng.random() >= 0.006]
                seq += 10
                arrive.append((k * 20, frames))
            cursor = 0
            per_tick = []
            for i in range(300):                # 300 拍 x 40 ms = 12 s
                clock[0] += 0.04
                batch = []
                while cursor < len(arrive) and arrive[cursor][0] <= i * 40:
                    batch.extend(arrive[cursor][1])
                    cursor += 1
                per_tick.append(len(buf.feed(batch)))
        steady = per_tick[3:]
        self.assertNotIn(0, steady, steady)
        self.assertLessEqual(max(steady), 45, steady)
        self.assertGreater(sum(steady) / len(steady), 18.0)

    def test_gui_udp_controls_and_live_labels(self):
        from PyQt5 import QtWidgets
        from main_window import ClassicMainWindow

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        # 本用例注入固定 100B 帧，显式选择旧协议。默认布局已改为 fw04。
        window = ClassicMainWindow(protocol="fw100")
        try:
            window._t.stop()
            window._t_link.stop()
            window.mon.timer.stop()
            window.show()
            app.processEvents()
            window.cmb_src.setCurrentIndex(window.cmb_src.findData("udp"))
            app.processEvents()
            self.assertTrue(window.ed_udp_ip.isVisible())
            self.assertTrue(window.cmb_com.isVisible())
            window.cmb_com.setCurrentText("COM17")
            window.ed_udp_ip.setText("127.0.0.1")
            window.ed_udp_port.setText("5000")
            src = make_source("udp", target_ip="127.0.0.1", port=5000,
                              protocol="fw100", udp_replay=False)
            src.start = lambda: None  # 只替换 socket I/O，解析与界面走真实代码。
            with mock.patch("main_window._ConnectionWorker.start",
                            lambda worker: worker.run()), \
                    mock.patch("receivers.request_eeg_udp_mode") as mode, \
                    mock.patch("source.make_source", return_value=src) as factory:
                window.btn_conn.click()
                window._connection_finished()
                # 波特率来自配置/界面的同一处默认值，不在测试里复制 3M 常量。
                mode.assert_called_once_with("COM17",
                                             int(window.cmb_baud.currentText()))
                self.assertEqual(factory.call_args.kwargs["target_ip"], "127.0.0.1")
                self.assertEqual(factory.call_args.kwargs["port"], 5000)
                self.assertEqual(factory.call_args.kwargs["protocol"], "fw100")
            feed_firmware_datagrams(src)
            window.mon._tick()
            window.mon._refresh_status()
            window._refresh_link()
            self.assertEqual(window.mon._recv, 29)
            self.assertGreater(len(window.mon.curves[0].getData()[0]), 0)
            self.assertIn("累计帧 29", window.mon.lbl.text())
            # UDP 右下角只显示两项真机数值（丢包率+电量），诊断留在悬停提示里。
            self.assertIn("丢包率 ", window.lbl_link.text())
            self.assertIn("电量", window.lbl_link.text())
            self.assertNotIn("测试包", window.lbl_link.text())
            self.assertNotIn("解出帧", window.lbl_link.text())
            self.assertNotIn("CRC错", window.lbl_link.text())
            self.assertIn("测试包 10/10", window.lbl_link.toolTip())
            self.assertIn("CRC错 1", window.lbl_link.toolTip())
            # 瞬时丢包率只作诊断，不进右下角
            self.assertIn("瞬时丢包", window.lbl_link.toolTip())
            window.mon.view_tabs.setCurrentIndex(1)
            window.mon._tick(force=True)
            self.assertGreater(len(window.mon._overlay_curves[0].getData()[0]), 0)
        finally:
            window._disconnect(silent=True)
            window.close()


if __name__ == "__main__":
    unittest.main()

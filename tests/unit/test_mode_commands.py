"""串口模式切换命令的顺序和确认，无需连接真实设备。"""
import sys
import threading
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

from receivers import (LinkError, SerialReceiver, StatusSerialProbe,
                       EspUdpReceiver, make_receiver, request_eeg_udp_mode,
                       parse_battery_reply, parse_status_reply, POLL_COMMANDS,
                       _extract_status_fields)
import receivers as receivers_module
from contract import battery_status_text, battery_conflict_text


class FakeSerial:
    def __init__(self, replies=None):
        self.writes = []
        self.pending = b""
        self.closed = False
        self.replies = replies or {}

    @property
    def in_waiting(self):
        return len(self.pending)

    def reset_input_buffer(self):
        self.pending = b""

    def write(self, data):
        self.writes.append(data)
        default = {
            b"EEG OUTPUT UART\r\n": b"OK EEG OUTPUT UART result=0\r\n",
            b"EEG UART OFF\r\n": b"OK EEG UART OFF\r\n",
            b"DEVICE UID\r\n": b"DEVICE UID 00112233445566778899AABB id=0\r\n",
            b"EEG UART ON\r\n": b"OK EEG UART ON\r\n",
            b"EEG OUTPUT UDP\r\n": b"OK EEG OUTPUT UDP result=0\r\n",
        }
        if data.startswith(b"TIME SYNC "):
            response = b"OK TIME SYNC tick_ms=1\r\n"
        elif data.startswith(b"DEVICE ID SET "):
            response = b"OK DEVICE ID id=" + data[len(b"DEVICE ID SET "):].strip() + b"\r\n"
        else:
            response = self.replies.get(data, default.get(data, b""))
        self.pending = response.pop(0) if isinstance(response, list) else response
        return len(data)

    def flush(self):
        pass

    def read(self, size):
        chunk, self.pending = self.pending[:size], self.pending[size:]
        return chunk

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class ModeCommandTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        # 基础握手用例不依赖现场的三板试验配置。
        config_patcher = mock.patch.object(receivers_module.contract, "load_run_config",
                                           return_value={"optical_mode": ""})
        config_patcher.start()
        self.addCleanup(config_patcher.stop)
        patcher = mock.patch.object(receivers_module, "DEVICE_ID_MAP_PATH",
                                    Path(directory.name) / "device_ids.json")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_uart_mode_uses_receiver_port_before_reading(self):
        port = FakeSerial()
        with mock.patch("serial.Serial", return_value=port) as factory:
            opened = SerialReceiver(com="COM17", baud=921600)._open()
        self.assertIs(opened, port)
        factory.assert_called_once_with("COM17", 921600, timeout=0.2, write_timeout=2)
        sync = [w for w in port.writes if w.startswith(b"TIME SYNC ")]
        self.assertEqual(len(sync), 1)
        self.assertEqual(port.writes,
                         [b"EEG UART OFF\r\n", b"EEG OUTPUT UART\r\n",
                          b"DEVICE UID\r\n", b"DEVICE ID SET 1\r\n",
                          sync[0], b"EEG UART ON\r\n"])
        self.assertFalse(port.closed)

    def test_uart_mode_retries_after_optical_boot_self_test(self):
        class BootingSerial(FakeSerial):
            def __init__(self):
                super().__init__()
                self.first_output = True
                self.ready_sent = False

            def write(self, data):
                if data == b"EEG UART OFF\r\n" and self.first_output:
                    self.first_output = False
                    self.writes.append(data)
                    self.pending = (b"BOOT reset=OTHER\r\n"
                                    b"AFE4404 CH2 CN14 LED_VISUAL START tx=1\r\n")
                    return len(data)
                return super().write(data)

            def read(self, size):
                if not self.pending and not self.ready_sent and not self.first_output:
                    self.ready_sent = True
                    self.pending = b"CMD READY; send HELP + Enter\r\n"
                return super().read(size)

        port = BootingSerial()
        ticks = iter(i * 0.1 for i in range(10000))
        with mock.patch("serial.Serial", return_value=port), \
             mock.patch.object(receivers_module.time, "monotonic",
                               side_effect=lambda: next(ticks)):
            SerialReceiver(com="COM17")._open()
        self.assertEqual(port.writes.count(b"EEG UART OFF\r\n"), 2)
        self.assertIn(b"EEG UART ON\r\n", port.writes)

    def test_uart_mode_does_not_retry_timeout_without_boot_log(self):
        port = FakeSerial({b"EEG UART OFF\r\n": b"unrelated noise\r\n"})
        ticks = iter(i * 0.1 for i in range(10000))
        with mock.patch("serial.Serial", return_value=port), \
             mock.patch.object(receivers_module.time, "monotonic",
                               side_effect=lambda: next(ticks)):
            with self.assertRaisesRegex(LinkError, "没有收到固件确认"):
                SerialReceiver(com="COM17")._open()
        self.assertEqual(port.writes.count(b"EEG UART OFF\r\n"), 2)

    def test_udp_mode_releases_control_port(self):
        port = FakeSerial()
        with mock.patch("serial.Serial", return_value=port):
            request_eeg_udp_mode("COM17", 921600)
        self.assertEqual(port.writes,
                         [b"EEG OUTPUT UART\r\n", b"EEG UART OFF\r\n",
                          b"DEVICE UID\r\n", b"DEVICE ID SET 1\r\n",
                          b"EEG OUTPUT UDP\r\n"])
        self.assertTrue(port.closed)

    def test_distinct_uids_get_stable_slots_on_reconnect(self):
        first = SerialReceiver(com="COM17")
        with mock.patch("serial.Serial", return_value=FakeSerial()):
            first._open()
        self.assertEqual(first.device_id, 1)
        second_port = FakeSerial({
            b"DEVICE UID\r\n": b"DEVICE UID AABBCCDDEEFF001122334455 id=0\r\n",
        })
        second = SerialReceiver(com="COM18")
        with mock.patch("serial.Serial", return_value=second_port):
            second._open()
        self.assertEqual(second.device_id, 2)
        self.assertIn(b"DEVICE ID SET 2\r\n", second_port.writes)
        again_port = FakeSerial()
        again = SerialReceiver(com="COM19")
        with mock.patch("serial.Serial", return_value=again_port):
            again._open()
        self.assertEqual(again.device_id, 1)
        self.assertIn(b"DEVICE ID SET 1\r\n", again_port.writes)

    def test_uid_reply_split_across_reads(self):
        class FragmentedSerial(FakeSerial):
            def read(self, size):
                return super().read(min(size, 5))

        port = FragmentedSerial()
        receiver = SerialReceiver(com="COM17")
        with mock.patch("serial.Serial", return_value=port):
            receiver._open()
        self.assertEqual(receiver.device_uid, "00112233445566778899AABB")
        self.assertEqual(receiver.device_id, 1)

    def test_old_stream_bytes_are_discarded_before_reassignment(self):
        port = FakeSerial()
        port.pending = b"\xAA\x55old\xAA\x55old"
        receiver = SerialReceiver(com="COM17")
        with mock.patch("serial.Serial", return_value=port):
            receiver._open()
        self.assertNotIn(b"\xAA\x55old", receiver._pre_bytes)
        self.assertIn(b"OK DEVICE ID id=1", receiver._pre_bytes)

    def test_bad_uid_prevents_opening_stream(self):
        port = FakeSerial({b"DEVICE UID\r\n": b"DEVICE UID corrupt id=0\r\n"})
        with mock.patch("serial.Serial", return_value=port):
            with self.assertRaises(LinkError):
                SerialReceiver(com="COM17")._open()
        self.assertNotIn(b"EEG UART ON\r\n", port.writes)
        self.assertTrue(port.closed)

    def test_only_eight_unique_uids_can_receive_slots(self):
        for number in range(1, 9):
            uid = f"{number:024X}".encode("ascii")
            port = FakeSerial({b"DEVICE UID\r\n": b"DEVICE UID " + uid + b" id=0\r\n"})
            receiver = SerialReceiver(com=f"COM{number}")
            with mock.patch("serial.Serial", return_value=port):
                receiver._open()
            self.assertEqual(receiver.device_id, number)
        ninth = FakeSerial({
            b"DEVICE UID\r\n": b"DEVICE UID 000000000000000000000009 id=0\r\n",
        })
        with mock.patch("serial.Serial", return_value=ninth):
            with self.assertRaisesRegex(LinkError, "8 个设备 UID"):
                SerialReceiver(com="COM9")._open()
        self.assertNotIn(b"EEG UART ON\r\n", ninth.writes)

    def test_uart_charge_lock_is_cleared_before_retry(self):
        port = FakeSerial({
            b"EEG UART ON\r\n": [
                b"ERR EEG UART blocked by charge lock; send CHARGE OFF\r\n",
                b"OK EEG UART ON\r\n"],
            b"CHARGE OFF\r\n": b"OK CHARGE OFF result=0\r\n",
        })
        with mock.patch("serial.Serial", return_value=port):
            SerialReceiver(com="COM17", baud=921600)._open()
        sync = [w for w in port.writes if w.startswith(b"TIME SYNC ")]
        self.assertEqual(len(sync), 1)
        self.assertEqual(port.writes, [b"EEG UART OFF\r\n", b"EEG OUTPUT UART\r\n",
                                       b"DEVICE UID\r\n", b"DEVICE ID SET 1\r\n",
                                       sync[0], b"EEG UART ON\r\n",
                                       b"CHARGE OFF\r\n", b"EEG UART ON\r\n"])

    def test_optical_start_waits_for_charge_unlock(self):
        port = FakeSerial({
            b"EEG UART ON\r\n": [
                b"ERR EEG UART blocked by charge lock; send CHARGE OFF\r\n",
                b"OK EEG UART ON\r\n",
                b"OK EEG UART ON\r\n"],
            b"CHARGE OFF\r\n": b"OK CHARGE OFF result=0\r\n",
            b"FNIRS OPTICAL STOP\r\n": b"OK FNIRS OPTICAL STOP hal=0\r\n",
            b"EEG RATE 1000\r\n": b"OK EEG RATE selected=1000 active=1000 uart_baud=3000000\r\n",
            b"FNIRS MODE SEQ3\r\n": b"OK FNIRS MODE SEQ3 prf_hz=400\r\n",
            b"FNIRS OPTICAL START\r\n": b"OK FNIRS OPTICAL START mode=3 prf_hz=400 hal=0\r\n",
        })
        with mock.patch.object(receivers_module.contract, "load_run_config",
                               return_value={"optical_mode": "SEQ3"}), \
             mock.patch("serial.Serial", return_value=port):
            SerialReceiver(com="COM17", baud=3_000_000)._open()
        commands = port.writes
        self.assertLess(commands.index(b"CHARGE OFF\r\n"),
                        commands.index(b"FNIRS OPTICAL START\r\n"))
        self.assertLess(commands.index(b"FNIRS OPTICAL START\r\n"),
                        len(commands) - 1)
        self.assertEqual(commands[-1], b"EEG UART ON\r\n")

    def test_four_board_reconnect_waits_for_optical_cleanup(self):
        port = FakeSerial({
            b"FNIRS OPTICAL STOP\r\n": [b"OK FNIRS OPTICAL STOP hal=2\r\n",
                                          b"OK FNIRS OPTICAL STOP hal=0\r\n"],
            b"EEG RATE 1000\r\n": b"OK EEG RATE selected=1000 active=1000 uart_baud=3000000\r\n",
            b"FNIRS MODE SEQ\r\n": b"OK FNIRS MODE SEQ\r\n",
            **{f"FNIRS LED {i} 25 25\r\n".encode("ascii"):
               f"OK FNIRS LED source={i} wave1=25 wave2=25 preset=1 applied=0\r\n".encode("ascii")
               for i in range(1, 5)},
            b"FNIRS OPTICAL START\r\n": b"OK FNIRS OPTICAL START mode=1 prf_hz=400 hal=0\r\n",
        })
        with mock.patch.object(receivers_module.contract, "load_run_config",
                               return_value={"optical_mode": "SEQ",
                                             "optical_led_codes": [[25, 25]] * 4}), \
             mock.patch("serial.Serial", return_value=port):
            rx = SerialReceiver(com="COM17", baud=3_000_000)
            rx._open()
        commands = port.writes
        stops = [i for i, command in enumerate(commands)
                 if command == b"FNIRS OPTICAL STOP\r\n"]
        self.assertEqual(len(stops), 2)
        self.assertLess(stops[-1], commands.index(b"FNIRS MODE SEQ\r\n"))
        self.assertLess(commands.index(b"EEG RATE 1000\r\n"),
                        commands.index(b"FNIRS OPTICAL START\r\n"))
        self.assertEqual(sum(command.startswith(b"FNIRS LED ") for command in commands), 4)
        self.assertLess(commands.index(b"FNIRS LED 4 25 25\r\n"),
                        commands.index(b"FNIRS OPTICAL START\r\n"))
        self.assertIn("四板十槽", rx.mode_note)
        self.assertIn("LED 码=", rx.mode_note)

    def test_serial_small_reads_are_batched_without_losing_bytes(self):
        rx = SerialReceiver(com="COM17", baud=3_000_000)
        rx.running = True

        class SmallReads:
            in_waiting = 100
            reads = 0

            def read(self, _size):
                self.reads += 1
                if self.reads == 200:
                    rx.running = False
                return bytes([self.reads % 256]) * 100

        with mock.patch.object(rx, "_poll_if_due"), mock.patch.object(rx, "_consume_bytes"):
            rx._read_loop(SmallReads())
        chunks = []
        while True:
            chunk = rx.pop()
            if chunk is None:
                break
            chunks.append(chunk)
        self.assertEqual(sum(map(len, chunks)), 20_000)
        self.assertLess(len(chunks), 20)
        self.assertEqual(rx.n_queue_dropped, 0)

    def test_disconnect_turns_off_firmware_uart_stream(self):
        rx = SerialReceiver(com="COM17", baud=3_000_000)
        port = FakeSerial()
        rx._ser = port
        rx.running = True
        with mock.patch.object(rx, "_text_transaction", side_effect=lambda command, *_: (
                bool(port.write(command.encode("ascii") + b"\r\n")), "", b"OK EEG UART OFF\r\n")):
            rx.stop()
        self.assertEqual(port.writes[-1], b"EEG UART OFF\r\n")
        self.assertTrue(port.closed)
        self.assertFalse(rx.running)

    def test_udp_charge_lock_is_cleared_before_retry(self):
        port = FakeSerial({
            b"EEG OUTPUT UDP\r\n": [b"ERR EEG OUTPUT UDP result=6\r\n",
                                        b"OK EEG OUTPUT UDP result=0\r\n"],
            b"CHARGE OFF\r\n": b"OK CHARGE OFF result=0\r\n",
        })
        with mock.patch("serial.Serial", return_value=port):
            request_eeg_udp_mode("COM17", 921600)
        self.assertEqual(port.writes, [b"EEG OUTPUT UART\r\n", b"EEG UART OFF\r\n",
                                       b"DEVICE UID\r\n", b"DEVICE ID SET 1\r\n",
                                       b"EEG OUTPUT UDP\r\n", b"CHARGE OFF\r\n",
                                       b"EEG OUTPUT UDP\r\n"])
        self.assertTrue(port.closed)

    def test_pending_charge_off_is_reported_as_failure(self):
        port = FakeSerial({
            b"EEG UART ON\r\n": b"ERR EEG UART blocked by charge lock; send CHARGE OFF\r\n",
            b"CHARGE OFF\r\n": b"OK CHARGE OFF result=8\r\n",
        })
        with mock.patch("serial.Serial", return_value=port):
            with self.assertRaisesRegex(LinkError, "未实际生效"):
                SerialReceiver(com="COM17", baud=921600)._open()
        self.assertTrue(port.closed)


class BatteryStatusQueryTest(unittest.TestCase):
    """按 README_UART_COMMANDS.md 回包格式解析；read_result 不是电量字段。"""

    def test_battery_percent_is_parsed(self):
        # 权威回包前缀是 IP5356M CHARGE；电量只在明确带 % 时取。
        self.assertEqual(parse_battery_reply(b"IP5356M CHARGE soc=87% vbus=0"),
                         (87.0, "IP5356M CHARGE soc=87% vbus=0"))
        self.assertEqual(parse_battery_reply(b"IP5356M CHARGE pct=42.5%\r"),
                         (42.5, "IP5356M CHARGE pct=42.5%"))

    def test_real_soc_reply_with_charge_fields_is_parsed(self):
        # 2026-12-01 COM4 真机回包：有明确 soc=94% 才显示 94%。
        line = (b"IP5356M CHARGE CHARGING vbus=4575mV iin=664mA vbat=4170mV "
                b"ibat=687mA soc=94% chg=1 full=0 timeout=0 ntc=00 d0=AD e9=2A "
                b"ext=1 request=1 applied=1")
        self.assertEqual(parse_battery_reply(line), (94.0, line.decode()))

    def test_read_result_is_not_battery_percent(self):
        # 2026-11-30 现场更正：read_result=8 不是 8% 电量，不能显示成百分比。
        line = b"IP5356M CHARGE STANDBY read_result=8 int=0"
        self.assertEqual(parse_battery_reply(line), (-1.0, line.decode()))
        self.assertEqual(battery_status_text(line.decode()),
                         "非电量字段 read_result=8")

    def test_unknown_battery_format_keeps_raw_and_reports_unknown(self):
        # 文档未给百分比字段名；vbus(mV)/裸数字/超范围不得当成百分比。
        for raw in (b"IP5356M CHARGE request=ON applied=1 vbus=3700 chg=0",
                    b"IP5356M CHARGE battery=87", b"IP5356M CHARGE soc=150%"):
            pct, text = parse_battery_reply(raw)
            self.assertEqual(pct, -1.0, raw)
            self.assertIn("IP5356M CHARGE", text)

    def test_soc_zero_is_a_valid_reading_not_a_failure(self):
        """soc=0% 要当合法值解析出来，再由 vbat 交叉校验决定可不可信。

        2026-12-01 E3 实测：3.80V 时这块电量计已经报 soc=1%。所以低电量的
        0~5% 不能一律判成"读数错误"，只有 4.0V 以上还报 0% 才是真矛盾。
        """
        line = b"IP5356M CHARGE STANDBY vbat=4170mV soc=0% read_result=0"
        self.assertEqual(parse_battery_reply(line)[0], 0.0)
        self.assertIn("矛盾", battery_conflict_text(line.decode(), 0.0))
        # E3 实测组合：3.80V / 1% 是这台设备的真实映射，不能算矛盾。
        e3 = ("IP5356M CHARGE DISABLED vbus=5018mV iin=152mA vbat=3800mV "
              "ibat=188mA soc=1% chg=0")
        note = battery_conflict_text(e3, 1.0)
        self.assertIn("低压", note)
        self.assertNotIn("矛盾", note)
        low = "IP5356M CHARGE STANDBY vbat=3050mV soc=0%"
        self.assertIn("自洽", battery_conflict_text(low, 0.0))
        self.assertEqual(battery_conflict_text("IP5356M CHARGE soc=94%", 94.0), "")

    def test_soc_field_wins_over_earlier_percent_token(self):
        """回包里先出现别的百分比时，仍然取 soc= 那一个。"""
        line = b"IP5356M CHARGE duty=30% vbat=4170mV soc=88%"
        self.assertEqual(parse_battery_reply(line)[0], 88.0)

    def test_status_dropped_is_parsed(self):
        # README:49/73 EEG STATUS 的 dropped 是链路累计丢样数。
        line = b"EEG acquisition=1 output=UART uart=1 dropped=3 uart_sent=900"
        self.assertEqual(parse_status_reply(line),
                         (3, line.decode()))
        self.assertEqual(parse_status_reply(b"EEG uart=1"), (None, "EEG uart=1"))

    def test_bare_cr_terminated_reply_is_extracted(self):
        """[规格] 回包只以裸 \\r 结尾、后面紧跟二进制帧时也必须解析出电量。

        旧实现只按 \\n 分行，这类回包永远卡在 tail 里，界面恒定"等待 BAT READ
        应答 / 电量 --%"。这是从真实字节流复现出来的缺陷，不是格式猜测。
        """
        bat = (b"IP5356M CHARGE DISABLED vbus=5018mV iin=152mA "
               b"vbat=3804mV ibat=188mA soc=1% chg=0")
        data = b"\xaa\x55\x10\x20" + bat + b"\r\xaa\x55\x11"
        _, raw, pct, _, _ = _extract_status_fields(data, b"")
        self.assertEqual(pct, 1.0)
        self.assertEqual(raw, bat.decode())

    def test_soc_field_is_recognised_without_ip5356m_prefix(self):
        """[规格] 电量字段 soc=<n>% 是唯一事实源（用户 2026-12-07 确认）。

        固件回包头变化（不再以 IP5356M 开头）时，旧实现会把整条回包丢掉，
        界面恒显 `--%`。按字段识别后必须照常解析出百分比。
        """
        for reply in (b"BAT soc=87%\r\n",
                      b"OK CHARGE STANDBY vbat=4170mV soc=94% chg=0\r\n",
                      b"soc=0%\r\n"):
            _, raw, pct, _, _ = _extract_status_fields(
                b"\xaa\x55\x10\x20" + reply, b"")
            self.assertIsNotNone(raw, reply)
            self.assertIn("soc=", raw)
        self.assertEqual(_extract_status_fields(b"BAT soc=87%\r\n", b"")[2], 87.0)
        self.assertEqual(
            _extract_status_fields(b"OK CHARGE vbat=4170mV soc=94%\r\n", b"")[2],
            94.0)
        # soc=0% 是合法取值，不能当解析失败吞掉
        self.assertEqual(_extract_status_fields(b"soc=0%\r\n", b"")[2], 0.0)

    def test_soc_fallback_does_not_swallow_non_battery_lines(self):
        """[规格] 兜底只认 soc=/pct= 带 % 的字段，别的回包不许被当成电量。"""
        _, raw, pct, _, _ = _extract_status_fields(
            b"EEG acquisition=1 dropped=3\r\n", b"")
        self.assertIsNone(raw)
        self.assertIsNone(pct)
        # read_result / 裸数字 / mV 都不是电量字段
        _, raw, pct, _, _ = _extract_status_fields(
            b"IP5356M CHARGE STANDBY read_result=8 int=0\r\n", b"")
        self.assertEqual(pct, -1.0)

    def test_soc_fallback_handles_binary_tail_before_field(self):
        """[规格] soc 字段前粘着二进制帧尾巴时也要切出 ASCII 段再解析。"""
        data = b"\xaa\x55\x10\x20\xff\xfeBAT soc=63% chg=0\r\n"
        _, raw, pct, _, _ = _extract_status_fields(data, b"")
        self.assertEqual(pct, 63.0)
        self.assertIn("soc=63%", raw)

    def test_firmware_refuses_battery_while_streaming(self):
        """[E3 依据] 2026-12-07 COM4@3M 真机：BAT READ 回包前缀是 IP5356M CACHED。

        固件在 EEG 流式期间不给电量数值。放宽前缀后必须把原文抓出来，界面才
        能显示"固件拒绝"而不是"等待 BAT READ 应答"；数值仍必须是 -1，不能编。
        """
        reply = b"IP5356M CACHED unavailable while EEG streaming\r\n"
        _, raw, pct, _, _ = _extract_status_fields(b"\xaa\x55\x10\x20" + reply, b"")
        self.assertEqual(pct, -1.0)
        self.assertIn("CACHED unavailable", raw)
        text = battery_status_text(raw)
        self.assertIn("固件拒绝", text)
        self.assertNotIn("等待 BAT READ 应答", text)

    def test_split_ascii_reply_across_reads_is_assembled(self):
        rx = SerialReceiver(com="COM17")
        rx._consume_bytes(b"\xaa\x55\x00\x01IP5356M CHARGE soc=6")
        self.assertEqual(rx.battery_pct, -1.0)          # 半行不猜
        rx._consume_bytes(b"7%\r\n")
        self.assertEqual(rx.battery_pct, 67.0)
        self.assertEqual(rx.battery_raw, "IP5356M CHARGE soc=67%")

    def test_status_line_updates_mcu_dropped(self):
        rx = SerialReceiver(com="COM17")
        rx._consume_bytes(b"EEG acquisition=1 output=UART dropped=12\r\n")
        self.assertEqual(rx.mcu_dropped, 12)
        self.assertEqual(rx.stats()["mcu_dropped"], 12)

    def test_query_writes_bat_read_and_reports_write_failure(self):
        port = FakeSerial()
        rx = SerialReceiver(com="COM17")
        rx._query_commands(port)
        self.assertEqual(port.writes, [POLL_COMMANDS[0]])
        self.assertEqual(rx.stats()["query_error"], "")

        # 按权威命令表轮换 BAT READ / EEG STATUS
        alt_port = FakeSerial()
        alt_rx = SerialReceiver(com="COM17")
        for _ in range(len(POLL_COMMANDS)):
            alt_rx._query_commands(alt_port)
        self.assertEqual(alt_port.writes, list(POLL_COMMANDS))
        self.assertIn(b"BAT READ\r\n", alt_port.writes)
        self.assertIn(b"EEG STATUS\r\n", alt_port.writes)
        self.assertEqual(alt_rx.stats()["last_query"],
                         POLL_COMMANDS[-1].decode().strip())

        # UI 点"读电量"强制问 BAT READ
        force_port = FakeSerial()
        force_rx = SerialReceiver(com="COM17")
        force_rx._query_commands(force_port, force_battery=True)
        self.assertEqual(force_port.writes, [b"BAT READ\r\n"])

        class BrokenPort:
            def write(self, _):
                raise OSError("port gone")

            def flush(self):
                pass

        rx._query_commands(BrokenPort())
        self.assertIn("发送失败", rx.stats()["query_error"])

    def test_serial_forced_battery_query_does_not_wait_for_incoming_bytes(self):
        """充电禁传停发 EEG 后没有新字节，也必须能主动发出 BAT READ。

        旧实现把轮询放在 `if d:` 内：没有帧就没有查询，手动点读电量会一直
        停在 --%。现场表现就是"电量有时能查到，有时查不到"。
        """
        class NoDataThenStop(FakeSerial):
            def __init__(self):
                super().__init__()
                self.reads = 0

            def read(self, size):
                self.reads += 1
                if self.reads >= 3:
                    raise StopIteration
                return b""

        port = NoDataThenStop()
        rx = SerialReceiver(com="COM17")
        rx.running = True
        rx.request_battery()
        with self.assertRaises(StopIteration):
            rx._read_loop(port)
        self.assertEqual(port.writes, [b"BAT READ\r\n"])
        self.assertEqual(rx.stats()["last_query"], "BAT READ")

    def test_serial_poll_skips_during_charge_transaction(self):
        """CHARGE 命令等回包期间不能插入 BAT READ，避免两条文本命令打架。"""
        port = FakeSerial()
        rx = SerialReceiver(com="COM17")
        rx._text_waiter = {"buf": bytearray(), "lock": threading.Lock()}
        rx.request_battery()
        rx._poll_if_due(port, time.monotonic())
        self.assertEqual(port.writes, [])
        self.assertTrue(rx._force_battery)   # 请求保留，充电事务结束后再发

    def test_ascii_reply_glued_to_binary_tail_is_parsed(self):
        """回包贴在 AA55 帧二进制尾后也能抓到；纯二进制残片不当回包。"""
        rx = SerialReceiver(com="COM17")
        rx._consume_bytes(b"\xaa\x55\x01\x02\x03IP5356M CHARGE soc=87%\r\n")
        self.assertEqual(rx.battery_pct, 87.0)
        self.assertEqual(rx.battery_raw, "IP5356M CHARGE soc=87%")

        rx2 = SerialReceiver(com="COM17")
        rx2._consume_bytes(b"\xaa\x55\x01\xff\x00EEG acquisition=1 dropped=5\r\n")
        self.assertIn("EEG acquisition=", rx2.status_raw)
        self.assertEqual(rx2.mcu_dropped, 5)

        rx3 = SerialReceiver(com="COM17")
        rx3._consume_bytes(b"\xaa\x55\x01\xff\x00\x0a\xff")
        self.assertEqual(rx3.battery_raw, "")
        self.assertEqual(rx3.battery_pct, -1.0)


class UdpStatusProbeTest(unittest.TestCase):
    """WiFi 收 EEG、串口只读电量：不能把 UDP 输出模式抢回 UART。"""

    def test_status_probe_reads_battery_without_mode_switch(self):
        class OneShotStatusSerial(FakeSerial):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.seen_reply = False

            def read(self, size):
                chunk = super().read(size)
                if chunk:
                    self.seen_reply = True
                elif self.seen_reply:
                    raise StopIteration
                return chunk

        probe = StatusSerialProbe("COM17")
        probe.running = True
        port = OneShotStatusSerial(replies={
            b"BAT READ\r\n": b"IP5356M CHARGE CHARGING soc=94%\r\n",
        })
        with self.assertRaises(StopIteration):
            probe._read_loop(port)
        self.assertEqual(port.writes, [b"BAT READ\r\n"])
        self.assertEqual(probe.battery_pct, 94.0)
        self.assertIn("soc=94%", probe.battery_raw)

    def test_udp_stats_merge_status_probe(self):
        rx = EspUdpReceiver("127.0.0.1", port=5000, status_com="COM17")
        rx.status_probe.battery_pct = 94.0
        rx.status_probe.battery_raw = "IP5356M CHARGE CHARGING soc=94%"
        rx.status_probe.mcu_dropped = 3
        rx.last_dropped = None
        st = rx.stats()
        self.assertEqual(st["battery_pct"], 94.0)
        self.assertEqual(st["mcu_dropped"], 3)
        self.assertEqual(rx.battery_pct, 94.0)

        ret = rx.request_battery()
        self.assertIn("BAT READ", ret)
        self.assertTrue(rx.status_probe._force_battery)
        self.assertEqual(rx.status_probe.battery_pct, -1.0)

    def test_make_receiver_passes_control_com_to_udp(self):
        rx = make_receiver("udp", target_ip="127.0.0.1", port=5000,
                           com="COM17", baud=921600)
        self.assertIsInstance(rx, EspUdpReceiver)
        self.assertIsNotNone(rx.status_probe)
        self.assertEqual(rx.status_probe.com, "COM17")
        self.assertEqual(rx.status_probe.baud, 921600)


if __name__ == "__main__":
    unittest.main()

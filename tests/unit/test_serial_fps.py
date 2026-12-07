"""串口链路帧率口径：按帧内设备时钟算，不把数字凑到 1000。

背景：真机 1000 SPS 板卡界面显示 993.9Hz，现场误判为下位机丢帧。
核查真机 CSV：seq 零缺口、设备时间戳算出 998Hz；993.9 来自挂钟
(n_frames-1)/(t_last-t_first)，span 被 UI 调度拉长。本测试锁住新口径：
设备时钟优先、无设备时间时回退挂钟、不伪造/凑数。
证据等级：E1（自造数据纯函数自测），不是 E3 真机验证。
"""
import os
import sys
from pathlib import Path
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

from source import RealSource


class _NoRx:
    kind = "serial"
    mode_note = "fake serial for fps test"

    def stats(self):
        return {}

    def start(self):
        pass

    def stop(self):
        pass


def _make_serial_src():
    """绕开串口打开，只测 RealSource 的帧率口径。"""
    src = RealSource.__new__(RealSource)
    src.proto = "serial"
    src.com = "COM3"
    src.baud = 3000000
    src.target_ip = None
    src._rx = _NoRx()
    src._buf = bytearray()
    src._dump = None
    src.n_frames = 0
    src.n_crc_bad = 0
    src.n_hdr_bad = 0
    src._t_first = None
    src._t_last = None
    src._first_dev_seq = src._first_dev_tick = None
    src._last_dev_seq = src._last_dev_tick = None
    src._replay = None
    return src


class SerialFpsTest(unittest.TestCase):
    def test_device_clock_used_for_serial_not_wall_clock(self):
        """设备时钟口径：seq 跨度 1000 帧 / 1001ms ≈ 999Hz，不受挂钟影响。"""
        src = _make_serial_src()
        # ts_abs_ms 为 1ms 递增；frame_to_ui_dict 把它映射成 t_dev_ms。
        frames = [{"seq": s, "t_dev_ms": 1000 + s} for s in range(1001)]
        src.n_frames = len(frames)
        src._t_first, src._t_last = 0.0, 2.0   # 故意造 500Hz 的挂钟假象
        # 直接喂设备首末统计（等价于 poll_frames 里的记录）
        src._first_dev_seq, src._first_dev_tick = frames[0]["seq"], frames[0]["t_dev_ms"]
        src._last_dev_seq, src._last_dev_tick = frames[-1]["seq"], frames[-1]["t_dev_ms"]
        fps = src.measured_fps()
        self.assertAlmostEqual(fps, 1000.0, delta=1.0)
        self.assertGreater(fps, 900.0, "串口帧率不得被挂钟假象拉到 500Hz")
        # 明确不凑数：设备时钟真值 998Hz 时，不许显示成 1000。
        # seq 跨度 1000 帧，tick 跨度改为 1002ms -> 998.0Hz。
        src._last_dev_tick = src._first_dev_tick + 1002
        self.assertAlmostEqual(src.measured_fps(), 1000.0 * 1000 / 1002, delta=0.5)
        self.assertLess(src.measured_fps(), 1000.0, "不得把设备真实帧率凑到 1000")

    def test_no_device_time_falls_back_to_wall_clock(self):
        """老协议没填设备时间时回退挂钟，不能显示 --。"""
        src = _make_serial_src()
        src.n_frames = 101
        src._t_first, src._t_last = 0.0, 0.1
        fps = src.measured_fps()
        self.assertAlmostEqual(fps, 1000.0, delta=1.0)

    def test_zero_tick_frames_do_not_pollute_device_clock(self):
        """t_dev_ms=0 的帧不进设备时钟口径，避免 0ms 起点除零/跳变。"""
        src = _make_serial_src()
        for fr in [{"seq": 0, "t_dev_ms": 0}, {"seq": 1, "t_dev_ms": 10},
                   {"seq": 2, "t_dev_ms": 11}]:
            tick = int(fr["t_dev_ms"] or 0)
            if tick <= 0:
                continue
            if src._first_dev_seq is None:
                src._first_dev_seq, src._first_dev_tick = fr["seq"], tick
            src._last_dev_seq, src._last_dev_tick = fr["seq"], tick
        self.assertEqual(src._first_dev_seq, 1)
        self.assertEqual(src._first_dev_tick, 10)
        self.assertAlmostEqual(src.measured_fps(), 1000.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()

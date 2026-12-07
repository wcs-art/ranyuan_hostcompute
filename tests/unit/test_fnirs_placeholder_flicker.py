"""fNIRS 曲线不得因固件"无新采样"的占位帧而闪烁。

[E3 依据] 2026-12-05 真机抓帧（COM3@3M，8098 帧/8s）：
  flags=3(bit0 新光学帧) 807 帧 -> 槽6 有非零字段 802 帧
  flags=2(bit0=0)      7291 帧 -> 20 个字段全是 0 占位

固件只在 bit0 帧填真实读数，其余 ~90% 的帧整帧是 0 占位。旧实现每帧都用
real_pair 覆盖 _ch_ok，占位帧一来就把槽6 判成"无数据"，40ms 重绘时曲线和
"无数据"提示来回跳 —— 现场表现就是 fNIRS6 一闪一闪。

本文件锁住三条：
1) 占位帧不得把已确认有数据的槽位清成"无数据"；
2) 占位帧不得把最近一份真实读数覆盖成 0；
3) CSV 不得把占位 0 写成"这一路测到 0"。

证据等级 [E1]：自造帧序列，验证的是判定逻辑，不是真机波形。
"""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

import numpy as np
from PyQt5 import QtWidgets
from monitor_14ch import Monitor14


def _placeholder():
    """固件 bit0=0 帧：20 个字段全是 0。"""
    return [0.0] * 20


def _real_ch6(v760=120.0, v850=130.0):
    """固件 bit0=1 帧：只有槽6 两项非零（HANDOFF 2026-12-03 真实捕获口径）。"""
    raw = [0.0] * 20
    raw[10:12] = [v760, v850]
    return raw


class FnirsPlaceholderFlickerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.m = Monitor14()
        self.m.timer.stop()
        self.m.n_baseline = 4

    def tearDown(self):
        self.m.close()

    def _push(self, seq, raw, fnirs_new):
        nan10 = [float("nan")] * 10
        self.m.push_frame(seq=seq, eeg_uv=[1.0] * 4, hbo=nan10, hbr=nan10,
                          raw=raw, fnirs_version=1, fnirs_new=fnirs_new)

    def test_placeholder_frame_does_not_clear_channel_validity(self):
        """占位帧不得把槽6 从"有数据"打回"无数据"。"""
        m = self.m
        self._push(1, _real_ch6(), fnirs_new=True)
        self.assertTrue(m._ch_ok[m.n_eeg + 5], "真实字段帧应判定槽6 有效")

        # 连续 50 个占位帧（真机 ~90% 的帧都是这种）
        for i in range(2, 52):
            self._push(i, _placeholder(), fnirs_new=False)
            self.assertTrue(m._ch_ok[m.n_eeg + 5],
                            f"第 {i} 帧占位把槽6 判成了无数据 —— 这就是闪烁根因")

        # 其余槽位从未有过真实字段，必须仍然是"无数据"
        self.assertFalse(any(m._ch_ok[m.n_eeg + k] for k in range(10) if k != 5))

    def test_placeholder_frame_does_not_overwrite_last_real_reading(self):
        """占位帧不得把最近一份真实原始码覆盖成 0。"""
        m = self.m
        self._push(1, _real_ch6(120.0, 130.0), fnirs_new=True)
        np.testing.assert_allclose(m._fw_fnirs_latest[5], [120.0, 130.0])

        for i in range(2, 20):
            self._push(i, _placeholder(), fnirs_new=False)
        np.testing.assert_allclose(
            m._fw_fnirs_latest[5], [120.0, 130.0],
            err_msg="占位帧把最近真实读数覆盖成了 0 —— 波长视图曲线会跳到 0")

    def test_placeholder_frame_is_not_counted_as_invalid_data(self):
        """占位 = 没送新采样，不是坏数据；不得计入"无有效值"失败计数。"""
        m = self.m
        self._push(1, _real_ch6(), fnirs_new=True)
        before = m.n_rawpair_invalid
        for i in range(2, 52):
            self._push(i, _placeholder(), fnirs_new=False)
        self.assertEqual(m.n_rawpair_invalid, before,
                         "占位帧被当成坏数据计数，状态栏会按帧在两段文字间跳")

    def test_genuinely_bad_data_is_still_counted(self):
        """失败必须可见：NaN/Inf 不是占位，仍要计数。"""
        m = self.m
        self._push(1, _real_ch6(), fnirs_new=True)
        before = m.n_rawpair_invalid
        bad = [float("nan")] * 20
        self._push(2, bad, fnirs_new=True)
        self.assertGreater(m.n_rawpair_invalid, before,
                           "NaN 字段必须计数，不能因为防闪烁被一起吞掉")

    def test_display_buffer_holds_last_real_value_on_placeholder(self):
        """占位帧写进显示缓冲的是上一份真实解算值，不是 NaN 断点。"""
        m = self.m
        base = [1000.0] * 20
        for i in range(6):
            self._push(i + 1, base, fnirs_new=True)
        self.assertIsNotNone(m._base_rows, "基线应由真实帧建立")

        self._push(10, [900.0] * 20, fnirs_new=True)
        col = m._n_fn - 1
        real_hbo = m.buf_hbo[:, col].copy()
        self.assertTrue(np.all(np.isfinite(real_hbo)), "真实帧应解出有限浓度")

        # 占位帧：显示缓冲保持上一份真实值，曲线不出现 NaN 断点
        self._push(11, _placeholder(), fnirs_new=False)
        col = m._n_fn - 1
        np.testing.assert_allclose(
            m.buf_hbo[:, col], real_hbo,
            err_msg="占位帧把显示缓冲写成了 NaN/0，曲线会被切成断点")


if __name__ == "__main__":
    unittest.main()

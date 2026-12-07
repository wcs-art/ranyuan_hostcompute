"""2026-12-07 用户反馈三项：时间轴一卡一卡 / 丢包率太高 / 电量不显示。

本文件只覆盖上位机能改的两项（时间轴缺口、丢包率显示口径）。
电量是下位机固件在 EEG 流式期间拒绝上报（E3 2026-12-07: CACHED unavailable），
上位机不能编百分比，测试里只断言"不显示假值"。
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
import pytest
from PyQt5 import QtWidgets

from monitor_14ch import Monitor14


class GapAndLossTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.m = Monitor14()
        self.m.timer.stop()
        self.m.n_baseline = 2
        self.m.fnirs_quality = None

    def tearDown(self):
        self.m.close()

    def _push(self, seq, val=1.0):
        self.m.push_frame(seq=seq, eeg_uv=[val] * 4,
                          hbo=[float("nan")] * 10, hbr=[float("nan")] * 10,
                          raw=[1000.0] * 20, fnirs_version=2, fnirs_new=True)

    # ---- 时间轴缺口 ------------------------------------------------------
    def test_gap_advances_axis_and_fills_nan_not_zero(self):
        """丢 N 帧时横轴推进 N+1 点，缺口是 NaN（不画线），不是 0。"""
        m = self.m
        self._push(1, 1.0)
        self._push(2, 1.0)
        n_before = m._n_eeg
        self._push(10, 2.0)                    # 丢 7 帧
        self.assertEqual(m._n_eeg - n_before, 8, "丢 7 帧应推进 8 个采样点")
        self.assertEqual(m._gap_filled, 7)
        self.assertEqual(m._gap_truncated, 0)
        col = m.buf_eeg.shape[1] - 1
        np.testing.assert_allclose(m.buf_eeg[:, col], 2.0)
        gap_cols = m.buf_eeg[:, col - 7:col]
        self.assertTrue(np.isnan(gap_cols).all(), "缺口必须是 NaN，不能补 0")

    def test_gap_keeps_fnirs_axis_aligned_with_eeg(self):
        """fNIRS 缓冲缺口同步补齐，两条曲线共用一条时间轴。"""
        m = self.m
        self._push(1)
        self._push(2)
        self._push(8)                          # 丢 5 帧
        self.assertEqual(m._n_fn, m._n_eeg, "fNIRS 与 EEG 绝对序号必须一致")

    def test_gap_over_limit_is_counted_not_silent(self):
        """超上限的缺口只计数，状态栏必须能报出来（失败可见）。"""
        m = self.m
        self._push(1)
        self._push(1 + 1 + m._GAP_FILL_MAX + 50)
        self.assertEqual(m._gap_filled, m._GAP_FILL_MAX)
        self.assertEqual(m._gap_truncated, 50)

    def test_no_gap_keeps_previous_behavior(self):
        """连续帧不补缺口，缓冲行为与改动前一致。"""
        m = self.m
        for i in range(1, 6):
            self._push(i, float(i))
        self.assertEqual(m._gap_filled, 0)
        col = m.buf_eeg.shape[1] - 1
        np.testing.assert_allclose(m.buf_eeg[:, col], 5.0)
        np.testing.assert_allclose(m.buf_eeg[:, col - 1], 4.0)

    # ---- 丢包率显示口径 --------------------------------------------------
    def test_loss_text_shows_window_not_cumulative(self):
        """状态栏丢包率是最近 500 帧的瞬时值；累计值另有出口。"""
        m = self.m
        self._push(1)
        self._push(2)
        self._push(10)                         # 丢 7 帧
        self._push(11)
        # 窗口内仍有缺口 -> 瞬时非 0
        self.assertNotIn("0.0%", m.loss_text())
        self.assertIn("累计丢包", m.cumulative_loss_text())
        # 连续喂满窗口后，瞬时值回到 0，累计仍保留历史
        for i in range(12, 12 + 600):
            self._push(i)
        self.assertIn("0.0%", m.loss_text())
        self.assertIn("丢 7", m.cumulative_loss_text())

    def test_status_bar_uses_window_loss(self):
        """状态栏主行用瞬时丢包，不被启动抖动长期污染。"""
        m = self.m
        self._push(1)
        self._push(50)                         # 启动期一次大缺口
        for i in range(51, 51 + 600):
            self._push(i)
        m._refresh_status()
        self.assertIn("丢包率 0.0%", m.lbl.text())

    # ---- 电量 ------------------------------------------------------------
    def test_battery_never_shows_fake_percent(self):
        """下位机不上报时必须是 --%，不拿 read_result 之类的字段冒充。"""
        m = self.m
        self._push(1)
        m._refresh_status()
        self.assertIn("电量 --%", m.lbl.text())
        m.set_battery(-1.0, "IP5356M CACHED unavailable")
        m._refresh_status()
        self.assertIn("电量 --%", m.lbl.text())
        self.assertNotRegex(m.lbl.text(), r"电量 \d+%")


if __name__ == "__main__":
    unittest.main()

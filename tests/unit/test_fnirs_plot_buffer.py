"""fNIRS 绘图缓存应覆盖完整时间窗，并在环形回绕后保持顺序。"""
import os
import sys
import time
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


class FnirsPlotBufferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.monitor = Monitor14()
        self.monitor.timer.stop()

    def tearDown(self):
        self.monitor.close()

    def test_full_window_and_wrap_order(self):
        m = self.monitor
        n_buf = int(m.fs_eeg * 30)
        n_win = int(m.fs_eeg * 10)
        self.assertEqual(m.buf_hbo.shape[1], n_buf)
        self.assertEqual(m.buf_hbr.shape[1], n_buf)
        self.assertEqual(m.fs_fnirs, m.fs_eeg)

        wrap_start = n_buf - n_win // 5
        sample_ids = np.arange(n_win, n_win + n_buf)
        m.buf_hbo[0, sample_ids % n_buf] = sample_ids
        # 本测试验证完整缓冲和回绕顺序，显式关闭绘制抽稀；实时界面另有限点测试。
        x, segment = m._take(m.buf_hbo, wrap_start, n_win, m.fs_eeg, n_win + n_buf,
                             max_pts=n_win)
        self.assertEqual(len(x), n_win)
        np.testing.assert_array_equal(segment[0], np.arange(wrap_start, wrap_start + n_win))
        self.assertAlmostEqual(x[-1] - x[0], (n_win - 1) / m.fs_eeg)

    def test_zero_placeholder_spans_ten_second_plot(self):
        m = self.monitor
        m._recv = m._n_eeg = m._n_fn = int(m.fs_eeg * 45)
        m._ch_ok = [True] * m.n_total
        m._t_rx = time.time()
        m.win_s = 10.0                 # 本用例固定 10s，不跟随界面默认档位变化
        m._tick(force=True)
        eeg_x = m.curves[0].getData()[0]
        # 当前只绘制可见页；fNIRS 在第 2 页，切过去再取，隐藏页不重画是性能设计。
        m._show_page(1)
        m._tick(force=True)
        fnirs_x = m.curves[4].getData()[0]
        # 缓冲覆盖完整 10s；屏幕曲线允许按像素密度抽稀，不拿显示点数当样本数。
        from monitor_14ch import MAX_DRAW
        self.assertGreater(len(eeg_x), 0)
        self.assertLessEqual(len(eeg_x), MAX_DRAW)
        self.assertLessEqual(len(fnirs_x), MAX_DRAW)
        self.assertAlmostEqual(eeg_x[-1] - eeg_x[0], 10.0, delta=0.05)
        np.testing.assert_array_equal(fnirs_x, eeg_x)

    def test_each_frame_writes_next_ring_column(self):
        m = self.monitor
        for i in range(3):
            m.push_frame(seq=i, eeg_uv=[0.0] * 4,
                         hbo=[float(i)] * 10, hbr=[float(-i)] * 10,
                         raw=None, t_dev_ms=i * 2)
        x, hbo = m._take(m.buf_hbo, 0, 3, 500.0, 3)
        _, hbr = m._take(m.buf_hbr, 0, 3, 500.0, 3)
        np.testing.assert_array_equal(hbo[0], [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(hbr[0], [0.0, -1.0, -2.0])
        self.assertEqual(len(x), 3)

    def test_firmware_frames_use_host_mbll_and_stable_metric_labels(self):
        """S1: 固件帧也在上位机解 ΔHbO2/ΔHbR, 单位 µM, 下拉框恒定两项。

        旧行为把原始码直接塞进 hbo/hbr 并把下拉框改成"波长1/波长2",
        那是把码值冒充浓度, 已作废。
        """
        m = self.monitor
        self.assertEqual([m.cmb_fnirs.itemText(i) for i in range(2)],
                         ["ΔHbO2", "ΔHbR"])
        # HANDOFF 2026-12-03 真实捕获：版本01 只有槽6两项非零。
        # 有效槽位必须按真实字段判定，不能按版本写死前6路。
        dark = [0.0] * 20
        dark[12:14] = [120.0, 130.0]
        # 真实链路 contract 在没浓度时传 NaN, 不传 0(0 会被当真实读数)。
        nan10 = [float("nan")] * 10
        m.push_frame(seq=1, eeg_uv=[1.0] * 4, hbo=nan10,
                     hbr=nan10, raw=dark, fnirs_version=1, fnirs_new=True)
        self.assertEqual(m.fnirs_version, 1)
        self.assertEqual(m.fnirs_unit, "µM")
        self.assertEqual([m.cmb_fnirs.itemText(i) for i in range(2)],
                         ["ΔHbO2", "ΔHbR"])  # 不随 proto_ver 劫持
        self.assertFalse(any(m._ch_ok[4:10]))       # 槽1~5 全零占位
        self.assertTrue(m._ch_ok[10])              # 只有槽6有真实字段
        self.assertFalse(any(m._ch_ok[11:]))
        # 基线未建完 -> 浓度留 NaN, 绝不把原始码当浓度画出来
        self.assertTrue(np.isnan(m.buf_hbo[0, 0]))
        self.assertTrue(np.isnan(m.buf_hbr[0, 0]))
        # 非光强且基线未建: 状态栏必须解释"为什么没曲线", 不能假装正常。
        state = m.fnirs_state()
        self.assertTrue("未解算" in state or "基线" in state, state)
        m.push_frame(seq=2, eeg_uv=[2.0] * 4, hbo=nan10,
                     hbr=nan10, raw=None, fnirs_version=1, fnirs_new=False)
        _, seg = m._take(m.buf_eeg, max(0, m._n_eeg - 2), 2, m.fs_eeg, m._n_eeg)
        self.assertEqual(seg[0, -1], 2.0)
        m.push_frame(seq=3, eeg_uv=[3.0] * 4, hbo=nan10,
                     hbr=nan10, raw=[float(i+100) for i in range(20)],
                     fnirs_version=2, fnirs_new=True)
        self.assertEqual(m.fnirs_version, 2)
        self.assertTrue(all(m._ch_ok[4:]))
        self.assertTrue(np.isnan(m.buf_hbo[9, 2]))  # 基线仍未建完
        m._tick(force=True)
        m._set_fnirs_metric(1)
        self.assertEqual(m.cmb_fnirs.currentIndex(), 1)
        self.assertEqual(m.cmb_fnirs.itemText(1), "ΔHbR")

    def test_version01_accepts_real_fields_outside_first_six(self):
        """[规格 HANDOFF 2026-12-03] 有效槽位按真实字段，不按版本写死前6路。"""
        m = self.monitor
        nan10 = [float("nan")] * 10
        raw = [0.0] * 20
        raw[14:16] = [210.0, 220.0]  # 槽8(index 7)两项非零
        m.push_frame(seq=1, eeg_uv=[1.0] * 4, hbo=nan10,
                     hbr=nan10, raw=raw, fnirs_version=1, fnirs_new=True)
        self.assertFalse(any(m._ch_ok[4:10]))  # 槽1~5 仍全零
        self.assertFalse(m._ch_ok[10])         # 槽6 本帧没有真实字段
        self.assertTrue(m._ch_ok[11])          # 槽8 有真实字段，必须被采集
        self.assertFalse(any(m._ch_ok[12:]))


if __name__ == "__main__":
    unittest.main()

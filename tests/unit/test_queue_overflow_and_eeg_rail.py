"""队列溢出并入丢包口径 + EEG 饱和判定。

2026-12-08 现场实测：串口 3177 包只解出 43 帧、队列溢出 2126 包，
状态栏丢包率仍显示 0.0% —— 队列丢的整包不进解析器，seq 看不到缺口。
同一批数据里 EEG1 恒为 ADC 0x800000(负满量程)，旧判据只看 RMS>1.0
反而判成"好"。两处都必须有回归测试。
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ev1", "algorithm"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ev1", "protocol"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "ev1", "ui"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import quality  # noqa: E402


class TestEegSaturation(unittest.TestCase):
    """饱和判定：满量程码值折算成 µV 后与实测峰值比。"""

    UV_PER_LSB = 2.2351741790771484e-05      # device_frame 默认口径(gain24/vref4.5/preamp1000)

    def test_negative_full_scale_is_saturated(self):
        """[规格] EEG1 恒为 ADC 0x800000 → 必须判"饱和"，不能判"好"。"""
        rail = quality.ADC_FULL_SCALE_CODE * self.UV_PER_LSB
        v = np.full((1, 500), -rail)
        self.assertEqual(quality.eeg_contact(v, uv_per_lsb=self.UV_PER_LSB), ["饱和"])

    def test_normal_channel_not_saturated(self):
        """正常脑电幅值(几十 µV)离满量程 187µV 很远，不能误报饱和。"""
        v = np.random.RandomState(0).randn(1, 500) * 20.0
        self.assertEqual(quality.eeg_contact(v, uv_per_lsb=self.UV_PER_LSB), ["好"])

    def test_no_uv_per_lsb_skips_saturation(self):
        """文本链路单位未定，不给 uv_per_lsb 就不判饱和（值域差上千倍会全误报）。"""
        rail = quality.ADC_FULL_SCALE_CODE * self.UV_PER_LSB
        v = np.full((1, 500), -rail)
        self.assertEqual(quality.eeg_contact(v), ["好"])

    def test_nan_gap_not_counted_as_peak(self):
        """丢包缺口补的是 NaN，不能算进峰值（否则一个缺口就把整道判饱和）。"""
        v = np.full((1, 500), 5.0)
        v[0, 10] = np.nan
        self.assertEqual(quality.eeg_contact(v, uv_per_lsb=self.UV_PER_LSB), ["好"])

    def test_all_nan_is_bad_contact(self):
        """整道都是缺口 = 没有有效样本，不能判"好"。"""
        self.assertEqual(quality.eeg_contact(np.full((1, 500), np.nan)), ["接触差"])


class TestQueueOverflowInLossRate(unittest.TestCase):
    """队列溢出必须进丢包率，且按窗口口径（不能把累计值塞进窗口）。"""

    @classmethod
    def setUpClass(cls):
        from PyQt5 import QtWidgets
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        import monitor_14ch
        cls.M = monitor_14ch

    def _new(self):
        return self.M.Monitor14()

    @staticmethod
    def _push(m, a, b):
        for s in range(a, b):
            m.push_frame(seq=s, eeg_uv=[1.0] * 4, hbo=[0.0] * 10, hbr=[0.0] * 10, raw=None)

    def test_overflow_makes_loss_rate_nonzero(self):
        """[规格] 只按 seq 算会把"成片丢数据"报成 0.0%，并入溢出后必须非 0。"""
        m = self._new()
        self._push(m, 1, 101)
        self.assertEqual(m.loss_text(), "丢包率 0.0%")
        m.note_queue_dropped(1993 * 100)          # 1993 帧 × 100B 帧长
        self._push(m, 101, 102)
        self.assertNotIn("0.0%", m.loss_text())

    def test_overflow_rolls_out_of_window(self):
        """[规格] 瞬时口径：溢出停止后推满窗口，丢包率要降回 0，累计仍留账。"""
        m = self._new()
        self._push(m, 1, 101)
        m.note_queue_dropped(1993 * 100)
        self._push(m, 101, 102)
        self._push(m, 102, 702)                   # 再推 600 帧 > 窗口 500
        self.assertIn("0.0%", m.loss_text())
        self.assertNotIn("队列溢出", m.loss_text())   # 窗口内已无溢出，不挂历史数
        self.assertIn("1916", m.cumulative_loss_text())   # 累计账目还在

    def test_cumulative_not_used_as_window_numerator(self):
        """[回归] 累计值除进窗口会得 79.9% 且永不下降；窗口只认增量。"""
        m = self._new()
        self._push(m, 1, 101)
        m.note_queue_dropped(1993 * 100)
        self._push(m, 101, 102)
        rate = m._window_loss_rate()
        # 窗口内 1 帧 + 1916 溢出帧，分子远小于累计总量
        self.assertLess(rate, 1.0)
        self._push(m, 102, 702)
        self.assertEqual(m._window_loss_rate(), 0.0)

    def test_repeated_call_does_not_double_count(self):
        """[规格] queue_dropped_bytes 是累计值，重复传同一个值不能重复累加。"""
        m = self._new()
        self._push(m, 1, 101)
        m.note_queue_dropped(20000)
        first = m._queue_dropped_frames
        m.note_queue_dropped(20000)
        self.assertEqual(m._queue_dropped_frames, first)

    def test_reset_clears_overflow_accounting(self):
        """换源后队列溢出计数归零，不带上一条链路的账。"""
        m = self._new()
        self._push(m, 1, 101)
        m.note_queue_dropped(20000)
        m.reset_buffers()
        self.assertEqual(m._queue_dropped_frames, 0)
        self.assertEqual(m._queue_dropped_window, 0)
        self.assertEqual(m._queue_dropped_pending, 0)


if __name__ == "__main__":
    unittest.main()

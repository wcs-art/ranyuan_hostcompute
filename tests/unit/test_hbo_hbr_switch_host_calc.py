"""S1: fNIRS 默认显示 ΔHbO2, 可切换 ΔHbR, 计算在上位机完成。

固件(fw100)只送 760/850 双波长原始码, 不送浓度。上位机按文档 §1/§3.6
走 码值->光强->ΔOD->MBLL 解出 ΔHbO2/ΔHbR, 单位 µM。
"""
import math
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

import derive
from monitor_14ch import Monitor14


class HostCalcHbSwitchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self._saved_params = derive._DEFAULT_PARAMS
        self.m = Monitor14()
        self.m.timer.stop()
        self.m.n_baseline = 4  # 缩短基线, 单测里快速进入解算段
        # 单测没有真实质控信号; 清掉避免 §1.5 全排除掩盖光强合法性这条路径。
        self.m.fnirs_quality = None

    def tearDown(self):
        derive._DEFAULT_PARAMS = self._saved_params
        self.m.close()

    def _use_direct_mode(self):
        """显式切到 dod_direct 回退口径。

        2026-12-11 起默认口径是文档 §3.3 的 intensity(log10)。dod_direct 仍是
        受支持的调试回退，所以这几条用例保留，但必须自己声明口径，不能再
        依赖"全局默认恰好是 dod_direct"。
        """
        from dataclasses import replace
        derive._DEFAULT_PARAMS = replace(derive.default_params(),
                                         input_mode="dod_direct")

    def _push(self, seq, raw):
        self.m.push_frame(seq=seq, eeg_uv=[0.0] * 4, hbo=[float("nan")] * 10,
                          hbr=[float("nan")] * 10, raw=raw,
                          fnirs_version=2, fnirs_new=True)

    def test_default_is_hbo_and_switch_points_to_hbr_buffer(self):
        """默认 ΔHbO2(index 0), buf_fn 指 hbo; 切到 index 1 指 hbr。"""
        m = self.m
        self.assertEqual(m.cmb_fnirs.currentIndex(), 0)
        self.assertEqual(m.cmb_fnirs.itemText(0), "ΔHbO2")
        self.assertEqual(m.cmb_fnirs.itemText(1), "ΔHbR")
        self.assertIs(m.buf_fn, m.buf_hbo)
        m._set_fnirs_metric(1)
        self.assertIs(m.buf_fn, m.buf_hbr)
        m._set_fnirs_metric(0)
        self.assertIs(m.buf_fn, m.buf_hbo)

    def test_firmware_raw_is_solved_on_host_not_copied_as_concentration(self):
        """固件帧的原始码不会被直接写进 hbo/hbr; 必须经上位机 MBLL 解算。"""
        m = self.m
        base = np.full(20, 100000.0)
        for i in range(4):  # 建基线
            self._push(i + 1, base.tolist())
        self.assertIsNotNone(m._base_rows, "基线应由上位机建立")

        # 两波长都下降 -> ΔOD>0, MBLL 应解出有限浓度(不是原始码 99000)
        # 文档 §3.4（2026-12-05 接入主链）：ΔOD 要过因果三点中值+滑动平均，
        # 单帧阶跃会被中值当尖峰削掉，所以必须连续喂样本让滤波器收敛再比对。
        drop = np.full(20, 90000.0)
        for k in range(8):
            self._push(10 + k, drop.tolist())
        hbo_last = m.buf_hbo[:, m._n_fn - 1]
        hbr_last = m.buf_hbr[:, m._n_fn - 1]
        self.assertTrue(np.all(np.isfinite(hbo_last)), "上位机应解出有限 ΔHbO2")
        self.assertTrue(np.all(np.isfinite(hbr_last)), "上位机应解出有限 ΔHbR")
        self.assertFalse(np.any(np.isclose(hbo_last, 99000.0)),
                         "不得把原始码当浓度")
        # ΔHbO2 与 ΔHbR 不同值 -> 两份缓冲确实分别来自 MBLL 的两行
        self.assertFalse(np.array_equal(hbo_last, hbr_last))
        self.assertEqual(m.fnirs_unit, "µM")  # 文档 §3.6：MBLL mM ×1000 后显示
        # 唯一出口 ×1000：曲线/CSV 的数值必须等于"滤波后 ΔOD → MBLL mM ×1000"。
        # 这里用公开 API 独立复算同一条链，不复用 monitor 内部状态。
        from derive import od_delta, od_delta_direct, mbll_batch, CausalOdFilter
        # 按当前生效口径独立复算：intensity=log10(I0/I)，dod_direct=线性近似。
        if derive.default_params().input_mode == "dod_direct":
            od = od_delta_direct(derive.dark_correct(drop), m._base_rows)
        else:
            od = od_delta(derive.raw_to_lux(drop), m._base_rows)
        ref = CausalOdFilter()
        for k in range(8):
            r = ref.push(od, k * 0.01)
        expected = mbll_batch(r.od[0::2], r.od[1::2])
        np.testing.assert_allclose(hbo_last, expected.hbo_mM * 1000.0, rtol=1e-9)
        np.testing.assert_allclose(hbr_last, expected.hbr_mM * 1000.0, rtol=1e-9)

    def test_firmware_uncalibrated_quality_does_not_block_direct_calc(self):
        """用户指定双波长直算：固件的"未标定"质检不能再把全部通道 mask 掉。"""
        self._use_direct_mode()
        m = self.m
        m.fnirs_quality = ["未标定"] * 10
        base = np.full(20, 100000.0)
        for i in range(4):
            self._push(i + 1, base.tolist())
        self._push(10, np.full(20, 90000.0).tolist())
        last = m._n_fn - 1
        self.assertTrue(np.all(np.isfinite(m.buf_hbo[:, last])))
        self.assertTrue(np.all(np.isfinite(m.buf_hbr[:, last])))
        self.assertIn("原始码当ΔOD直算", m.fnirs_state())

    def test_dark_negative_codes_are_solved_in_user_direct_mode(self):
        """用户指定直算：暗场负码也按 ΔOD 线性近似进 MBLL，不再拒解。"""
        self._use_direct_mode()
        m = self.m
        dark = [-27.0, 92.0] * 10
        for i in range(6):
            self._push(i + 1, dark)  # 全帧都一样, 含负数
        last = m._n_fn - 1
        self.assertTrue(np.all(np.isfinite(m.buf_hbo[:, last])))
        self.assertTrue(np.all(np.isfinite(m.buf_hbr[:, last])))
        self.assertIn("原始码当ΔOD直算", m.fnirs_state())

    def test_non_finite_codes_are_still_rejected(self):
        """NaN/Inf 仍计数并留空(CSV)，不冒充浓度；曲线侧零阶保持不断线。

        2026-12-11 起 buf 对 NaN 做零阶保持(上一份有效值)，所以绘图缓冲不再
        全 NaN —— 现场断点修复。CSV 仍按 _rec_row 掩码留空，n_rawpair_invalid
        仍计数，"不冒充浓度"的契约由 CSV 侧守。
        """
        m = self.m
        base = np.full(20, 100.0)
        for i in range(4):
            self._push(i + 1, base.tolist())
        self._push(10, [float("nan")] * 20)
        last = m._n_fn - 1
        self.assertGreater(m.n_rawpair_invalid, 0)
        # 整帧 NaN 时 hold 仍有上一份有效值(基线后第4帧解算)，buf 零阶保持不断线
        self.assertTrue(np.all(np.isfinite(m.buf_hbo[:, last])))
        self.assertTrue(np.all(np.isfinite(m.buf_hbr[:, last])))

    def test_switch_shows_solved_hbo_then_hbr_on_same_frame(self):
        """同一批解算结果, 切换指标后曲线取另一份, 值来自上位机 MBLL。"""
        m = self.m
        base = np.full(20, 100000.0)
        for i in range(4):
            self._push(i + 1, base.tolist())
        self._push(10, np.full(20, 95000.0).tolist())
        m._tick(force=True)
        self.assertEqual(m.cmb_fnirs.currentIndex(), 0)
        arr_hbo = m.curves[13].getData()[1]
        m._set_fnirs_metric(1)
        arr_hbr = m.curves[13].getData()[1]
        # 切换后整条历史换成另一份, 且与 hbo 不同(证明不是同一份假数据)
        self.assertFalse(np.array_equal(arr_hbo, arr_hbr))
        self.assertTrue(np.any(np.isfinite(arr_hbr)))

    def test_raw_wave_toggle_restores_dc9909c_view(self):
        """现场测试开关：复用 dc9909c 旧路径，两列字段直接进 hbo/hbr 缓冲。

        默认仍必须是 S1 浓度图；勾选后才切成"原始码·波长1/波长2"，
        单位 ADC码。按 HANDOFF 2026-12-03，全零字段是占位，
        不能画成平线冒充真实采集。
        """
        m = self.m
        self.assertFalse(m.wave_view)
        self.assertEqual(m.fnirs_unit, "µM")

        m.btn_wave_view.setChecked(True)
        self.assertTrue(m.wave_view)
        self.assertEqual(m.btn_wave_view.text(), "图谱: 波长1/波长2")
        self.assertEqual(m.cmb_fnirs.itemText(0), "原始码·波长1")
        self.assertEqual(m.cmb_fnirs.itemText(1), "原始码·波长2")
        self.assertEqual(m.fnirs_unit, "ADC码")
        # 图内必须写当前波长，不能只写"原始码"让现场分不清是哪一路
        self.assertEqual(m.plots[4].getAxis("left").labelText, "原始码 波长1")
        self.assertIn("波长1", m._overlay.getAxis("right").labelText)

        # 全零字段是占位，不画平线、状态栏明确 0/10。
        self._push(1, [0.0] * 20)
        self.assertFalse(any(m._ch_ok[m.n_eeg:]))
        self.assertIn("字段 0/10", m.fnirs_state())

        # 两列不同值：下拉切到"波长2"后 buf_fn 指向 hbr
        self._push(2, [100.0, 200.0] * 10)
        last = m._n_fn - 1
        np.testing.assert_allclose(m.buf_hbo[:, last], 100.0)
        np.testing.assert_allclose(m.buf_hbr[:, last], 200.0)
        m._set_fnirs_metric(1)
        self.assertIs(m.buf_fn, m.buf_hbr)
        self.assertEqual(m.cmb_fnirs.currentText(), "原始码·波长2")
        self.assertEqual(m.plots[4].getAxis("left").labelText, "原始码 波长2")
        self.assertIn("波长2", m._overlay.getAxis("right").labelText)
        self.assertIn("原始码·波长2", m.fnirs_state())

        # 取消勾选回到 S1 浓度图
        m.btn_wave_view.setChecked(False)
        self.assertFalse(m.wave_view)
        self.assertEqual(m.btn_wave_view.text(), "图谱: ΔHbO2/ΔHbR")
        self.assertEqual(m.cmb_fnirs.itemText(0), "ΔHbO2")
        self.assertEqual(m.cmb_fnirs.itemText(1), "ΔHbR")
        self.assertEqual(m.fnirs_unit, "µM")
        self.assertEqual(m.plots[4].getAxis("left").labelText, "ΔHbO2·ΔHbR")

    def test_wave_view_adc_codes_never_land_in_csv_concentration_columns(self):
        """[规格 文档 §1/§3.6] 原始码视图的 hbo/hbr 是 ADC 码, CSV 浓度列必须留空。

        波形缓冲仍保留 ADC 码供显示; 只拦写入 CSV 的那一路。
        """
        import csv as _csv
        import io as _io
        from ev1.protocol import contract

        m = self.m
        buf = _io.StringIO()
        wr = _csv.writer(buf)
        header = contract.csv_header(optional=True)
        wr.writerow(header)

        class _Writer:
            def __init__(self, w, h):
                self._w, self.header = w, h
            def write_row(self, row):
                wr.writerow(row)

        m._writer = _Writer(wr, header)
        m._optional_cols_recording = True
        m.btn_wave_view.setChecked(True)   # 原始码视图
        raw = [100.0, 200.0] * 10
        self._push(1, raw)
        self._push(2, raw)

        rows = list(_csv.reader(_io.StringIO(buf.getvalue())))
        data = rows[-1]
        hbo_cols = [header.index(c) for c in contract.hb_column_names("hbo_")]
        hbr_cols = [header.index(c) for c in contract.hb_column_names("hbr_")]
        od_cols = [header.index(c) for c in contract.fnirs_column_names("_od")]
        raw_cols = [header.index(c) for c in contract.fnirs_column_names("_raw")]
        # 波形缓冲照常显示 ADC 码
        np.testing.assert_allclose(m.buf_hbo[:, m._n_fn - 1], 100.0)
        np.testing.assert_allclose(m.buf_hbr[:, m._n_fn - 1], 200.0)
        # CSV: raw 写实测值, 浓度/OD 列全空
        self.assertEqual([data[i] for i in raw_cols][:2], ["100.0", "200.0"])
        self.assertTrue(all(data[i] == "" for i in hbo_cols))
        self.assertTrue(all(data[i] == "" for i in hbr_cols))
        self.assertTrue(all(data[i] == "" for i in od_cols))

        # 切回浓度视图: 同一份原始码, 浓度列恢复正常写入(基线未建完则留空)
        m.btn_wave_view.setChecked(False)
        m._base_rows = np.full(20, 100000.0)
        m._od_filter.reset()
        self._push(3, raw)
        data_back = list(_csv.reader(_io.StringIO(buf.getvalue())))[-1]
        self.assertTrue(any(data_back[i] != "" for i in hbo_cols))

    def test_doc_dark_correction_log10_and_um_conversion(self):
        """[规格 文档 §3.1/§3.3/§3.6] 减暗电流、log10 OD、MBLL mM->µM。"""
        from dataclasses import replace
        import derive

        p = derive.default_params()
        dark = replace(p, dark_760=100.0, dark_850=50.0)
        raw = np.array([1100.0, 1050.0] * 10)
        corrected = derive.dark_correct(raw, dark)
        np.testing.assert_allclose(corrected[:2], [1000.0, 1000.0])
        od = derive.od_delta(derive.raw_to_lux(raw, dark),
                             np.full(20, 1000.0))
        assert float(od[0]) == pytest.approx(0.0, abs=1e-12)
        # 光强减半 -> log10(2)，不是自然对数 ln(2)
        half = np.array([600.0, 550.0] * 10)  # 减暗后两路都是 500
        od_half = derive.od_delta(derive.raw_to_lux(half, dark),
                                  np.full(20, 1000.0))
        assert float(od_half[0]) == pytest.approx(math.log10(2.0), abs=1e-12)
        # MBLL 仍按 mM 解算；界面/CSV 出口在 _derive_fnirs 唯一处 ×1000 转 µM。


if __name__ == "__main__":
    unittest.main()

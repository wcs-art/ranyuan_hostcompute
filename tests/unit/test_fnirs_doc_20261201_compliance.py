"""fnirs_760_850_HbO_HbR.docx + 甲方 C 参考实现的符合性锚点（2026-12-11）。

覆盖：
- §8 第一层数学验证：基线 100000/120000、两路减半 → ΔOD=log10(2)，
  用文档 §5 默认光学参数必须输出 HbO≈11.6253 µM、HbR≈6.40275 µM。
- §3.1/§3.2：非正光强无效，且不得进入基线。
- §3.6：MBLL mM→µM 只在唯一出口 ×1000。

这些用例不依赖真机，属于 E1 自测：它们钉住的是"算法与文档公式一致"，
不证明物理参数（ε/DPF/L/暗电流）已被甲方确认。
"""
import os
import sys
from dataclasses import replace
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

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def doc_default_params():
    """文档 §5 / fnirs_ml_default_config() 的默认调试参数（只用于交叉复算）。"""
    return replace(derive.default_params(),
                   e_hbo_760=0.586, e_hbr_760=1.548,
                   e_hbo_850=1.058, e_hbr_850=0.691,
                   dpf_760=6.0, dpf_850=6.0, src_det_cm=3.0,
                   input_mode="intensity", dark_760=0.0, dark_850=0.0)


def test_doc_section8_reference_values():
    """[文档 §8] 光强减半 → ΔOD=log10(2)，HbO=11.6253 µM、HbR=6.40275 µM。"""
    p = doc_default_params()
    base = np.array([100000.0, 120000.0])
    half = base / 2.0
    od = derive.od_delta(half, base, p)
    np.testing.assert_allclose(od, [np.log10(2.0)] * 2, atol=1e-12)

    res = derive.mbll_batch(od[0::2], od[1::2], params=p)
    assert res.hbo_mM[0] * 1000.0 == pytest.approx(11.6253, abs=1e-4)
    assert res.hbr_mM[0] * 1000.0 == pytest.approx(6.40275, abs=1e-5)


def test_doc_section8_reference_after_causal_filter():
    """[文档 §3.4+§8] 滤波收敛后仍须落在同一对参考值上（唯一出口 ×1000）。"""
    p = doc_default_params()
    base = np.array([100000.0, 120000.0])
    od = derive.od_delta(base / 2.0, base, p)
    filt = derive.CausalOdFilter()
    out = None
    for k in range(12):          # 阶跃会被三点中值当尖峰，连续喂到窗口收敛
        out = filt.push(od, k * 0.01)
    res = derive.mbll_batch(out.od[0::2], out.od[1::2], params=p)
    assert res.hbo_mM[0] * 1000.0 == pytest.approx(11.6253, abs=1e-4)
    assert res.hbr_mM[0] * 1000.0 == pytest.approx(6.40275, abs=1e-5)


def test_nonpositive_signal_never_enters_baseline():
    """[文档 §3.1/§3.2 + C:314-331] 非正光强不进基线，I0 不被负值拉低。"""
    from PyQt5 import QtWidgets  # noqa: F401  (app fixture 已建 QApplication)
    from monitor_14ch import Monitor14

    old = derive._DEFAULT_PARAMS
    derive._DEFAULT_PARAMS = replace(old, input_mode="intensity")
    m = Monitor14()
    try:
        m.timer.stop()
        m.n_baseline = 4
        m.fnirs_quality = None
        good = np.full(20, 100000.0)
        bad = good.copy()
        bad[0] = -50.0            # 槽1 的 W1 非正
        bad[1] = 0.0              # 槽1 的 W2 非正
        seq = 0
        for _ in range(2):
            seq += 1
            m.push_frame(seq=seq, eeg_uv=[0.0] * 4, hbo=[np.nan] * 10,
                         hbr=[np.nan] * 10, raw=bad.tolist(),
                         fnirs_version=2, fnirs_new=True)
        for _ in range(2):
            seq += 1
            m.push_frame(seq=seq, eeg_uv=[0.0] * 4, hbo=[np.nan] * 10,
                         hbr=[np.nan] * 10, raw=good.tolist(),
                         fnirs_version=2, fnirs_new=True)
        assert m._base_rows is not None
        # 其余 9 槽基线必须正好是 100000；槽1 也只按有效的两帧平均。
        np.testing.assert_allclose(m._base_rows, np.full(20, 100000.0))
        assert m.n_baseline_invalid_cols == 0
    finally:
        m.close()
        derive._DEFAULT_PARAMS = old


def test_all_invalid_channel_baseline_is_nan_not_zero():
    """[文档 §3.1] 基线窗口里从没有效光强的一路：I0=NaN，不能当 0 去 log10。"""
    from monitor_14ch import Monitor14

    old = derive._DEFAULT_PARAMS
    derive._DEFAULT_PARAMS = replace(old, input_mode="intensity")
    m = Monitor14()
    try:
        m.timer.stop()
        m.n_baseline = 4
        m.fnirs_quality = None
        raw = np.full(20, 100000.0)
        raw[0] = raw[1] = -10.0    # 槽1 两路一直非正
        for seq in range(1, 5):
            m.push_frame(seq=seq, eeg_uv=[0.0] * 4, hbo=[np.nan] * 10,
                         hbr=[np.nan] * 10, raw=raw.tolist(),
                         fnirs_version=2, fnirs_new=True)
        assert np.isnan(m._base_rows[0]) and np.isnan(m._base_rows[1])
        assert m.n_baseline_invalid_cols == 2
        np.testing.assert_allclose(m._base_rows[2:], np.full(18, 100000.0))
    finally:
        m.close()
        derive._DEFAULT_PARAMS = old


def test_invalid_sample_holds_last_valid_for_plot_not_breaks_curve():
    """[回归, 现场 2026-12-11] 非正光强点不得在曲线上画断口。

    现象：fNIRS7/8/9/10 在 intensity(log10) 口径下约 16% 的采样点非正 →
    ΔOD=NaN → buf 写 NaN → 重绘断成一截一截。修复：绘图缓冲对 NaN 做零阶
    保持(用上一份有效浓度)，CSV 仍按掩码留空。
    """
    from monitor_14ch import Monitor14

    old = derive._DEFAULT_PARAMS
    derive._DEFAULT_PARAMS = replace(old, input_mode="intensity")
    m = Monitor14()
    try:
        m.timer.stop()
        m.n_baseline = 4
        m.fnirs_quality = None
        good = np.full(20, 100000.0)
        for seq in range(1, 5):           # 建基线 + 收集有效解算
            m.push_frame(seq=seq, eeg_uv=[0.0] * 4, hbo=[np.nan] * 10,
                         hbr=[np.nan] * 10, raw=good.tolist(),
                         fnirs_version=2, fnirs_new=True)
        # 槽7(索引6)两路非正 -> ΔOD=NaN -> hbo/hbr[6]=NaN
        bad = good.copy()
        bad[12] = -50.0                   # 槽7 W1
        bad[13] = 0.0                     # 槽7 W2
        prev_hbo = float(m.buf_hbo[6, m._n_fn - 1])
        assert np.isfinite(prev_hbo), "基线后槽7应有有效解算"
        m.push_frame(seq=10, eeg_uv=[0.0] * 4, hbo=[np.nan] * 10,
                     hbr=[np.nan] * 10, raw=bad.tolist(),
                     fnirs_version=2, fnirs_new=True)
        cur_hbo = float(m.buf_hbo[6, m._n_fn - 1])
        assert np.isfinite(cur_hbo), "非正点应零阶保持，不得写 NaN 断曲线"
        assert cur_hbo == pytest.approx(prev_hbo), "保持的是上一份有效值"
        # 其余通道正常解算，不被槽7的 NaN 拖累
        assert np.all(np.isfinite(m.buf_hbo[:6, m._n_fn - 1]))
    finally:
        m.close()
        derive._DEFAULT_PARAMS = old

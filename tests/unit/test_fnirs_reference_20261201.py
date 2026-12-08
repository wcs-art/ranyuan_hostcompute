# -*- coding: utf-8 -*-
"""2026-12-01 甲方资料：C 参考实现的 Python 对照守卫。

期望值来源（不由被测实现反推）：
  [规格] fnirs_760_850_HbO_HbR.docx §8：
         基线两路 100000/120000，随后都减半 → ΔOD≈log10(2)=0.30103，
         HbO≈11.6253 µM，HbR≈6.40275 µM（默认光学参数）。
  [规格] 同文档 §3.3 ΔOD 用 log10；§3.4 三点中值 + 因果滑动平均；
         §3.5 一阶后向差分；§7 状态码；§5 参数表与「默认调试值」声明。
  [E1]   本机自测，输入是文档自带的自造样例，不是真机数据、不是临床验证。

这条链是**新增的独立参考实现**：不改 derive.py 默认链、不改界面、不写 CSV。
"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

import derive  # noqa: E402
import fnirs_reference as ref  # noqa: E402


def _doc_config(**overrides):
    cfg = ref.load_reference_config()
    return replace(cfg, **overrides) if overrides else cfg


def _feed(processor, t0, pairs):
    """先建立基线，再逐点喂数据；返回处理后的结果列表。"""
    out = [processor.process_sample(t0, pairs[0][0], pairs[0][1])]
    for i, (a, b) in enumerate(pairs[1:], 1):
        out.append(processor.process_sample(t0 + i, a, b))
    return out


# ---------------------------------------------------------------- §5 参数状态
def test_reference_values_are_debug_and_do_not_touch_default_chain():
    """资料原文写明是调试值；默认链按 2026-12-08 用户决定 A 已是甲方 §5 值。"""
    cfg = ref.load_reference_config()
    assert cfg.status == "reference_debug_values_not_confirmed"
    assert cfg.distance_mm == pytest.approx(30.0)
    assert cfg.smooth_window == 5 and cfg.baseline_samples == 100

    p = derive.default_params()
    assert p.src_det_cm == pytest.approx(3.0)
    # 默认 ε 现在与参考实现数值一致，但状态来源不同：
    # 默认链 status=pending_partner_confirmation，参考链 status=debug_not_confirmed。
    assert p.e_hbo_760 == pytest.approx(0.586)
    assert p.e_hbr_760 == pytest.approx(1.548)
    assert p.e_hbo_850 == pytest.approx(1.058)
    assert p.e_hbr_850 == pytest.approx(0.691)
    assert p.optical_calibrated is False


def test_reference_config_marks_source_document():
    """数值有出处才能追溯，不允许无来源的中间档位。"""
    cfg = ref.load_reference_config()
    assert "fnirs_760_850_HbO_HbR" in cfg.source
    assert "fnirs_mathlib_embedded.c" in cfg.source


def test_even_smooth_window_is_rejected_not_silently_fixed():
    """C 要求 W 为 1~101 奇数；偶数必须报错，不许悄悄 +1。"""
    cfg = _doc_config(smooth_window=6)
    assert ref.validate_config(cfg) == ref.ERR_CONFIG
    with pytest.raises(ValueError, match="配置非法"):
        ref.FnirsReference(cfg)


# ---------------------------------------------------------------- §8 文档样例
def test_document_example_reproduces_c_reference_numbers():
    """[规格 §8] 文档给出的唯一数值样例，逐项对齐 C 参考实现。"""
    cfg = _doc_config(baseline_samples=4, smooth_window=1,
                      motion_threshold_od_per_s=0.1)
    processor = ref.FnirsReference(cfg)

    for k in range(4):
        r = processor.process_sample(float(k), 100000.0, 120000.0)
        assert r.status == ref.BASELINE_IN_PROGRESS
        assert r.valid is False

    r = processor.process_sample(4.0, 50000.0, 60000.0)
    assert r.status == ref.OK and r.valid is True
    assert r.delta_od_760 == pytest.approx(math.log10(2.0), abs=2e-5)
    assert r.delta_od_850 == pytest.approx(math.log10(2.0), abs=2e-5)
    assert r.hbo_uM == pytest.approx(11.6253, abs=0.01)
    assert r.hbr_uM == pytest.approx(6.40275, abs=0.01)


def test_od_uses_log10_not_ln():
    """[规格 §3.3] ΔOD=log10(I0/I)。写成自然对数会让 HbO/HbR 放大 2.3026 倍。"""
    cfg = _doc_config(baseline_samples=1, smooth_window=1,
                      motion_threshold_od_per_s=0.0)
    r = _feed(ref.FnirsReference(cfg), 0.0, [(100.0, 120.0), (50.0, 60.0)])[-1]
    assert r.valid is True
    assert r.delta_od_760 == pytest.approx(math.log10(2.0), abs=1e-12)
    assert r.delta_od_760 != pytest.approx(math.log(2.0), abs=1e-6)


# ---------------------------------------------------------------- §3.1/§3.2/§7
def test_dark_current_and_nonpositive_signal_are_visible():
    """[规格 §3.1] 减暗电流后 <=0 必须返回 ERR_SIGNAL，不取对数。"""
    cfg = _doc_config(dark_760=60.0, dark_850=10.0, baseline_samples=1)
    processor = ref.FnirsReference(cfg)
    assert processor.process_sample(0.0, 100.0, 120.0).status == ref.BASELINE_IN_PROGRESS
    r = processor.process_sample(1.0, 60.0, 120.0)  # 760 路减暗电流后为 0
    assert r.status == ref.ERR_SIGNAL and r.valid is False
    assert math.isnan(r.hbo_uM)


def test_time_must_strictly_increase():
    """[规格 §7] 时间重复/倒退返回 ERR_TIME。"""
    cfg = _doc_config(baseline_samples=1, smooth_window=1)
    processor = ref.FnirsReference(cfg)
    processor.process_sample(1.0, 100.0, 120.0)
    r = processor.process_sample(1.0, 100.0, 120.0)
    assert r.status == ref.ERR_TIME and r.valid is False


def test_reset_invalidates_baseline():
    """[规格 §6] 重连/增益切换后旧基线失效，必须重新建立。"""
    cfg = _doc_config(baseline_samples=1, smooth_window=1)
    processor = ref.FnirsReference(cfg)
    assert processor.process_sample(0.0, 100.0, 120.0).status == ref.BASELINE_IN_PROGRESS
    assert processor.process_sample(1.0, 50.0, 60.0).valid is True

    processor.reset()
    assert processor.baseline_ready is False
    assert processor.process_sample(2.0, 100.0, 120.0).status == ref.BASELINE_IN_PROGRESS


# ---------------------------------------------------------------- §3.4/§3.5
def test_causal_median_suppresses_single_spike():
    """[规格 §3.4] 单点毛刺被因果三点中值消掉，不等未来数据。"""
    cfg = _doc_config(baseline_samples=1, smooth_window=1,
                      motion_threshold_od_per_s=0.0)
    processor = ref.FnirsReference(cfg)
    processor.process_sample(0.0, 100.0, 120.0)      # 基线 100/120
    vals = []
    for k, intensity in enumerate((100.0, 100.0, 50.0, 100.0), 1):
        vals.append(processor.process_sample(float(k), intensity, 120.0))
    # 第三点 OD=0.301 被 [0, 0, 0.301] 的中值 0 消掉
    assert vals[1].delta_od_760 == pytest.approx(0.0, abs=1e-12)
    assert vals[2].delta_od_760 == pytest.approx(0.0, abs=1e-12)


def test_motion_flag_uses_backward_difference():
    """[规格 §3.5] 任一路导数超阈值即置 motion_suspected，阈值 0 关闭。"""
    cfg = _doc_config(baseline_samples=1, smooth_window=1,
                      motion_threshold_od_per_s=0.1)
    processor = ref.FnirsReference(cfg)
    processor.process_sample(0.0, 100.0, 120.0)
    processor.process_sample(1.0, 100.0, 120.0)      # OD 0, 导数 0
    # 不足 3 点时 C 直接用当前 OD（不做中值），所以这一点导数就是 0.301/s
    r = processor.process_sample(2.0, 50.0, 60.0)
    assert r.valid is True
    assert r.derivative_od_760_per_s == pytest.approx(math.log10(2.0), abs=1e-12)
    assert r.motion_suspected is True

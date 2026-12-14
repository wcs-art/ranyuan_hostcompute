"""文档 §3.4/§3.5 滤波接入主链的守卫测试。

来源：fnirs_760_850_HbO_HbR.docx §3.4（因果三点中值 + 因果滑动平均）、
§3.5（一阶后向差分运动提示）、§8（验证样例）。

证据等级：E1（本机自造数据单测，不是真机验收）。
"""
from __future__ import annotations

import dataclasses
import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ev1" / "algorithm"))

import config_loader  # noqa: E402
import derive  # noqa: E402

DOC_EPS = dict(e_hbo_760=0.586, e_hbr_760=1.548,
               e_hbo_850=1.058, e_hbr_850=0.691,
               dpf_760=6.0, dpf_850=6.0, src_det_cm=3.0,
               input_mode="intensity", dark_760=0.0, dark_850=0.0)


def _doc_params():
    return dataclasses.replace(derive.default_params(), **DOC_EPS)


# ---------------------------------------------------------------- 配置单一事实源

def test_filter_params_come_from_config():
    """[规格] 窗长/阈值只许在 config 的 filter 段定义一次。"""
    cfg = config_loader.load_fnirs_calibration()
    f = cfg["filter"]
    p = derive.default_filter_params()
    assert p.median3_enabled is bool(f["median3_enabled"])
    assert p.smooth_window == int(f["smooth_window"])
    assert p.motion_threshold_od_per_s == pytest.approx(
        float(f["motion_threshold_od_per_s"]))


def test_code_has_no_duplicate_filter_constants():
    """[规格] derive.py 里不许再写一份窗长/阈值常量。"""
    src = inspect.getsource(derive)
    assert "MAX_SMOOTH_WINDOW = config_loader.MAX_SMOOTH_WINDOW" in src
    assert "MAX_SMOOTH_WINDOW = 101" not in src
    assert "motion_threshold_od_per_s: float = 0.5" not in src
    assert "smooth_window: int = 5" not in src


@pytest.mark.parametrize("mutate", [
    lambda f: f.pop("smooth_window"),
    lambda f: f.__setitem__("smooth_window", 4),        # 偶数窗
    lambda f: f.__setitem__("smooth_window", 102),      # 超上限
    lambda f: f.__setitem__("smooth_window", "5"),
    lambda f: f.__setitem__("median3_enabled", "yes"),
    lambda f: f.__setitem__("motion_threshold_od_per_s", -0.1),
])
def test_bad_filter_config_raises(mutate):
    """[规格] 配置写坏必须显式报错，不静默回退默认窗长。"""
    cfg = config_loader.load_fnirs_calibration()
    mutate(cfg["filter"])
    with pytest.raises(ValueError):
        config_loader.load_filter_config(cfg)


def test_missing_filter_section_raises():
    cfg = config_loader.load_fnirs_calibration()
    cfg.pop("filter")
    with pytest.raises(ValueError):
        config_loader.load_filter_config(cfg)


# ---------------------------------------------------------------- §3.4 中值

def test_median3_removes_single_spike():
    """[规格] §3.4 因果三点中值：单点尖峰不得进滑动平均。"""
    filt = derive.CausalOdFilter()
    outs = [filt.push([v], i * 0.01).od[0] for i, v in
            enumerate([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])]
    assert outs[2] == pytest.approx(0.0), "尖峰那一拍必须被中值削掉"


def test_median3_uses_current_value_before_three_points():
    """[规格] 不足 3 点时中值级直接用当前值（与甲方 C 一致）。

    窗长取 1 以便单独观察中值级输出，否则滑动平均会把前一点混进来。
    """
    p = dataclasses.replace(derive.default_filter_params(), smooth_window=1)
    filt = derive.CausalOdFilter(p)
    assert filt.push([0.4], 0.0).od[0] == pytest.approx(0.4)
    assert filt.push([0.6], 0.01).od[0] == pytest.approx(0.6)


def test_median_can_be_disabled():
    p = dataclasses.replace(derive.default_filter_params(), median3_enabled=False,
                            smooth_window=1)
    filt = derive.CausalOdFilter(p)
    assert filt.push([1.0], 0.0).od[0] == pytest.approx(1.0)


# ---------------------------------------------------------------- §3.4 滑动平均

def test_moving_average_is_causal_mean_of_window():
    """[规格] 因果滑动平均 = 最近 W 个中值输出的均值，不偷看未来。"""
    w = derive.default_filter_params().smooth_window
    p = dataclasses.replace(derive.default_filter_params(), median3_enabled=False,
                            smooth_window=w)
    filt = derive.CausalOdFilter(p)
    vals = [0.1 * i for i in range(1, w + 6)]
    got = [filt.push([v], i * 0.01).od[0] for i, v in enumerate(vals)]
    for i in range(len(vals)):
        lo = max(0, i - w + 1)
        assert got[i] == pytest.approx(float(np.mean(vals[lo:i + 1])))


def test_window_length_follows_config():
    """[规格] 改配置窗长，结果必须跟着变 —— 证明不是摆设。"""
    for w in (1, 3, 9):
        p = dataclasses.replace(derive.default_filter_params(), median3_enabled=False,
                                smooth_window=w)
        filt = derive.CausalOdFilter(p)
        seq = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        got = [filt.push([v], i * 0.01).od[0] for i, v in enumerate(seq)]
        assert got[-1] == pytest.approx(float(np.mean(seq[-w:])))


# ---------------------------------------------------------------- 占位帧 / 异常值

def test_placeholder_frame_does_not_advance_state():
    """[规格] 占位帧(bit0=0)不推进滤波器：1000Hz 帧不得把 ~100Hz 样本重复喂进去。"""
    filt = derive.CausalOdFilter()
    filt.push([0.2], 0.0)
    filt.push([0.4], 0.01)
    n_before = filt.n_push
    r = filt.push([99.0], 0.02, advance=False)
    assert r.advanced is False
    assert filt.n_push == n_before
    # 状态未被 99.0 污染：继续推进后结果只由真实样本决定
    nxt = filt.push([0.4], 0.03)
    assert nxt.od[0] < 1.0


def test_placeholder_before_any_sample_returns_nan():
    filt = derive.CausalOdFilter()
    r = filt.push([0.0], 0.0, advance=False)
    assert r.advanced is False
    assert np.isnan(r.od).all()


def test_nonfinite_does_not_poison_window():
    """[规格 §3.4] 非有限点不参与平均，分母是"当前有效点数"，历史不清空。

    2026-12-11 改：旧实现一遇非正光强就清掉该元素全部历史，真机约 16% 的
    非正采样点会让平滑窗反复清零、曲线成片断线。现在与甲方 C 的"无效样本
    不推进滤波状态"同向：孤立无效点不产出假值，也不毁掉前后有效样本。
    """
    filt = derive.CausalOdFilter()
    outs = [filt.push([v], i * 0.01).od[0] for i, v in
            enumerate([0.1, 0.1, np.nan, 0.1, 0.1, 0.1, 0.1, 0.1])]
    assert filt.n_nan_reset >= 1          # 无效点必须被计数，不静默
    assert all(np.isfinite(outs))         # 有有效历史时不制造断线
    assert outs[-1] == pytest.approx(0.1)  # 恢复后不被 NaN 拖成 0

    # 窗口里一个有效点都没有时，只能输出 NaN，不能造 0。
    filt2 = derive.CausalOdFilter()
    r = filt2.push([np.nan], 0.0)
    assert np.isnan(r.od[0])
    r = filt2.push([np.nan], 0.01)
    assert np.isnan(r.od[0])


# ---------------------------------------------------------------- §3.5 导数/运动

def test_first_sample_derivative_is_zero():
    """[规格] 第一个滤波点没有前值 → 导数 0（与甲方 C 一致）。"""
    filt = derive.CausalOdFilter()
    r = filt.push([0.3], 0.0)
    assert r.deriv[0] == pytest.approx(0.0)
    assert bool(r.motion[0]) is False


def test_backward_difference_and_motion_flag():
    """[规格] §3.5 一阶后向差分；超过阈值置运动标志，且不改浓度。"""
    p = dataclasses.replace(derive.default_filter_params(), median3_enabled=False,
                            smooth_window=1, motion_threshold_od_per_s=0.5)
    filt = derive.CausalOdFilter(p)
    filt.push([0.0], 0.0)
    r = filt.push([0.1], 0.1)          # 1.0 OD/s > 0.5
    assert r.deriv[0] == pytest.approx(1.0)
    assert bool(r.motion[0]) is True
    r2 = filt.push([0.11], 0.2)        # 0.1 OD/s < 0.5
    assert r2.deriv[0] == pytest.approx(0.1, abs=1e-9)
    assert bool(r2.motion[0]) is False


def test_motion_threshold_zero_disables_flag():
    p = dataclasses.replace(derive.default_filter_params(), median3_enabled=False,
                            smooth_window=1, motion_threshold_od_per_s=0.0)
    filt = derive.CausalOdFilter(p)
    filt.push([0.0], 0.0)
    r = filt.push([5.0], 0.1)
    assert bool(r.motion[0]) is False


def test_time_not_increasing_is_visible():
    """[规格] 时间倒退不产生导数，并计数（失败可见，不静默补 0）。"""
    filt = derive.CausalOdFilter()
    filt.push([0.1], 1.0)
    r = filt.push([0.2], 0.5)
    assert np.isnan(r.deriv).all()
    assert filt.n_bad_time == 1


def test_bad_time_value_is_visible():
    filt = derive.CausalOdFilter()
    filt.push([0.1], 0.0)
    r = filt.push([0.2], None)
    assert np.isnan(r.deriv).all()
    assert filt.n_bad_time == 1


def test_reset_clears_history():
    filt = derive.CausalOdFilter()
    filt.push([0.1], 0.0)
    filt.push([0.9], 0.01)
    filt.reset()
    assert filt.n_push == 0
    r = filt.push([0.5], 0.0)
    assert r.od[0] == pytest.approx(0.5)   # 不受旧窗口影响
    assert r.deriv[0] == pytest.approx(0.0)


# ---------------------------------------------------------------- §8 端到端

def test_doc_section8_example_through_main_chain():
    """[规格] 文档 §8 算例过主链(暗修正→基线→log10→§3.4/§3.5→MBLL)必须命中。"""
    pp = _doc_params()
    base = np.array([100000.0, 120000.0])      # §8 基线
    half = np.array([50000.0, 60000.0])        # 两路都减半
    filt = derive.CausalOdFilter()
    t = 0.0
    hbo = hbr = float("nan")
    for _ in range(12):
        t += 0.01
        od = derive.od_delta(derive.raw_to_lux(half, pp), base, pp)
        r = filt.push(od, t)
        hbo, hbr = derive.mbll(r.od[0], r.od[1], pp)
    assert r.od[0] == pytest.approx(math.log10(2.0), abs=1e-9)
    assert r.od[1] == pytest.approx(math.log10(2.0), abs=1e-9)
    assert hbo * 1000.0 == pytest.approx(11.6253, abs=1e-3)
    assert hbr * 1000.0 == pytest.approx(6.40275, abs=1e-3)
    assert bool(r.motion.any()) is False

# -*- coding: utf-8 -*-
"""Scholkmann & Wolf 2013 DPF 经验公式：文献复现 + 不接默认链。

期望值来源：
  [规格] 用户 2026-12-03 给出的文献公式与系数（J Biomed Opt 2013;
         18(10):105004）。测试里**独立代入公式**算期望，不调用被测实现。
证据等级：E0（文献）+ E1（本机复算），非真机。
"""
from __future__ import annotations

import pytest

import config_loader
import derive
import dpf_calibration as dc


def _literature(lam, age):
    """独立复写文献公式，用来产生期望值。"""
    return (223.3 + 0.05624 * (age ** 0.8493)
            - 5.723e-7 * (lam ** 3) + 0.001245 * (lam ** 2)
            - 0.9025 * lam)


def test_matches_literature_formula():
    for lam in (690, 760, 800, 850, 900):
        for age in (1, 20, 25, 40, 60, 80):
            assert dc.dpf_scholkwolf_2013(lam, age) == pytest.approx(
                _literature(lam, age), rel=1e-12)


def test_known_values_age25_and_config_gap():
    """[E1 台账] 25 岁：760nm≈6.152、850nm≈5.089，与当前 active 配置有差。

    用户 2026-12-04 已把 active DPF 改成公式值(5.6835/4.6213)，这里不再
    断言旧的 6.0/5.5；改为核对 active 值确实来自唯一配置源。
    """
    d760 = dc.dpf_scholkwolf_2013(760, 25)
    d850 = dc.dpf_scholkwolf_2013(850, 25)
    assert d760 == pytest.approx(6.152, abs=0.002)
    assert d850 == pytest.approx(5.089, abs=0.002)
    assert d760 > d850, "额部 DPF 随波长升高而降低"
    active = config_loader.load_fnirs_calibration()["mbll"]
    p = derive.default_params()
    assert p.dpf_760 == pytest.approx(active["dpf_760"])
    assert p.dpf_850 == pytest.approx(active["dpf_850"])
    # active 是用户填的值，不能等同于"25 岁公式已启用"
    assert abs(d760 - p.dpf_760) > 0.1
    assert abs(d850 - p.dpf_850) > 0.4


def test_dpf_increases_with_age():
    vals = [dc.dpf_scholkwolf_2013(760, a) for a in (1, 20, 40, 60, 80)]
    assert all(b > a for a, b in zip(vals, vals[1:]))


def test_wavelength_sensitivity_at_850():
    """850nm 偏 ±5nm，DPF 变化 > 0.1 → LED 实际中心波长必须确认。"""
    a = dc.dpf_scholkwolf_2013(845, 30)
    b = dc.dpf_scholkwolf_2013(850, 30)
    c = dc.dpf_scholkwolf_2013(855, 30)
    assert a > b > c
    assert abs(a - c) > 0.1


def test_calibrate_dpf_returns_both_wavelengths():
    out = dc.calibrate_dpf(30, (760, 850))
    assert set(out) == {760.0, 850.0}
    assert out[760.0] == pytest.approx(_literature(760, 30))
    assert out[850.0] == pytest.approx(_literature(850, 30))
    assert out[760.0] != pytest.approx(out[850.0])


@pytest.mark.parametrize("lam,age", [
    (None, 25), (float("nan"), 25), (760, None), (760, float("inf")),
    (400, 25), (1200, 25), (760, -1), (760, 150),
])
def test_invalid_input_raises_not_falls_back(lam, age):
    """[规格] 缺年龄/波长或超范围必须报错，不许回退到调试默认值。"""
    with pytest.raises(ValueError):
        dc.dpf_scholkwolf_2013(lam, age)


def test_calibrate_empty_wavelengths_raises():
    with pytest.raises(ValueError):
        dc.calibrate_dpf(30, ())


def test_default_chain_untouched():
    """[规格] 离线标定不得偷偷改默认系数（不造假数据）。"""
    before = derive.default_params()
    dc.calibrate_dpf(40, (760, 850))
    after = derive.default_params()
    assert after is before
    assert (after.dpf_760, after.dpf_850) == (before.dpf_760, before.dpf_850)

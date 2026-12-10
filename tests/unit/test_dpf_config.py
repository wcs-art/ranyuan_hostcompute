# -*- coding: utf-8 -*-
"""DPF 经验公式放进配置后的：单一事实源 / 年龄门控 / 显式写入。

期望值来源：
  [规格] 用户 2026-12-03 给出的 Scholkmann & Wolf 2013 公式与系数
         （J Biomed Opt 2013;18(10):105004, PMID 24121731）。
  本文件里的 LITERATURE 是**测试 oracle**，故意独立复写文献值，
  用来发现 ev1/config/fnirs_calibration.json 的系数被改错；
  它不是生产代码的常量副本，不参与任何运行期计算。
证据等级：E0（文献）+ E1（本机复算），非真机。
"""
from __future__ import annotations

import inspect
import json
import shutil

import pytest

import config_loader
import dpf_calibration as dc
import derive

# 文献原式：223.3 + 0.05624·A^0.8493 − 5.723e-7·λ³ + 0.001245·λ² − 0.9025·λ
LITERATURE = {
    "c0": 223.3,
    "age_coeff": 0.05624,
    "age_exp": 0.8493,
    "lambda3": -5.723e-7,
    "lambda2": 0.001245,
    "lambda1": -0.9025,
}


def _literature_dpf(lam, age):
    return (223.3 + 0.05624 * (age ** 0.8493)
            - 5.723e-7 * (lam ** 3) + 0.001245 * (lam ** 2)
            - 0.9025 * lam)


@pytest.fixture
def cfg_copy(tmp_path, monkeypatch):
    """所有会写配置的测试都只碰临时副本，绝不污染真机配置。"""
    dst = tmp_path / "fnirs_calibration.json"
    shutil.copy(config_loader.CALIBRATION_FILE, dst)
    monkeypatch.setattr(config_loader, "CALIBRATION_FILE", dst)
    assert config_loader.CALIBRATION_FILE == dst
    return dst


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, cfg):
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def test_config_contains_literature_formula():
    """[规格] 公式、6 个系数、出处、适用范围必须真的在配置文件里。"""
    cfg = _read(config_loader.CALIBRATION_FILE)
    m = cfg["dpf_model"]
    assert m["coefficients"] == pytest.approx(LITERATURE)
    for token in ("A^0.8493", "λ^3", "λ^2", "0.9025"):
        assert token in m["formula"], f"公式文本缺 {token}"
    assert "24121731" in m["source"]
    assert m["wavelength_nm_range"] == [650.0, 1000.0]
    assert m["age_years_range"] == [0.0, 120.0]
    # 公式默认放在配置里，但没激活：运行期不求解 DPF。
    assert m["active"] is False
    assert m["age_years"] is None
    # 公式段与 active mbll 是两套值：active 以配置为唯一事实源，
    # 用户 2026-12-04 改成公式值后这里随配置走，不再硬编码旧的 6.0/5.5。
    p = derive.default_params()
    assert cfg["mbll"]["dpf_760"] == pytest.approx(p.dpf_760)
    assert cfg["mbll"]["dpf_850"] == pytest.approx(p.dpf_850)


def test_code_has_no_duplicate_formula_constants():
    """[规格] 代码里不许再存一份系数，否则改配置不生效。"""
    assert not hasattr(dc, "_FORMULA")
    src = inspect.getsource(dc)
    for token in ("223.3", "0.05624", "0.8493", "5.723e-7", "0.001245", "0.9025"):
        assert token not in src, f"dpf_calibration.py 仍硬编码 {token}"


def test_coefficients_are_actually_read_from_config(cfg_copy):
    """[规格] 改配置系数，结果必须跟着变——证明不是摆设。"""
    cfg = _read(cfg_copy)
    cfg["dpf_model"]["coefficients"]["c0"] = LITERATURE["c0"] + 1.0
    _write(cfg_copy, cfg)
    got = dc.dpf_scholkwolf_2013(760, 25)
    assert got == pytest.approx(_literature_dpf(760, 25) + 1.0, rel=1e-12)


@pytest.mark.parametrize("mutate", [
    lambda m: m["coefficients"].pop("lambda3"),
    lambda m: m["coefficients"].__setitem__("c0", "abc"),
    lambda m: m.__setitem__("wavelength_nm_range", [1000.0, 650.0]),
])
def test_broken_model_config_raises_not_falls_back(cfg_copy, mutate):
    """[规格] 配置被改坏必须报错，不许回退到代码里的默认系数。"""
    cfg = _read(cfg_copy)
    mutate(cfg["dpf_model"])
    _write(cfg_copy, cfg)
    with pytest.raises(ValueError):
        config_loader.load_dpf_model()


def test_age_not_in_config_raises(cfg_copy):
    """[规格] age_years=null 时不得编默认年龄去算 DPF。"""
    with pytest.raises(ValueError, match="年龄"):
        dc.configured_age_years()
    with pytest.raises(ValueError, match="年龄"):
        dc.dpf_from_config(760)


def test_age_in_config_is_used(cfg_copy):
    cfg = _read(cfg_copy)
    cfg["dpf_model"]["age_years"] = 40
    _write(cfg_copy, cfg)
    assert dc.configured_age_years() == pytest.approx(40.0)
    assert dc.dpf_from_config(760) == pytest.approx(_literature_dpf(760, 40))
    # 显式传入优先于配置，便于不同受试者分别标定。
    assert dc.dpf_from_config(760, 25) == pytest.approx(_literature_dpf(760, 25))


def test_apply_requires_confirm_and_touches_nothing(cfg_copy):
    """[规格] 不确认就不写文件，避免公式结果悄悄覆盖甲方待确认值。"""
    before = cfg_copy.read_bytes()
    with pytest.raises(ValueError, match="confirm"):
        dc.apply_dpf_calibration(25, (760, 850))
    assert cfg_copy.read_bytes() == before


def test_apply_writes_mbll_with_trace(cfg_copy):
    """[规格] 确认后写入两波长 DPF 并留痕；ε 不动；默认链进程内零变化。"""
    before = derive.default_params()
    orig_mbll = _read(cfg_copy)["mbll"]
    orig_source = orig_mbll["source"]
    cfg = dc.apply_dpf_calibration(25, (760, 850), confirm=True)
    mb = cfg["mbll"]
    assert mb["dpf_760"] == pytest.approx(_literature_dpf(760, 25))
    assert mb["dpf_850"] == pytest.approx(_literature_dpf(850, 25))
    assert mb["e_hbo_760"] == pytest.approx(1.4866)
    assert mb["e_hbr_760"] == pytest.approx(3.8437)
    assert mb["e_hbo_850"] == pytest.approx(2.5264)
    assert mb["e_hbr_850"] == pytest.approx(1.798)
    assert mb["dpf_age_years"] == pytest.approx(25.0)
    assert "Scholkmann" in mb["dpf_source"]
    assert mb["source"] == orig_source, "原数值来源不许被公式标定抹掉"
    assert mb["status"] != "confirmed_by_partner", "公式标定不等于甲方确认"
    assert "dpf_calibrated_at" in mb
    # 磁盘上确实写进去了
    assert _read(cfg_copy)["mbll"]["dpf_760"] == pytest.approx(_literature_dpf(760, 25))
    # 进程内默认参数不变：不 reload_params 就绝不生效。
    assert derive.default_params() is before
    assert (before.dpf_760, before.dpf_850) == (
        pytest.approx(orig_mbll["dpf_760"]), pytest.approx(orig_mbll["dpf_850"]))


def test_apply_rejects_wavelength_mismatch(cfg_copy):
    """[规格] LED 实际中心波长若与 mbll 键不一致，报错不猜。"""
    before = cfg_copy.read_bytes()
    with pytest.raises(ValueError, match="不一一对应"):
        dc.apply_dpf_calibration(25, (760, 860), confirm=True)
    assert cfg_copy.read_bytes() == before


def test_save_rejects_broken_dpf_model(cfg_copy):
    """[规格] 保存配置时也要校验公式段，避免写坏后现场才发现。"""
    cfg = _read(cfg_copy)
    cfg["dpf_model"]["coefficients"]["age_coeff"] = None
    with pytest.raises(ValueError):
        config_loader.save_fnirs_calibration(cfg)
    assert _read(cfg_copy)["dpf_model"]["coefficients"]["age_coeff"] == 0.05624

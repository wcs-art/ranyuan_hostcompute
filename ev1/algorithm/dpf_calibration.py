"""DPF 文献经验公式标定 —— 公式在配置里，本模块只负责计算与显式落地。

唯一事实源：``ev1/config/fnirs_calibration.json`` 的 ``dpf_model`` 段
（6 个系数、波长/年龄范围、文献出处、age_years、active）。本模块**不再**
复制任何公式系数常量；配置被改坏时显式报错，不静默回退到
"代码里那份看起来一样的默认值"。

文献：
  Scholkmann F, Wolf M. General equation for the differential pathlength
  factor of the frontal human head depending on wavelength and age.
  J Biomed Opt. 2013 Oct;18(10):105004. doi:10.1117/1.JBO.18.10.105004
  PMID: 24121731.

纪律（三条工程规则 + 用户结论纪律）：
  1. 年龄 A、波长 λ **必须显式传入，或来自配置里已录入的 age_years**。
     ``age_years=null`` 时报错——A 是受试者个体参数，编"25 岁"写进
     设备配置就是造假数据。
  2. **运行期不调用本模块**。``ev1/algorithm/derive.py`` 只用 mbll 段的
     固定 DPF 预计算 MBLL 矩阵，符合"运行期间不再反复求解 DPF"。
     ``active=false`` 时本模块也不会自己改默认链。
  3. 标定结果必须 ``confirm=True`` 才写入 mbll，并写入年龄/波长/来源留痕；
     不确认就抛错、不碰文件。公式标定 ≠ 甲方确认，状态仍标待确认。
  4. 蒙特卡洛/分区域 DPF（Zhao 2002 在 799nm 额部 7.25、太阳穴 6.25）
     是特定研究条件结果，不写进代码当所有用户的固定值。
  5. 波长单一事实源是 ``ev1/protocol/contract.py`` 的 FNIRS_WLS；本模块
     只接收调用方传入的波长，不在自己这里写 760/850 字面量。

证据等级：E0（文献公式）+ E1（本机复算）。未接真机，E3 未验证。
"""
from __future__ import annotations

import math
from datetime import datetime

import config_loader  # 唯一的光学配置入口


def _check_number(value, name: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} 必须是数字，收到 {value!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} 必须是有限数，收到 {value!r}")
    return v


def dpf_model() -> dict:
    """返回校验后的公式配置（系数/范围/年龄/状态），供界面与标定调用。"""
    return config_loader.load_dpf_model()


def dpf_scholkwolf_2013(wavelength_nm: float, age_years: float) -> float:
    """按配置里的文献公式算单波长、单年龄的 DPF；非法输入显式报错。

    纯函数：不缓存、不写全局配置、运行期不调用。
    """
    m = dpf_model()
    c = m["coefficients"]
    lam = _check_number(wavelength_nm, "wavelength_nm")
    age = _check_number(age_years, "age_years")
    wl_lo, wl_hi = m["wavelength_nm_range"]
    if not (wl_lo <= lam <= wl_hi):
        raise ValueError(
            f"wavelength_nm={lam} 超出文献 NIR 范围 [{wl_lo}, {wl_hi}] nm；"
            "请确认 LED 实际中心波长"
        )
    age_lo, age_hi = m["age_years_range"]
    if not (age_lo <= age <= age_hi):
        raise ValueError(f"age_years={age} 超出 [{age_lo}, {age_hi}] 岁")
    dpf = (c["c0"] + c["age_coeff"] * (age ** c["age_exp"])
           + c["lambda3"] * (lam ** 3) + c["lambda2"] * (lam ** 2)
           + c["lambda1"] * lam)
    if not math.isfinite(dpf) or dpf <= 0.0:
        raise ValueError(
            f"公式给出非正 DPF={dpf}（λ={lam}nm, A={age}岁）；"
            "该波长已超出公式有效域，不能拿来标定"
        )
    return dpf


def configured_age_years() -> float:
    """读配置里已录入的受试者年龄；未录入就报错，绝不编默认值。"""
    age = dpf_model()["age_years"]
    if age is None:
        raise ValueError(
            "fnirs_calibration.json 的 dpf_model.age_years=null（未录入受试者年龄）。"
            "年龄是个体参数，请在配置里填真实年龄或在调用处显式传入；"
            "不接受任何默认年龄。"
        )
    return float(age)


def dpf_from_config(wavelength_nm: float, age_years=None) -> float:
    """用配置里的年龄算 DPF；未传年龄则从配置读，仍未录入就报错。"""
    if age_years is None:
        age_years = configured_age_years()
    return dpf_scholkwolf_2013(wavelength_nm, age_years)


def calibrate_dpf(age_years: float, wavelengths_nm) -> dict:
    """离线标定：给定年龄与波长列表，返回 {波长: DPF}，供人工确认。

    不写文件、不改默认链。波长应由调用方从 contract.FNIRS_WLS 取，
    或用甲方确认的 LED 实际中心波长（不要默认用名义值）。
    """
    out = {}
    for lam in wavelengths_nm:
        out[float(lam)] = dpf_scholkwolf_2013(lam, age_years)
    if not out:
        raise ValueError("wavelengths_nm 不能为空")
    return out


def apply_dpf_calibration(age_years: float, wavelengths_nm, *,
                          confirm: bool = False) -> dict:
    """把公式结果写入 mbll.dpf_<nm>；**必须人工 confirm=True**，否则不写。

    返回写入后的配置。键名从 mbll 现有的 ``dpf_<nm>`` 键解析，代码里
    不复制 760/850 常量；波长必须和这些键一一对应，否则报错不猜。

    注意：写入只影响配置文件，进程内 ``derive.default_params()`` 需调用
    ``derive.reload_params()`` 才更新；运行期仍然不求解 DPF。
    """
    if not confirm:
        raise ValueError(
            "标定结果须人工确认后传 confirm=True 才可写入 mbll；"
            "本次未修改任何文件"
        )
    vals = calibrate_dpf(age_years, wavelengths_nm)
    cfg = config_loader.load_fnirs_calibration()
    mb = cfg["mbll"]
    dpf_keys = sorted(k for k in mb if k.startswith("dpf_") and k[4:].isdigit())
    key_wls = [float(k[4:]) for k in dpf_keys]
    given_wls = sorted(vals)
    if len(given_wls) != len(key_wls) or given_wls != key_wls:
        raise ValueError(
            f"波长 {given_wls} 与 mbll 的 DPF 键 {dpf_keys} 不一一对应；"
            "请用甲方确认的 LED 实际中心波长，不许猜测"
        )
    for key, wl in zip(dpf_keys, key_wls):
        mb[key] = vals[wl]
    # 留痕：不是甲方确认值，状态不能写成 confirmed_by_partner。
    mb["dpf_source"] = "Scholkmann & Wolf 2013 (dpf_model.formula)"
    mb["dpf_age_years"] = float(age_years)
    mb["dpf_wavelengths_nm"] = key_wls
    mb["dpf_calibrated_at"] = datetime.now().isoformat(timespec="seconds")
    mb["status"] = "value_filled_pending_partner_confirmation"
    config_loader.save_fnirs_calibration(cfg)
    return cfg

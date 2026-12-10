"""读取/写入光学配置：系数与探头坐标分开，各自只有一个事实源。

- ev1/config/fnirs_calibration.json：DPF / 消光系数 / 定标系数；
- ev1/config/probe_coordinates.json：S4 源探 3D 坐标，供 SNIRF probe 使用。

失败必须可见：配置缺失、格式错、数值非法都不静默回退到占位值。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Optional

CONFIG_DIR = (Path(sys.executable).resolve().parent / "ev1" / "config"
              if getattr(sys, "frozen", False)
              else Path(__file__).resolve().parents[1] / "config")
CALIBRATION_FILE = CONFIG_DIR / "fnirs_calibration.json"
PROBE_FILE = CONFIG_DIR / "probe_coordinates.json"

REQUIRED_SECTIONS = ("optical", "mbll", "filter")
#: 文档 §3.4/§3.5 的滤波参数；事实源是 fnirs_calibration.json 的 filter 段。
FILTER_KEYS = ("median3_enabled", "smooth_window", "motion_threshold_od_per_s")
#: 甲方 C 的 FNIRS_ML_MAX_SMOOTH_WINDOW；derive / fnirs_reference 都引用这里，不各写一份。
MAX_SMOOTH_WINDOW = 101
#: MBLL 需要甲方确认的物理系数；单一事实源在本文件，不在 derive/UI 复制。
MBLL_KEYS = ("e_hbo_760", "e_hbr_760", "e_hbo_850", "e_hbr_850",
             "dpf_760", "dpf_850", "src_det_cm")
#: 文档 §3.1 暗电流，单位与原始 ADC 码相同；可为 0/负值，但不能非有限。
DARK_KEYS = ("dark_760", "dark_850")
#: fNIRS 输入口径。intensity=文档 §1.1 合规光强；dod_direct=用户 2026-12-04
#: 指定用 ΔOD≈(I0-I)/|I0| 把下位机两路字段线性近似成 ΔOD，允许负值，不冒充文档合规口径。
INPUT_MODES = ("intensity", "dod_direct")

#: DPF 文献经验公式系数，事实源是 fnirs_calibration.json 的 dpf_model 段。
#: 代码里不许再写一份公式系数常量；改数值只改 JSON 那一段。
DPF_MODEL_KEYS = ("c0", "age_coeff", "age_exp",
                  "lambda3", "lambda2", "lambda1")


def load_fnirs_calibration() -> dict:
    if not CALIBRATION_FILE.exists():
        raise FileNotFoundError(f"光学配置缺失: {CALIBRATION_FILE}")
    with CALIBRATION_FILE.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"光学配置必须是 JSON 对象: {CALIBRATION_FILE}")
    for key in REQUIRED_SECTIONS:
        if key not in cfg:
            raise ValueError(f"光学配置缺字段 {key}: {CALIBRATION_FILE}")
    return cfg


def _positive(value, name: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} 必须是数字，收到 {value!r}") from None
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} 必须是有限正数，收到 {value!r}")
    return v


def _finite(value, name: str) -> float:
    """有限数字校验（DPF 公式里有负系数，不能用 _positive）。"""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} 必须是数字，收到 {value!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} 必须是有限数，收到 {value!r}")
    return v


def _validate_dpf_model(cfg: dict) -> dict:
    """校验 dpf_model 段并返回规范化结果；缺段/系数被改坏都显式报错。

    不回退到代码里的默认系数——那会让配置写了却没生效，现场最难查。
    """
    m = cfg.get("dpf_model")
    if not isinstance(m, dict):
        raise ValueError(f"光学配置缺 dpf_model 段: {CALIBRATION_FILE}")
    c = m.get("coefficients")
    if not isinstance(c, dict):
        raise ValueError("dpf_model.coefficients 必须是对象")
    coeffs = {}
    for k in DPF_MODEL_KEYS:
        if k not in c:
            raise ValueError(f"dpf_model.coefficients 缺字段 {k}")
        coeffs[k] = _finite(c[k], f"dpf_model.coefficients.{k}")

    def _range(key: str):
        v = m.get(key)
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError(f"dpf_model.{key} 必须是 [下限, 上限]")
        lo = _finite(v[0], f"dpf_model.{key}[0]")
        hi = _finite(v[1], f"dpf_model.{key}[1]")
        if not lo < hi:
            raise ValueError(f"dpf_model.{key} 下限必须小于上限，收到 {v!r}")
        return (lo, hi)

    wl_range = _range("wavelength_nm_range")
    age_range = _range("age_years_range")
    age = m.get("age_years")
    if age is not None:
        age = _finite(age, "dpf_model.age_years")
        if not (age_range[0] <= age <= age_range[1]):
            raise ValueError(
                f"dpf_model.age_years={age} 超出 {age_range}；"
                "受试者年龄不许编默认值")
    return {
        "coefficients": coeffs,
        "wavelength_nm_range": wl_range,
        "age_years_range": age_range,
        "age_years": age,
        "active": bool(m.get("active")),
        "status": m.get("status", ""),
        "source": m.get("source", ""),
        "formula": m.get("formula", ""),
        "applies_to": m.get("applies_to", ""),
    }


def load_dpf_model() -> dict:
    """读取 DPF 经验公式配置（唯一事实源）；离线标定模块专用。"""
    return _validate_dpf_model(load_fnirs_calibration())


def _validate_filter(cfg: dict) -> dict:
    """校验 filter 段（文档 §3.4/§3.5）；缺段/非法值显式报错，不回退默认窗长。"""
    f = cfg.get("filter")
    if not isinstance(f, dict):
        raise ValueError(f"光学配置缺 filter 段: {CALIBRATION_FILE}")
    missing = [k for k in FILTER_KEYS if k not in f]
    if missing:
        raise ValueError(f"filter 缺字段 {missing}")
    if not isinstance(f["median3_enabled"], bool):
        raise ValueError(
            f"filter.median3_enabled 必须是布尔值，收到 {f['median3_enabled']!r}")
    w = f["smooth_window"]
    if isinstance(w, bool) or not isinstance(w, int):
        raise ValueError(f"filter.smooth_window 必须是整数，收到 {w!r}")
    if w < 1 or w > MAX_SMOOTH_WINDOW:
        raise ValueError(
            f"filter.smooth_window 必须在 1~{MAX_SMOOTH_WINDOW}，收到 {w!r}")
    if w % 2 == 0:
        raise ValueError(f"filter.smooth_window 必须是奇数（对齐甲方 C），收到 {w!r}")
    thr = _finite(f["motion_threshold_od_per_s"], "filter.motion_threshold_od_per_s")
    if thr < 0:
        raise ValueError(
            f"filter.motion_threshold_od_per_s 不能为负，收到 {thr!r}")
    return {
        "median3_enabled": bool(f["median3_enabled"]),
        "smooth_window": int(w),
        "motion_threshold_od_per_s": thr,
        "status": f.get("status", ""),
        "source": f.get("source", ""),
        "note": f.get("note", ""),
    }


def load_filter_config(cfg: Optional[dict] = None) -> dict:
    """读取滤波参数（唯一事实源）；cfg 省略时读配置文件。"""
    return _validate_filter(load_fnirs_calibration() if cfg is None else cfg)


def save_fnirs_calibration(cfg: dict) -> Path:
    """校验后原子写入唯一配置入口；失败抛异常，调用方必须显示。"""
    if not isinstance(cfg, dict):
        raise ValueError("光学配置必须是 dict")
    for key in REQUIRED_SECTIONS:
        if key not in cfg:
            raise ValueError(f"光学配置缺字段 {key}")
    if "dpf_model" in cfg:
        _validate_dpf_model(cfg)   # 保存时也不许把公式系数写坏
    _validate_filter(cfg)          # 滤波段同样不许写坏/写没
    opt = cfg["optical"]
    mb = cfg["mbll"]
    lux = opt.get("lux_per_lsb")
    if lux is not None and lux != "":
        opt["lux_per_lsb"] = _positive(lux, "lux_per_lsb")
    for k in DARK_KEYS:
        if k not in opt:
            raise ValueError(f"光学配置 optical 缺字段 {k}")
        opt[k] = _finite(opt[k], k)
    mode = opt.get("input_mode", "intensity")
    if mode not in INPUT_MODES:
        raise ValueError(f"optical.input_mode 必须是 {INPUT_MODES} 之一，收到 {mode!r}")
    opt["input_mode"] = mode
    for k in MBLL_KEYS:
        if k not in mb:
            raise ValueError(f"光学配置 mbll 缺字段 {k}")
        mb[k] = _positive(mb[k], k)
    CALIBRATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CALIBRATION_FILE.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(CALIBRATION_FILE)
    return CALIBRATION_FILE


def save_coefficients(values: dict) -> dict:
    """把界面填写的系数写回配置；返回写入后的完整配置。

    values 键：lux_per_lsb（空字符串表示未定标）、dark_760/dark_850、
    四个 ε、两个 DPF、src_det_cm、optical_confirmed、mbll_confirmed（甲方确认勾选）。
    不编数值：留空就是未定标，确认勾选只由填写人负责。
    """
    cfg = load_fnirs_calibration()
    opt, mb = cfg["optical"], cfg["mbll"]

    raw_lux = values.get("lux_per_lsb")
    if raw_lux is None or (isinstance(raw_lux, str) and not raw_lux.strip()):
        opt["lux_per_lsb"] = None
        opt["calibrated"] = False
        opt["status"] = "pending_partner_confirmation"
    else:
        opt["lux_per_lsb"] = _positive(raw_lux, "lux_per_lsb")
        confirmed = bool(values.get("optical_confirmed"))
        opt["calibrated"] = confirmed
        opt["status"] = ("confirmed_by_partner" if confirmed
                         else "value_filled_pending_partner_confirmation")

    for k in DARK_KEYS:
        if k not in values:
            raise ValueError(f"界面未提交系数 {k}")
        opt[k] = _finite(values[k], k)
    for k in MBLL_KEYS:
        if k not in values:
            raise ValueError(f"界面未提交系数 {k}")
        mb[k] = _positive(values[k], k)
    mb["status"] = ("confirmed_by_partner" if values.get("mbll_confirmed")
                    else "values_filled_pending_partner_confirmation")
    # source / note 保持原值：不替甲方伪造数值来源。

    save_fnirs_calibration(cfg)
    return cfg


def _coords(value, name: str, expected_rows: int) -> list[list[float]]:
    """把 probe 里的坐标段校验成 N×3 有限数字；甲方没填完就显式报错。"""
    if not isinstance(value, (list, tuple)) or len(value) != expected_rows:
        got = len(value) if isinstance(value, (list, tuple)) else type(value).__name__
        raise ValueError(f"probe.{name} 必须是 {expected_rows} 行 [x,y,z]，实际 {got}")
    out: list[list[float]] = []
    for i, row in enumerate(value, 1):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(f"probe.{name} 第{i}行必须是 [x,y,z]，实际 {row!r}")
        try:
            xyz = [float(v) for v in row]
        except (TypeError, ValueError):
            raise ValueError(f"probe.{name} 第{i}行含非数字；请把 null 替换为真实坐标") from None
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"probe.{name} 第{i}行必须是有限数字，实际 {xyz}")
        out.append(xyz)
    if not any(any(v != 0.0 for v in row) for row in out):
        raise ValueError(f"probe.{name} 不能全为零；请用甲方 S4 真实坐标")
    return out


def load_probe_coordinates() -> dict:
    """读取探头坐标配置文件；文件缺失比坐标未冻结更严重，直接抛错。"""
    if not PROBE_FILE.exists():
        raise FileNotFoundError(f"探头坐标配置缺失: {PROBE_FILE}")
    with PROBE_FILE.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict) or not isinstance(cfg.get("probe"), dict):
        raise ValueError(f"探头坐标配置必须是含 probe 对象的 JSON: {PROBE_FILE}")
    return cfg


def probe_from_config() -> Optional[dict]:
    """返回可供 SNIRF 导出使用的源探坐标；未冻结时返回 None。

    坐标只从 probe_coordinates.json 读，不再从 fnirs_calibration.json 读，
    避免两个文件各写一份导致口径不一致。confirmed=false 时明确返回 None，
    由导出器报「S4 源探坐标未冻结」；一旦 confirmed=true 就必须给出
    1 个光源 + 10 个探测器的有限非零坐标，错误要显示，不静默回退。
    """
    probe = load_probe_coordinates()["probe"]
    if not probe.get("confirmed"):
        return None
    return {
        "source": _coords(probe.get("sourcePos3D"), "sourcePos3D", 1),
        "detector": _coords(probe.get("detectorPos3D"), "detectorPos3D", 10),
    }

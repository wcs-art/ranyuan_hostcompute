"""读取/写入光学配置：系数与探头坐标分开，各自只有一个事实源。

- ev1/config/fnirs_calibration.json：DPF / 消光系数 / 定标系数；
- ev1/config/probe_coordinates.json：S4 源探 3D 坐标，供 SNIRF probe 使用。

失败必须可见：配置缺失、格式错、数值非法都不静默回退到占位值。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
CALIBRATION_FILE = CONFIG_DIR / "fnirs_calibration.json"
PROBE_FILE = CONFIG_DIR / "probe_coordinates.json"

REQUIRED_SECTIONS = ("optical", "mbll")
#: MBLL 需要甲方确认的物理系数；单一事实源在本文件，不在 derive/UI 复制。
MBLL_KEYS = ("e_hbo_760", "e_hbr_760", "e_hbo_850", "e_hbr_850",
             "dpf_760", "dpf_850", "src_det_cm")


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


def save_fnirs_calibration(cfg: dict) -> Path:
    """校验后原子写入唯一配置入口；失败抛异常，调用方必须显示。"""
    if not isinstance(cfg, dict):
        raise ValueError("光学配置必须是 dict")
    for key in REQUIRED_SECTIONS:
        if key not in cfg:
            raise ValueError(f"光学配置缺字段 {key}")
    opt = cfg["optical"]
    mb = cfg["mbll"]
    lux = opt.get("lux_per_lsb")
    if lux is not None and lux != "":
        opt["lux_per_lsb"] = _positive(lux, "lux_per_lsb")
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

    values 键：lux_per_lsb（空字符串表示未定标）、四个 ε、两个 DPF、
    src_det_cm、optical_confirmed、mbll_confirmed（甲方确认勾选）。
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

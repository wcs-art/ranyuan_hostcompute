"""读取/写入光学配置：系数与探头坐标分开，各自只有一个事实源。

- ev1/config/fnirs_calibration.json：DPF / 消光系数 / 定标系数；
- ev1/config/probe_coordinates.json：S4 源探 3D 坐标，供 SNIRF probe 使用；
- ev1/config/probe_preview.json：甲方示意图 XZ 估读 + 配对表，仅供界面映射图显示，不进 SNIRF。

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
PREVIEW_FILE = CONFIG_DIR / "probe_preview.json"

REQUIRED_SECTIONS = ("optical", "mbll", "filter")
#: 文档 §3.4/§3.5 的滤波参数；事实源是 fnirs_calibration.json 的 filter 段。
FILTER_KEYS = ("median3_enabled", "smooth_window", "motion_threshold_od_per_s")
#: 甲方 C 的 FNIRS_ML_MAX_SMOOTH_WINDOW；derive / fnirs_reference 都引用这里，不各写一份。
MAX_SMOOTH_WINDOW = 101
#: MBLL 需要甲方确认的物理系数；单一事实源在本文件，不在 derive/UI 复制。
MBLL_KEYS = ("e_hbo_760", "e_hbr_760", "e_hbo_850", "e_hbr_850",
             "dpf_760", "dpf_850", "src_det_cm")
#: 文档 §3.1 暗电流，单位与原始 ADC 码相同；可为 0/负值，但不能非有限。
#: 这两个是**全槽统一**的调试标量，只在没有逐通道实测表时当回退用。
DARK_KEYS = ("dark_760", "dark_850")

#: 十槽 × 两波长的逐通道定标表。
#: 为什么必须有这张表：`FNIRS CAL DARK RESULT` 给的是 20 个各不相同的值
#: （十槽两波长的有符号码均值/最小/最大），用每波长一个标量去减，是把对的数变成错的；
#: k 同理，是按「同一探测器位置」逐通道拟合出来的，不是一个全局常数。
PER_CHANNEL_SLOTS = 10
WAVE_SLOTS = 2
#: 表按**帧内波位**排列：第 1 列 = 帧里第一个波长字段（README 里的 wave1），
#: 第 2 列 = wave2。之所以不按 760/850 命名列，是因为 TX2=wave1 / TX1=wave2
#: 已由下位机文档给出，但 760/850 与 wave1/wave2 的对应关系**至今没有实物确认**；
#: 按物理波长命名会让一个未确认的假设看起来像事实，而按波位排则不需要这个假设。
PER_CHANNEL_COLUMNS = ("wave1(帧内第1个波长字段)",
                       "wave2(帧内第2个波长字段)")
#: 逐通道段的状态取值。not_measured=还没测；recorded=已写入实测表（留痕见元数据）。
PER_CHANNEL_STATUS = ("not_measured", "recorded")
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


def _per_channel_table(value, name: str, *, positive: bool):
    """校验 10 槽 × 2 波的逐通道表；返回 tuple[tuple]，None 表示没有实测表。

    三条硬规则，都是为了「失败必须可见」：
      1. 空值只认 None 或 ""，表示整表没有；**不允许部分行/部分格有值**，
         因为半张表 + 标量回退混用会算出既非逐通道也非统一值的东西，且看不出来。
      2. dark 允许负值（CAL DARK RESULT 是有符号码均值），k 必须为正（光强正比于码）。
      3. 行数/列数必须精确 10×2，多的少的都报错，不截断不补齐。
    """
    if value is None or value == "":
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"optical.per_channel.{name} 必须是 {PER_CHANNEL_SLOTS}×{WAVE_SLOTS} 数组或 null，"
            f"实际 {type(value).__name__}")
    if len(value) != PER_CHANNEL_SLOTS:
        raise ValueError(
            f"optical.per_channel.{name} 必须是 {PER_CHANNEL_SLOTS} 槽，实际 {len(value)} 槽")
    out = []
    for i, row in enumerate(value, 1):
        if not isinstance(row, (list, tuple)) or len(row) != WAVE_SLOTS:
            raise ValueError(
                f"optical.per_channel.{name} 第{i}槽必须是 {WAVE_SLOTS} 列"
                f"（{PER_CHANNEL_COLUMNS[0]} / {PER_CHANNEL_COLUMNS[1]}），实际 {row!r}")
        cells = []
        for j, v in enumerate(row):
            field = f"optical.per_channel.{name}[{i}][{j + 1}]"
            if v is None or v == "":
                raise ValueError(
                    f"{field} 为空；逐通道表要么 20 个值全给，要么整表 null。"
                    "部分填写会与统一标量静默混用，算出的值既不是逐通道也不是统一值")
            cells.append(_positive(v, field) if positive else _finite(v, field))
        out.append(tuple(cells))
    return tuple(out)


def _validate_per_channel(opt: dict) -> dict:
    """校验 optical.per_channel 段；缺段等价于「没测过」，不算错误。

    缺段是合法的（历史配置都没有这一段），返回的 dark/k 为 None，运行期走标量回退，
    行为与加这一段之前完全一致 —— 这样升级配置结构不会改变任何既有数值。
    但只要写了这一段，就必须是完整的 10×2，写坏了一律报错。
    """
    pc = opt.get("per_channel")
    if pc is None:
        return {"dark": None, "k": None, "status": "not_measured",
                "measured_at": None, "instrument": None, "operator": None,
                "note": ""}
    if not isinstance(pc, dict):
        raise ValueError(f"optical.per_channel 必须是对象，实际 {type(pc).__name__}")
    dark = _per_channel_table(pc.get("dark"), "dark", positive=False)
    k = _per_channel_table(pc.get("k"), "k", positive=True)
    status = str(pc.get("status") or "not_measured")
    if status not in PER_CHANNEL_STATUS:
        raise ValueError(
            f"optical.per_channel.status 必须是 {PER_CHANNEL_STATUS} 之一，收到 {status!r}")
    # 状态与内容必须自洽：声称 recorded 却没有任何表，就是自欺。
    if status == "recorded" and dark is None and k is None:
        raise ValueError(
            "optical.per_channel.status=recorded 但 dark/k 都是 null；"
            "没有实测值就不能标成已记录")
    return {
        "dark": dark, "k": k, "status": status,
        "measured_at": pc.get("measured_at"),
        "instrument": pc.get("instrument"),
        "operator": pc.get("operator"),
        "note": str(pc.get("note") or ""),
    }


def load_per_channel(cfg: Optional[dict] = None) -> dict:
    """读取逐通道定标表（唯一事实源）。

    返回 {"dark": 10×2 tuple 或 None, "k": ..., "status", "measured_at", ...}。
    dark/k 为 None 表示没有实测表，调用方必须回退到 optical.dark_760/dark_850
    与 lux_per_lsb 标量，并且不得把回退值说成"逐通道标定"。
    """
    cfg = load_fnirs_calibration() if cfg is None else cfg
    return _validate_per_channel(cfg["optical"])


def save_per_channel(dark=None, k=None, *, measured_at: Optional[str] = None,
                     instrument: Optional[str] = None,
                     operator: Optional[str] = None,
                     note: str = "") -> Path:
    """写入十槽 × 两波长的实测表（唯一写入口，原子写入）。

    用途：`tools/fnirs_cal.py` 拿到 `FNIRS CAL DARK RESULT` 的 20 个暗值，
    或实验室拟合出 20 个 k 之后，把结果落到配置里，而不是抄进代码或留在聊天记录里。

    两条纪律：
      1. **写表 ≠ 定标通过**。本函数不动 optical.calibrated，也不动 lux_per_lsb。
         绝对光功率密度列是否写进 CSV，仍由 calibrated（甲方确认勾选）决定。
      2. 只写传进来的那一张表；传 None 表示"这张表没有/清空"，不会用另一张表顶替。
    校验失败抛 ValueError 且不落盘（不会存出半份配置）。
    """
    cfg = load_fnirs_calibration()
    opt = cfg["optical"]
    pc = dict(opt.get("per_channel") or {})
    dark_t = _per_channel_table(dark, "dark", positive=False)
    k_t = _per_channel_table(k, "k", positive=True)
    if dark_t is None and k_t is None:
        raise ValueError("dark 和 k 都是空的，没有可写入的实测表")
    pc["dark"] = [list(r) for r in dark_t] if dark_t is not None else None
    pc["k"] = [list(r) for r in k_t] if k_t is not None else None
    pc["status"] = "recorded"
    pc.setdefault("columns", list(PER_CHANNEL_COLUMNS))
    if measured_at is not None:
        pc["measured_at"] = measured_at
    if instrument is not None:
        pc["instrument"] = instrument
    if operator is not None:
        pc["operator"] = operator
    if note:
        pc["note"] = note
    opt["per_channel"] = pc
    _validate_per_channel(opt)      # 落盘前再验一遍，保证写进去的能读出来
    return save_fnirs_calibration(cfg)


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
    if "per_channel" in opt:
        _validate_per_channel(opt)   # 逐通道表写坏/写残都不许落盘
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
        per_channel = _validate_per_channel(opt)
        confirmed = bool(values.get("optical_confirmed"))
        if confirmed and (per_channel["k"] is None or per_channel["dark"] is None):
            raise ValueError("缺少完整的逐通道 dark/k 表；不能确认光功率密度定标")
        opt["calibrated"] = confirmed and per_channel["k"] is not None and per_channel["dark"] is not None
        opt["status"] = ("confirmed_by_partner" if opt["calibrated"]
                         else "pending_partner_confirmation")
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


def _channel_map(value, n_sources: int, n_detectors: int,
                 expected: int = 10) -> list[tuple[int, int]]:
    """校验通道配对表：expected 项 [sourceIndex, detectorIndex]，均 1-based。

    甲方 Figure S3（时分复用时序图）给出 4 LED × 4 PD 的 10 条有效通道；
    SNIRF measurementList 必须按这张表写真实源探号，不能按"1 光源+10 探测器"
    臆造。配对越界或缺项都要显式报错。
    """
    if not isinstance(value, (list, tuple)) or len(value) != expected:
        got = len(value) if isinstance(value, (list, tuple)) else type(value).__name__
        raise ValueError(f"probe.channelMap 必须是 {expected} 项 [源,探] 配对，实际 {got}")
    out: list[tuple[int, int]] = []
    for i, pair in enumerate(value, 1):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"probe.channelMap 第{i}项必须是 [源,探]，实际 {pair!r}")
        try:
            s, d = int(pair[0]), int(pair[1])
        except (TypeError, ValueError):
            raise ValueError(f"probe.channelMap 第{i}项必须是整数索引") from None
        if not (1 <= s <= n_sources) or not (1 <= d <= n_detectors):
            raise ValueError(
                f"probe.channelMap 第{i}项 [{s},{d}] 越界；源 1..{n_sources} 探 1..{n_detectors}")
        out.append((s, d))
    return out


def allow_unverified_probe_export() -> bool:
    """是否允许在「坐标未冻结」的情况下仍导出 SNIRF。

    只由 probe_coordinates.json 的 allow_unverified_export 决定；默认 True 时
    Y 仍是占位默认值也能出文件，但文件内会写 ProbeGeometryStatus，
    并且 confirmed 不会被改写 —— 导出可用 ≠ S4 验收通过。
    """
    probe = load_probe_coordinates()["probe"]
    return bool(probe.get("allow_unverified_export"))


def probe_from_config(allow_unverified: bool = False) -> Optional[dict]:
    """返回可供 SNIRF 导出使用的源探坐标与配对表；未冻结时返回 None。

    坐标只从 probe_coordinates.json 读，不再从 fnirs_calibration.json 读。
    confirmed=false 时默认返回 None（严格行为不变），由导出器报
    「S4 源探坐标未冻结」。allow_unverified=True 时改为：只要坐标齐全就返回，
    并在 geometry_status 里标明为什么它不是验收几何（例如 Y 是占位值）。

    两种布局都支持（通道数固定 10）：
      旧: 1 光源 + 10 探测器，无 channelMap -> 配对按顺序 (1,1)..(1,10)；
      新: 4 光源 + 4 探测器 + channelMap  -> 按甲方 Figure S3 的 10 条有效通道。
    """
    probe = load_probe_coordinates()["probe"]
    confirmed = bool(probe.get("confirmed"))
    if not confirmed and not allow_unverified:
        return None
    ch_map_raw = probe.get("channelMap")
    if ch_map_raw:
        source = _coords(probe.get("sourcePos3D"), "sourcePos3D", 4)
        detector = _coords(probe.get("detectorPos3D"), "detectorPos3D", 4)
        ch_map = _channel_map(ch_map_raw, len(source), len(detector))
    else:
        source = _coords(probe.get("sourcePos3D"), "sourcePos3D", 1)
        detector = _coords(probe.get("detectorPos3D"), "detectorPos3D", 10)
        ch_map = None
    return {"source": source, "detector": detector, "channel_map": ch_map,
            "confirmed": confirmed,
            "geometry_status": probe_geometry_status(probe, confirmed)}


def probe_geometry_status(probe: Optional[dict] = None,
                          confirmed: Optional[bool] = None) -> str:
    """几何状态短标签，用于 SNIRF metaDataTags 与界面提示。"""
    probe = load_probe_coordinates()["probe"] if probe is None else probe
    if confirmed is None:
        confirmed = bool(probe.get("confirmed"))
    if confirmed:
        return "confirmed"
    y_src = str(probe.get("y_source") or "").strip()
    xy_src = str(probe.get("xy_source") or "").strip()
    parts = []
    if y_src.startswith("placeholder"):
        # 把占位 Y 的具体数值写进标签，界面/SNIRF 里一眼能看出用的是哪个固定值。
        yph = probe.get("y_placeholder_mm")
        if isinstance(yph, (int, float)) and math.isfinite(float(yph)):
            parts.append(f"Y={float(yph):g}mm placeholder (not measured)")
        else:
            parts.append("Y placeholder (not measured)")
    if xy_src.startswith("estimated"):
        parts.append("X/Z estimated from partner XZ figure")
    return "; ".join(parts) or "unverified"


def save_probe_coordinates(source, detector, confirmed: Optional[bool] = None) -> Path:
    """把源探 3D 坐标写回 probe_coordinates.json（唯一写入口，原子写入）。

    只改 sourcePos3D/detectorPos3D 与状态字段；`_说明`、channelMap、坐标系说明
    原样保留，不重新生成文件。校验与读取共用 `_coords`（必须是有限数、不得全零），
    校验失败抛 ValueError 且**不落盘**，绝不写半份配置。

    confirmed=None 保持原值；True 表示甲方已确认这组坐标（y_source 记
    measured_by_partner）；False 保持未确认，且按 Y 是否全 0 如实标注来源。
    """
    cfg = load_probe_coordinates()
    probe = cfg["probe"]
    n_src = len(probe.get("sourcePos3D") or [0, 0, 0, 0])
    n_det = len(probe.get("detectorPos3D") or [0, 0, 0, 0])
    src = _coords(list(source), "sourcePos3D", n_src)
    det = _coords(list(detector), "detectorPos3D", n_det)
    if probe.get("channelMap"):
        # 配对表不在这里改，但要确认新坐标行数仍能容纳它，避免存出一个越界文件。
        _channel_map(probe["channelMap"], len(src), len(det))
    probe["sourcePos3D"] = src
    probe["detectorPos3D"] = det
    if confirmed is not None:
        probe["confirmed"] = bool(confirmed)
    ys = [float(r[1]) for r in src] + [float(r[1]) for r in det]
    if probe.get("confirmed"):
        probe["status"] = "confirmed"
        probe["y_source"] = "measured_by_partner"
    else:
        probe["status"] = "pending_s4_y_axis"
        # 未确认时如实区分三种 Y：全 0 / 全部相同（统一占位）/ 各点不同（界面手填）。
        # 统一占位值不改变通道间相对几何，但仍然不是实测，标签一律带 placeholder。
        if all(abs(v) < 1e-9 for v in ys):
            probe["y_source"] = "placeholder_default_0"
            probe["y_placeholder_mm"] = 0.0
        elif max(ys) - min(ys) < 1e-9:
            probe["y_source"] = "placeholder_uniform"
            probe["y_placeholder_mm"] = ys[0]
        else:
            probe["y_source"] = "edited_in_ui_unconfirmed"
            probe.pop("y_placeholder_mm", None)
    PROBE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROBE_FILE.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(PROBE_FILE)
    return PROBE_FILE


def _coords_xz(value, name: str, expected_rows: int) -> list[list[float]]:
    """校验示意布局的 N×2 [x,z]（甲方图是 XZ 投影，没有 Y，绝不补零造 3D）。"""
    if not isinstance(value, (list, tuple)) or len(value) != expected_rows:
        got = len(value) if isinstance(value, (list, tuple)) else type(value).__name__
        raise ValueError(f"probe_preview.{name} 必须是 {expected_rows} 行 [x,z]，实际 {got}")
    out: list[list[float]] = []
    for i, row in enumerate(value, 1):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError(f"probe_preview.{name} 第{i}行必须是 [x,z]，实际 {row!r}")
        try:
            xz = [float(v) for v in row]
        except (TypeError, ValueError):
            raise ValueError(f"probe_preview.{name} 第{i}行含非数字") from None
        if not all(math.isfinite(v) for v in xz):
            raise ValueError(f"probe_preview.{name} 第{i}行必须是有限数")
        out.append(xz)
    return out


def probe_preview_from_config() -> Optional[dict]:
    """读取仅在界面显示的示意布局：甲方 XZ 图估读 + 10 条配对表。

    绝不供 SNIRF 导出使用（导出器只调 probe_from_config）。结构或数值有误
    一律抛错，不静默回退。返回坐标的第三维明确为 None，表示 Y 未提供。
    """
    if not PREVIEW_FILE.exists():
        return None
    with PREVIEW_FILE.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict) or not cfg.get("preview_only"):
        raise ValueError("probe_preview.json 必须标记 preview_only=true，防止被误当验收坐标")
    src = _coords_xz(cfg.get("sourceXZ"), "sourceXZ", 4)
    det = _coords_xz(cfg.get("detectorXZ"), "detectorXZ", 4)
    ch_map = _channel_map(cfg.get("channelMap"), len(src), len(det))
    return {
        "source": [[x, None, z] for x, z in src],
        "detector": [[x, None, z] for x, z in det],
        "channel_map": ch_map,
        "source_label": str(cfg.get("source") or "甲方示意图估读"),
        "axes": ["X", "Z"],
    }

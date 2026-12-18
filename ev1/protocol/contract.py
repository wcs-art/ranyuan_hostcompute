"""数据契约：一帧数据的唯一形状与转换。"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# --------------------------------------------------------------------------
# 通道口径 —— 已按合同 F1/F2 冻结(2026-11-12 合同 2.5.2 截图)
#   合同原文: "EEG 4ch × 24bit(首版; EV2 起 6ch, 按帧头通道数字段配置)、
#             fNIRS 10ch × 2 波长 × 24bit"、"LED 双波长时序"
#   因此 4/10/2 波长是**合同值**, 不是临时占位; 改这三个数等于改合同。
#   device_frame 的默认帧布局从这个文件取值, 保证"帧里几路"与"CSV 几列"同源。
#   E5 要求"通道数可配置、改到 64 通道后界面正常", 所以生效通道数由配置决定,
#   合同基准值 CONTRACT_N_EEG 仍固定为 4 —— 配置只能选档位, 不能改合同。
# --------------------------------------------------------------------------
CONTRACT_N_EEG = 4
N_FNIRS = 10
FNIRS_WLS = (760, 850)

#: E5 允许的通道档位：首版 4、EV2 6、64 通道扩展（合同 E1~E5）。
#: 别的数字一律报错：既不是合同档位，也没有对应的帧布局，静默接受只会
#: 让"改配置文件"看起来生效、实际按错误帧长切帧（现场表现：解出帧 0、CRC 全错）。
EEG_CHANNEL_CHOICES = (4, 6, 64)


def _run_config_candidates() -> list[Path]:
    """config/run.json 的唯一查找顺序：exe/源码目录 → 打包内 → 源码树。

    现场改 exe 旁配置必须生效（main.py 也是这个顺序）。以前这里把包内配置
    放在第一位，导致改了 exe 旁 `eeg_channels` 却仍按包内旧值切帧。
    """
    out: list[Path] = []
    try:
        out.append(Path(sys.argv[0]).resolve().parent / "config" / "run.json")
    except Exception:  # noqa: BLE001 - 取不到 argv[0] 时只少了这一路候选
        pass
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        out.append(Path(meipass) / "config" / "run.json")
    here = Path(__file__).resolve()
    if len(here.parents) >= 3:
        out.append(here.parents[2] / "config" / "run.json")
    return out


def load_run_config() -> dict:
    """全工程共用的 config/run.json 读取口；下划线开头的注释键不返回。"""
    for p in _run_config_candidates():
        try:
            if not p.is_file():
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - 配置坏了不炸 import，按缺配置处理
            continue
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if not str(k).startswith("_")}
    return {}


def _eeg_channels_from_config() -> tuple[int, str]:
    """E5「通道数可配置，改为 64 通道后界面正常」的唯一读点。

    返回 ``(通道数, 来源说明)``。优先级：
      1. 环境变量 ``EV1_EEG_CHANNELS``（现场试档位/单测用，不落盘）
      2. ``config/run.json`` 的 ``eeg_channels``
      3. 合同基准 4

    配置里写了非法档位就抛 ``ValueError``，不静默回退成 4：回退会让
    "改了配置"与"没改"看起来一样，正是这类验收项最容易漏的地方。
    """
    raw = os.environ.get("EV1_EEG_CHANNELS")
    source = "环境变量 EV1_EEG_CHANNELS"
    if raw is None or not str(raw).strip():
        raw, source = None, ""
        data = load_run_config()
        if data and data.get("eeg_channels") is not None:
            raw, source = data.get("eeg_channels"), "config/run.json"
    if raw is None or not str(raw).strip():
        return CONTRACT_N_EEG, "默认(合同基准 4)"
    try:
        n = int(str(raw).strip())
    except (TypeError, ValueError):
        raise ValueError(
            f"eeg_channels 必须是整数通道数，收到 {raw!r}（{source}）") from None
    if n not in EEG_CHANNEL_CHOICES:
        raise ValueError(
            f"eeg_channels={n} 不在合同档位 {EEG_CHANNEL_CHOICES} 内（{source}）。"
            f"首版 4、EV2 6、64 通道扩展；别的值没有对应帧布局，不能猜。")
    return n, source


N_EEG, EEG_CHANNELS_SOURCE = _eeg_channels_from_config()


def battery_status_text(raw: str, limit: int = 120) -> str:
    """把 `BAT READ` 回包转成现场可诊断文本。

    能解析出百分比时由 `receivers.parse_battery_reply()` 直接显示电量，不调用这里。
    这里只处理解析失败。2026-11-30 现场更正：`read_result=N` 是读取结果字段，
    **不是电量信息**，不能显示成 N%。有该字段时明确提示“非电量字段”，
    其余情况保留原始回包，避免界面只显示 `--%` 而没有诊断信息。
    """
    raw = str(raw or "").strip()
    if not raw:
        return "等待 BAT READ 应答"
    if "cached unavailable" in raw.lower():
        # 2026-12-07 E3 真机：固件在 EEG 流式期间不给电量，回包只有这句。
        # 直接说人话，别让现场去猜 "CACHED" 是不是缓存的旧电量。
        return "固件拒绝：EEG 流式期间不提供电量（IP5356M CACHED unavailable）"
    m = re.search(r"\bread_result\s*=\s*(\d+)", raw, re.I)
    if m:
        return f"非电量字段 read_result={m.group(1)}"
    return raw if len(raw) <= limit else raw[:limit] + "…"


def battery_conflict_text(raw: str, pct: float) -> str:
    """低电量时的自洽性判读；电量正常返回空串。

    2026-12-01 E3 实测（COM4，5 次采样）：`IP5356M CHARGE DISABLED vbus=5018mV
    iin=152mA vbat=3800~3804mV ibat=188mA soc=1% chg=0`。也就是说这块电量计
    把 **3.80V 就报成 1%**（此前 4.17V 报 94%）。所以：
    - 4.0V 以上还报 0~5% 才是真矛盾（电池未接入/电量计未初始化/字段填错）。
    - 3.7~3.9V 报 0~5% 是这台设备当前的真实映射，不算矛盾，只提示偏保守。
    - 3.7V 以下报 0~5% 与电压自洽，电池确实接近耗尽。
    判定阈值全部来自上面这条实测，不靠猜。
    """
    if pct > 5:
        return ""
    m = re.search(r"\bvbat\s*=\s*(\d+)\s*mV", str(raw or ""), re.I)
    if not m:
        return f"soc={pct:g}% 但回包里没有 vbat 字段，无法交叉校验"
    mv = int(m.group(1))
    if mv >= 4000:
        return (f"矛盾: vbat={mv}mV 对应 soc={pct:g}%（4.17V 实测为 94%），"
                f"疑似电池未接入或电量计未初始化")
    if mv >= 3700:
        return (f"低压: vbat={mv}mV / soc={pct:g}%（E3 实测 3804mV≈1%，"
                f"该电量计偏保守，不能按百分比估续航）")
    return f"vbat={mv}mV 与 soc={pct:g}% 自洽（电池接近耗尽）"


# --------------------------------------------------------------------------
# 唯一的帧形状
# --------------------------------------------------------------------------
@dataclass
class Frame:
    """一帧已校验数据的内部表示。链路层产出它, 其它层只消费它。"""

    device_id: int
    seq: int
    t_device_ms: int                      # 帧内时间戳(设备上电归零, 单调 ms)
    t_host_s: float                       # 上位机接收时刻(统一时间轴上的秒)
    t_abs_ms: int = 0                     # 设备侧绝对时间(Unix ms, 对时后有效; 0=未对时)
    eeg_uv: list[float] = field(default_factory=list)          # 4 路, 已折算 uV
    fnirs_raw: list[list[int]] = field(default_factory=list)   # [10][2], 原始码值
    fnirs_intensity: Optional[list[float]] = None              # 未标定时空；确认定标后为暗修正光功率密度(mW/cm²)
    od: Optional[list[float]] = None                           # 20 路光密度, None=未算
    hbo: Optional[list[float]] = None                          # 10 通道 dHbO
    hbr: Optional[list[float]] = None                          # 10 通道 dHbR
    hbt: Optional[list[float]] = None                          # 10 通道 dHbT = dHbO+dHbR
    sto2: Optional[list[float]] = None                         # 10 通道变化量氧合占比(非绝对 StO2)
    acc_xyz: Optional[list[float]] = None
    gyro_xyz: Optional[list[float]] = None
    battery_pct: float = -1.0                                  # <0 表示设备未上报
    loss_pct: float = 0.0
    event_type: int = 0
    event_ts: int = 0
    crc_ok: bool = False
    fnirs_version: int = 0                # fw100: 1=暗场, 2=十槽, 3=三板七槽；v04: 4；0=其它
    fnirs_new: bool = False               # 固件 flags bit0；填零帧不是新采样
    # ---- 无线 v04 分组帧；旧定长帧保持默认值 ----
    v04: bool = False
    group_id: int = 0
    opt_dt_us: int = 0
    slot_mask: tuple[int, ...] = ()       # 0-based；本帧真实携带新样本的槽


# --------------------------------------------------------------------------
# CSV 列定义: 三组分离, 默认只出第一组
# --------------------------------------------------------------------------
def _raw_cols() -> list[str]:
    return fnirs_column_names("_raw")


def _intensity_cols() -> list[str]:
    return fnirs_column_names("_intensity")


def _od_cols() -> list[str]:
    return fnirs_column_names("_od")


def eeg_column_names() -> list[str]:
    """CSV/导出共用的 EEG 列名，通道数只有一个来源。"""
    return [f"eeg{i}_uv" for i in range(1, N_EEG + 1)]


def hb_column_names(prefix: str) -> list[str]:
    """CSV/导出共用的 ΔHbO/ΔHbR 列名。"""
    return [f"{prefix}{c}" for c in range(1, N_FNIRS + 1)]


def fnirs_column_names(suffix: str) -> list[str]:
    """CSV/导出共用的 fNIRS 原始/光强/OD 列名。"""
    return [f"fnirs{c}_{w}{suffix}"
            for c in range(1, N_FNIRS + 1) for w in FNIRS_WLS]


#: S2 CSV 要求 + 其他合同条款点名的列, 只保留这些。
#: S2: 时间戳、4 EEG、20 raw、20 光强、可选的 OD/ΔHbO/ΔHbR。
#: F2: device_id(区分设备)、seq(丢包统计)、time_abs_ms(绝对时间戳)。
#: F8: event_type/event_ts(事件标记)。H6: battery_pct(电量验收项)。
#: 项目扩展列 loss_pct/hbt_*/sto2_delta_* 已按用户要求移除(2026-11-25)。
#: time_abs_ms 未对时时写空串(不是 0), 与"未标定写空"同一口径。
REQUIRED_COLUMNS: list[str] = (
    ["timestamp_s", "time_abs_ms", "device_id", "seq", "battery_pct"]
    + eeg_column_names()
    + _raw_cols()
    + _intensity_cols()
    + ["event_type", "event_ts"]
)

#: S2 原文"可选存 OD 与 ΔHbO/ΔHbR", 逐通道存不用均值压缩。
#: ΔHbT 与变化量氧合占比不是 S2 要求的 CSV 列, 算法仍在 derive.py 计算,
#: 但不再落盘(用户 2026-11-25 要求 CSV 只保留合同点名列)。
OPTIONAL_S2_COLUMNS: list[str] = (
    _od_cols()
    + hb_column_names("hbo_")
    + hb_column_names("hbr_")
)

#: 交付范围外: 6 列 S8 姿态 + 4 列 S9 指标。默认不写, 由 --extra-cols 打开。
EXTRA_COLUMNS: list[str] = [
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
    "brain_active", "brain_relax", "focus", "hr_bpm",
]


#: 无线 v04 分组帧的追溯列（交接文档 §4.5：额外保存 group_id、opt_dt_us 与有效槽掩码，
#: 原始帧 seq 已由必需列 `seq` 承担；§6 要求"导出保留…设备时间"，故 t_dev_ms 也在这里）。
#: 只在 v04 会话开（trace=True）：旧定长 fw100 串口会话的表头一列都不变，
#: 甲方按旧列名读 CSV 的脚本不会错位。
V04_TRACE_COLUMNS: list[str] = ["group_id", "opt_dt_us", "slot_mask", "t_dev_ms"]


def csv_header(optional: bool = False, extra: bool = False,
               trace: bool = False) -> list[str]:
    """返回表头。默认只含 S1~S5 必需列。

    trace=True 追加 v04 追溯三列；调用方必须与 ``frame_to_row(trace=...)`` 用同一个
    开关，否则行列表数 ≠ 表头列数（CsvWriter 会抛 ValueError，界面会停写）。
    """
    cols = list(REQUIRED_COLUMNS)
    if optional:
        cols += OPTIONAL_S2_COLUMNS
    if extra:
        cols += EXTRA_COLUMNS
    if trace:
        cols += V04_TRACE_COLUMNS
    return cols


def slot_mask_text(mask: Any) -> str:
    """槽掩码 -> CSV 文本：1-based 槽号、分号分隔；本帧无新槽写空串。

    为什么必须单独一列：v04 里数值 0 是合法 ADC 原始码，缺席槽只能靠掩码表达。
    用 0 填缺席槽等于把"没测到"写成"测到 0"，甲方复算时无法区分。

    分隔符用 `;` 不用 `,`：单元格里的逗号会让 csv 写出 `"1,2"` 带引号的形式，
    Excel/pandas 读回来是字符串但肉眼和简单 split 都容易误判成多列。
    """
    slots = sorted({int(s) + 1 for s in (mask or ())})
    return ";".join(str(s) for s in slots)


# --------------------------------------------------------------------------
# 转换 1: 协议解析结果 -> Frame
# --------------------------------------------------------------------------
def from_protocol(df: Any, t_host_s: Optional[float] = None) -> Frame:
    """Protocol.device_frame.DataFrame -> Frame.

    t_host_s 由调用方(接收侧)传入, 因为"这帧什么时候到的"只有那一层知道;
    不传则暂用设备时间戳换算, 并置 0 起点 —— 这属于未完成的时间映射, 见 clock_mapper。
    """
    ts = getattr(df, "timestamp_ms", 0)
    # 串口 04 经 V04RoundAssembler 后是十槽列表；无线 04 则是按 slot_mask
    # 排列的紧凑列表。两条路径须先区分，才能正确交给同一个波形入口。
    serial_v04 = (bool(getattr(df, "fw100", False)) and
                  int(getattr(df, "proto_ver", 0)) == 4)
    v04 = serial_v04 or bool(getattr(df, "v04", False))
    fnirs_version = (4 if v04 else
                     (int(getattr(df, "proto_ver", 0))
                      if getattr(df, "fw100", False) else 0))
    compact = [list(ch) for ch in (getattr(df, "fnirs_raw", []) or [])]
    if serial_v04 and getattr(df, "raw_slots", None) is not None:
        # Individual v04 frame before round assembly. Zero is valid data.
        slots = df.raw_slots
        fnirs_raw = [pair if i in slots else None for i, pair in enumerate(compact)]
    elif serial_v04:
        fnirs_raw = compact
        slots = (tuple(range(N_FNIRS))
                 if int(getattr(df, "flags", 0)) & 1 else ())
    elif v04:
        # v04 的 fnirs_raw 是"本组槽"的紧凑列表；展开到 10 槽定长形状时，
        # 未在新组里出现的槽写 None（不是 0）——真实 ADC 码 0 是合法样本，
        # 用 0 填缺席槽会把"没测到"伪装成"测到 0"。
        slots = tuple(int(s) for s in (getattr(df, "slot_mask", ()) or ()))
        fnirs_raw = [None] * N_FNIRS
        for i, s in enumerate(slots):
            if 0 <= s < N_FNIRS and i < len(compact):
                fnirs_raw[s] = compact[i]
    else:
        fnirs_raw = compact
        slots = ()
    if fnirs_version == 3:
        # 三板试验协议只有槽 1..7；即使异常固件写入后三槽也不交给显示/导出。
        for slot in range(7, min(10, len(fnirs_raw))):
            fnirs_raw[slot] = [0, 0]
    return Frame(
        device_id=getattr(df, "device_id", 0),
        seq=getattr(df, "seq", 0),
        t_device_ms=ts,
        t_host_s=float(t_host_s) if t_host_s is not None else ts / 1000.0,
        t_abs_ms=int(getattr(df, "timestamp_abs_ms", 0) or 0),
        eeg_uv=list(getattr(df, "eeg_uv", []) or []),
        fnirs_raw=fnirs_raw,
        event_type=getattr(df, "event_type", 0),
        event_ts=getattr(df, "event_ts", 0),
        crc_ok=bool(getattr(df, "crc_ok", False)),
        fnirs_version=fnirs_version,
        fnirs_new=bool(getattr(df, "flags", 0) & 1),
        v04=v04,
        group_id=int(getattr(df, "group_id", getattr(df, "fnirs_group_id", 0)) or 0) if v04 else 0,
        opt_dt_us=int(getattr(df, "opt_dt_us", 0) or 0) if v04 else 0,
        slot_mask=slots,
    )


# --------------------------------------------------------------------------
# 转换 2: Frame -> 界面 push_frame 的入参(dict, 按名传参, 不按位置)
# --------------------------------------------------------------------------
def frame_to_ui_dict(fr: Frame) -> dict:
    """返回的键必须与 Monitor14.push_frame 的形参名逐一对应。

    tests/test_contract.py 用 ast 解析 push_frame 签名做交叉校验:
    本函数改了键、或 push_frame 改了形参名, 测试立刻红。
    """
    # 2026-12-08 折中：intensity 口径也不再因 bit0=0 丢掉 raw。现场板子 ~90%
    # 的帧 flags=2(bit0=0)，旧逻辑把所有 raw 置 None 导致界面无曲线；基线与
    # 因果滤波的推进在 push_frame 里仍由 fnirs_new 门控，重复值不会污染状态。
    raw = _flatten_raw(fr.fnirs_raw)
    return {
        "device_id": int(fr.device_id),
        "seq": fr.seq,
        "ts_abs_ms": int(fr.t_abs_ms or 0),
        "t_dev_ms": int(fr.t_device_ms or 0),   # 设备单调时钟：CSV 采样时刻的首选来源
        "eeg_uv": [float(v) for v in fr.eeg_uv],
        # 这一帧真实带了几路 EEG。界面只画这几路，其余不画（不留假平线）。
        "eeg_n": len(fr.eeg_uv),
        # 浓度值：这一帧没算出来就交 NaN（界面不画、CSV 留空）。
        # 以前填 0.0，波形上是一条贴 0 的平线，看着像"ΔHbO=0"，其实是没数据。
        "hbo": list(fr.hbo) if fr.hbo is not None else [float("nan")] * N_FNIRS,
        "hbr": list(fr.hbr) if fr.hbr is not None else [float("nan")] * N_FNIRS,
        "raw": raw,
        "fnirs_version": fr.fnirs_version,
        "fnirs_new": fr.fnirs_new,
        # v04：本帧组号 / 组内槽掩码 / 高分辨率时间差，供界面按掩码更新与追溯。
        "v04": fr.v04,
        "group_id": fr.group_id,
        "opt_dt_us": fr.opt_dt_us,
        "slot_mask": tuple(fr.slot_mask),
        "battery": fr.battery_pct,
        "acc_xyz": list(fr.acc_xyz) if fr.acc_xyz is not None else None,
        "gyro_xyz": list(fr.gyro_xyz) if fr.gyro_xyz is not None else None,
        "event_type": int(fr.event_type),
        "event_ts": int(fr.event_ts),
    }


def _flatten_raw(fnirs_raw: list[list[int]]) -> list[float]:
    """[10][2] -> 20 个, 顺序与列定义一致: c1-760, c1-850, c2-760, ..."""
    out: list[float] = []
    for ch in fnirs_raw:
        if ch is None:
            # v04 未在本帧组里出现的槽：NaN -> CSV _num() 写空，不是 0。
            out += [float("nan")] * len(FNIRS_WLS)
            continue
        for wl in (ch or [])[:len(FNIRS_WLS)]:
            out.append(float(wl) if wl is not None else float("nan"))
    if len(out) < N_FNIRS * len(FNIRS_WLS):
        out += [0.0] * (N_FNIRS * len(FNIRS_WLS) - len(out))
    return out[: N_FNIRS * len(FNIRS_WLS)]


def unnest_raw(flat, n_wl: Optional[int] = None) -> list[list[float]]:
    """_flatten_raw 的逆操作: 平铺 20 列 -> [10][2]。

    界面层拿到的是平铺的 raw(便于画图), 写 CSV 要走 frame_to_row, 需要嵌套形状。
    有了它, 界面侧就不必再手写一遍列序 —— 那是列错位的唯一来源。
    """
    n_wl = n_wl or len(FNIRS_WLS)
    vals = [float(v) for v in (flat or [])]
    need = N_FNIRS * n_wl
    vals += [0.0] * (need - len(vals))
    return [vals[c * n_wl:(c + 1) * n_wl] for c in range(N_FNIRS)]


# --------------------------------------------------------------------------
# 转换 3: Frame -> CSV 行(长度恒等于 len(csv_header(...)))
# --------------------------------------------------------------------------
def _flat(vals: Any, n: int) -> list:
    """把 [[a,b],[c,d]] 或 [a,b,c,d] 统一成定长 n 的平铺列表。

    为什么需要这个: frame_to_row 按列数逐列取值, 一旦调用方把 20 路光强按
    [10][2] 传进来, 只会写出 10 列, 整行比表头少 10 列。CsvWriter 会拦下并
    抛 ValueError —— 但在界面里这等于"点开始记录后一行都写不进去"。
    与其让调用方记住形状, 不如在这里两种都接。
    """
    if not vals:
        return [""] * n
    out: list = []
    for v in vals:
        if isinstance(v, (list, tuple)):
            out.extend(v)
        else:
            out.append(v)
    if len(out) < n:
        out += [""] * (n - len(out))
    return out[:n]


def frame_to_row(fr: Frame, optional: bool = False, extra: bool = False,
                 metrics: Optional[dict] = None,
                 trace: bool = False) -> list:
    """未标定的量写空串, 不写 0.0。

    metrics: S9 指标(范围外列)。界面侧算出真实值时传进来, 不传则写空串 ——
    宁可为空, 也不编一个 50.0 出来。
    """
    row: list = [
        round(fr.t_host_s, 6),
        fr.t_abs_ms if fr.t_abs_ms else "",     # 未对时写空, 不写 0
        fr.device_id, fr.seq,
        _num(fr.battery_pct),
    ]
    row += [_num(v) for v in fr.eeg_uv[:N_EEG]] + [""] * max(0, N_EEG - len(fr.eeg_uv))
    row += [_num(v) for v in _flatten_raw(fr.fnirs_raw)]
    row += [_num(v) if v is not None else ""
            for v in _flat(fr.fnirs_intensity, N_FNIRS * len(FNIRS_WLS))]
    row += [fr.event_type, fr.event_ts]
    if optional:
        row += [_num(v) if v is not None else "" for v in _flat(fr.od, N_FNIRS * len(FNIRS_WLS))]
        row += [_num(v) if v is not None else "" for v in _flat(fr.hbo, N_FNIRS)]
        row += [_num(v) if v is not None else "" for v in _flat(fr.hbr, N_FNIRS)]
    if extra:
        row += [_num(v) if v is not None else "" for v in (fr.acc_xyz or [None] * 3)]
        row += [_num(v) if v is not None else "" for v in (fr.gyro_xyz or [None] * 3)]
        keys = ("brain_active", "brain_relax", "focus", "hr_bpm")
        if metrics:
            row += [_num(metrics.get(k)) for k in keys]
        else:
            row += [""] * 4  # 界面未算出 S9 指标时写空, 不写占位值
    if trace:
        # 只有 v04 帧才有组号/组内时间差/槽掩码；旧定长帧写空, 不写 0 ——
        # group_id=0 在 v04 里是"本帧无光学组"的有效值, 空串才能区分"不适用"。
        # t_dev_ms 是帧内 EEG DRDY 设备单调毫秒：CSV 里 timestamp_s 是上位机接收
        # 时刻，两者混用会把网络抖动算进采样间隔，所以必须单独落一列。
        row += ([fr.group_id, fr.opt_dt_us, slot_mask_text(fr.slot_mask),
                 int(fr.t_device_ms or 0)] if fr.v04 else ["", "", "", ""])
    return row


def _num(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        # NaN/Inf 是"无有效值", 不是 0。写成 nan 字符串会让下游 pandas 读成
        # 文本列; 写成 0 更糟 —— 看起来像合法读数。
        return round(v, 6) if math.isfinite(v) else ""
    return v

"""H4/A2 合同验收指标的离线核算。

只做测量与核算，不改数据、不补点、不把结果凑成达标。

三项指标（合同条款号在括注里）：
1. 时间戳抖动（H4/嵌入式行：抖动 ≤100 µs）—— 只能用帧内设备时钟算。
2. 跨设备对齐误差（H4：双模态对齐 ≤1 ms；跨设备事件对齐走 F8 硬件 ≤0.5 ms）
   —— 需要同一份记录里有 ≥2 个 device_id 且已对时（time_abs_ms 非空）。
3. 双波长切换频率（A2：切换频率 >100 Hz，且切换频率及其主谐波不得落入
   0~50 Hz EEG 频带，含 500 SPS 采样混叠镜像）。

**分辨率边界（必须随结论一起报，不能只报数字）**
`device_frame.py` 里 `t_device_ms` 是 `<I` 毫秒整数，`ts_abs` 是 `<Q` 毫秒整数。
1 ms 量化下：
- 抖动测不出优于 ±1 ms 的值。合同要 ≤100 µs 时，本模块给出的是
  "量化后观测值"，`jitter_resolvable=False` 明确标出不可判定。
- 跨设备对齐同样只能到 1 ms 分辨率，1 ms 阈值恰好等于量化步长，
  判定结论只能给"未见超阈值"，不能说"达标"。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

# --------------------------------------------------------------------------
# 合同阈值：唯一事实源在这里，别处引用本模块常量
# --------------------------------------------------------------------------
#: H4 / 嵌入式行：时间戳抖动 ≤100 µs
JITTER_LIMIT_US = 100.0
#: H4：双模态对齐误差 ≤1 ms
ALIGN_LIMIT_MS = 1.0
#: A2：切换频率 >100 Hz
SWITCH_MIN_HZ = 100.0
#: A2：切换频率及其主谐波不得落入的 EEG 频带
EEG_BAND_HZ = (0.0, 50.0)
#: 合同 A2 点名的混叠参考采样率（500 SPS 采样混叠后的镜像频率）
ALIAS_SPS = 500.0
#: 主谐波只算到第 N 次（N 次以上幅度已远低于 EEG 频带内的量级）
MAX_HARMONIC = 10
#: 判定"谐波落进 EEG 频带"的最小间隔：等于 1 ms 量化带来的频率不确定度之上留余量
HARMONIC_GUARD_HZ = 0.5


@dataclass
class JitterResult:
    """时间戳抖动核算结果。"""
    n: int = 0
    #: 观测到的量化步长（ms）。等于 1 时说明分辨率不足以判 100 µs。
    quantum_ms: float = 0.0
    #: 相邻帧间隔相对其自身中位数的偏差（微秒），取绝对值统计
    dev_p50_us: float = 0.0
    dev_p95_us: float = 0.0
    dev_max_us: float = 0.0
    #: 丢帧造成的间隔跳变次数（seq 不连续），不计入抖动统计
    n_gaps: int = 0
    #: 分辨率是否足以判定合同阈值
    jitter_resolvable: bool = False
    verdict: str = ""


@dataclass
class AlignResult:
    """跨设备对齐误差核算结果。"""
    n_pairs: int = 0
    devices: list[int] = field(default_factory=list)
    #: 相邻两设备在相同时刻的绝对时间戳差（ms）
    offset_p50_ms: float = 0.0
    offset_max_abs_ms: float = 0.0
    #: 记录里 time_abs_ms 是否有值（未对时则无法判对齐）
    synced: bool = False
    align_resolvable: bool = False
    verdict: str = ""


@dataclass
class SwitchResult:
    """双波长切换频率与谐波核算结果。"""
    n_optical: int = 0
    #: 由真实光学帧间隔反推的切换频率
    switch_hz: float = 0.0
    interval_ms: float = 0.0
    #: 落在 0~50 Hz 内的谐波（含混叠镜像），[(频率Hz, 说明)]
    in_band: list[tuple[float, str]] = field(default_factory=list)
    meets_min_hz: bool = False
    verdict: str = ""


# --------------------------------------------------------------------------
# 1. 时间戳抖动
# --------------------------------------------------------------------------
def measure_jitter(t_dev_ms: list[int], seq: list[int]) -> JitterResult:
    """用帧内设备时钟算相邻帧间隔抖动。

    丢帧（seq 不连续）的间隔不代表抖动，单独计数并排除 —— 否则一次 142 帧的
    缺口会被算成"抖动 142 ms"，结论完全失真。
    """
    r = JitterResult()
    if len(t_dev_ms) < 3 or len(seq) != len(t_dev_ms):
        r.verdict = "样本不足，无法核算"
        return r

    deltas: list[int] = []
    for i in range(1, len(t_dev_ms)):
        step = ((seq[i] - seq[i - 1]) & 0xFFFFFFFF)
        if step != 1:
            r.n_gaps += 1
            continue
        d = t_dev_ms[i] - t_dev_ms[i - 1]
        if d <= 0:
            # 设备时钟倒退/回绕不是抖动，是异常；不参与统计，但要计数可见。
            r.n_gaps += 1
            continue
        deltas.append(d)
    r.n = len(deltas)
    if r.n < 2:
        r.verdict = "连续帧不足，无法核算"
        return r

    r.quantum_ms = float(min(deltas))
    med = _median(deltas)
    devs = sorted(abs(d - med) for d in deltas)
    r.dev_p50_us = devs[len(devs) // 2] * 1000.0
    r.dev_p95_us = devs[min(len(devs) - 1, int(len(devs) * 0.95))] * 1000.0
    r.dev_max_us = devs[-1] * 1000.0
    # 量化步长 1 ms 时，任何偏差都是 1000 µs 的整数倍，无法与 100 µs 阈值比较。
    r.jitter_resolvable = r.quantum_ms * 1000.0 <= JITTER_LIMIT_US
    if not r.jitter_resolvable:
        r.verdict = (f"不可判定：设备时钟量化步长 {r.quantum_ms:g} ms，"
                     f"分辨率不足以核验 ≤{JITTER_LIMIT_US:g} µs")
    elif r.dev_max_us <= JITTER_LIMIT_US:
        r.verdict = f"未见超阈值（最大偏差 {r.dev_max_us:g} µs ≤ {JITTER_LIMIT_US:g} µs）"
    else:
        r.verdict = (f"超阈值：最大偏差 {r.dev_max_us:g} µs > {JITTER_LIMIT_US:g} µs"
                     f"（p95 {r.dev_p95_us:g} µs）")
    return r


# --------------------------------------------------------------------------
# 2. 跨设备对齐
# --------------------------------------------------------------------------
def measure_alignment(t_abs_ms: list[int], device_id: list[int],
                      seq: list[int]) -> AlignResult:
    """跨设备对齐误差：同 seq 序号下两台设备的绝对时间戳差。

    合同 H4 的对齐口径是"同一时刻两台设备的时间戳差"，这里用相同 seq 近似同一
    采样时刻（两台设备若同时启动，seq 相同即同一采样序号）。这不是硬件真值，
    只能反映对时命令 + 设备时钟的合成偏差。
    """
    r = AlignResult()
    if len(device_id) != len(t_abs_ms) or len(seq) != len(device_id):
        r.verdict = "样本长度不一致，无法核算"
        return r
    r.devices = sorted(set(device_id))
    r.synced = any(v > 0 for v in t_abs_ms)
    if len(r.devices) < 2:
        r.verdict = "单设备记录，无法核算跨设备对齐"
        return r
    if not r.synced:
        r.verdict = "未对时（time_abs_ms 全空），无法核算对齐误差"
        return r

    by_dev: dict[int, dict[int, int]] = {}
    for d, s, t in zip(device_id, seq, t_abs_ms):
        if t > 0:
            by_dev.setdefault(d, {})[s] = t
    devs = sorted(by_dev)
    offsets: list[int] = []
    for a, b in zip(devs, devs[1:]):
        common = set(by_dev[a]) & set(by_dev[b])
        for s in common:
            offsets.append(by_dev[a][s] - by_dev[b][s])
    r.n_pairs = len(offsets)
    if not r.n_pairs:
        r.verdict = "两设备没有相同 seq 的帧，无法核算对齐误差"
        return r
    r.offset_p50_ms = float(_median(offsets))
    r.offset_max_abs_ms = float(max(abs(v) for v in offsets))
    # 1 ms 量化下，1 ms 阈值恰好等于量化步长：只能说"未见超阈值"，不能说达标。
    r.align_resolvable = False
    if r.offset_max_abs_ms <= ALIGN_LIMIT_MS:
        r.verdict = (f"未见超阈值：最大 |Δ| {r.offset_max_abs_ms:g} ms ≤ "
                     f"{ALIGN_LIMIT_MS:g} ms；但时间戳量化步长 1 ms 与阈值同量级，"
                     f"不能声称达标")
    else:
        r.verdict = (f"超阈值：最大 |Δ| {r.offset_max_abs_ms:g} ms > "
                     f"{ALIGN_LIMIT_MS:g} ms")
    return r


# --------------------------------------------------------------------------
# 3. 双波长切换频率与谐波（A2）
# --------------------------------------------------------------------------
def measure_switch_rate(t_sample_s: list[float], optical: list[bool],
                        nominal_sps: Optional[float] = None) -> SwitchResult:
    """由真实光学帧的间隔反推**上位机观测到的光学帧率**，并核算谐波/混叠镜像落点。

    optical[i] 为 True 表示第 i 帧是真实光学采样（固件 flags bit0=1，或该帧
    fNIRS 字段有非占位值）。占位帧不参与，否则 1000 SPS 的 EEG 帧会把
    频率算成 1000 Hz。

    **口径边界（不能越界解读）**：合同 A2 的"切换频率"指下位机 LED 在 760/850
    之间的时分复用切换频率。上位机收到的是固件已解复用后的两路波长字段，
    一帧里同时带 760 和 850，所以这里测到的是**光学帧率**（约 100 Hz），
    **不是 LED 切换频率**。LED 切换频率要下位机上报或从 LED 时序实测才能核验。
    因此本函数对 A2 只能给"上位机可观测的口径"，不能给"切换频率是否 >100 Hz"的结论。
    """
    r = SwitchResult()
    idx = [i for i, ok in enumerate(optical) if ok]
    r.n_optical = len(idx)
    if r.n_optical < 3:
        r.verdict = "真实光学帧不足，无法反推光学帧率"
        return r
    gaps = [t_sample_s[idx[i]] - t_sample_s[idx[i - 1]]
            for i in range(1, len(idx))]
    gaps = [g for g in gaps if g > 0]
    if not gaps:
        r.verdict = "光学帧间隔全为 0，无法反推光学帧率"
        return r
    r.interval_ms = _median(gaps) * 1000.0
    span = t_sample_s[idx[-1]] - t_sample_s[idx[0]]
    r.switch_hz = (len(idx) - 1) / span if span > 0 else 0.0
    r.meets_min_hz = r.switch_hz > SWITCH_MIN_HZ
    r.in_band = harmonic_in_eeg_band(r.switch_hz, nominal_sps)
    r.verdict = (
        f"上位机观测光学帧率 {r.switch_hz:.1f} Hz（间隔中位 {r.interval_ms:g} ms）。"
        f"这是固件解复用后的采样率，**不是 A2 的 LED 切换频率**，"
        f"切换频率须下位机上报或从 LED 时序实测")
    return r


def audit_switch_plan(f_switch_hz: float,
                      nominal_sps: Optional[float] = None) -> SwitchResult:
    """A2 频率规划核算：给定下位机 LED 切换频率，检查是否满足合同两条硬约束。

    合同 A2 原文：切换频率 >100 Hz；切换频率及其主谐波不得落入 0~50 Hz EEG 频带
    （含 500 SPS 采样混叠后的镜像频率）。

    这是**规划核算**，输入应由下位机提供（固件配置或实测 LED 时序）。
    上位机不能从解复用后的数据反推切换频率，见 measure_switch_rate 的口径边界。
    """
    r = SwitchResult(switch_hz=float(f_switch_hz))
    if f_switch_hz <= 0:
        r.verdict = "切换频率未提供或非法，无法核算"
        return r
    r.meets_min_hz = f_switch_hz > SWITCH_MIN_HZ
    r.in_band = harmonic_in_eeg_band(f_switch_hz, nominal_sps)
    if not r.meets_min_hz:
        r.verdict = (f"不满足：切换频率 {f_switch_hz:.1f} Hz ≤ {SWITCH_MIN_HZ:g} Hz")
    elif r.in_band:
        hits = "、".join(f"{f:.1f}Hz({why})" for f, why in r.in_band)
        r.verdict = (f"不满足：切换频率 {f_switch_hz:.1f} Hz > {SWITCH_MIN_HZ:g} Hz，"
                     f"但落入 {EEG_BAND_HZ[0]:g}~{EEG_BAND_HZ[1]:g} Hz：{hits}")
    else:
        r.verdict = (f"满足：切换频率 {f_switch_hz:.1f} Hz > {SWITCH_MIN_HZ:g} Hz，"
                     f"1~{MAX_HARMONIC} 次谐波及 "
                     f"{(nominal_sps or ALIAS_SPS):g} SPS 混叠镜像"
                     f"均未落入 {EEG_BAND_HZ[0]:g}~{EEG_BAND_HZ[1]:g} Hz")
    return r


def harmonic_in_eeg_band(f0: float,
                         nominal_sps: Optional[float] = None
                         ) -> list[tuple[float, str]]:
    """列出 f0 的 1~N 次谐波及采样混叠镜像中落入 0~50 Hz 的那些。

    混叠镜像频率 = |k·fs − n·f0| 落在 [0, fs/2]。合同 A2 点名 500 SPS 的镜像，
    所以默认用 ALIAS_SPS；传了 nominal_sps 就用传的值。
    """
    if f0 <= 0:
        return []
    fs = float(nominal_sps) if nominal_sps else ALIAS_SPS
    lo, hi = EEG_BAND_HZ
    out: list[tuple[float, str]] = []
    for n in range(1, MAX_HARMONIC + 1):
        f = n * f0
        if lo <= f <= hi:
            out.append((f, f"{n} 次谐波"))
        if fs > 0:
            # 采样后 n·f0 折叠进 [0, fs/2] 的镜像
            folded = f % fs
            if folded > fs / 2:
                folded = fs - folded
            if lo < folded <= hi and abs(folded - f) > HARMONIC_GUARD_HZ:
                out.append((folded, f"{n} 次谐波经 {fs:g}SPS 混叠"))
    return out


def _median(vals: list) -> float:
    s = sorted(vals)
    n = len(s)
    if not n:
        return 0.0
    mid = n // 2
    return float(s[mid]) if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def format_report(jitter: JitterResult, align: AlignResult,
                  switch: SwitchResult) -> str:
    """现场可读的三项核算结论。"""
    lines = [
        "=== H4/A2 验收核算 ===",
        "",
        "[H4 时间戳抖动 ≤100 µs]",
        f"  连续帧 {jitter.n}，丢帧/异常跳变 {jitter.n_gaps}（已排除）",
        f"  量化步长 {jitter.quantum_ms:g} ms；偏差 p50 {jitter.dev_p50_us:g} µs"
        f" / p95 {jitter.dev_p95_us:g} µs / max {jitter.dev_max_us:g} µs",
        f"  结论：{jitter.verdict}",
        "",
        "[H4 跨设备对齐 ≤1 ms]",
        f"  设备 {align.devices}，配对帧 {align.n_pairs}，已对时 {align.synced}",
        f"  Δ 中位 {align.offset_p50_ms:g} ms，最大 |Δ| {align.offset_max_abs_ms:g} ms",
        f"  结论：{align.verdict}",
        "",
        "[A2 双波长切换 >100 Hz 且谐波不落入 0~50 Hz]",
        f"  真实光学帧 {switch.n_optical}，间隔中位 {switch.interval_ms:g} ms，"
        f"切换频率 {switch.switch_hz:.1f} Hz",
        f"  结论：{switch.verdict}",
    ]
    return "\n".join(lines)

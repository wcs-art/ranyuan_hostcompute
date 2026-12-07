"""2026-12-01 甲方资料给出的 fNIRS 实时算法参考实现（独立、可选、不改默认链）。

来源（唯一事实源）：
  - `261201-EV1确认参数.docx` §2「S1 同步显示」算法清单；
  - `fnirs_760_850_HbO_HbR.docx` §3 公式、§5 参数、§7 状态码、§8 验证样例；
  - `FNIRS_Test/FNIRS_Test/fnirs_mathlib_embedded.c`（甲方给出的 C 参考实现）。

纪律：
  1. 这里的所有数值只在 `ev1/config/fnirs_calibration.json` 的
     `reference_20261201` 段定义一次，源码里不复制系数。
  2. 该段 status 明确是 `reference_debug_values_not_confirmed`：
     资料原文写明这些是「默认调试值」「正式使用前必须替换成经确认的数据」。
     所以本模块**不参与**现有 `derive.py` / UI / CSV 的默认计算，必须显式构造。
  3. 与 C 实现逐步骤对应：暗电流修正 → 基线 → log10 ΔOD → 因果三点中值 →
     因果滑动平均 → 一阶后向差分运动提示 → MBLL(µM)。任何错误返回状态码，
     不静默降级（对应 C 的 fnirs_ml_status_t）。

证据等级：E1（本机用文档给出的自造样例复算，非真机、非临床）。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import config_loader

#: C 库状态码原文（fnirs_mathlib_embedded.h 的 fnirs_ml_status_t / status_text）
OK = "ok"
BASELINE_IN_PROGRESS = "baseline in progress"
ERR_NULL = "null pointer"
ERR_CONFIG = "invalid configuration"
ERR_SIGNAL = "invalid or non-finite signal"
ERR_TIME = "time is not strictly increasing"
ERR_COUNT = "sample count is zero"

MAX_SMOOTH_WINDOW = config_loader.MAX_SMOOTH_WINDOW  # C: FNIRS_ML_MAX_SMOOTH_WINDOW
DET_EPS = 1.0e-12        # C: FNIRS_ML_DET_EPS


@dataclass(frozen=True)
class ReferenceConfig:
    """§5 参数表；数值全部来自配置，不在代码里另写一份。"""

    distance_mm: float
    dpf_760: float
    dpf_850: float
    epsilon_hbo_760: float
    epsilon_hbr_760: float
    epsilon_hbo_850: float
    epsilon_hbr_850: float
    dark_760: float
    dark_850: float
    baseline_samples: int
    smooth_window: int
    motion_threshold_od_per_s: float
    source: str = ""
    status: str = ""


@dataclass(frozen=True)
class ReferenceResult:
    """§2 输出：时间、两路 ΔOD、两路导数、ΔHbO/ΔHbR(µM)、质量位。"""

    time_s: float
    delta_od_760: float
    delta_od_850: float
    derivative_od_760_per_s: float
    derivative_od_850_per_s: float
    hbo_uM: float
    hbr_uM: float
    motion_suspected: bool
    valid: bool
    status: str


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _positive(value) -> bool:
    return _finite(value) and float(value) > 0.0


def load_reference_config() -> ReferenceConfig:
    """从唯一配置入口读 2026-12-01 参考参数；缺段/非法值显式报错。"""
    cfg = config_loader.load_fnirs_calibration()
    section = cfg.get("reference_20261201")
    if not isinstance(section, dict):
        raise ValueError(
            "光学配置缺 reference_20261201 段：2026-12-01 甲方 C 参考实现参数未入库"
        )
    need = (
        "distance_mm", "dpf_760", "dpf_850",
        "epsilon_hbo_760", "epsilon_hbr_760",
        "epsilon_hbo_850", "epsilon_hbr_850",
        "dark_760", "dark_850", "baseline_samples",
        "smooth_window", "motion_threshold_od_per_s",
    )
    missing = [k for k in need if k not in section]
    if missing:
        raise ValueError(f"reference_20261201 缺字段: {missing}")
    out = ReferenceConfig(
        distance_mm=float(section["distance_mm"]),
        dpf_760=float(section["dpf_760"]),
        dpf_850=float(section["dpf_850"]),
        epsilon_hbo_760=float(section["epsilon_hbo_760"]),
        epsilon_hbr_760=float(section["epsilon_hbr_760"]),
        epsilon_hbo_850=float(section["epsilon_hbo_850"]),
        epsilon_hbr_850=float(section["epsilon_hbr_850"]),
        dark_760=float(section["dark_760"]),
        dark_850=float(section["dark_850"]),
        baseline_samples=int(section["baseline_samples"]),
        smooth_window=int(section["smooth_window"]),
        motion_threshold_od_per_s=float(section["motion_threshold_od_per_s"]),
        source=str(section.get("source", "")),
        status=str(section.get("status", "")),
    )
    check = validate_config(out)
    if check != OK:
        raise ValueError(f"reference_20261201 配置非法: {check}")
    return out


def validate_config(cfg: Optional[ReferenceConfig]) -> str:
    """对应 C 的 config_is_valid()：配置错必须可见，不回退调试值。"""
    if cfg is None:
        return ERR_NULL
    positive = (
        cfg.distance_mm, cfg.dpf_760, cfg.dpf_850,
        cfg.epsilon_hbo_760, cfg.epsilon_hbr_760,
        cfg.epsilon_hbo_850, cfg.epsilon_hbr_850,
    )
    if not all(_positive(v) for v in positive):
        return ERR_CONFIG
    if not all(_finite(v) for v in (cfg.dark_760, cfg.dark_850,
                                    cfg.motion_threshold_od_per_s)):
        return ERR_CONFIG
    if cfg.baseline_samples <= 0 or cfg.smooth_window <= 0:
        return ERR_CONFIG
    if cfg.smooth_window > MAX_SMOOTH_WINDOW or cfg.smooth_window % 2 == 0:
        return ERR_CONFIG
    if cfg.motion_threshold_od_per_s < 0.0:
        return ERR_CONFIG
    det = _determinant(cfg)
    if not (_finite(det) and abs(det) > DET_EPS):
        return ERR_CONFIG
    return OK


def _determinant(cfg: ReferenceConfig) -> float:
    """C: A·D - B·C，L 用 cm（distance_mm × 0.1）。"""
    length_cm = cfg.distance_mm * 0.1
    a = cfg.epsilon_hbo_760 * length_cm * cfg.dpf_760
    b = cfg.epsilon_hbr_760 * length_cm * cfg.dpf_760
    c = cfg.epsilon_hbo_850 * length_cm * cfg.dpf_850
    d = cfg.epsilon_hbr_850 * length_cm * cfg.dpf_850
    return a * d - b * c


def _median3(a: float, b: float, c: float) -> float:
    """C 的 median3：三次比较，不分配内存。"""
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        b = a
    return b


def _invalid_result(time_s: float, status: str) -> ReferenceResult:
    """失败也返回完整结构；valid=False 让调用方不会把错误当数据画出来。"""
    return ReferenceResult(
        time_s=time_s, delta_od_760=math.nan, delta_od_850=math.nan,
        derivative_od_760_per_s=0.0, derivative_od_850_per_s=0.0,
        hbo_uM=math.nan, hbr_uM=math.nan,
        motion_suspected=False, valid=False, status=status,
    )


class FnirsReference:
    """一对同步 760/850 样本的流式处理器；每个源-探对建一个实例。"""

    def __init__(self, cfg: Optional[ReferenceConfig] = None):
        self.cfg = cfg if cfg is not None else load_reference_config()
        status = validate_config(self.cfg)
        if status != OK:
            raise ValueError(f"参考算法配置非法: {status}")
        self.reset()

    def reset(self) -> None:
        """重连/增益切换后必须调用：基线失效，全部历史清零。"""
        self._baseline_count = 0
        self._baseline_sum_760 = 0.0
        self._baseline_sum_850 = 0.0
        self._baseline_760 = 0.0
        self._baseline_850 = 0.0
        self._baseline_ready = False
        self._median_760: list[float] = []
        self._median_850: list[float] = []
        self._smooth_760: list[float] = []
        self._smooth_850: list[float] = []
        self._previous_input_time: Optional[float] = None
        self._previous_filtered_time: Optional[float] = None
        self._previous_filtered_760 = 0.0
        self._previous_filtered_850 = 0.0

    @property
    def baseline_ready(self) -> bool:
        return self._baseline_ready

    def process_sample(self, time_s: float, signal_760: float,
                       signal_850: float) -> ReferenceResult:
        """处理一对同步样本，返回 §2 的输出结构。

        严格按 C 的顺序：时间检查 → 暗修正 → 基线 → log10 OD → 中值 →
        滑动平均 → 导数/运动 → MBLL。任一步失败都返回对应状态码，不静默跳过。
        """
        if not (_finite(time_s) and _finite(signal_760) and _finite(signal_850)):
            return _invalid_result(time_s, ERR_SIGNAL)
        t = float(time_s)
        if self._previous_input_time is not None and t <= self._previous_input_time:
            return _invalid_result(t, ERR_TIME)
        self._previous_input_time = t

        # §3.1 暗电流修正：修正后必须 > 0 才能取对数
        i760 = float(signal_760) - self.cfg.dark_760
        i850 = float(signal_850) - self.cfg.dark_850
        if i760 <= 0.0 or i850 <= 0.0:
            return _invalid_result(t, ERR_SIGNAL)

        # §3.2 基线：前 N 个有效点累加，结束前不输出 HbO/HbR
        if not self._baseline_ready:
            self._baseline_sum_760 += i760
            self._baseline_sum_850 += i850
            self._baseline_count += 1
            if self._baseline_count >= self.cfg.baseline_samples:
                self._baseline_760 = self._baseline_sum_760 / self._baseline_count
                self._baseline_850 = self._baseline_sum_850 / self._baseline_count
                self._baseline_ready = True
            return _invalid_result(t, BASELINE_IN_PROGRESS)

        # §3.3 ΔOD = log10(I0/I)：注意是 log10，不是自然对数
        od760 = -math.log10(i760 / self._baseline_760)
        od850 = -math.log10(i850 / self._baseline_850)
        if not (_finite(od760) and _finite(od850)):
            return _invalid_result(t, ERR_SIGNAL)

        # §3.4 因果三点中值（不足 3 点时直接用当前值）
        self._median_760.append(od760)
        self._median_850.append(od850)
        if len(self._median_760) > 3:
            self._median_760.pop(0)
            self._median_850.pop(0)
        if len(self._median_760) == 3:
            f760 = _median3(*self._median_760)
            f850 = _median3(*self._median_850)
        else:
            f760, f850 = od760, od850

        # §3.4 因果滑动平均：固定环形缓冲 + 滚动和，O(1)/点
        window = self.cfg.smooth_window
        self._smooth_760.append(f760)
        self._smooth_850.append(f850)
        if len(self._smooth_760) > window:
            self._smooth_760.pop(0)
            self._smooth_850.pop(0)
        d_od760 = sum(self._smooth_760) / len(self._smooth_760)
        d_od850 = sum(self._smooth_850) / len(self._smooth_850)

        # §3.5 一阶后向差分，第一个滤波结果没有前一点 → 导数为 0
        deriv760 = 0.0
        deriv850 = 0.0
        motion = False
        if self._previous_filtered_time is not None:
            dt = t - self._previous_filtered_time
            deriv760 = (d_od760 - self._previous_filtered_760) / dt
            deriv850 = (d_od850 - self._previous_filtered_850) / dt
            threshold = self.cfg.motion_threshold_od_per_s
            if threshold > 0.0 and (abs(deriv760) > threshold
                                    or abs(deriv850) > threshold):
                motion = True
        self._previous_filtered_time = t
        self._previous_filtered_760 = d_od760
        self._previous_filtered_850 = d_od850

        # §3.6 MBLL：Cramer 解 2×2，先得 mM 再 ×1000 转 µM
        length_cm = self.cfg.distance_mm * 0.1
        a = self.cfg.epsilon_hbo_760 * length_cm * self.cfg.dpf_760
        b = self.cfg.epsilon_hbr_760 * length_cm * self.cfg.dpf_760
        c = self.cfg.epsilon_hbo_850 * length_cm * self.cfg.dpf_850
        d = self.cfg.epsilon_hbr_850 * length_cm * self.cfg.dpf_850
        det = a * d - b * c
        if not (_finite(det) and abs(det) > DET_EPS):
            return _invalid_result(t, ERR_CONFIG)
        hbo = 1000.0 * (d_od760 * d - b * d_od850) / det
        hbr = 1000.0 * (a * d_od850 - d_od760 * c) / det
        if not (_finite(hbo) and _finite(hbr)):
            return _invalid_result(t, ERR_SIGNAL)

        return ReferenceResult(
            time_s=t, delta_od_760=d_od760, delta_od_850=d_od850,
            derivative_od_760_per_s=deriv760, derivative_od_850_per_s=deriv850,
            hbo_uM=hbo, hbr_uM=hbr, motion_suspected=motion,
            valid=True, status=OK,
        )


def config_file_hint() -> Path:
    """给界面/文档显示配置路径用，避免在别处复制相对路径字符串。"""
    return config_loader.CALIBRATION_FILE

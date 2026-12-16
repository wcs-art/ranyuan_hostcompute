"""质量评估：EEG 接触状态、fNIRS 暗噪声基线与饱和、坏道标记。"""
from __future__ import annotations
from typing import Optional, Union

from dataclasses import dataclass

import numpy as np

IMPEDANCE_BAD_KOHM = 50.0   # 接触阻抗>50kΩ判坏道(待2.1.3确认)
SAT_LUX = 60000.0           # fNIRS光强饱和上限(待甲方确认)
DARK_LUX = 50.0             # 暗噪声基线下限(待甲方确认)
DARK_SIGMA_K = 3.0          # 暗判据 μ_dark + k·σ_dark 的 k(文档未给, 待定标)

#: ADS1299 24bit 补码的满量程码值绝对值(0x800000 = 负满量程)。
#: 现场 2026-12-08：EEG1 恒为 ADC 0x800000(折算后约 -187.5µV)，
#: 旧判据只看 RMS>1.0，这种"恒定满量程"反而被判成"好"。
ADC_FULL_SCALE_CODE = 1 << 23
#: 判定饱和的余量：码值达到满量程的 99.9% 就算顶格。
#: 不取 100%，因为折算回 µV 再比会引入浮点误差，正好等于满量程时可能漏判。
RAIL_FRACTION = 0.999


def eeg_contact(eeg_uv: np.ndarray, impedance_kohm: Optional[np.ndarray] = None,
                uv_per_lsb: Optional[float] = None) -> list[str]:
    """返回每导联状态: 好 / 接触差 / 坏道 / 饱和。

    uv_per_lsb 给定时才判饱和：把满量程码值折算成 µV 与实测峰值比。
    不给(文本链路、单位未定)就不判 —— 那条链路的值域和 µV 差上千倍，
    拿满量程阈值去套会全判成饱和。
    """
    out = []
    for i, v in enumerate(np.atleast_2d(eeg_uv)):
        if impedance_kohm is not None and impedance_kohm[i] > IMPEDANCE_BAD_KOHM:
            out.append("坏道"); continue
        a = np.asarray(v, dtype=float).reshape(-1)
        a = a[np.isfinite(a)]          # 丢包缺口补的是 NaN，不能算进峰值/RMS
        if a.size == 0:
            out.append("接触差"); continue
        if uv_per_lsb is not None and uv_per_lsb > 0:
            rail_uv = ADC_FULL_SCALE_CODE * float(uv_per_lsb) * RAIL_FRACTION
            if float(np.max(np.abs(a))) >= rail_uv:
                out.append("饱和"); continue
        rms = float(np.sqrt(np.mean(a**2)))
        out.append("好" if rms > 1.0 else "接触差")
    return out

def eeg_signal_grades(eeg_uv: np.ndarray, min_samples: int,
                      uv_per_lsb: Optional[float] = None) -> list[str]:
    """实时 EEG 波形分级。去除直流后检查平线、削顶和突发跳变。"""
    grades = []
    for row in np.atleast_2d(eeg_uv):
        present = np.isfinite(row)
        samples = row[present]
        if samples.size < min_samples:
            grades.append("中")
            continue
        resolution = uv_per_lsb or 0.0
        if np.ptp(samples) <= resolution:
            grades.append("差")
            continue
        clipped = (np.mean(np.abs(samples) >= ADC_FULL_SCALE_CODE * resolution * RAIL_FRACTION)
                   if resolution > 0 else 0.0)
        if clipped >= 0.01:
            grades.append("差")
            continue
        # 分位范围不受直流偏置影响；用它区分孤立尖峰与持续波动。
        low, high = np.percentile(samples, [5, 95])
        span = max(high - low, resolution)
        spike = np.ptp(samples) > 10 * span
        grades.append("中" if clipped or spike or np.mean(present) < 0.9 else "好")
    return grades


def fnirs_flags(lux: np.ndarray) -> list[str]:
    """每 fNIRS 通道状态: 正常 / 饱和 / 暗噪声 / 异常。

    判据为什么用 max 而不是 mean: 饱和是"某个时刻顶到上限", 一旦发生该帧就是废的。
    取窗内均值会把"30 帧饱和 + 20 帧正常"平均回正常区间, 恰好把要找的问题抹掉。
    暗噪声则相反 —— 它是一条持续的低基线, 用中位数比均值稳(不怕个别尖峰)。
    """
    out = []
    for v in np.atleast_2d(lux):
        a = np.asarray(v, dtype=float).reshape(-1)
        if a.size == 0 or not np.all(np.isfinite(a)):
            out.append("异常")
            continue
        if float(np.max(a)) >= SAT_LUX:
            out.append("饱和")
        elif float(np.median(a)) <= DARK_LUX:
            out.append("暗噪声")
        else:
            out.append("正常")
    return out


def fnirs_levels(lux: np.ndarray) -> list[tuple[float, float, float]]:
    """每通道 (最小, 中位, 最大) 光强, 供界面显示暗噪声基线/饱和余量。"""
    out = []
    for v in np.atleast_2d(lux):
        a = np.asarray(v, dtype=float).reshape(-1)
        if a.size == 0:
            out.append((float("nan"),) * 3)
        else:
            out.append((float(np.min(a)), float(np.median(a)), float(np.max(a))))
    return out


# --------------------------------------------------------------------------
# 文档 §1.4 / §1.5: 暗场统计与采集端质控门控
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DarkReference:
    """暗场参考统计值。sigma 用 N-1 分母(样本标准差), 与文档公式一致。"""

    mu: float
    sigma: float
    n: int


def dark_reference(dark_samples, min_samples: int = 2) -> DarkReference:
    """按文档公式从暗场采集样本算 (μ_dark, σ_dark)。

    非有限值剔除后计数; 样本数 < min_samples 时 sigma=NaN, 调用方据此
    停用暗判据而不是拿一个假的小标准差把所有通道判成异常。
    """
    a = np.asarray(dark_samples, dtype=float).reshape(-1)
    a = a[np.isfinite(a)]
    n = int(a.size)
    if n == 0:
        return DarkReference(float("nan"), float("nan"), 0)
    mu = float(a.mean())
    sigma = float(a.std(ddof=1)) if n >= min_samples else float("nan")
    return DarkReference(mu, sigma, n)


def fnirs_flags_by_dark(lux, ref: DarkReference,
                        sat_lux: float = SAT_LUX,
                        k: float = DARK_SIGMA_K) -> list[str]:
    """基于暗场参考的逐通道状态: 正常 / 饱和 / 暗噪声 / 异常。

    饱和仍用 max(任一时刻顶到上限即废帧); 暗噪声用窗内中位数与
    μ_dark + k·σ_dark 比较。sigma 非有限(样本不足)时不做暗判据 ——
    宁可漏报, 也不拿没有统计意义的值误杀正常通道。
    """
    threshold = (ref.mu + k * ref.sigma) if np.isfinite(ref.sigma) else None
    out: list[str] = []
    for v in np.atleast_2d(lux):
        a = np.asarray(v, dtype=float).reshape(-1)
        if a.size == 0 or not np.all(np.isfinite(a)):
            out.append("异常")
        elif float(np.max(a)) >= sat_lux:
            out.append("饱和")
        elif threshold is not None and float(np.median(a)) <= threshold:
            out.append("暗噪声")
        else:
            out.append("正常")
    return out


def mask_from_flags(flags) -> np.ndarray:
    """只让"正常"通道进入 MBLL; 其余按文档 §1.5 不做处理。"""
    return np.array([f == "正常" for f in flags], dtype=bool)


# --------------------------------------------------------------------------
# 未定标时的 fNIRS 通道质量：只用与单位无关的判据
# --------------------------------------------------------------------------
#
# fnirs_flags() 的 50/60000 是 lux(光功率密度)口径，来自文档 §5。未定标时
# 送进来的是 ADC 码(现场约 1000)，落在 50~60000 区间是必然结果，套 lux 阈值
# 会把十路全判"正常"—— 等于没有判别力，现场看不出哪一路真有问题。
# 所以未定标时改用下面这套判据，它不依赖 lux_per_lsb，也不声称光强合规。


def fnirs_flags_raw(raw, sat_code: float = 65535.0) -> list[str]:
    """未定标时按 ADC 码判每通道质量: 正常 / 暗噪声 / 饱和 / 异常 / 无数据。

    判据只用与标定无关的量：
      无数据 —— 空窗口(这一路没有可判样本)
      异常   —— 含 NaN/Inf(坏数据，不是"没送")
      暗噪声 —— 中位数 <= 0，物理上不可能有光；固件全零占位帧也落在这里
      饱和   —— 中位数 >= sat_code。默认取 16bit 满量程 65535，是码值口径
                的占位上限；甲方给出真实 ADC 位宽/满量程后应替换此默认值。
      正常   —— 其余

    仍用中位数而非均值：暗基线是持续低电平，均值会被个别尖峰拉回正常区。
    """
    out: list[str] = []
    for v in np.atleast_2d(raw):
        a = np.asarray(v, dtype=float).reshape(-1)
        if a.size == 0:
            out.append("无数据")
            continue
        finite = a[np.isfinite(a)]
        if finite.size != a.size:
            out.append("异常")
            continue
        med = float(np.median(a))
        if med <= 0.0:
            out.append("暗噪声")
        elif sat_code > 0 and med >= sat_code:
            out.append("饱和")
        else:
            out.append("正常")
    return out


def fnirs_raw_levels(raw) -> list[tuple[float, float, float, float]]:
    """每通道 (最小, 中位, 最大, 峰峰值/中位) 原始码可观测量。

    质量判"正常"不等于信号好用，把这些数一起摆出来，现场能自己判断
    这一路是不是"有光但没变化"。相对峰峰值无量纲，未定标也能比较通道间
    谁在动、谁是死线。
    """
    out: list[tuple[float, float, float, float]] = []
    for v in np.atleast_2d(raw):
        a = np.asarray(v, dtype=float).reshape(-1)
        a = a[np.isfinite(a)]
        if a.size == 0:
            out.append((float("nan"),) * 4)
            continue
        med = float(np.median(a))
        p2p = float(a.max() - a.min())
        rel = p2p / abs(med) if med else float("nan")
        out.append((float(a.min()), med, float(a.max()), rel))
    return out


# --------------------------------------------------------------------------
# 三档评级：好 / 中 / 差 —— 现场要的是能一眼看的结论
# --------------------------------------------------------------------------
#
# 细状态(正常/暗噪声/饱和/异常)是给排障用的，不是给现场操作员看的。
# 这里压成三档，判据仍只用与标定无关的量，未定标也有判别力。
#
# 阈值是经验值，不是甲方验收口径（2026-12-11 按现场反馈放宽）：
#   现场十路相对峰峰常见 0.7%~38.5%；旧阈值 0.5%/20% 把七路判成"中"，
#   操作员无法分辨哪路真有问题。改成"好是默认档、三级递进"：
#     < LOW       -> 几乎不动(死线)，判"中"
#     LOW..HIGH   -> 正常起伏(含真机 38.5%)，判"好"
#     HIGH..BAD   -> 跳得偏大(有点差/运动伪迹)，判"中"
#     > BAD       -> 跳得离谱(接触不良/光路松动)，判"差"
#     无数据/NaN/非正/饱和 -> 直接"差"
# 甲方给出定标与验收阈值后，这几个常量按定标值替换。

GRADE_LOW_REL = 0.002       # 0.2% 相对峰峰，低于视为"几乎不动"
GRADE_HIGH_REL = 0.50       # 50% 相对峰峰，高于视为"偏大"
GRADE_BAD_REL = 2.00        # 200% 相对峰峰，高于视为"离谱"-> 差
# 相对本次采集开始的亮场读数，用于识别遮挡和光路衰减。
FNIRS_WARN_LIGHT_FRACTION = 0.70
FNIRS_BAD_LIGHT_FRACTION = 0.30
SAT_CODE_DEFAULT = 65535.0  # 16bit 满量程占位（待甲方给真实 ADC 位宽）

#: 细状态 -> 三档。已定标走 lux 口径时用这张表折算。
GRADE_MAP = {"正常": "好", "饱和": "差", "暗噪声": "差", "异常": "差",
             "无数据": "差", "--": "差", "未标定": "中"}


def fnirs_grade_from_flags(flags) -> list[str]:
    """把细状态(正常/饱和/暗噪声/异常)折算成 好/中/差。"""
    return [GRADE_MAP.get(str(f), "中") for f in flags]


def fnirs_grade_raw(raw, sat_code: float = SAT_CODE_DEFAULT) -> list[str]:
    """未定标时直接按 ADC 码给每通道三档评级: 好 / 中 / 差。

    "差"是不可用(没数据、坏值、无光、饱和、跳得离谱>200%)，不看曲线也知道不能信；
    "中"是"有光但波形可疑"(几乎不动或跳得偏大)，需要人看一眼探头；
    其余"好"(默认档，正常起伏不降级)。
    """
    out: list[str] = []
    for v in np.atleast_2d(raw):
        a = np.asarray(v, dtype=float).reshape(-1)
        if a.size == 0:
            out.append("差")
            continue
        if not np.all(np.isfinite(a)):
            out.append("差")          # NaN/Inf：坏数据，不是"没送"
            continue
        med = float(np.median(a))
        if med <= 0.0:
            out.append("差")          # 全零/非正：没有有效光强
            continue
        if sat_code > 0 and med >= sat_code:
            out.append("差")          # 顶满量程
            continue
        p2p = float(a.max() - a.min())
        if p2p <= 0.0:
            out.append("中")          # 一点变化都没有，可疑的死线
            continue
        rel = p2p / abs(med)
        if rel > GRADE_BAD_REL:
            out.append("差")          # 跳得离谱，不能当真实信号
        elif rel < GRADE_LOW_REL or rel > GRADE_HIGH_REL:
            out.append("中")          # 几乎不动 / 跳得偏大
        else:
            out.append("好")
    return out


def fnirs_grade_against_reference(samples: np.ndarray, reference: np.ndarray) -> str:
    """双波长 ADC 窗，取较差一档。首次可用的中值作为该会话的参考。"""
    if len(samples) < 8:
        return "中"
    grades = fnirs_grade_raw(samples.T, sat_code=0)
    if "差" in grades:
        return "差"
    med = np.median(samples, axis=0)
    if not np.isfinite(reference).all():
        reference[:] = med
    light = float(np.min(med / reference))
    if light <= FNIRS_BAD_LIGHT_FRACTION:
        return "差"
    if light <= FNIRS_WARN_LIGHT_FRACTION or "中" in grades:
        return "中"
    return "好"

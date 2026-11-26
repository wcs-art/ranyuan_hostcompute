"""光强 → OD → ΔHbO/ΔHbR 数值链（修正 Beer-Lambert 定律）。"""
from __future__ import annotations
from typing import Optional, Union

from dataclasses import dataclass

import numpy as np

import config_loader  # 唯一的光学配置入口, 不允许在代码里再写一份系数

_CFG = config_loader.load_fnirs_calibration()
_OPT = _CFG["optical"]
_MB = _CFG["mbll"]
# 未标定时 lux_per_lsb 只能是显示占位；绝不能据此把 raw 当 lux 写进 CSV。
_LUX_DEFAULT = float(_OPT["lux_per_lsb"] if _OPT["lux_per_lsb"] is not None
                     else _OPT["display_placeholder"])

# --------------------------------------------------------------------------
# 系数表: 一个对象装全部可注入参数
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FnirsOpticalParams:
    """fNIRS 光学/定标系数。数值来自 ev1/config/fnirs_calibration.json。

    本类只负责承载与注入；配置缺失/格式错由 config_loader 显式报错，
    不在这里静默回退到占位值。
    """

    # ---- 定标: 原始码值 -> 光强 ----
    # 未标定时 lux_per_lsb 是 display_placeholder，仅供界面把 raw 显示出来；
    # 是否可写 CSV 由 optical_calibrated 独立决定，不看系数是否等于 1.0。
    lux_per_lsb: float = _LUX_DEFAULT

    # ---- 消光系数 ε / 1/(mM·cm) ----
    # 来源与状态见 config/fnirs_calibration.json：VR002 无数值表，
    # 当前为 Prahl 文献值，状态 pending_partner_confirmation。
    e_hbo_760: float = float(_MB["e_hbo_760"])
    e_hbr_760: float = float(_MB["e_hbr_760"])
    e_hbo_850: float = float(_MB["e_hbo_850"])
    e_hbr_850: float = float(_MB["e_hbr_850"])

    # ---- 微分路径因子 DPF / 无量纲 ----
    # 来源与状态同上：文档只给了 760nm 示例，850nm 仍是待甲方确认的文献值。
    dpf_760: float = float(_MB["dpf_760"])
    dpf_850: float = float(_MB["dpf_850"])

    # ---- 源检距 L / cm ----
    src_det_cm: float = float(_MB["src_det_cm"])

    # ---- 数值参数(非物理系数) ----
    # 值 1e-9 / 单位 lux / 来源: 数值下限, 防 log(0) 得 -inf
    od_eps: float = 1e-9
    # 值 1e-12 / 无量纲 / 来源: 数值判据, |det| <= det_eps·max|ε|^2 判为奇异
    det_eps: float = 1e-12
    # 值 1e-12 / mM / 来源: 数值判据, |ΔHbT| <= hbt_eps 时变化量占比无意义 -> NaN
    hbt_eps: float = 1e-12

    # ---- 标定状态门控 ----
    # 与 lux_per_lsb 分离：不能用系数值判断标定。False 时 CSV intensity 必须留空。
    optical_calibrated: bool = bool(_OPT["calibrated"])


def _build_params(cfg: dict) -> FnirsOpticalParams:
    """从配置显式构造；不能依赖 dataclass 类默认值（那会让界面改了不生效）。"""
    opt, mb = cfg["optical"], cfg["mbll"]
    return FnirsOpticalParams(
        lux_per_lsb=float(opt["lux_per_lsb"] if opt.get("lux_per_lsb") is not None
                          else opt["display_placeholder"]),
        e_hbo_760=float(mb["e_hbo_760"]), e_hbr_760=float(mb["e_hbr_760"]),
        e_hbo_850=float(mb["e_hbo_850"]), e_hbr_850=float(mb["e_hbr_850"]),
        dpf_760=float(mb["dpf_760"]), dpf_850=float(mb["dpf_850"]),
        src_det_cm=float(mb["src_det_cm"]),
        optical_calibrated=bool(opt["calibrated"]),
    )


_DEFAULT_PARAMS = _build_params(_CFG)


def default_params() -> FnirsOpticalParams:
    """全仓默认系数(不可变)。调用方需要别的取值请用 dataclasses.replace 派生。"""
    return _DEFAULT_PARAMS


def reload_params() -> FnirsOpticalParams:
    """界面保存系数后调用：重读 JSON 并替换进程内默认参数，不重启也生效。"""
    global _CFG, _OPT, _MB, _LUX_DEFAULT, _DEFAULT_PARAMS
    _CFG = config_loader.load_fnirs_calibration()
    _OPT = _CFG["optical"]
    _MB = _CFG["mbll"]
    _LUX_DEFAULT = float(_OPT["lux_per_lsb"] if _OPT["lux_per_lsb"] is not None
                         else _OPT["display_placeholder"])
    _DEFAULT_PARAMS = _build_params(_CFG)
    return _DEFAULT_PARAMS


def optical_calibration_status(params: Optional[FnirsOpticalParams] = None) -> dict:
    """对外只暴露已确认的系数；未标定时 lux_per_lsb 返回 None。"""
    p = _p(params)
    return {
        "calibrated": bool(p.optical_calibrated),
        "lux_per_lsb": float(p.lux_per_lsb) if p.optical_calibrated else None,
        "config_status": _OPT["status"],
    }


def _p(params: Optional[FnirsOpticalParams]) -> FnirsOpticalParams:
    return _DEFAULT_PARAMS if params is None else params


# --------------------------------------------------------------------------
# 光强
# --------------------------------------------------------------------------


def raw_to_lux(raw: np.ndarray, params: Optional[FnirsOpticalParams] = None) -> np.ndarray:
    """原始码值 -> 光强 lux。形状不变, 逐元素乘定标系数(单位 lux/LSB)。"""
    return np.asarray(raw, dtype=float) * _p(params).lux_per_lsb


# --------------------------------------------------------------------------
# OD 与基线(基线来源由参数给, 不写死窗长)
# --------------------------------------------------------------------------


def leading_mean_baseline(lux: np.ndarray, n_samples: int) -> np.ndarray:
    """基线 I0 = 沿最后一维前 n_samples 点均值, 结果保留该维长度 1 以便广播。

    n_samples 由调用方给(例如 10Hz 下 5 s -> 50 点); 超过长度时取全长。
    """
    if n_samples <= 0:
        raise ValueError("baseline window must be > 0 samples")
    a = np.asarray(lux, dtype=float)
    n = min(int(n_samples), a.shape[-1])
    return a[..., :n].mean(axis=-1, keepdims=True)


def od_delta(
    lux: np.ndarray,
    baseline: np.ndarray,
    params: Optional[FnirsOpticalParams] = None,
) -> np.ndarray:
    """ΔOD = -ln(I/I0), 无量纲。baseline 可传外部暗帧/参考帧, 也可用 leading_mean_baseline。

    分母分子都夹到 od_eps 以上, 保证 0 光强时返回有限值而非 -inf。
    """
    e = _p(params).od_eps
    i = np.asarray(lux, dtype=float)
    b = np.asarray(baseline, dtype=float)
    return -np.log(np.maximum(i, e) / np.maximum(b, e))


# --------------------------------------------------------------------------
# MBLL: 解 2x2 线性方程组, 奇异返回 NaN 并计数
# --------------------------------------------------------------------------


def extinction_matrix(params: Optional[FnirsOpticalParams] = None) -> np.ndarray:
    """2x2 消光矩阵, 行=(760, 850), 列=(HbO, HbR), 单位 1/(mM·cm)。"""
    p = _p(params)
    return np.array(
        [[p.e_hbo_760, p.e_hbr_760], [p.e_hbo_850, p.e_hbr_850]], dtype=float
    )


def differential_path_cm(params: Optional[FnirsOpticalParams] = None) -> np.ndarray:
    """[DPF_760·L, DPF_850·L], 单位 cm。"""
    p = _p(params)
    return np.array([p.dpf_760 * p.src_det_cm, p.dpf_850 * p.src_det_cm], dtype=float)


@dataclass(frozen=True)
class MbllResult:
    """MBLL 批量结果。hbo/hbr 单位 mM。

    n_singular = 矩阵/数值不可解元素数; n_masked = 质控判为异常、按文档
    "异常通道不做处理"被排除的元素数。两者分开计, 不能把主动排除混进故障计数。
    """

    hbo_mM: np.ndarray
    hbr_mM: np.ndarray
    n_singular: int
    n_total: int
    n_masked: int = 0


def _valid_mask(valid: Optional[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    """把外部给的通道有效位广播成 OD 形状; 不传则全有效。"""
    if valid is None:
        return np.ones(shape, dtype=bool)
    m = np.asarray(valid, dtype=bool)
    try:
        return np.broadcast_to(m, shape)
    except ValueError as exc:
        raise ValueError(
            f"valid shape {m.shape} 不能广播到 OD shape {shape}"
        ) from exc


def mbll_batch(
    od760: np.ndarray,
    od850: np.ndarray,
    params: Optional[FnirsOpticalParams] = None,
    valid: Optional[np.ndarray] = None,
) -> MbllResult:
    """批量 MBLL。od760/od850 同形(任一维之前可广播), 返回同形 ΔHbO/ΔHbR [mM]。

    valid=False 的位置直接输出 NaN(不参与浓度反解), 计入 n_masked 而非 n_singular。
    矩阵奇异(两波长消光行线性相关)或元素不可解时, 该位置为 NaN 并计入
    n_singular, 绝不抛异常 —— 现场一路坏道不能让整条链崩。

    文档《fNIRS和血氧计算20261012---VR002》§1.5: 异常通道不做处理。
    """
    p = _p(params)
    b760, b850 = np.broadcast_arrays(
        np.asarray(od760, dtype=float), np.asarray(od850, dtype=float)
    )
    shape = b760.shape
    n_total = int(b760.size)
    ok = _valid_mask(valid, shape)
    masked = ~ok
    n_masked = int(np.count_nonzero(masked))

    E = extinction_matrix(p)
    dp = differential_path_cm(p)
    det = float(E[0, 0] * E[1, 1] - E[0, 1] * E[1, 0])
    scale = float(np.max(np.abs(E))) ** 2

    if not abs(det) > p.det_eps * scale:
        nan = np.full(shape, np.nan)
        return MbllResult(nan, nan.copy(), n_total - n_masked, n_total, n_masked)

    with np.errstate(invalid="ignore", divide="ignore"):
        b0 = b760 / dp[0]
        b1 = b850 / dp[1]
        hbo = (E[1, 1] * b0 - E[0, 1] * b1) / det
        hbr = (-E[1, 0] * b0 + E[0, 0] * b1) / det

    singular = ~(np.isfinite(hbo) & np.isfinite(hbr))
    bad = singular | masked                 # 被排除的位不再重复算作奇异
    n_singular = int(np.count_nonzero(singular & ok))
    if np.any(bad):
        hbo = np.where(bad, np.nan, hbo)
        hbr = np.where(bad, np.nan, hbr)
    return MbllResult(hbo, hbr, n_singular, n_total, n_masked)


def mbll(
    od760: float, od850: float, params: Optional[FnirsOpticalParams] = None
) -> tuple[float, float]:
    """单通道双波长 -> (ΔHbO, ΔHbR) mM。奇异时返回 (nan, nan), 不抛异常。"""
    r = mbll_batch(od760, od850, params)
    return float(r.hbo_mM), float(r.hbr_mM)


# --------------------------------------------------------------------------
# 文档 §1.3 输出指标: ΔHbT 与变化量氧合占比
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HbMetrics:
    """hbt_mM = ΔHbO+ΔHbR; sto2_delta = ΔHbO/(ΔHbO+ΔHbR)。

    sto2_delta 是**变化量的氧合占比**, 不是绝对组织血氧饱和度。
    文档 §1.3 用的是 Δ 量之比; 绝对 StO₂ 还需要基线浓度与散射绝对定标,
    本项目尚无这两项, 因此不能把该列标成 StO₂ 绝对值交付。
    """

    hbt_mM: np.ndarray
    sto2_delta: np.ndarray


def hb_metrics(
    hbo_mM: np.ndarray,
    hbr_mM: np.ndarray,
    params: Optional[FnirsOpticalParams] = None,
) -> HbMetrics:
    """按文档公式逐元素算 ΔHbT 与变化量占比。|ΔHbT|<=hbt_eps 时占比为 NaN。"""
    p = _p(params)
    hbo, hbr = np.broadcast_arrays(
        np.asarray(hbo_mM, dtype=float), np.asarray(hbr_mM, dtype=float)
    )
    hbt = hbo + hbr
    with np.errstate(invalid="ignore", divide="ignore"):
        sto2 = np.where(np.abs(hbt) > p.hbt_eps, hbo / hbt, np.nan)
    return HbMetrics(hbt, sto2)

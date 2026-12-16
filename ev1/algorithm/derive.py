"""光强 → OD → ΔHbO/ΔHbR 数值链（修正 Beer-Lambert 定律）。"""
from __future__ import annotations
from typing import Optional, Union

from dataclasses import dataclass, replace
from functools import lru_cache
import warnings

import numpy as np

import config_loader  # 唯一的光学配置入口, 不允许在代码里再写一份系数

_CFG = config_loader.load_fnirs_calibration()
_OPT = _CFG["optical"]
_MB = _CFG["mbll"]
# 逐通道实测表（十槽×两波长）。全 null 时下面两个字段是 None，运行期走标量回退，
# 与没引入这段结构之前逐位一致。
_PC = config_loader.load_per_channel(_CFG)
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

    # ---- 暗电流修正（文档 §3.1，单位与原始 ADC 码相同）----
    # 默认来自配置的调试值 0；正式使用前必须换成遮光实测值，不允许在代码里写死。
    dark_760: float = float(_OPT["dark_760"])
    dark_850: float = float(_OPT["dark_850"])

    # ---- 逐通道实测表（十槽×两波长，None=没测过）----
    # 为什么需要：CAL DARK RESULT 给的是 20 个各不相同的暗值，CAL 拟合的 k 也是
    # 逐通道的。用上面两个标量统一减，是把对的数变成错的；这个字段装得下 20 个值。
    # 排列 = 帧内波位（第1列 wave1、第2列 wave2），不按 760/850 命名，
    # 因为 760/850 与 wave1/wave2 的对应尚未实物确认。
    # 非 None 时 dark_correct / raw_to_lux 走逐元素路径，标量字段仅作交付记录。
    dark_per_slot: Optional[tuple] = _PC["dark"]
    k_per_slot: Optional[tuple] = _PC["k"]

    # ---- 输入口径（唯一事实源：optical.input_mode）----
    # intensity     = 文档 §1.1：两路是照明下的 PD 光强，走 log10(I0/I)；
    # dod_direct    = 用户 2026-12-04 指定：ΔOD≈(I0-I)/|I0| 线性近似，允许负值。
    #                 此口径不合规，只用于当前板子原始码，界面必须显式标注。
    input_mode: str = str(_OPT.get("input_mode", "intensity"))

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
    mode = str(opt.get("input_mode", "intensity"))
    if mode not in config_loader.INPUT_MODES:
        raise ValueError(f"optical.input_mode 必须是 {config_loader.INPUT_MODES} 之一，收到 {mode!r}")
    p = config_loader.load_per_channel(cfg)
    return FnirsOpticalParams(
        lux_per_lsb=float(opt["lux_per_lsb"] if opt.get("lux_per_lsb") is not None
                          else opt["display_placeholder"]),
        dark_760=float(opt["dark_760"]), dark_850=float(opt["dark_850"]),
        dark_per_slot=p["dark"],
        # k 只在已定标时进计算链：未定标时配置里的 k 只是实验室草稿，
        # 不能悄悄拿它去乘 raw（那会输出看起来像已定标的光强）。
        k_per_slot=p["k"] if bool(opt["calibrated"]) else None,
        input_mode=mode,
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


# --------------------------------------------------------------------------
# 文档 §3.4 / §3.5：因果三点中值 → 因果滑动平均 → 一阶后向差分运动提示
# --------------------------------------------------------------------------

#: 窗长上限，事实源在 config_loader（与甲方 C 的 FNIRS_ML_MAX_SMOOTH_WINDOW 一致）。
MAX_SMOOTH_WINDOW = config_loader.MAX_SMOOTH_WINDOW


@dataclass(frozen=True)
class FnirsFilterParams:
    """文档 §3.4/§3.5 的数值参数；唯一事实源是配置 filter 段，代码里不写默认值。"""

    median3_enabled: bool
    smooth_window: int
    motion_threshold_od_per_s: float


def _build_filter_params(cfg: dict) -> FnirsFilterParams:
    f = config_loader.load_filter_config(cfg)
    return FnirsFilterParams(
        median3_enabled=bool(f["median3_enabled"]),
        smooth_window=int(f["smooth_window"]),
        motion_threshold_od_per_s=float(f["motion_threshold_od_per_s"]),
    )


_DEFAULT_FILTER = _build_filter_params(_CFG)


def default_filter_params() -> FnirsFilterParams:
    """全仓默认滤波参数(不可变)。要别的取值用 dataclasses.replace 派生。"""
    return _DEFAULT_FILTER


@dataclass(frozen=True)
class OdFilterResult:
    """一次 push 的输出；od/deriv/motion 与输入同形（展平后）。

    advanced=False 表示本次没有新光学采样（占位帧），返回的是上一份结果，
    调用方不得把它当成一次新采样写进统计。
    """

    od: np.ndarray
    deriv: np.ndarray
    motion: np.ndarray
    advanced: bool


class CausalOdFilter:
    """逐样本推进的因果滤波器（文档 §3.4 中值+滑动平均、§3.5 后向差分）。

    纪律：
    1. advance=False（固件占位帧/没有新光学采样）**不推进任何状态**，直接回上一份
       结果。1000Hz 的 EEG 帧里只有 bit0 帧带新光学采样，若每帧都推进，~100Hz 的
       光学样本会被重复喂 10 次，窗口与导数全错。
    2. 非有限输入不参与平均：该元素本点输出 NaN，但**保留它的历史窗口**
       （2026-12-11 改）。文档 §3.4 的滑动平均分母写的是"当前有效点数"，
       甲方 C 在光强非正时直接返回 ERR_SIGNAL、不推进任何滤波状态 —— 两种
       口径都不是"把历史清零"。旧实现一遇到非正光强就清窗，真机约 16% 的
       非正采样点会让平滑窗口反复清空、曲线成片断线。绝不用 nan_to_num 当 0。
    3. 时间非有限或倒退不产生导数，计入 n_bad_time；失败可见，不静默补 0。
    """

    def __init__(self, params: Optional[FnirsFilterParams] = None):
        self.params = default_filter_params() if params is None else params
        self.reset()

    def reset(self) -> None:
        """重连/换源/基线重建后必须调用：滤波器历史全部作废。"""
        self._med: list[np.ndarray] = []
        self._win: list[np.ndarray] = []
        self._prev_od: Optional[np.ndarray] = None
        self._prev_t: Optional[float] = None
        self._last: Optional[OdFilterResult] = None
        self.n_push = 0          # 真正推进过的样本数
        self.n_nan_reset = 0     # 非有限(无效)输入采样点计数，失败必须可见
        self.n_bad_time = 0      # 时间非有限/倒退导致无导数的次数

    def push(self, od, t_s, advance: bool = True) -> OdFilterResult:
        cur = np.asarray(od, dtype=float).reshape(-1)
        if not advance:
            if self._last is not None and self._last.od.shape == cur.shape:
                return replace(self._last, advanced=False)
            nan = np.full(cur.shape, np.nan)
            return OdFilterResult(nan, nan.copy(),
                                  np.zeros(cur.shape, dtype=bool), False)

        self.n_push += 1
        # 无效采样点在入口就计数（中值会把孤立 NaN 补成有效中值，事后就数不到了）。
        self.n_nan_reset += int(np.count_nonzero(~np.isfinite(cur)))
        # §3.4 因果三点中值：不足 3 点直接用当前值（与甲方 C 一致）。
        # 三点里按"有效点取中值"：只有一个点非有限不该把另外两个有效点也废掉；
        # 三个都非有限才输出 NaN。
        if self.params.median3_enabled:
            self._med.append(cur.copy())
            if len(self._med) > 3:
                self._med.pop(0)
            if len(self._med) == 3:
                stack3 = np.stack(self._med)
                with warnings.catch_warnings():
                    # 全 NaN 列是"三点都无效"，输出 NaN；这不是需要刷屏的异常。
                    warnings.simplefilter("ignore", RuntimeWarning)
                    f = np.nanmedian(stack3, axis=0)
            else:
                f = cur.copy()
        else:
            f = cur.copy()

        # §3.4 因果滑动平均：窗长来自配置；分母是"当前有效点数"。
        # 非有限点留在窗口里占位但不参与求和，历史不被清空（见类纪律 2）。
        self._win.append(f)
        if len(self._win) > self.params.smooth_window:
            self._win.pop(0)
        stack = np.stack(self._win)
        fin = np.isfinite(stack)
        cnt = fin.sum(axis=0)
        total = np.where(fin, stack, 0.0).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(cnt > 0, total / np.maximum(cnt, 1), np.nan)

        # §3.5 一阶后向差分；第一点没有前值 → 导数 0（与 C 一致），非有限点为 NaN。
        deriv = np.where(np.isfinite(out), 0.0, np.nan)
        motion = np.zeros(cur.shape, dtype=bool)
        t = None
        try:
            tv = float(t_s)
            if np.isfinite(tv):
                t = tv
        except (TypeError, ValueError):
            t = None
        if t is None:
            self.n_bad_time += 1
            deriv = np.full(cur.shape, np.nan)
        elif self._prev_od is not None and self._prev_t is not None:
            dt = t - self._prev_t
            if dt > 0.0:
                with np.errstate(invalid="ignore", divide="ignore"):
                    deriv = (out - self._prev_od) / dt
                thr = self.params.motion_threshold_od_per_s
                if thr > 0.0:
                    motion = np.isfinite(deriv) & (np.abs(deriv) > thr)
            else:
                self.n_bad_time += 1
                deriv = np.full(cur.shape, np.nan)
        if t is not None:
            self._prev_t = t
        self._prev_od = out
        self._last = OdFilterResult(out, deriv, motion, True)
        return self._last


def reload_params() -> FnirsOpticalParams:
    """界面保存系数后调用：重读 JSON 并替换进程内默认参数，不重启也生效。"""
    global _CFG, _OPT, _MB, _PC, _LUX_DEFAULT, _DEFAULT_PARAMS, _DEFAULT_FILTER
    _CFG = config_loader.load_fnirs_calibration()
    _OPT = _CFG["optical"]
    _MB = _CFG["mbll"]
    _PC = config_loader.load_per_channel(_CFG)
    _LUX_DEFAULT = float(_OPT["lux_per_lsb"] if _OPT["lux_per_lsb"] is not None
                         else _OPT["display_placeholder"])
    _DEFAULT_PARAMS = _build_params(_CFG)
    _DEFAULT_FILTER = _build_filter_params(_CFG)
    return _DEFAULT_PARAMS


def optical_calibration_status(params: Optional[FnirsOpticalParams] = None) -> dict:
    """对外只暴露已确认的系数；未标定时 lux_per_lsb 返回 None。"""
    p = _p(params)
    return {
        "calibrated": bool(p.optical_calibrated),
        "lux_per_lsb": float(p.lux_per_lsb) if p.optical_calibrated else None,
        "power_density_unit": ("mW/cm^2" if p.optical_calibrated and
                                p.k_per_slot is not None else None),
        "k_source": ("per_channel" if p.k_per_slot is not None else "scalar"),
        "config_status": _OPT["status"],
    }


def export_coefficients(params: Optional[FnirsOpticalParams] = None) -> dict:
    """S2③：导出本次生效的全部换算系数，供 CSV 旁车文件交付甲方独立复算。

    数值全部来自 fnirs_calibration.json（经本模块注入），不在此复制、不写死。
    关键纪律：未标定时 lux_per_lsb 必须是 None，绝不把 display_placeholder
    (1.0) 当定标系数交付——那会让甲方把 raw 当成已换算的光功率密度。
    """
    p = _p(params)
    f = _DEFAULT_FILTER
    pc = config_loader.load_per_channel()
    # 允许调用者传入显式参数快照（离线导出/计算）；否则用配置候选表。
    pc_dark = p.dark_per_slot if p.dark_per_slot is not None else pc["dark"]
    pc_k = p.k_per_slot if p.k_per_slot is not None else pc["k"]
    # 甲方复算必须知道用的是哪一套暗值/系数：逐通道表优先，标量只是回退。
    # 不写这一条，甲方拿标量去复算一份用逐通道表算出来的 CSV，必然对不上，
    # 而且会误判成"上位机算错"。
    dark_source = ("per_channel" if p.dark_per_slot is not None else "scalar")
    k_source = ("per_channel" if p.k_per_slot is not None else "scalar")
    # 元数据只在真的用了逐通道表时才给：否则会出现"dark_source=scalar，
    # 却附带一次逐通道实测时间"的自相矛盾交付，甲方无从判断该信哪个。
    has_pc = p.dark_per_slot is not None or p.k_per_slot is not None
    return {
        "optical": {
            "calibrated": bool(p.optical_calibrated),
            "lux_per_lsb": float(p.lux_per_lsb) if p.optical_calibrated else None,
            "power_density_unit": ("mW/cm^2" if p.optical_calibrated and
                                    p.k_per_slot is not None else None),
            "input_mode": p.input_mode,
            "dark_760": float(p.dark_760),
            "dark_850": float(p.dark_850),
            "dark_source": dark_source,
            "k_source": k_source,
            # 实测候选表始终随快照交付，但 k_active 表明是否已甲方确认并参与运行。
            "per_channel": {
                "status": pc["status"],
                "columns": list(config_loader.PER_CHANNEL_COLUMNS),
                "dark": ([list(r) for r in pc_dark]
                         if pc_dark is not None else None),
                "k": ([list(r) for r in pc_k]
                      if pc_k is not None else None),
                "k_active": bool(p.optical_calibrated and p.k_per_slot is not None),
                "k_unit": "mW/cm^2/ADC_code" if pc_k is not None else None,
                "measured_at": pc["measured_at"] if has_pc else None,
                "instrument": pc["instrument"] if has_pc else None,
                "operator": pc["operator"] if has_pc else None,
            },
        },
        "mbll": {
            "e_hbo_760": float(p.e_hbo_760), "e_hbr_760": float(p.e_hbr_760),
            "e_hbo_850": float(p.e_hbo_850), "e_hbr_850": float(p.e_hbr_850),
            "dpf_760": float(p.dpf_760), "dpf_850": float(p.dpf_850),
            "src_det_cm": float(p.src_det_cm),
        },
        "filter": {
            "median3_enabled": bool(f.median3_enabled),
            "smooth_window": int(f.smooth_window),
            "motion_threshold_od_per_s": float(f.motion_threshold_od_per_s),
        },
        "numeric": {
            "od_eps": float(p.od_eps), "det_eps": float(p.det_eps),
            "hbt_eps": float(p.hbt_eps),
        },
    }


def _p(params: Optional[FnirsOpticalParams]) -> FnirsOpticalParams:
    return _DEFAULT_PARAMS if params is None else params


# --------------------------------------------------------------------------
# 光强
# --------------------------------------------------------------------------


def _slot_vector(values, last_dim: int, name: str) -> np.ndarray:
    """把 10×2 逐通道表摊平，取前 last_dim 个值（= 前 last_dim/2 槽）。

    允许少于 10 槽调用：单槽调试/单通道复算只传 2 路，按「前 N 槽」取，
    语义明确。但 last_dim 大于表长一律报错——那说明帧布局比定标表还宽，
    静默补 0 会把没定标的槽当成暗值 0。
    """
    v = np.asarray(values, dtype=float).ravel()
    if last_dim % 2:
        raise ValueError(f"fNIRS 列数必须成对(760/850)，实际 {last_dim}")
    if v.size < last_dim:
        raise ValueError(
            f"{name} 只有 {v.size} 个值，本次数据末维却是 {last_dim} 路"
            f"（{last_dim // 2} 槽）；定标表比帧布局窄，拒绝补 0 继续算")
    return v[:last_dim]


def dark_correct(raw: np.ndarray, params: Optional[FnirsOpticalParams] = None) -> np.ndarray:
    """文档 §3.1：I = Raw - Dark，仍在 ADC 单位；最后一维按 760/850 成对。

    暗电流来源有两条，优先级明确：
      1. optical.per_channel.dark（十槽两波长实测表）存在 → 逐元素相减。
         CAL DARK RESULT 给的就是 20 个各不相同的值，标量减会把对的值减错。
      2. 否则回退到 optical.dark_760/dark_850 两个标量（默认调试值 0）。
    界面判"是否合法光强"也必须走这里，不能另写一份减暗逻辑。
    """
    p = _p(params)
    a = np.asarray(raw, dtype=float)
    if a.shape[-1] % 2:
        raise ValueError(f"fNIRS 原始码必须成对(760/850)，实际末维 {a.shape[-1]}")
    a = a.copy()
    if p.dark_per_slot is not None:
        return a - _slot_vector(p.dark_per_slot, a.shape[-1], "optical.per_channel.dark")
    a[..., 0::2] -= p.dark_760
    a[..., 1::2] -= p.dark_850
    return a


def raw_to_lux(raw: np.ndarray, params: Optional[FnirsOpticalParams] = None) -> np.ndarray:
    """原始码 -> 暗修正并按系数换算的光学量。

    逐通道表优先，按 E=(raw-dark)*k 输出 mW/cm²；旧标量配置仅作兼容。
    是否允许写入记录由 calibrated 状态控制，未确认时记录链不调用本函数。
    """
    p = _p(params)
    corrected = dark_correct(raw, p)
    if p.k_per_slot is not None:
        return corrected * _slot_vector(p.k_per_slot, corrected.shape[-1],
                                        "optical.per_channel.k")
    return corrected * p.lux_per_lsb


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
    """ΔOD = log10(I0/I)，无量纲（文档 §3.3 明确用 log10，不是自然对数）。

    baseline 可传外部暗帧/参考帧, 也可用 leading_mean_baseline。
    写成 ln 会把 HbO/HbR 放大 ln(10)=2.3026 倍，属于静默数值错误。

    2026-12-11 按 fnirs_760_850_HbO_HbR.docx §3.1 + 甲方 C 参考实现
    (fnirs_mathlib_embedded.c:314) 改为：**暗修正后光强 <=0 的点是无效点，
    返回 NaN**，不再夹到 od_eps。旧写法 log10(I0/1e-9)≈+9 会造出一个巨大的
    假 ΔOD 写进 CSV —— 断纤/暗场被记成"光密度暴涨"，比 -inf 更误导。
    无效点由调用方按 §7 FNIRS_ML_ERR_SIGNAL 报"信号非正"，不进入基线与滤波。
    """
    i = np.asarray(lux, dtype=float)
    b = np.asarray(baseline, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.log10(b / i)
    bad = ~(np.isfinite(i) & np.isfinite(b)) | (i <= 0) | (b <= 0)
    return np.where(bad, np.nan, out)


def od_delta_direct(
    signal: np.ndarray,
    baseline: np.ndarray,
    params: Optional[FnirsOpticalParams] = None,
) -> np.ndarray:
    """用户 2026-12-04 指定口径：两路字段线性近似成 ΔOD，不取 log10。

    ΔOD ≈ (I0 - I) / |I0|，是 log10(I0/I) 在 |ΔI|≪I0 时的线性近似扩展，
    允许负基线/负差分码，避免 log 对负数无意义。分母用 |I0| 对暗码也稳定；
    |I0|≤od_eps 时夹到 od_eps，防止 0 除。

    这是非文档口径，调用方必须在界面标注，不能声称光强合规或定量准确。
    """
    e = _p(params).od_eps
    b = np.asarray(baseline, dtype=float)
    s = np.asarray(signal, dtype=float)
    return (b - s) / np.maximum(np.abs(b), e)


# --------------------------------------------------------------------------
# MBLL: 解 2x2 线性方程组, 奇异返回 NaN 并计数
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MbllMatrix:
    """一次算好的 MBLL 解算矩阵（预计算，运行期不再重建）。

    物理系数只从 FnirsOpticalParams 读，本对象只保存推导量，不复制任何系数
    数值。Cramer 系数已把 1/det 折进去：
        hbo = c_hbo_0*b0 + c_hbo_1*b1
        hbr = c_hbr_0*b0 + c_hbr_1*b1
    其中 b0 = ΔOD760 / (DPF760·L)、b1 = ΔOD850 / (DPF850·L)。
    """

    extinction: np.ndarray          # 2x2, 1/(mM·cm)
    path_cm: np.ndarray             # [DPF760·L, DPF850·L], cm
    det: float
    scale: float
    singular: bool
    c_hbo_0: float
    c_hbo_1: float
    c_hbr_0: float
    c_hbr_1: float


def build_mbll_matrix(params: Optional[FnirsOpticalParams] = None) -> MbllMatrix:
    """从配置构造一次 MBLL 矩阵；DPF/ε/L 变化必须重新构造（或走 _matrix_for）。

    对应文档策略「将 DPF、消光系数、源探距离作为配置参数，预计算 MBLL
    矩阵，运行期间不再反复求解 DPF」。奇异只标记不抛异常，由 mbll_batch
    按文档 §1.5 输出 NaN 并计数。
    """
    p = _p(params)
    E = np.array(
        [[p.e_hbo_760, p.e_hbr_760], [p.e_hbo_850, p.e_hbr_850]], dtype=float
    )
    dp = np.array([p.dpf_760 * p.src_det_cm,
                   p.dpf_850 * p.src_det_cm], dtype=float)
    det = float(E[0, 0] * E[1, 1] - E[0, 1] * E[1, 0])
    scale = float(np.max(np.abs(E))) ** 2
    singular = not (abs(det) > p.det_eps * scale)
    if singular:
        c = (0.0, 0.0, 0.0, 0.0)
    else:
        c = (E[1, 1] / det, -E[0, 1] / det,
             -E[1, 0] / det, E[0, 0] / det)
    E.setflags(write=False)
    dp.setflags(write=False)
    return MbllMatrix(E, dp, det, scale, singular, *c)


@lru_cache(maxsize=64)
def _matrix_for(p: FnirsOpticalParams) -> MbllMatrix:
    """同一组系数只构建一次；reload_params() 生成新对象，不会串味。"""
    return build_mbll_matrix(p)


def extinction_matrix(params: Optional[FnirsOpticalParams] = None) -> np.ndarray:
    """2x2 消光矩阵, 行=(760, 850), 列=(HbO, HbR), 单位 1/(mM·cm)。

    返回副本：调用方改动不能污染预计算缓存。
    """
    return _matrix_for(_p(params)).extinction.copy()


def differential_path_cm(params: Optional[FnirsOpticalParams] = None) -> np.ndarray:
    """[DPF_760·L, DPF_850·L], 单位 cm。返回副本。"""
    return _matrix_for(_p(params)).path_cm.copy()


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

    # 矩阵/行列式/Cramer 系数已在配置阶段算好（_matrix_for 缓存），
    # 运行期只做乘加：不重建 E、不重算 det，更不在每帧求解 DPF。
    M = _matrix_for(p)
    if M.singular:
        nan = np.full(shape, np.nan)
        return MbllResult(nan, nan.copy(), n_total - n_masked, n_total, n_masked)

    with np.errstate(invalid="ignore", divide="ignore"):
        b0 = b760 / M.path_cm[0]
        b1 = b850 / M.path_cm[1]
        hbo = M.c_hbo_0 * b0 + M.c_hbo_1 * b1
        hbr = M.c_hbr_0 * b0 + M.c_hbr_1 * b1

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

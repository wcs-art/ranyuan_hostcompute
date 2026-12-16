"""拟合 fNIRS 逐槽/逐波位光功率密度系数。"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

N_SLOTS = 10
N_WAVES = 2
MIN_LEVELS = 3
POWER_DENSITY_UNIT = "mW/cm^2"
K_UNIT = "mW/cm^2/ADC_code"


def fit_power_density_coefficients(rows: Iterable[dict], *, min_levels: int = MIN_LEVELS) -> dict:
    """对 CSV 行做过原点最小二乘，拟合 E = (raw - dark) * k。

    每行需有 slot(1..10), wave(1|2), raw, dark, power_density_mw_cm2。
    每个槽/波位至少 ``min_levels`` 个不同的暗修正码值；必须覆盖全部 20 路，
    因为配置层不允许部分表与标量值混用。
    """
    if min_levels < 2:
        raise ValueError("min_levels 至少为 2")
    samples: dict[tuple[int, int], list[tuple[float, float, float]]] = defaultdict(list)
    for line_no, row in enumerate(rows, 1):
        try:
            slot, wave = int(row["slot"]), int(row["wave"])
            raw = float(row["raw"])
            dark = float(row["dark"])
            power = float(row["power_density_mw_cm2"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"第 {line_no} 行字段缺失或不是数字: {exc}") from None
        if not 1 <= slot <= N_SLOTS or not 1 <= wave <= N_WAVES:
            raise ValueError(f"第 {line_no} 行 slot/wave 越界: {slot}/{wave}")
        if not all(map(math.isfinite, (raw, dark, power))):
            raise ValueError(f"第 {line_no} 行含 NaN/Inf")
        corrected = raw - dark
        if corrected <= 0:
            raise ValueError(f"第 {line_no} 行 raw-dark 必须 > 0，实际 {corrected:g}")
        if power <= 0:
            raise ValueError(f"第 {line_no} 行功率密度必须 > 0，单位 {POWER_DENSITY_UNIT}")
        samples[(slot, wave)].append((corrected, power, dark))

    missing = [(s, w) for s in range(1, N_SLOTS + 1)
               for w in range(1, N_WAVES + 1) if (s, w) not in samples]
    if missing:
        text = ", ".join(f"{s}/wave{w}" for s, w in missing)
        raise ValueError(f"缺少 {len(missing)} 路测量，不能生成完整 10×2 系数表: {text}")

    k_table = [[0.0] * N_WAVES for _ in range(N_SLOTS)]
    dark_table = [[0.0] * N_WAVES for _ in range(N_SLOTS)]
    diagnostics = []
    for slot in range(1, N_SLOTS + 1):
        for wave in range(1, N_WAVES + 1):
            group = samples[(slot, wave)]
            darks = {r[2] for r in group}
            if len(darks) != 1:
                raise ValueError(f"slot {slot}/wave{wave} 的 dark 不一致；请使用同一次暗场结果")
            xs = [r[0] for r in group]
            ys = [r[1] for r in group]
            if len(set(xs)) < min_levels or len(set(ys)) < min_levels:
                raise ValueError(
                    f"slot {slot}/wave{wave} 至少要有 {min_levels} 个不同光强等级")
            denom = sum(x * x for x in xs)
            if denom <= 0:
                raise ValueError(f"slot {slot}/wave{wave} 的拟合分母为 0")
            k = sum(x * y for x, y in zip(xs, ys)) / denom
            predicted = [k * x for x in xs]
            residuals = [y - p for y, p in zip(ys, predicted)]
            mean_y = sum(ys) / len(ys)
            ss_tot = sum((y - mean_y) ** 2 for y in ys)
            ss_res = sum(r * r for r in residuals)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            rms = math.sqrt(ss_res / len(ys))
            k_table[slot - 1][wave - 1] = k
            dark_table[slot - 1][wave - 1] = next(iter(darks))
            diagnostics.append({"slot": slot, "wave": wave, "n": len(xs),
                                "k": k, "r2": r2, "rmse_mw_cm2": rms})
    return {"k": k_table, "dark": dark_table, "diagnostics": diagnostics,
            "power_density_unit": POWER_DENSITY_UNIT, "k_unit": K_UNIT,
            "formula": "E_mW_cm2 = (raw_adc_code - dark_adc_code) * k"}

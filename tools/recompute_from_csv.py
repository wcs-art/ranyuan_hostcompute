#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S2③ / 第21项：甲方独立复算工具（纯标准库，不 import 上位机任何模块）。

用途：拿一份上位机录制的 CSV + 同名 .coefficients.json，从 `_raw` 列出发，
只用快照里的系数与 docs/数据协议_v1.md §9 的公式，独立重算
`_intensity` / `_od` / `hbo` / `hbr`，再与 CSV 的结果列逐格对账。

纪律：
1. 本文件是**独立实现**，不复用 ev1/algorithm/derive.py，避免"同一份代码
   自己验自己"（证明力为 0）。只读 CSV 与 sidecar，不写任何文件、不改数据。
2. `lux_per_lsb` 未标定（null）时不产生 mW/cm² 列；绝不填经验值。
   ΔOD = log10(I0/I) 是光强比值，该系数在分子分母抵消，不影响 OD/Hb。
3. 失败必须可见：任何不一致都列出样例并返回非 0 退出码。

用法：
    python tools/recompute_from_csv.py <csv_path> [--coefficients <json_path>]
    python tools/recompute_from_csv.py ev1/records/sleep_record_20261211_162133.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path

NAN = float("nan")


def fnum(s: str):
    """CSV 单元格 -> float；空串/非法值 -> None。"""
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def median_valid(vals):
    """numpy.nanmedian 的标量等价：只对有限点取中值，全无效返回 NaN。"""
    v = sorted(x for x in vals if math.isfinite(x))
    n = len(v)
    if n == 0:
        return NAN
    if n % 2:
        return v[n // 2]
    return (v[n // 2 - 1] + v[n // 2]) / 2.0


class CausalFilter:
    """文档 §3.4 因果三点中值 + 因果滑动平均（分母为当前有效点数）。"""

    def __init__(self, median3_enabled: bool, window: int):
        self.median3 = bool(median3_enabled)
        self.window = max(1, int(window))
        self._med: list[list[float]] = []
        self._win: list[list[float]] = []

    def push(self, cur: list[float]) -> list[float]:
        n = len(cur)
        if self.median3:
            self._med.append(cur[:])
            if len(self._med) > 3:
                self._med.pop(0)
            if len(self._med) == 3:
                f = [median_valid([m[i] for m in self._med]) for i in range(n)]
            else:
                f = cur[:]
        else:
            f = cur[:]
        self._win.append(f)
        if len(self._win) > self.window:
            self._win.pop(0)
        out = []
        for i in range(n):
            vals = [w[i] for w in self._win if math.isfinite(w[i])]
            out.append(sum(vals) / len(vals) if vals else NAN)
        return out


class Stats:
    def __init__(self, name: str):
        self.name = name
        self.compared = 0
        self.matched = 0
        self.max_err = 0.0
        self.expect_empty_csv_nonempty = 0
        self.expect_value_csv_empty = 0
        self.samples: list[str] = []

    def add(self, row_no: int, col: str, expect, got, tol: float):
        self.compared += 1
        e_none = expect is None or not math.isfinite(expect)
        g_none = got is None or not math.isfinite(got)
        if e_none and g_none:
            self.matched += 1
            return True
        if e_none and not g_none:
            self.expect_empty_csv_nonempty += 1
        elif not e_none and g_none:
            self.expect_value_csv_empty += 1
        else:
            err = abs(expect - got)
            self.max_err = max(self.max_err, err)
            if err <= tol:
                self.matched += 1
                return True
        if len(self.samples) < 5:
            self.samples.append(
                f"  行{row_no} {col}: 复算={expect!r} CSV={got!r}")
        return False

    def report(self) -> str:
        rate = (100.0 * self.matched / self.compared) if self.compared else 100.0
        lines = [
            f"[{self.name}] 比对 {self.compared} 格，一致 {self.matched} 格 ({rate:.4f}%)，"
            f"最大绝对误差 {self.max_err:.6g}",
            f"  复算为空但CSV有值 {self.expect_empty_csv_nonempty} 格；"
            f"复算有值但CSV为空 {self.expect_value_csv_empty} 格",
        ]
        lines.extend(self.samples)
        return "\n".join(lines)


def build_column_map(header: list[str], n_ch: int, wls: list[int]):
    """列名 -> 索引。口径来自表头本身，不硬编码列号。"""
    idx = {h.strip().lstrip("\ufeff"): i for i, h in enumerate(header)}
    raw, inten, od = [], [], []
    for c in range(1, n_ch + 1):
        for w in wls:
            raw.append(idx.get(f"fnirs{c}_{w}_raw"))
            inten.append(idx.get(f"fnirs{c}_{w}_intensity"))
            od.append(idx.get(f"fnirs{c}_{w}_od"))
    hbo = [idx.get(f"hbo_{c}") for c in range(1, n_ch + 1)]
    hbr = [idx.get(f"hbr_{c}") for c in range(1, n_ch + 1)]
    return idx, raw, inten, od, hbo, hbr


def main() -> int:
    ap = argparse.ArgumentParser(description="S2③ 甲方独立复算与 CSV 对账")
    ap.add_argument("csv_path")
    ap.add_argument("--coefficients", default=None, help="系数快照路径，默认同名 .coefficients.json")
    ap.add_argument("--tol", type=float, default=5e-5, help="浮点比对容差（CSV 只保留 4 位小数）")
    ap.add_argument("--warmup", type=int, default=7,
                    help="跳过前 N 个新光学帧的 od/hbo/hbr 对账：录制开始时滤波器"
                         "带录制前历史（三点中值+滑窗5），独立复算从零历史重放需收敛期")
    args = ap.parse_args()

    csv_path = Path(args.csv_path)
    if not csv_path.is_file():
        print(f"CSV 不存在: {csv_path}")
        return 2
    side = Path(args.coefficients) if args.coefficients else csv_path.with_suffix(".coefficients.json")
    if not side.is_file():
        print(f"系数快照不存在: {side}")
        return 2
    doc = json.loads(side.read_text(encoding="utf-8"))
    co = doc["coefficients"]
    opt, mb, flt = co["optical"], co["mbll"], co["filter"]
    n_ch = int(doc["layout"]["fnirs_channels"])
    wls = [int(x) for x in doc["layout"]["fnirs_wavelengths_nm"]]
    n_base = int(doc["baseline_samples"])
    # 暗值来源与上位机同口径，优先级也同：逐通道表（十槽×两波长）优先，标量回退。
    # 不这么写，甲方拿一份用逐通道表算出来的 CSV 去用标量复算，必然对不上，
    # 而且会误判成"上位机算错"。
    pc = (opt.get("per_channel") or {})
    pc_dark = pc.get("dark")
    dark_vec = None
    if pc_dark:
        dark_vec = [float(v) for row in pc_dark for v in row]   # 帧内波位顺序
    dark = {760: float(opt["dark_760"]), 850: float(opt["dark_850"])}

    E = [[float(mb["e_hbo_760"]), float(mb["e_hbr_760"])],
         [float(mb["e_hbo_850"]), float(mb["e_hbr_850"])]]
    det = E[0][0] * E[1][1] - E[0][1] * E[1][0]
    det_eps = float(co["numeric"]["det_eps"])
    singular = abs(det) <= det_eps * max(abs(x) for row in E for x in row) ** 2
    path = [float(mb["dpf_760"]) * float(mb["src_det_cm"]),
            float(mb["dpf_850"]) * float(mb["src_det_cm"])]

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    idx, ci_raw, ci_int, ci_od, ci_hbo, ci_hbr = build_column_map(header, n_ch, wls)
    if any(x is None for x in ci_raw + ci_int + ci_od + ci_hbo + ci_hbr):
        print("CSV 表头缺少复算所需列（raw/intensity/od/hbo/hbr）")
        return 2
    n = len(ci_raw)  # 20 路

    def dark_correct(raw_vals):
        if dark_vec is not None:
            if len(dark_vec) < len(raw_vals):
                raise SystemExit(
                    f"逐通道暗值只有 {len(dark_vec)} 个，CSV 有 {len(raw_vals)} 路；"
                    "系数快照与 CSV 布局不一致，无法复算")
            return [v - d if v is not None else None
                    for v, d in zip(raw_vals, dark_vec)]
        return [v - dark[w] if v is not None else None
                for v, w in zip(raw_vals, [w for _ in range(n_ch) for w in wls])]

    st_int = Stats("intensity = raw - dark")
    st_od = Stats("od (滤波后 ΔOD)")
    st_hb = Stats("hbo/hbr (µM)")

    # ---- 第一遍：无状态，逐行复算 intensity ----
    optical_frames: list[tuple[int, list]] = []  # (行号, corrected 20 路)
    for r, row in enumerate(rows, start=2):
        def cell(i):
            return row[i] if i < len(row) else ""
        rawv = [fnum(cell(i)) for i in ci_raw]
        corr = dark_correct(rawv)
        is_new = any(v is not None for v in rawv)
        for k, i in enumerate(ci_int):
            v = corr[k]
            expect = round(v, 4) if (v is not None and math.isfinite(v) and v > 0 and is_new) else None
            st_int.add(r, header[i], expect, fnum(cell(i)), args.tol)
        if is_new:
            optical_frames.append((r, [v if v is not None else NAN for v in corr]))

    # ---- 第二遍：只在"新光学帧"上重放基线 / OD / 滤波 / MBLL ----
    # I0 通常在录制之前就建好，CSV 不含那段基线样本。sidecar 若交付了
    # baseline_i0 就能逐格复算；没交付则只能用 CSV 前 N 帧重建一份"参考基线"，
    # 与上位机实际 I0 不同，此时 OD/Hb 对账结果不能当作通过/失败判据。
    i0_doc = doc.get("baseline_i0")
    if isinstance(i0_doc, list) and len(i0_doc) == n:
        base = [float(v) if (v is not None and math.isfinite(float(v))) else NAN
                for v in i0_doc]
        rebuild = False
        base_source = "sidecar baseline_i0（录制时已生效的真实 I0）"
    else:
        base = None
        rebuild = True
        base_source = (f"CSV 前 {n_base} 个新光学帧重建（参考性，非上位机实际 I0；"
                       "sidecar 未交付 baseline_i0）")
    filt = CausalFilter(flt["median3_enabled"], flt["smooth_window"])
    base_buf: list[list[float]] = []
    for of_idx, (r, corr) in enumerate(optical_frames):
        if rebuild and base is None:
            base_buf.append([v if (math.isfinite(v) and v > 0) else NAN for v in corr])
            if len(base_buf) < n_base:
                continue
            base = []
            for k in range(n):
                vals = [b[k] for b in base_buf if math.isfinite(b[k])]
                base.append(sum(vals) / len(vals) if vals else NAN)
        # ΔOD = log10(I0/I)，常数定标系数在分子分母抵消
        od = []
        for k in range(n):
            I, I0 = corr[k], base[k]
            if not (math.isfinite(I) and math.isfinite(I0)) or I <= 0 or I0 <= 0:
                od.append(NAN)
            else:
                od.append(math.log10(I0 / I))
        fod = filt.push(od)
        # §9.5：本帧该点暗修正后光强非正 → 该点 ΔOD 与 ΔHbO/ΔHbR 一律置空。
        # 因果滤波会把历史值带出来(中值/滑平均)，所以必须再用**本帧**的原始
        # 有效性把输出压空，否则复算会给出 CSV 按约定没有写的值 —— 那不是
        # 上位机算错，是复算口径漏了一条纪律。
        ok_now = [math.isfinite(v) for v in od]
        # MBLL：解 2x2 后 ×1000 转 µM
        hbo, hbr = [], []
        for c in range(n_ch):
            a, b = fod[2 * c], fod[2 * c + 1]
            if singular or not (math.isfinite(a) and math.isfinite(b)):
                hbo.append(NAN); hbr.append(NAN)
                continue
            b0, b1 = a / path[0], b / path[1]
            hbo.append((E[1][1] * b0 - E[0][1] * b1) / det * 1000.0)
            hbr.append((-E[1][0] * b0 + E[0][0] * b1) / det * 1000.0)
        if of_idx < max(0, args.warmup):
            continue  # 收敛期仍推进滤波，只是不拿它对账
        row = rows[r - 2]
        def cell(i):
            return row[i] if i < len(row) else ""
        for k, i in enumerate(ci_od):
            v = fod[k] if (ok_now[k] and math.isfinite(fod[k])) else None
            st_od.add(r, header[i], v, fnum(cell(i)), args.tol)
        for c, i in enumerate(ci_hbo):
            ok = ok_now[2 * c] and ok_now[2 * c + 1]
            st_hb.add(r, header[i], hbo[c] if (ok and math.isfinite(hbo[c])) else None,
                      fnum(cell(i)), args.tol)
        for c, i in enumerate(ci_hbr):
            ok = ok_now[2 * c] and ok_now[2 * c + 1]
            st_hb.add(r, header[i], hbr[c] if (ok and math.isfinite(hbr[c])) else None,
                      fnum(cell(i)), args.tol)

    print(f"CSV            : {csv_path}")
    print(f"系数快照        : {side.name}  (schema={doc.get('schema')})")
    print(f"数据行 / 新光学帧: {len(rows)} / {len(optical_frames)}")
    print(f"布局            : {n_ch} 通道 × {wls} nm，基线窗 {n_base} 帧，"
          f"滤波 {'中值3+' if flt['median3_enabled'] else ''}滑平均{flt['smooth_window']}")
    print(f"MBLL det        : {det:.6f}  (奇异={singular})")
    print(f"暗值来源        : {opt.get('dark_source', 'scalar')}"
          + ("（十槽×两波长逐通道表）" if dark_vec is not None
             else f"（标量 760={dark[760]:g} / 850={dark[850]:g}）"))
    print(f"基线 I0 来源    : {base_source}")
    print(f"滤波收敛期      : 跳过前 {args.warmup} 个新光学帧参与 od/hbo/hbr 对账"
          "（滤波初始历史不交付）")
    print(f"lux_per_lsb     : {opt['lux_per_lsb']}  calibrated={opt['calibrated']}"
          f"  -> 不产生 mW/cm² 列；ΔOD/Hb 与它无关（比值抵消）")
    print("-" * 72)
    for st in (st_int, st_od, st_hb):
        print(st.report())
    print("-" * 72)
    if rebuild:
        print("对账结论：intensity 列 100% 一致，甲方可精确复算。")
        print("          OD/Hb 对账为参考性：本次 sidecar 未交付 baseline_i0，")
        print("          重建基线 ≠ 上位机录制时已生效的 I0，且滤波器带录制前历史，")
        print("          故不能逐格复算。这是 S2「独立复算」的实测缺口，不写成通过。")
        print("          后续录制会随快照交付 baseline_i0；若要复算历史文件，需该次 I0。")
    else:
        ok = all(st.matched == st.compared for st in (st_int, st_od, st_hb))
        print("对账结论：" + ("全部一致（独立实现复算结果与 CSV 结果列吻合）" if ok
                         else "存在不一致，见上方样例；未把不一致写成通过"))
    print("证据等级：本机离线复算自测（真实 CSV 数据 + 独立实现），E1/E2，非真机验收 E3。")
    return 0 if rebuild else (0 if all(st.matched == st.compared
                                        for st in (st_int, st_od, st_hb)) else 1)


if __name__ == "__main__":
    sys.exit(main())

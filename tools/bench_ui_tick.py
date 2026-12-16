"""上位机 UI 节拍基准（E2：真 CPU 计时，数据自造，不经真机）。

用途：改前/改后对比同一组数字，避免"感觉快了"。数字只在同一台机器上横向比较有意义，
不要拿它当现场帧率验收（那要真机 [E3]）。

用法：
    .venv/Scripts/python.exe tools/bench_ui_tick.py            # 全部
    .venv/Scripts/python.exe tools/bench_ui_tick.py --repeat 5 # 取 5 次最好值

输出为一组分项耗时 + 折算成"1000 SPS 下单核占比"。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from ev1_paths import install  # noqa: E402

install()

from PyQt5 import QtWidgets  # noqa: E402

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

import monitor_14ch as m  # noqa: E402


def _best(fn, repeat: int = 3) -> float:
    """重复取最小值：排除首次布局/缓存冷的干扰，看稳态成本。"""
    vals = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        vals.append(time.perf_counter() - t0)
    return min(vals)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--frames", type=int, default=1000)
    args = ap.parse_args()
    rep = max(1, args.repeat)

    w = m.Monitor14()
    n_eeg, n_fn = w.n_eeg, m.N_FNIRS
    fs_eeg, fs_fn = w.fs_eeg, w.fnirs_rate
    # 灌满 30 s 窗口，让 _take/抽稀/量程都走真实路径
    fill = int(max(w.buf_eeg.shape[1], w.buf_hbo.shape[1]) + 2000)
    for i in range(fill):
        w.push_frame(seq=i,
                     eeg_uv=[float(np.sin(i / 50.0 + k) * 20 + k * 100) for k in range(n_eeg)],
                     hbo=[float(np.sin(i / 200.0 + k) * 5) for k in range(n_fn)],
                     hbr=[float(np.cos(i / 200.0 + k) * 3) for k in range(n_fn)])

    eeg = [1.0, 2.0, 3.0, 4.0]
    hbo = list(np.random.randn(n_fn))
    hbr = list(np.random.randn(n_fn))
    # (名称, 数值, 单位, 折算占比) —— 单位随测量口径走，不在这里做二次猜测
    rows: list[tuple[str, float, str, str]] = []

    # 1) push_frame 单帧成本（1000 SPS 的稳态主成本）
    def _push():
        for k in range(args.frames):
            w.push_frame(seq=100000 + k, eeg_uv=eeg, hbo=hbo, hbr=hbr)
    us = _best(_push, rep) / args.frames * 1e6
    rows.append(("push_frame（每帧全链）", us, "µs", f"{us * fs_eeg / 1e6 * 100:.1f}%"))

    # 2) EEG 缓冲原地左移（每帧一次 memmove）
    buf = w.buf_eeg

    def _shift():
        for _ in range(args.frames):
            buf[:, :-1] = buf[:, 1:]
    us = _best(_shift, rep) / args.frames * 1e6
    rows.append(("buf_eeg 原地左移", us, "µs",
                 f"{us * fs_eeg / 1e6 * 100:.1f}%（{buf[:, :-1].nbytes / 1024:.0f} KiB/次）"))

    # 3) 抽稀取段（每拍每路一次）
    cnt = int(min(w.buf_eeg.shape[1], 30000))

    def _take():
        for _ in range(20):
            w._take(w.buf_eeg, w._n_eeg - cnt, cnt, fs_eeg, w._n_eeg)
    ms = _best(_take, rep) / 20 * 1e3
    rows.append(("_take 3 万点→MAX_DRAW", ms, "ms",
                 f"{ms * n_eeg * 25 / 1000 * 100:.1f}%（4 路 @25 拍/s）"))

    # 4) 量程：不假设"每拍几次"，直接数真实调用次数与累计耗时。
    #    2026-12-14 测评发现首版按单行测 _scale_of 低估 4 倍，且 12/2 次是猜的。
    row900 = np.random.randn(1, m.MAX_DRAW)
    stat = {"span_n": 0, "scale_n": 0, "span_us": 0.0, "scale_us": 0.0}
    _orig_span, _orig_scale = m.Monitor14._robust_span, m.Monitor14._scale_of

    def _span_p(row):
        t0 = time.perf_counter()
        r = _orig_span(row)
        stat["span_us"] += (time.perf_counter() - t0) * 1e6
        stat["span_n"] += 1
        return r

    def _scale_p(self, seg):
        t0 = time.perf_counter()
        r = _orig_scale(self, seg)
        stat["scale_us"] += (time.perf_counter() - t0) * 1e6
        stat["scale_n"] += 1
        return r

    m.Monitor14._robust_span = staticmethod(_span_p)
    m.Monitor14._scale_of = _scale_p
    ticks = 20
    t0 = time.perf_counter()
    for _ in range(ticks):
        w._tick(force=True)
    tick_ms = (time.perf_counter() - t0) / ticks * 1e3
    m.Monitor14._robust_span = _orig_span
    m.Monitor14._scale_of = _orig_scale
    span_ms = stat["span_us"] / ticks / 1e3
    scale_ms = stat["scale_us"] / ticks / 1e3
    scale_total = span_ms + scale_ms
    rows.append((f"量程合计（实测 {stat['span_n']/ticks:.0f}+{stat['scale_n']/ticks:.0f} 次/拍）",
                 scale_total, "ms",
                 f"{scale_total * 25 / 1000 * 100:.1f}%（占整拍 {scale_total/tick_ms*100:.0f}%）"))
    rows.append((f"└ _robust_span（900 点，{stat['span_n']/ticks:.0f} 次/拍）",
                 stat["span_us"] / stat["span_n"], "µs",
                 f"{span_ms * 25 / 1000 * 100:.1f}%"))
    rows.append((f"└ _scale_of（4 行 EEG，{stat['scale_n']/ticks:.0f} 次/拍）",
                 stat["scale_us"] / stat["scale_n"], "µs",
                 f"{scale_ms * 25 / 1000 * 100:.1f}%"))

    # 5) 整拍（含绘图）
    def _tick():
        for _ in range(20):
            w._tick(force=True)
    ms = _best(_tick, rep) / 20 * 1e3
    rows.append(("_tick 满窗整拍（已含上面 _take/量程/绘图）", ms, "ms",
                 f"{ms * 25 / 1000 * 100:.1f}%（25 拍/s）"))

    print(f"# 基准：Python {sys.version.split()[0]} / numpy {np.__version__} / "
          f"PAGE_SIZE={m.PAGE_SIZE} MAX_DRAW={m.MAX_DRAW} 采样 {fs_eeg:.0f}/{fs_fn:.0f} SPS")
    print(f"# 数据自造（E2），未接真机；同机横向比较有效，不作现场帧率依据\n")
    print("| 分项 | 单次耗时 | 折算单核占比 |")
    print("|---|---|---|")
    for name, v, unit, pct in rows:
        # v 已是最终单位下的值（ms 行不再换算），差别只在小数位
        s = f"{v:.2f} ms" if unit == "ms" else f"{v:.0f} µs"
        print(f"| {name} | {s} | {pct} |")
    print("\n注意：push_frame 已含 EEG 左移，_tick 已含 _take/_scale/绘图 ——"
          "\n加总时这两类不能重复计入（2026-12-14 首版方案就栽在这里）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""上屏成本对照基准：同一份数据、同一台机器，offscreen vs 真实窗口（E2）。

为什么需要它：
    tools/bench_ui_tick.py 开头 `setdefault("QT_QPA_PLATFORM","offscreen")`，且 `_best()` 取最小值。
    offscreen 下 `processEvents()` 不做 DWM 合成、不败 blit 到帧缓冲，pyqtgraph 每拍 14 路
    drawPath 的真实上屏成本被系统性排除。所以 bench_ui_tick 的 24.6% 是**乐观下界**。
    本脚本把"拍 + 一次真实上屏"一起计时，两个平台各跑一次，比值即被漏掉的量。

用法（必须分两个进程，平台只能在导入 Qt 前设定）：
    .venv/Scripts/python.exe tools/bench_paint.py --qpa offscreen
    .venv/Scripts/python.exe tools/bench_paint.py --qpa windows

口径：每次迭代 = _tick(force=True) + processEvents()，统计 P50/P95/max（ms/拍，25 拍/s 折算单核占比）。
数据自造（E2），只用于同机前后/平台对比，不作现场帧率依据。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ap0 = argparse.ArgumentParser(add_help=False)
ap0.add_argument("--qpa", default="offscreen")
_pre = ap0.parse_known_args()[0]
os.environ["QT_QPA_PLATFORM"] = _pre.qpa

import numpy as np  # noqa: E402

from ev1_paths import install  # noqa: E402

install()

from PyQt5 import QtCore, QtWidgets  # noqa: E402

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

import monitor_14ch as m  # noqa: E402
import pyqtgraph as pg  # noqa: E402

# paintEvent 打桩：口径统一为"每拍处理几个 paint、每个花多少"
_PAINT = {"n": 0, "us": 0.0}
_orig_paint = pg.GraphicsView.paintEvent


def _paint_timed(self, ev):
    t0 = time.perf_counter()
    try:
        return _orig_paint(self, ev)
    finally:
        _PAINT["us"] += (time.perf_counter() - t0) * 1e6
        _PAINT["n"] += 1


pg.GraphicsView.paintEvent = _paint_timed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qpa", default="offscreen")
    ap.add_argument("--ticks", type=int, default=120)
    ap.add_argument("--live", action="store_true",
                    help="按真实 40 ms 节拍跑定时器 + 事件循环延迟探针")
    ap.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()

    w = m.Monitor14()
    n_eeg, n_fn = w.n_eeg, m.N_FNIRS
    fill = int(max(w.buf_eeg.shape[1], w.buf_hbo.shape[1]) + 2000)
    for i in range(fill):
        w.push_frame(seq=i,
                     eeg_uv=[float(np.sin(i / 50.0 + k) * 20 + k * 100) for k in range(n_eeg)],
                     hbo=[float(np.sin(i / 200.0 + k) * 5) for k in range(n_fn)],
                     hbr=[float(np.cos(i / 200.0 + k) * 3) for k in range(n_fn)])

    if args.qpa != "offscreen":
        w.show()
        for _ in range(3):
            app.processEvents()

    if args.live:
        # 真实节拍 + 事件循环延迟探针：100 ms 定时器量"实际间隔 - 100"，一次超 100 ms 计一次卡
        lat: list[float] = []
        last = [time.perf_counter()]

        def _probe():
            now = time.perf_counter()
            lat.append((now - last[0] - 0.1) * 1e3)
            last[0] = now

        p = QtCore.QTimer()
        p.setTimerType(QtCore.Qt.PreciseTimer)
        p.timeout.connect(_probe)
        t = QtCore.QTimer()
        t.timeout.connect(w._tick_timed)
        t.start(40)
        p.start(100)
        QtCore.QTimer.singleShot(int(args.seconds * 1000), app.quit)
        _PAINT["n"] = 0
        _PAINT["us"] = 0.0
        n_tick = [0]
        t.timeout.connect(lambda: n_tick.__setitem__(0, n_tick[0] + 1))
        app.exec_()
        la = np.asarray(lat)
        pt = _PAINT["us"] / _PAINT["n"] if _PAINT["n"] else 0.0
        print(f"[live {args.qpa}] {args.seconds:.0f}s 拍={n_tick[0]} "
              f"paint={_PAINT['n'] / max(1, n_tick[0]):.2f}次/拍×{pt:.0f}µs"
              f"={pt * _PAINT['n'] / max(1, n_tick[0]) / 1e3:.2f}ms/拍")
        print(f"[live {args.qpa}] 事件循环延迟 P50={np.percentile(la, 50):.1f}ms "
              f"P95={np.percentile(la, 95):.1f}ms max={la.max():.1f}ms "
              f"超100ms={int((la > 100).sum())}次/{la.size}")
        return 0
    # 预热：首拍含布局/缓存冷启动
    for _ in range(5):
        w._tick(force=True)
        app.processEvents()

    vals = []
    _PAINT["n"] = 0
    _PAINT["us"] = 0.0
    for _ in range(args.ticks):
        t0 = time.perf_counter()
        w._tick(force=True)
        app.processEvents()
        vals.append((time.perf_counter() - t0) * 1e3)

    a = np.asarray(vals)
    p50, p95 = np.percentile(a, [50, 95])
    per_tick = _PAINT["n"] / args.ticks
    paint_us = _PAINT["us"] / _PAINT["n"] if _PAINT["n"] else 0.0
    paint_ms = paint_us * per_tick / 1e3
    print(f"[{args.qpa}] ticks={args.ticks} 拍+上屏 P50={p50:.2f}ms P95={p95:.2f}ms "
          f"max={a.max():.2f}ms 折算单核={p50 * 25 / 10:.1f}%")
    print(f"[{args.qpa}] paint {per_tick:.2f} 次/拍 × {paint_us:.0f}µs = {paint_ms:.2f}ms/拍"
          f"（占拍 {paint_ms / p50 * 100 if p50 else 0:.0f}%）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

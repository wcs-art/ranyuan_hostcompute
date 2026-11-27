"""定位缩回超宽：在 _unify_time_axis / _clamp_to_data 上打桩打印入参出参。"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ev1_paths import install as _ev1_install; _ev1_install()

import numpy as np
from PyQt5 import QtCore, QtWidgets

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
import monitor_14ch

FS = 500.0
mon = monitor_14ch.Monitor14()
mon.fs_eeg = mon.fs_fnirs = FS
seq = [0]

_orig_clamp = monitor_14ch.Monitor14._clamp_to_data
def traced_clamp(v0, v1, lo_ok, hi_ok, min_span=0.0):
    out = _orig_clamp(v0, v1, lo_ok, hi_ok, min_span)
    if (v1 - v0) > 60 or (out[1] - out[0]) > 60:
        print(f"  [clamp] in=[{v0:.2f},{v1:.2f}] w={v1-v0:.2f} "
              f"lo_ok={lo_ok:.2f} hi_ok={hi_ok:.2f} min_span={min_span:.3f} "
              f"-> out=[{out[0]:.2f},{out[1]:.2f}] w={out[1]-out[0]:.2f}")
    return out
monitor_14ch.Monitor14._clamp_to_data = staticmethod(traced_clamp)

_orig_unify = monitor_14ch.Monitor14._unify_time_axis
def traced_unify(self, src=None):
    ref = self.plots[0]
    before = ref.getViewBox().viewRange()[0]
    _orig_unify(self, src)
    after = ref.getViewBox().viewRange()[0]
    if (after[1] - after[0]) > 60 or (before[1] - before[0]) > 60:
        print(f"  [unify] src={src} before=[{before[0]:.2f},{before[1]:.2f}] "
              f"w={before[1]-before[0]:.2f} -> after=[{after[0]:.2f},{after[1]:.2f}] "
              f"w={after[1]-after[0]:.2f} follow={self._follow}")
monitor_14ch.Monitor14._unify_time_axis = traced_unify


def feed(seconds):
    n = int(seconds * FS)
    for _ in range(n):
        seq[0] += 1
        mon.push_frame(seq=seq[0],
                       eeg_uv=[50.0 + 10.0 * np.sin(2 * np.pi * seq[0] / FS), 0, 0, 0],
                       hbo=[0.0] * 10, hbr=[0.0] * 10, raw=None, eeg_n=1)
    mon._tick(force=True)
    app.processEvents()


def wheel(delta, n=1):
    vb = mon.plots[0].getViewBox()
    for _ in range(n):
        class _Ev:
            def delta(self): return delta
            def pos(self): return QtCore.QPointF(mon.plots[0].width()/2, mon.plots[0].height()/2)
            def accept(self): pass
        vb.wheelEvent(_Ev())
        app.processEvents()


def snap(tag):
    mon._tick(force=True)
    app.processEvents()
    x0, x1 = mon.plots[0].getViewBox().viewRange()[0]
    print(f"{tag:>22} x=[{x0:9.2f},{x1:9.2f}] w={x1-x0:9.2f} recv={mon._recv}")


feed(30); snap("① 30s")
wheel(120, 6); snap("② 放大 x6")
feed(10); snap("③ 续 10s")
wheel(-120, 6); snap("④ 缩回 x6")
print("--- 继续缩回，逐步打印 ---")
for i in range(1, 11):
    wheel(-120, 2)
    x0, x1 = mon.plots[0].getViewBox().viewRange()[0]
    print(f"   缩回轮次{i:2d} x=[{x0:9.2f},{x1:9.2f}] w={x1-x0:9.2f}")
snap("⑤ 缩回 x20 后")

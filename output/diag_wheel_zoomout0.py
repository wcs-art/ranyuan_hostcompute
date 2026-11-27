"""诊断：长时间运行后（缓冲只留最近30s），滚轮往回缩左边界能否到0。"""
import os
import sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ev1_paths import install as _ev1_install
_ev1_install()
import numpy as np
from PyQt5 import QtCore, QtWidgets

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
import monitor_14ch

FS = 500.0
mon = monitor_14ch.Monitor14()
mon.fs_eeg = mon.fs_fnirs = FS
seq = [0]


def feed(seconds):
    n = int(seconds * FS)
    for _ in range(n):
        seq[0] += 1
        mon.push_frame(seq=seq[0], eeg_uv=[50.0] * 4,
                       hbo=[0.0] * 10, hbr=[0.0] * 10, raw=None, eeg_n=4)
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
    fe = mon.fs_eeg
    lo_ok = max(0.0, (mon._recv - mon.buf_eeg.shape[1]) / fe)
    print(f"{tag:>16} x=[{x0:8.2f},{x1:8.2f}] w={x1-x0:8.2f} lo_ok={lo_ok:7.2f} recv={mon._recv}")


feed(120)
snap("① 喂120s")
print("--- 连续滚轮往回缩（每次-120），观察左边界 ---")
for i in range(1, 16):
    wheel(-120, 1)
    x0, x1 = mon.plots[0].getViewBox().viewRange()[0]
    print(f"   缩回轮次{i:2d} x=[{x0:8.2f},{x1:8.2f}] w={x1-x0:8.2f}")
snap("② 缩回15轮后")

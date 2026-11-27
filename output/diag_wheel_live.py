"""滚轮缩放诊断 2：数据持续流入时放大，看能否缩回/跟随，切页/放大往返是否守住横轴。"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ev1_paths import install as _ev1_install; _ev1_install()

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
import monitor_14ch

FS = 500.0
mon = monitor_14ch.Monitor14()
mon.fs_eeg = mon.fs_fnirs = FS
seq = [0]


def feed(seconds):
    n = int(seconds * FS)
    base = seq[0]
    for i in range(n):
        seq[0] += 1
        mon.push_frame(seq=seq[0],
                       eeg_uv=[50.0 + 10.0 * np.sin(2 * np.pi * seq[0] / FS), 0, 0, 0],
                       hbo=[0.0] * 10, hbr=[0.0] * 10, raw=None, eeg_n=1)
    mon._tick(force=True)
    app.processEvents()


def snap(tag):
    x0, x1 = mon.plots[0].getViewBox().viewRange()[0]
    print(f"{tag:>28} | x=[{x0:8.3f},{x1:8.3f}] w={x1-x0:8.3f} "
          f"| follow={mon._follow} | recv={mon._recv} | x_left={mon._x_left:8.3f} "
          f"| p1x0={mon.plots[1].getViewBox().viewRange()[0][0]:8.3f}")


def wheel(delta, n=1, plot=None):
    vb = (plot or mon.plots[0]).getViewBox()
    for _ in range(n):
        class _Ev:
            def delta(self): return delta
            def pos(self): return QtCore.QPointF(100, 20)
            def accept(self): pass
        vb.wheelEvent(_Ev())
        app.processEvents()


feed(30)
snap("① 30s 数据（跟随）")
wheel(120, 6)
snap("② 放大 x6")
feed(10)                       # 放大后继续来 10 秒真机数据
snap("③ 放大后继续来 10s")
wheel(-120, 6)
snap("④ 再滚轮缩回 x6")
wheel(-120, 20)
snap("⑤ 继续缩回 x20")
mon.btn_follow.setChecked(True)
snap("⑥ 跟随最新")

print("--- 放大 / 返回 往返 ---")
mon.btn_follow.setChecked(True)
feed(5)
snap("⑦ 跟随再喂 5s")
wheel(120, 8)
snap("⑧ 放大 x8")
mon._solo_plot(0)
snap("⑨ 双击进大图")
mon._restore_grid()
snap("⑩ 返回 4 图")
mon._turn_page(1)
mon._turn_page(-1)
snap("⑪ 翻页往返")

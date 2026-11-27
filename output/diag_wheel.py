"""滚轮缩放诊断：放大 -> 缩回 -> 点「跟随最新」三段，打印每段横轴范围。

只读诊断，不改产品代码。运行：.venv/Scripts/python.exe output/diag_wheel.py
"""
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
N = int(30 * FS)  # 30 s 数据，缓冲够长，允许往回翻
t = np.arange(N) / FS
vals = 10.0 * np.sin(2 * np.pi * 1.0 * t) + 50.0

mon = monitor_14ch.Monitor14()
mon.fs_eeg = mon.fs_fnirs = FS
for i, v in enumerate(vals):
    mon.push_frame(seq=i + 1, eeg_uv=[float(v), 0, 0, 0],
                   hbo=[0.0] * 10, hbr=[0.0] * 10, raw=None, eeg_n=1)
mon._tick(force=True)
app.processEvents()

p = mon.plots[0]
vb = p.getViewBox()


def snap(tag):
    mon._tick(force=True)
    app.processEvents()
    x0, x1 = vb.viewRange()[0]
    print(f"{tag:>26} | x=[{x0:8.3f},{x1:8.3f}] w={x1-x0:8.3f} "
          f"| follow={mon._follow} btn={mon.btn_follow.isChecked()} "
          f"| zoom_src={mon._zoom_src} | 其他图x0={mon.plots[1].getViewBox().viewRange()[0][0]:8.3f}")


def wheel(delta, n=1):
    for _ in range(n):
        class _Ev:
            def delta(self):
                return delta
            def pos(self):
                return QtCore.QPointF(100, 20)
            def accept(self):
                pass
        vb.wheelEvent(_Ev())
        app.processEvents()


snap("① 初始（跟随）")
wheel(120, 6)          # 连续放大 6 档
snap("② 滚轮放大 x6")
wheel(-120, 6)         # 原路缩回 6 档
snap("③ 滚轮缩回 x6")
wheel(120, 12)         # 放到最小窗
snap("④ 放到极限 x12")
wheel(-120, 30)        # 尽力往回缩
snap("⑤ 往回缩 x30")
mon.btn_follow.setChecked(True)
snap("⑥ 点「跟随最新」")
print(f"win_s={mon.win_s}  _abs_clock={mon._abs_clock}  _x_left={mon._x_left:.3f}")

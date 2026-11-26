from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ev1_paths import install  # noqa: E402
install()

from PyQt5 import QtWidgets  # noqa: E402
import monitor_14ch  # noqa: E402

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
mon = monitor_14ch.Monitor14()
mon.resize(1500, 950)
for k in range(400):
    mon.push_frame(seq=k + 1, eeg_uv=[50.0, -20.0, 10.0, 0.0],
                   hbo=[0.1 + 0.02 * (k % 10)] * 10,
                   hbr=[-0.05 + 0.01 * (k % 7)] * 10,
                   raw=[1000 + k % 50] * 20,
                   t_dev_ms=k * 10)
mon._ch_ok[mon.n_eeg:mon.n_total] = [True] * 10
mon._show_page(1)
mon.show()
app.processEvents()
mon._tick(force=True)
app.processEvents()
out = ROOT / "output" / "grid_page2.png"
mon.grab().save(str(out))
print(out)
print("lbl_page:", mon._lbl_page.text())
print("ylabels:", [(mon._ylbl_hi[i].text(), mon._ylbl_lo[i].text(),
                    mon._ylbl_hi[i].isVisible(), mon._ylbl_lo[i].isVisible())
                   for i in range(4, 8)])
mon.close()

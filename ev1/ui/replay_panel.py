"""CSV 回放：按原采样率推送到波形与指标面板。"""
from __future__ import annotations
import sys, csv
import numpy as np
from PyQt5 import QtWidgets, QtCore

import contract

class CsvReplayer(QtCore.QObject):
    tick = QtCore.pyqtSignal(dict)
    def __init__(self, path: str, speed: float = 1.0):
        super().__init__()
        self.rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        self.i = 0; self.speed = speed
        self.timer = QtCore.QTimer(); self.timer.timeout.connect(self._step)
    def start(self, interval_ms: int = 2):
        self.timer.start(max(1, int(interval_ms/self.speed)))
    def _step(self):
        if self.i >= len(self.rows): self.timer.stop(); return
        self.tick.emit(self.rows[self.i]); self.i += 1

def open_replay_windows(path: str, parent=None):
    """给主界面调用: 复用已有QApplication, 返回窗体列表(由调用方持有)."""
    from monitor_14ch import Monitor14
    from panels import MotionPanel, MetricsPanel
    mon = Monitor14(); mot = MotionPanel(); met = MetricsPanel()
    for w in (mon, mot, met): w.show()
    rp = CsvReplayer(path)
    def _on(row: dict):
        try:
            def num(key):
                """CSV 里没有这一列或为空 → NaN（无数据），不用 0/50/70 顶替。"""
                v = row.get(key)
                if v is None or str(v).strip() == "":
                    return float("nan")
                return float(v)

            eeg = [num(f"eeg{i+1}_uv") for i in range(contract.N_EEG)]
            hbo = [num("hbO")] * contract.N_FNIRS
            hbr = [num("hbR")] * contract.N_FNIRS
            acc = [num(k) for k in ("accel_x", "accel_y", "accel_z")]
            gyro = [num(k) for k in ("gyro_x", "gyro_y", "gyro_z")]
            has_acc = all(np.isfinite(acc))
            mon.push_frame(int(float(row.get("seq", 0))), eeg, hbo, hbr,
                           acc_xyz=acc if has_acc else None,
                           gyro_xyz=gyro if all(np.isfinite(gyro)) else None)
            if has_acc:
                mot.push(np.array(acc),
                         np.array(gyro) if all(np.isfinite(gyro)) else None)
            ba, br = num("brain_active"), num("brain_relax")
            fo, hr = num("focus"), num("hr_bpm")
            if all(np.isfinite(v) for v in (ba, br, fo, hr)):
                met.push(ba, br, fo, hr / 220 * 100, hr)
        except Exception: pass
    rp.tick.connect(_on); rp.start()
    return [mon, mot, met, rp]

def main(path: str):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    open_replay_windows(path)
    sys.exit(app.exec_())

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "verify_out.csv")

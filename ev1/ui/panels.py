"""运动姿态、状态指标、fNIRS 通道映射三个面板。"""
from __future__ import annotations
import time
from typing import Optional

import numpy as np
from PyQt5 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg


class MotionPanel(QtWidgets.QWidget):
    """运动姿态：三轴曲线 + 静止/活动占比。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("运动姿态 (S8)")
        self.fs = 100.0
        self.win_s = 10.0
        self.paused = False
        self.mode = "accel"
        self.buf = np.zeros((6, int(self.fs * 30)))
        self.att = np.zeros((3, int(self.fs * 30)))
        self.n_still = 0
        self.n_move = 0
        lay = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        self.cmb = QtWidgets.QComboBox()
        self.cmb.addItems(["加速度", "角速度", "姿态角(俯仰/横滚/偏航)"])
        self.cmb.currentIndexChanged.connect(self._switch)
        self.btn = QtWidgets.QPushButton("暂停")
        self.btn.setCheckable(True)
        self.btn.toggled.connect(lambda v: setattr(self, "paused", v))
        self.lbl = QtWidgets.QLabel("静止 --% | 活动 --%")
        bar.addWidget(self.cmb)
        bar.addWidget(self.btn)
        bar.addWidget(self.lbl)
        lay.addLayout(bar)
        self.plot = pg.PlotWidget(title="运动姿态 XYZ (X红/Y黄/Z蓝)")
        self.plot.showGrid(x=True, y=True)
        self.plot.setMouseEnabled(x=True, y=True)
        self.plot.addLegend()
        self.c = [self.plot.plot(pen=p, name=n) for p, n in
                  [("r", "X"), ("y", "Y"), ("b", "Z")]]
        lay.addWidget(self.plot, stretch=3)
        # 环形占比: 用饼图三片 (静止/活动) 简化实现
        self.pie = pg.PlotWidget(title="静止/活动占比")
        self.pie.setAspectLocked(True)
        self.pie.hideAxis("left")
        self.pie.hideAxis("bottom")
        lay.addWidget(self.pie, stretch=1)
        self.t = QtCore.QTimer(self)
        self.t.timeout.connect(self._tick)
        self.t.start(100)

    def _switch(self, i):
        self.mode = ["accel", "gyro", "att"][i]
        titles = {"accel": "加速度 XYZ", "gyro": "角速度 XYZ",
                  # 偏航需要陀螺积分/磁力计，目前没有解算，不画恒 0 的假曲线
                  "att": "姿态角 俯仰/横滚（偏航未解算）"}
        self.plot.setTitle(f"运动姿态 {titles[self.mode]} (X红/Y黄/Z蓝)")

    def push(self, acc_xyz, gyro_xyz=None, att_rpy=None):
        """与波形同节拍调用，共用统一时间轴。"""
        acc_xyz = np.asarray(acc_xyz, dtype=float).reshape(3)
        gyro_xyz = (np.asarray(gyro_xyz, dtype=float).reshape(3)
                    if gyro_xyz is not None else np.zeros(3))
        self.buf = np.roll(self.buf, -1, axis=1)
        self.buf[:, -1] = np.concatenate([acc_xyz, gyro_xyz])
        if att_rpy is None:
            try:
                from imu import attitude_rpy
                att_rpy = attitude_rpy(acc_xyz, gyro_xyz)
            except Exception:
                att_rpy = np.zeros(3)
        self.att = np.roll(self.att, -1, axis=1)
        self.att[:, -1] = np.asarray(att_rpy, dtype=float).reshape(3)
        try:
            from imu import still_active
            still = bool(still_active(acc_xyz, gyro_xyz))
        except Exception:
            still = float(np.linalg.norm(acc_xyz - np.array([0, 0, 1.0]))) < 0.3
        if still:
            self.n_still += 1
        else:
            self.n_move += 1

    def _tick(self):
        if self.paused:
            return
        n = int(self.fs * self.win_s)
        t = np.arange(n) / self.fs
        src = {"accel": self.buf[:3], "gyro": self.buf[3:],
               "att": self.att}[self.mode]
        nrows = 2 if self.mode == "att" else 3   # 姿态角只有俯仰/横滚两路是算出来的
        for i in range(3):
            self.c[i].setData(t, src[i, -n:] if i < nrows else [], [])
        tot = max(1, self.n_still + self.n_move)
        self.pie.clear()
        if self.n_still + self.n_move == 0:
            # 一帧姿态数据都没有时什么都不画。旧实现画 100% 静止的占位环，
            # 看上去像"测出来一动不动"，其实是没数据。
            self.lbl.setText("等待姿态数据…")
            return
        self.lbl.setText(f"静止 {self.n_still/tot:.0%} | 活动 {self.n_move/tot:.0%}")
        try:
            from PyQt5 import QtGui as _QG, QtCore as _QC
            import math
            vals = [self.n_still / tot, self.n_move / tot]
            brushes = ["g", "r"]
            start = 0.0
            for frac, brush in zip(vals, brushes):
                if frac <= 0:
                    continue
                pts = [(0, 0)]
                for k in range(17):
                    a = start + frac * 2 * math.pi * k / 16
                    pts.append((math.cos(a), math.sin(a)))
                poly = QtWidgets.QGraphicsPolygonItem(
                    _QG.QPolygonF([_QC.QPointF(x, y) for x, y in pts]))
                poly.setBrush(pg.mkBrush(brush))
                self.pie.addItem(poly)
                start += frac * 2 * math.pi
            self.pie.setXRange(-1.2, 1.2)
            self.pie.setYRange(-1.2, 1.2)
        except Exception as e:
            self.lbl.setText(f"占比图绘制失败: {e}")


class MetricsPanel(QtWidgets.QWidget):
    """状态指标：脑激活/放松/专注/心率，数字 + 环形 + 趋势。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("状态指标 (S9)")
        self.labs = {}
        self.dials = {}
        lay = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout()
        for j, (k, title) in enumerate([("brain_active", "脑激活"), ("brain_relax", "脑放松"),
                                        # 硬件没有 PPG：心率是用 fNIRS 码值均值代出来的，
                                        # 手册 §S9 明确"无生理意义、只看趋势"，标签就得这么写
                                        ("focus", "专注度"),
                                        ("hr_bpm", "心率bpm·码值代PPG")]):
            lb = QtWidgets.QLabel(f"{title}: --")
            dial = QtWidgets.QProgressBar()
            dial.setRange(0, 100)
            dial.setFormat("%v")
            self.labs[k] = lb
            self.dials[k] = dial
            grid.addWidget(QtWidgets.QLabel(title), 0, j)
            grid.addWidget(dial, 1, j)
            grid.addWidget(lb, 2, j)
        lay.addLayout(grid)
        self.plot = pg.PlotWidget(title="指标趋势 (≥1Hz刷新)")
        self.curves = {k: self.plot.plot(pen=p) for k, p in
                       zip(self.labs, "rgby")}
        self.hist = {k: [] for k in self.labs}
        lay.addWidget(self.plot)

    def push(self, active, relax, focus, hr01, bpm):
        """推一次指标。None/NaN 表示"这一项还算不出来"，显示 --，不画数。

        旧实现在算不出来时显示 50.0 / 0.0bpm，看起来像测到了，其实是占位。
        """
        vals = {"brain_active": active, "brain_relax": relax,
                "focus": focus, "hr_bpm": bpm}
        for k, v in vals.items():
            label = {"brain_active": "脑激活", "brain_relax": "脑放松",
                     "focus": "专注度", "hr_bpm": "心率bpm·码值代PPG"}[k]
            ok = v is not None and np.isfinite(float(v))
            if not ok:
                self.labs[k].setText(f"{label}: --")
                # 0 会让进度条看起来像"读数是 0"，这里清空而不是归零
                self.dials[k].setValue(0)
                self.dials[k].setFormat("--")
                self.hist[k].append(float("nan"))
                self.hist[k] = self.hist[k][-300:]
                self.curves[k].setData(self.hist[k])
                continue
            v = float(v)
            if k == "hr_bpm":
                self.labs[k].setText(f"{label}: {v:.1f}bpm ({min(v,220)/220*100:.0f}分)")
                self.dials[k].setFormat("%v")
                self.dials[k].setValue(int(min(max(v / 220 * 100, 0), 100)))
            else:
                self.labs[k].setText(f"{label}: {v:.1f}")
                self.dials[k].setFormat("%v")
                self.dials[k].setValue(int(min(max(v, 0), 100)))
            self.hist[k].append(v)
            self.hist[k] = self.hist[k][-300:]
            self.curves[k].setData(self.hist[k])


class FnirsMapPanel(QtWidgets.QWidget):
    """fNIRS 通道映射（S4）：按甲方坐标表画光源/探测器位置与 10 个通道。

    坐标只有一个来源：`ev1/config/probe_coordinates.json`（由 config_loader 读）。
    甲方没填（confirmed=false）时**不画假布局**，只把"待甲方 S4 坐标表"和
    "CHi = 源1-探i"的通道口径写清楚 —— 画一张看起来很像的示意图，现场会拿它
    去核硬件，比空着更糟（合同 Q8 就是这个状态）。

    质量列接 monitor 的 fnirs_quality（正常/饱和/暗噪声/异常），一处看图就能
    同时判断"这个通道接的是哪对源探"和"它现在好不好"。
    """

    #: 质量 → 颜色。与波形区状态栏同一套语义，现场不用记两套色。
    _Q_COLOR = {"正常": "#2e7d32", "饱和": "#e08a00", "暗噪声": "#1565c0",
                "异常": "#c62828", "未标定": "#757575", "--": "#9e9e9e"}
    _AXES = ("x", "y", "z")

    def __init__(self, quality_fn=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("fNIRS 通道映射 (S4)")
        self.resize(820, 680)
        self._quality_fn = quality_fn
        self._quality: list[str] = []
        lay = QtWidgets.QVBoxLayout(self)

        head = QtWidgets.QHBoxLayout()
        self.lbl_state = QtWidgets.QLabel("正在读取坐标…")
        self.lbl_state.setWordWrap(True)
        head.addWidget(self.lbl_state, 1)
        self.btn_reload = QtWidgets.QPushButton("重新读取坐标")
        self.btn_reload.clicked.connect(self.refresh)
        head.addWidget(self.btn_reload)
        lay.addLayout(head)

        self.plot = pg.PlotWidget(title="S4 源-探位置与通道映射")
        self.plot.setAspectLocked(True)
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        lay.addWidget(self.plot, 3)

        self.tbl = QtWidgets.QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["通道", "光源", "探测器", "源-探距离(mm)", "质量"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setMaximumHeight(240)
        lay.addWidget(self.tbl, 1)

        if quality_fn is not None:
            # 质量每 1 s 同步一次即可：它不是用来抓瞬态的，是让人把图和通道对上号。
            self._t_q = QtCore.QTimer(self)
            self._t_q.timeout.connect(self._pull_quality)
            self._t_q.start(1000)
        self.refresh()

    # ---------------- 读坐标 ----------------
    def _load(self) -> tuple[Optional[dict], str, str]:
        """返回 (probe_from_config 的结果, 状态文案, 错误文案)。"""
        try:
            import config_loader
            cfg = config_loader.load_probe_coordinates()
        except Exception as e:  # noqa: BLE001 - 读不到坐标要显式说出来
            return None, "", f"坐标文件读不到：{e}"
        probe = cfg.get("probe") or {}
        status = str(probe.get("status") or "")
        src = str(probe.get("source") or "")
        if not probe.get("confirmed"):
            why = "；".join(x for x in (src, status) if x) or "未填 confirmed=true"
            return None, (f"<b style='color:#c25e00'>待甲方 S4 布局坐标表</b>（合同 Q8）："
                          f"{why}。填写 ev1/config/probe_coordinates.json 后点"
                          f"「重新读取坐标」，无需重启。"), ""
        try:
            got = config_loader.probe_from_config()
        except Exception as e:  # noqa: BLE001 - 坐标填了但不合法, 错误要原样显示
            return None, "", f"坐标表填写有误：{e}"
        if not got:
            return None, "", "坐标表 confirmed=true 但读不出 source/detector"
        return got, "", ""

    # ---------------- 绘制 ----------------
    def refresh(self):
        got, pending, err = self._load()
        self.plot.clear()
        if err:
            self.lbl_state.setText(f"<b style='color:#c62828'>{err}</b>")
            self._fill_table(None)
            return
        if got is None:
            self.lbl_state.setText(pending)
            ti = pg.TextItem("待甲方 S4 坐标表\n（不画假布局）", color=(200, 94, 0),
                             anchor=(0.5, 0.5))
            self.plot.addItem(ti)
            ti.setPos(0, 0)
            self._fill_table(None)
            return

        src = np.asarray(got["source"], dtype=float)      # (1,3)
        det = np.asarray(got["detector"], dtype=float)    # (10,3)
        pts = np.vstack([src, det])
        # 2D 投影：取坐标跨度最大的两个轴，避免把"薄片"投影成一条线。
        axis_idx = np.argsort(pts.std(axis=0))[::-1][:2]
        axis_idx = sorted(axis_idx)                        # (x,y) 顺序显示更自然
        self.plot.setLabel("bottom", f"{self._AXES[axis_idx[0]]} (mm)")
        self.plot.setLabel("left", f"{self._AXES[axis_idx[1]]} (mm)")

        s2 = src[:, axis_idx]
        d2 = det[:, axis_idx]
        # 源-探连线就是"一个通道"：哪个探测器连到这个源，就是哪个通道。
        for i, d in enumerate(d2):
            q = self._quality[i] if i < len(self._quality) else ""
            color = self._Q_COLOR.get(q, "#7b1fa2")
            self.plot.plot([s2[0, 0], d[0]], [s2[0, 1], d[1]],
                           pen=pg.mkPen(color=color, width=1.5, style=QtCore.Qt.DashLine))
            self.plot.plot([d[0]], [d[1]], pen=None, symbol="o", symbolSize=12,
                           symbolBrush=pg.mkBrush(color), symbolPen=pg.mkPen("#37474f"))
            mid = ((s2[0] + d) / 2.0)
            ti = pg.TextItem(f"CH{i + 1}", color=(60, 60, 60), anchor=(0.5, 1.2))
            self.plot.addItem(ti)
            ti.setPos(float(mid[0]), float(mid[1]))
        self.plot.plot([s2[0, 0]], [s2[0, 1]], pen=None, symbol="star", symbolSize=22,
                       symbolBrush=pg.mkBrush("#ef6c00"), symbolPen=pg.mkPen("#4e342e"))
        ti = pg.TextItem("光源 S1", color=(239, 108, 0), anchor=(0.5, -0.4))
        self.plot.addItem(ti)
        ti.setPos(float(s2[0, 0]), float(s2[0, 1]))

        dist = np.linalg.norm(det - src, axis=1)
        self.lbl_state.setText(
            f"坐标来源：{config_loader_path_hint()}　坐标系与单位按甲方坐标表；"
            f"共 1 光源 + {len(det)} 探测器 = {len(det)} 通道，"
            f"源-探距离 {dist.min():.1f}~{dist.max():.1f} mm。"
            f"虚线颜色 = 该通道当前质量（绿正常/橙饱和/蓝暗噪声/红异常）")
        self._fill_table(det, src, dist)

    def _fill_table(self, det, src=None, dist=None):
        n = 10
        self.tbl.setRowCount(n)
        for i in range(n):
            cells = (f"CH{i + 1}", "S1", f"D{i + 1}",
                     f"{float(dist[i]):.1f}" if det is not None and dist is not None else "—",
                     (self._quality[i] if i < len(self._quality) else "—"))
            for c, text in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(text)
                if c == 0:
                    it.setTextAlignment(QtCore.Qt.AlignCenter)
                if c == 4:
                    color = self._Q_COLOR.get(text)
                    if color:
                        it.setForeground(QtGui.QColor(color))
                self.tbl.setItem(i, c, it)

    def set_quality(self, quality):
        """外部直接灌一组成绩（10 路状态），用于自检与手动刷新。"""
        self._quality = list(quality or [])
        self.refresh()

    def _pull_quality(self):
        try:
            q = list(self._quality_fn() or [])
        except Exception:  # noqa: BLE001 - 取质量失败不该影响看图
            return
        if q != self._quality:
            self._quality = q
            self.refresh()


def config_loader_path_hint() -> str:
    """坐标文件的可读路径（出错时也能看出读的是哪一份）。"""
    try:
        import config_loader
        return str(config_loader.PROBE_FILE)
    except Exception:  # noqa: BLE001
        return "ev1/config/probe_coordinates.json"

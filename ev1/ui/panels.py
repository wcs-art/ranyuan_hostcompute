"""运动姿态、状态指标、fNIRS 通道映射三个面板。"""
from __future__ import annotations
import os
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


class ProbeCoordDialog(QtWidgets.QDialog):
    """源探坐标可视化编辑 —— 甲方用，不需要改代码、不手写 JSON。

    单位 mm，SNIRF 右手系：X 向右、**Y 向前（前额凸起方向）**、Z 向上。
    Y 现在是固定占位值（默认 10.0，8 个点相同），只为导出后 3D 视图能分辨，
    不是测量值；甲方填完实测值并勾选“已确认”后才会写 confirmed=true，
    SNIRF 几何标签随之变成 confirmed。
    保存走 config_loader.save_probe_coordinates()，校验失败不落盘。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("编辑源探坐标 (S4)")
        self.resize(560, 460)
        import config_loader
        self._loader = config_loader
        self._path = config_loader.PROBE_FILE
        cfg = config_loader.load_probe_coordinates()
        probe = cfg.get("probe") or {}
        src = probe.get("sourcePos3D") or [[0.0, 0.0, 0.0]]
        det = probe.get("detectorPos3D") or [[0.0, 0.0, 0.0]]
        self._n_src = len(src)
        rows = ([("光源 S%d" % (i + 1), src[i]) for i in range(len(src))]
                + [("探测器 D%d" % (i + 1), det[i]) for i in range(len(det))])

        lay = QtWidgets.QVBoxLayout(self)
        tip = QtWidgets.QLabel(
            "单位 mm。X 向右、<b>Y 向前（前额凸起方向）</b>、Z 向上。<br>"
            "Y 现在是固定占位值 <b>10.0</b>（8 个点相同），只为导出后 3D 视图能分辨，"
            "<b>不是实测</b>；填了真实 Y 再勾选下面的“已确认”。")
        tip.setWordWrap(True)
        lay.addWidget(tip)

        self.tbl = QtWidgets.QTableWidget(len(rows), 4)
        self.tbl.setHorizontalHeaderLabels(["位置", "X (mm)", "Y (mm)", "Z (mm)"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setColumnWidth(0, 110)
        self.spins = []
        for r, (name, xyz) in enumerate(rows):
            it = QtWidgets.QTableWidgetItem(name)
            it.setFlags(QtCore.Qt.ItemIsEnabled)
            self.tbl.setItem(r, 0, it)
            spin_row = []
            for c in range(3):
                sp = QtWidgets.QDoubleSpinBox()
                sp.setDecimals(1)
                sp.setRange(-500.0, 500.0)
                sp.setSingleStep(1.0)
                sp.setSuffix("")           # 单位在表头，避免每格重复
                try:
                    sp.setValue(float(xyz[c]))
                except (TypeError, ValueError, IndexError):
                    sp.setValue(0.0)
                self.tbl.setCellWidget(r, c + 1, sp)
                spin_row.append(sp)
            self.spins.append(spin_row)
        self.tbl.resizeRowsToContents()
        lay.addWidget(self.tbl, 1)

        self.chk = QtWidgets.QCheckBox("这组坐标已由甲方确认（写入 confirmed=true）")
        self.chk.setChecked(bool(probe.get("confirmed")))
        lay.addWidget(self.chk)

        self.lbl_path = QtWidgets.QLabel(f"保存位置：{self._path}")
        self.lbl_path.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.lbl_path.setStyleSheet("color:#8ea8c1;")
        lay.addWidget(self.lbl_path)

        btns = QtWidgets.QHBoxLayout()
        btns.addStretch(1)
        self.btn_save = QtWidgets.QPushButton("保存")
        self.btn_save.setDefault(True)
        self.btn_save.clicked.connect(self._save)
        self.btn_cancel = QtWidgets.QPushButton("取消")
        self.btn_cancel.clicked.connect(self.reject)
        btns.addWidget(self.btn_save)
        btns.addWidget(self.btn_cancel)
        lay.addLayout(btns)

    def _save(self):
        vals = [[sp.value() for sp in row] for row in self.spins]
        src, det = vals[:self._n_src], vals[self._n_src:]
        try:
            path = self._loader.save_probe_coordinates(
                src, det, confirmed=self.chk.isChecked())
        except Exception as e:  # noqa: BLE001 - 失败必须让甲方看到原因
            QtWidgets.QMessageBox.warning(
                self, "保存失败",
                f"{type(e).__name__}: {e}\n\n配置文件未被修改。")
            return
        note = ("已保存并标记为已确认。" if self.chk.isChecked()
                else "已保存，但仍标记为未确认（confirmed=false），SNIRF 里会写几何未验证。")
        QtWidgets.QMessageBox.information(
            self, "已保存", f"{note}\n\n{path}\n\n映射图会自动重新读取。")
        self.accept()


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
    _Q_COLOR = {"正常": "#34d399", "饱和": "#fbbf24", "暗噪声": "#60a5fa",
                "异常": "#f87171", "未标定": "#94a3b8", "--": "#9e9e9e",
                "好": "#34d399", "中": "#fbbf24", "差": "#f87171"}
    #: 10 条通道固定识别色：线色和图上 CH 标签同色，表格质量列仍用质量色。
    _CH_COLORS = ("#ffd54f", "#4fc3f7", "#81c784", "#ff8a65", "#ba68c8",
                  "#4db6ac", "#f06292", "#aed581", "#7986cb", "#ffb74d")
    _AXES = ("x", "y", "z")

    def __init__(self, quality_fn=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("fNIRS 通道映射 (S4)")
        self.resize(820, 760)
        self._quality_fn = quality_fn
        self._quality: list[str] = []
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(10)

        head = QtWidgets.QHBoxLayout()
        head.setSpacing(8)
        self.lbl_state = QtWidgets.QLabel("正在读取坐标…")
        self.lbl_state.setWordWrap(True)
        self.lbl_state.setStyleSheet("color:#c3d7ea; font-size:8.5pt;")
        head.addWidget(self.lbl_state, 1)
        self.btn_reload = QtWidgets.QPushButton("重新读取坐标")
        self.btn_reload.clicked.connect(self.refresh)
        head.addWidget(self.btn_reload)
        self.btn_open_cfg = QtWidgets.QPushButton("打开正式坐标表")
        self.btn_open_cfg.clicked.connect(self.open_formal_config)
        head.addWidget(self.btn_open_cfg)
        # 甲方不用改代码/手写 JSON：直接在表里填 Y 并保存。
        self.btn_edit_cfg = QtWidgets.QPushButton("编辑坐标")
        self.btn_edit_cfg.setToolTip("按表格填 X/Y/Z（mm），保存即写入 probe_coordinates.json")
        self.btn_edit_cfg.clicked.connect(self.edit_coordinates)
        head.addWidget(self.btn_edit_cfg)
        lay.addLayout(head)

        self.plot = pg.PlotWidget(title="S4 源-探位置与通道映射")
        self.plot.setAspectLocked(True)
        self.plot.setBackground("#081522")
        self.plot.setTitle("S4 源-探位置与通道映射", color="#e9f2ff", size="11pt")
        self.plot.showGrid(x=True, y=True, alpha=0.14)
        self.plot.getViewBox().setBorder(pg.mkPen("#16324c"))
        self.plot.setStyleSheet(
            "PlotWidget{background:#0c1d31;border:1px solid #1d3a56;border-radius:12px;}")
        self.plot.setViewportMargins(8, 8, 8, 8)
        for _ax in ("left", "bottom"):
            a = self.plot.getAxis(_ax)
            a.setPen(pg.mkPen("#2b4a65"))
            a.setTextPen(pg.mkPen("#9fb8d0"))
            a.setStyle(tickFont=QtGui.QFont("Microsoft YaHei UI", 8))
        lay.addWidget(self.plot, 3)

        self.tbl = QtWidgets.QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["数据通道", "光源", "探测器", "源-探距离(mm)", "质量"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setShowGrid(False)
        self.tbl.setAlternatingRowColors(True)
        # 10 条通道必须一屏看全，不能让后面 6 条藏在滚动条下面。
        self.tbl.setMinimumHeight(270)
        self.tbl.setMaximumHeight(270)
        self.tbl.setColumnWidth(0, 118)
        lay.addWidget(self.tbl, 0)

        if quality_fn is not None:
            # 质量每 1 s 同步一次即可：它不是用来抓瞬态的，是让人把图和通道对上号。
            self._t_q = QtCore.QTimer(self)
            self._t_q.timeout.connect(self._pull_quality)
            self._t_q.start(1000)
        # 配置文件是唯一事实源：外部改 probe_coordinates.json / probe_preview.json
        # 后 1 秒内自动重画，不需要重启上位机，也不需要改代码。
        self._cfg_sig = self._config_signature()
        self._t_cfg = QtCore.QTimer(self)
        self._t_cfg.timeout.connect(self._watch_config)
        self._t_cfg.start(1000)
        self.refresh()

    # ---------------- 配置文件热更新 ----------------
    @staticmethod
    def _config_files():
        """返回正式坐标表和界面示意表；路径只由 config_loader 给，不写死第二份。"""
        try:
            import config_loader
            return [config_loader.PROBE_FILE, config_loader.PREVIEW_FILE]
        except Exception:  # noqa: BLE001 - 面板不能因找不到 loader 而打不开
            from pathlib import Path
            cfg = Path(__file__).resolve().parents[1] / "config"
            return [cfg / "probe_coordinates.json", cfg / "probe_preview.json"]

    def _config_signature(self):
        """mtime+size 变化即认为配置被改过；不缓存坐标内容。"""
        sig = []
        for p in self._config_files():
            try:
                st = os.stat(str(p))
                sig.append((str(p), int(st.st_mtime_ns), int(st.st_size)))
            except OSError:
                sig.append((str(p), None, None))
        return tuple(sig)

    def _watch_config(self):
        sig = self._config_signature()
        if sig == getattr(self, "_cfg_sig", None):
            return
        self._cfg_sig = sig
        self.refresh()
        self.lbl_state.setToolTip("检测到配置文件变化，已自动重新读取。")

    def open_formal_config(self):
        """直接打开正式坐标表；甲方坐标/通道编号只改这一个文件。"""
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self._config_files()[0])))

    def edit_coordinates(self):
        """可视化编辑源探坐标；保存后立刻按新坐标重画。"""
        dlg = ProbeCoordDialog(self)
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            self._cfg_sig = self._config_signature()
            self.refresh()

    # ---------------- 读坐标 ----------------
    def _load(self) -> tuple[Optional[dict], str, str]:
        """返回 (布局, 状态文案, 错误文案)。

        正式坐标（confirmed=true）优先，走 SNIRF 同一份数据；未冻结时改用
        甲方示意图的 XZ 估读做界面示意布局，但显式标 is_preview=True，
        绝不进 SNIRF。两类数据的区别必须在界面上说清楚。
        """
        try:
            import config_loader
            cfg = config_loader.load_probe_coordinates()
        except Exception as e:  # noqa: BLE001 - 读不到坐标要显式说出来
            return None, "", f"坐标文件读不到：{e}"
        probe = cfg.get("probe") or {}
        if probe.get("confirmed"):
            try:
                got = config_loader.probe_from_config()
            except Exception as e:  # noqa: BLE001 - 坐标填了但不合法, 错误要原样显示
                return None, "", f"坐标表填写有误：{e}"
            if not got:
                return None, "", "坐标表 confirmed=true 但读不出 source/detector"
            got["is_preview"] = False
            return got, "", ""
        # 正式坐标未冻结：退到示意布局（仅供界面看通道-源探对应关系）
        try:
            preview = config_loader.probe_preview_from_config()
        except Exception as e:  # noqa: BLE001 - 示意布局填错也要显示原文
            return None, "", f"示意布局填写有误：{e}"
        if preview is None:
            status = str(probe.get("status") or "")
            src = str(probe.get("source") or "")
            why = "；".join(x for x in (src, status) if x) or "未填 confirmed=true"
            return None, (f"<b style='color:#ffb454'>待甲方 S4 布局坐标表</b>（合同 Q8）："
                          f"{why}。点右上「编辑坐标」按表格填 X/Y/Z（mm）并勾选已确认，"
                          f"无需改代码或手写 JSON。"), ""
        preview["is_preview"] = True
        return preview, "", ""

    # ---------------- 绘制 ----------------
    def refresh(self):
        got, pending, err = self._load()
        self.plot.clear()
        if err:
            self.lbl_state.setText(f"<b style='color:#ff8a8a'>{err}</b>")
            self._fill_table(None)
            return
        if got is None:
            self.lbl_state.setText(pending)
            ti = pg.TextItem("待甲方 S4 坐标表\n（不画假布局）", color="#ffb454",
                             anchor=(0.5, 0.5))
            self.plot.addItem(ti)
            ti.setPos(0, 0)
            self._fill_table(None)
            return

        src = np.asarray(got["source"], dtype=float)      # (S,3)；示意时 Y 列为 NaN
        det = np.asarray(got["detector"], dtype=float)    # (D,3)
        ch_map = got.get("channel_map")                    # [(源1基,探1基), ...] 或 None
        is_preview = bool(got.get("is_preview"))
        # 2D 投影。示意数据没有 Y（NaN），固定画 X-Z；正式 3D 取跨度最大的两轴。
        if is_preview:
            axis_idx = (0, 2)
        else:
            pts = np.vstack([src, det])
            axis_idx = tuple(sorted(np.argsort(pts.std(axis=0))[::-1][:2]))
        self.plot.setLabel("bottom", f"{self._AXES[axis_idx[0]]} (mm)")
        self.plot.setLabel("left", f"{self._AXES[axis_idx[1]]} (mm)")

        s2 = src[:, axis_idx]
        d2 = det[:, axis_idx]
        # 光源与探测器本体：分别画符号 + 编号，看清 4×4 布局。
        for si, sp in enumerate(s2, 1):
            self.plot.plot([sp[0]], [sp[1]], pen=None, symbol="star", symbolSize=22,
                           symbolBrush=pg.mkBrush("#ef6c00"), symbolPen=pg.mkPen("#4e342e"))
            ti = pg.TextItem(f"S{si}", color="#ff9f43", anchor=(0.5, -0.4))
            self.plot.addItem(ti)
            ti.setPos(float(sp[0]), float(sp[1]))
        for di, dp in enumerate(d2, 1):
            self.plot.plot([dp[0]], [dp[1]], pen=None, symbol="o", symbolSize=11,
                           symbolBrush=pg.mkBrush("#90a4ae"), symbolPen=pg.mkPen("#37474f"))
            ti = pg.TextItem(f"D{di}", color="#9fb8d0", anchor=(0.5, -0.3))
            self.plot.addItem(ti)
            ti.setPos(float(dp[0]), float(dp[1]))

        # 通道连线：一条线 = 一对源-探，配对来自 channelMap；
        # 线色和 CH 标签固定按通道编号上色，不随质量变；质量只在表格列里表示。
        pairs = ch_map or [(1, i + 1) for i in range(len(det))]
        for i, (s1, d1) in enumerate(pairs):
            sp, dp = s2[s1 - 1], d2[d1 - 1]
            color = self._CH_COLORS[i % len(self._CH_COLORS)]
            self.plot.plot([sp[0], dp[0]], [sp[1], dp[1]],
                           pen=pg.mkPen(color=color, width=2.2, style=QtCore.Qt.DashLine))
            mid = (sp + dp) / 2.0
            ti = pg.TextItem(f"CH{i + 1}", color=color, anchor=(0.5, 1.2))
            self.plot.addItem(ti)
            ti.setPos(float(mid[0]), float(mid[1]))

        # 距离按配对表算；示意是 XZ 两维（Y=NaN），只算投影距离，绝不当真实 3D 距离。
        dist = []
        for s1, d1 in pairs:
            diff = det[d1 - 1] - src[s1 - 1]
            dist.append(float(np.linalg.norm(diff[~np.isnan(diff)])))
        is_preview = bool(got.get("is_preview"))
        if is_preview:
            self.lbl_state.setText(
                "<b style='color:#ffb454'>示意布局 · 非甲方冻结坐标</b>："
                f"{got.get('source_label', '甲方示意图估读')}。"
                f"{len(src)} 光源 × {len(det)} 探测器，按甲方时序图的 {len(pairs)} 条配对画出。"
                f"CH1~CH{len(pairs)} = 数据 fNIRS1~fNIRS{len(pairs)}（一一对应）。"
                f"X-Z 投影距离 {min(dist):.1f}~{max(dist):.1f} mm（非真实 3D 距离，不可用于核硬件）。"
                "线色/CH 标签按通道固定色，质量在表格列；"
                "点右上「编辑坐标」填好 X/Y/Z（mm）并勾选已确认，即切换为验收布局。")
        else:
            self.lbl_state.setText(
                f"坐标来源：{config_loader_path_hint()}　坐标系与单位按甲方坐标表；"
                f"共 {len(src)} 光源 + {len(det)} 探测器 = {len(pairs)} 通道，"
                f"CH1~CH{len(pairs)} = 数据 fNIRS1~fNIRS{len(pairs)}（一一对应），"
                f"源-探距离 {min(dist):.1f}~{max(dist):.1f} mm。"
                f"线色/CH 标签按通道固定色，质量在表格列（绿好、橙中、红差）。")
        self._fill_table(pairs, dist)

    def _fill_table(self, pairs, dist=None):
        pairs = pairs or [(1, i + 1) for i in range(10)]  # 无坐标时给出 10 行占位口径
        n = len(pairs)
        self.tbl.setRowCount(n)
        for i, (s1, d1) in enumerate(pairs):
            cells = (f"fNIRS{i + 1}/CH{i + 1}", f"S{s1}", f"D{d1}",
                     f"{float(dist[i]):.1f}" if dist is not None else "—",
                     (self._quality[i] if i < len(self._quality) else "—"))
            for c, text in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(text)
                if c == 0:
                    it.setTextAlignment(QtCore.Qt.AlignCenter)
                    it.setForeground(QtGui.QColor(self._CH_COLORS[i % len(self._CH_COLORS)]))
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

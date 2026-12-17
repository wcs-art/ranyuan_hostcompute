"""EEG 波形设置和离线文件入口。"""
from pathlib import Path
from PyQt5 import QtCore, QtWidgets as W

from eeg_filter import EEGFilter, FilterSettings
from eeg_filtered_csv import export_offline, raw_columns


class OfflineJob(QtCore.QThread):
    def __init__(self, parent, args):
        super().__init__(parent)
        self.args = args
        self.error = ""
        self.count = 0

    def run(self):
        try:
            self.count = export_offline(*self.args)
        except Exception as exc:
            self.error = str(exc)


class FilterDialog(W.QDialog):
    def __init__(self, parent, cfg, fs, active, save, recording):
        super().__init__(parent)
        self.setWindowTitle("EEG 信号处理")
        self.setMinimumWidth(440)
        self.fs = fs
        self.active = active
        box = W.QVBoxLayout(self)
        box.setSpacing(10)
        box.addWidget(W.QLabel(f"滤波采样率 {fs:g} Hz   ·   参与处理 {sum(active)} / {len(active)} 路"))
        self.master = W.QCheckBox("开启 EEG 滤波与重参考")
        self.master.setChecked(cfg.enabled)
        box.addWidget(self.master)
        group = W.QGroupBox("滤波参数")
        form = W.QFormLayout(group)
        form.setFieldGrowthPolicy(W.QFormLayout.AllNonFixedFieldsGrow)
        def choice(title, pairs, value):
            combo = W.QComboBox()
            for label, val in pairs:
                combo.addItem(label, val)
            combo.setCurrentIndex(combo.findData(value))
            form.addRow(title, combo)
            return combo
        def hz(title, values, current):
            return choice(title, [("关闭", 0)] + [(f"{v} Hz", v) for v in values], current)
        self.hp = hz("高通", [0.1, 0.3, 0.5, 1, 2], cfg.highpass)
        self.lp = hz("低通", [30, 35, 40, 45, 70], cfg.lowpass)
        self.notch = hz("工频陷波", [50, 60], cfg.notch)
        self.q = W.QSpinBox()
        self.q.setRange(10, 50)
        self.q.setValue(cfg.q)
        form.addRow("陷波 Q 值", self.q)
        self.notch.currentIndexChanged.connect(lambda i: self.q.setEnabled(i > 0))
        self.q.setEnabled(bool(cfg.notch))
        self.order = choice("Butterworth 阶数", [(f"{i} 阶", i) for i in (2, 4, 6)], cfg.order)
        self.ref = choice("软件重参考", [("关闭", 0), ("平均参考 CAR", -1)] +
                          [(f"EEG{i+1}", i+1) for i in range(len(active))], cfg.reference)
        self.ref.setToolTip("按采集掩码选取通道，隐藏曲线不会改变参考。指定通道自身相减后为零。")
        box.addWidget(group)
        self.save = W.QCheckBox("录制时另存实时滤波数据（.filtered.csv）")
        self.save.setChecked(save)
        box.addWidget(self.save)
        self.master.setDisabled(recording)
        for w in (group, self.save):
            w.setEnabled(cfg.enabled and not recording)
            self.master.toggled.connect(w.setEnabled)
        note = W.QLabel("录制期间参数锁定，可在主窗口切换视图。" if recording else
                        "录制时保留原始 CSV。实时滤波有相位延迟，沿用原始时间戳。")
        note.setWordWrap(True)
        box.addWidget(note)
        self.offline = W.QPushButton("用当前参数处理已有 CSV（离线零相位）…")
        self.offline.setEnabled(cfg.enabled and not recording)
        self.master.toggled.connect(self.offline.setEnabled)
        self.offline.clicked.connect(self.process_csv)
        box.addWidget(self.offline)
        controls = W.QDialogButtonBox()
        controls.addButton("应用", W.QDialogButtonBox.AcceptRole)
        controls.addButton("取消", W.QDialogButtonBox.RejectRole)
        controls.accepted.connect(self.validate)
        controls.rejected.connect(self.reject)
        box.addWidget(controls)

    def settings(self):
        return FilterSettings(self.master.isChecked(), self.hp.currentData(), self.lp.currentData(),
                              self.notch.currentData(), self.q.value(), self.order.currentData(),
                              self.ref.currentData())

    def validate(self):
        try:
            EEGFilter(self.settings(), self.fs, self.active)
        except ValueError as exc:
            W.QMessageBox.warning(self, "无法应用", str(exc))
            return
        self.accept()

    def process_csv(self):
        source, _ = W.QFileDialog.getOpenFileName(self, "选择原始记录", "", "CSV (*.csv)")
        if not source:
            return
        try:
            names = raw_columns(source)
            cfg = self.settings()
            options = W.QDialog(self)
            options.setWindowTitle("核对原始记录的采集参数")
            form = W.QFormLayout(options)
            rate = W.QSpinBox()
            rate.setRange(1, 32000)
            rate.setValue(round(self.fs))
            rate.setSuffix(" Hz")
            form.addRow("原始采样率", rate)
            enabled = W.QListWidget()
            for i, name in enumerate(names):
                item = W.QListWidgetItem(name, enabled)
                ok = len(self.active) != len(names) or self.active[i]
                item.setCheckState(QtCore.Qt.Checked if ok else QtCore.Qt.Unchecked)
            form.addRow("参与处理的通道", enabled)
            form.addRow(W.QLabel("请排除未启用的补零通道。缺失和过短的连续段留空。"))
            buttons = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
            buttons.accepted.connect(options.accept)
            buttons.rejected.connect(options.reject)
            form.addRow(buttons)
            if not options.exec_():
                return
            active = [enabled.item(i).checkState() == QtCore.Qt.Checked for i in range(len(names))]
            if not any(active):
                raise ValueError("请至少选择一个采集通道。")
            EEGFilter(cfg, rate.value(), active)
            suggested = str(Path(source).with_suffix(".zero_phase.csv"))
            target, _ = W.QFileDialog.getSaveFileName(self, "另存为新文件", suggested, "CSV (*.csv)")
            if not target:
                return
            job = OfflineJob(self, (source, target, cfg, rate.value(), active))
            busy = W.QProgressDialog("正在处理连续采样段…", "", 0, 0, self)
            busy.setWindowTitle("离线滤波")
            busy.setCancelButton(None)
            busy.setWindowFlag(QtCore.Qt.WindowCloseButtonHint, False)
            busy.setWindowModality(QtCore.Qt.ApplicationModal)
            busy.show()
            loop = QtCore.QEventLoop()
            job.finished.connect(loop.quit)
            job.start()
            loop.exec_()
            busy.close()
            if job.error:
                raise ValueError(job.error)
            W.QMessageBox.information(self, "完成", f"已输出 {job.count} 行有效滤波数据\n{target}")
        except Exception as exc:
            W.QMessageBox.warning(self, "离线处理失败", str(exc))

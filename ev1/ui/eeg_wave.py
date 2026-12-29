"""Monitor14 的 EEG 派生视图。数据、序号与时钟均从原始缓冲读取。"""
from dataclasses import replace

import numpy as np
from PyQt5 import QtCore, QtWidgets
import pyqtgraph as pg

import contract
import device_frame
from eeg_filter import FilterSettings, EEGFilter, LiveWave
from eeg_filter_panel import FilterDialog
from eeg_filtered_csv import LiveCSV


class EEGWaveMixin:
    def _init_eeg_controls(self, layout):
        self.filter_cfg = FilterSettings()
        self.save_filtered = False
        self._filtered_file = None
        self._filter_breaks = []
        self._voltage_view = QtWidgets.QComboBox()
        self._voltage_view.addItems(["电极端折算电压", "ADS 输入端电压"])
        self._voltage_view.setAccessibleName("EEG 显示电压")
        self._voltage_view.currentIndexChanged.connect(self._voltage_changed)
        self._filter_view = QtWidgets.QComboBox()
        self._filter_view.addItems(["原始波形", "滤波波形", "原始 / 滤波对比"])
        self._filter_view.setCurrentIndex(1)
        self._filter_view.currentIndexChanged.connect(self._view_changed)
        self.btn_filter = QtWidgets.QPushButton("EEG 滤波…")
        self.btn_filter.clicked.connect(self._edit_filter)
        self.filter_status = QtWidgets.QLabel()
        self.filter_status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        layout.addWidget(self._voltage_view)
        layout.addWidget(self.btn_filter)
        layout.addWidget(self._filter_view)
        layout.addWidget(self.filter_status, 10)

    def _init_comparison(self, colors):
        # 不改既有图例、通道索引及 fNIRS 右轴。虚线只在对比模式出现。
        self._raw_compare = {}
        for plot in self.plots[:self.n_eeg] + [self._big]:
            self._raw_compare[plot] = plot.plot(
                pen=pg.mkPen("#62cdf5", style=QtCore.Qt.DashLine), dynamicRangeLimit=None)
        self._overlay_raw = []
        for i in range(self.n_eeg):
            item = pg.PlotDataItem(pen=pg.mkPen(colors[i % len(colors)], style=QtCore.Qt.DashLine))
            self._overlay.addItem(item)
            self._overlay_raw.append(item)
        for item in list(self._raw_compare.values()) + self._overlay_raw:
            item.setZValue(-1)
            item.hide()
        self._setup_filter_source(None)

    def _setup_filter_source(self, receiver):
        cfg = contract.load_run_config()
        # 在接入时记录解码器实际使用的前置增益，回看时不再读取可变化的配置文件。
        self._preamp = device_frame.current_gain()[2]
        unknown = getattr(self, "unit_unknown", False)
        self._voltage_view.setEnabled(not unknown)
        with QtCore.QSignalBlocker(self._voltage_view):
            if unknown and self._voltage_view.currentIndex() >= 0:
                self._last_voltage_view = self._voltage_view.currentIndex()
                self._voltage_view.setPlaceholderText("文本原始值")
                self._voltage_view.setCurrentIndex(-1)
            elif not unknown and self._voltage_view.currentIndex() < 0:
                self._voltage_view.setCurrentIndex(self._last_voltage_view)
        self._voltage_view.setToolTip(
            "文本链路的单位未确认，仅显示原始值。" if unknown else
            f"ADS 输入端 = 电极端 × {self._preamp:g}。仅改变波形显示，记录和导出始终使用电极端折算值。")
        self._voltage_factor = self._display_factor()
        rx = getattr(receiver, "_rx", receiver)
        real = getattr(receiver, "kind", "") == "real"
        # 按配置采样率设计系数，不能用 USB/UDP 到达间隔反复改变截止频率。
        rate = getattr(rx, "eeg_rate_hz", None) or getattr(receiver, "eeg_fs", None)
        self.filter_fs = float(rate or cfg.get("eeg_rate_hz") or 1000)
        mask = getattr(rx, "eeg_channel_mask", cfg.get("eeg_channel_mask")) if real else None
        profile = getattr(receiver, "f5_profile", None)
        if profile and getattr(receiver, "proto", "") != "serial":
            mask = profile.get("eeg_channel_mask", 15)
            self.filter_fs = float(profile.get("eeg_rate_hz") or self.filter_fs)
        self.filter_active = [mask is None or bool(mask & (1 << i)) for i in range(self.n_eeg)]
        self._filter_breaks.clear()
        self._filter_last_time = None
        try:
            self._configure_filter(self.filter_cfg)
        except ValueError as exc:
            self._configure_filter(replace(self.filter_cfg, enabled=False))
            self.filter_status.setText(f"已切至原始波形 · {exc}")

    def _configure_filter(self, cfg):
        processor = EEGFilter(cfg, self.filter_fs, self.filter_active)
        self.filter_cfg = cfg
        self._live_wave = LiveWave(processor, self.filter_fs, self.buf_eeg.shape[1])
        enabled = cfg.enabled and not getattr(self, "unit_unknown", False)
        if self._filter_view.isEnabled() != enabled:
            with QtCore.QSignalBlocker(self._filter_view):
                if not enabled:
                    self._last_filter_view = self._filter_view.currentIndex()
                self._filter_view.setCurrentIndex(getattr(self, "_last_filter_view", 1) if enabled else 0)
                self._filter_view.setEnabled(enabled)
        self._filter_label()

    def _edit_filter(self):
        dialog = FilterDialog(self.btn_filter, self.filter_cfg, self.filter_fs,
                              self.filter_active, self.save_filtered, self._writer is not None)
        if dialog.exec_():
            if dialog.settings() != self.filter_cfg:
                self._configure_filter(dialog.settings())
            self.save_filtered = dialog.save.isChecked()
            self._view_changed()
        dialog.deleteLater()

    def _filter_mode(self):
        return self._filter_view.currentIndex() if self._filter_view.isEnabled() else 0

    def _filter_label(self):
        c = self.filter_cfg
        options = [f"{name} {v:g} Hz" for name, v in
                   (("高通", c.highpass), ("低通", c.lowpass), ("陷波", c.notch)) if v]
        if c.reference:
            options.append("CAR" if c.reference == -1 else f"参考 EEG{c.reference}")
        info = " · ".join(options) or "未选择处理项"
        if not self._filter_view.isEnabled():
            info = "原始波形 · 未滤波"
        if self._filter_mode() == 2:
            info = "虚线 原始　实线 滤波"
        if self.save_filtered and self._filter_view.isEnabled():
            info += " · 另存滤波"
        if getattr(self, "unit_unknown", False):
            info = "文本输入 · 原始值"
        self.filter_status.setText(info)
        self.filter_status.setToolTip(" · ".join(options) + "\n实时滤波有相位延迟，时间戳与原始采样一致。")

    def _display_factor(self):
        return self._preamp if not self.unit_unknown and self._voltage_view.currentIndex() == 1 else 1.0

    def _voltage_changed(self):
        factor = self._display_factor()
        # 叠加页共用固定的左轴。等比转换已有视窗，保留缩放位置和 fNIRS 右轴。
        ratio = factor / self._voltage_factor
        self._voltage_factor = factor
        self._overlay_eeg_range = tuple(v * ratio for v in self._overlay_eeg_range)
        self._overlay.setYRange(*self._overlay_eeg_range, padding=0)
        self._apply_axis_labels()
        self._view_changed()

    def _log_eeg_display(self):
        if getattr(self._receiver, "kind", None) != "real":
            return
        mask = sum(1 << i for i, enabled in enumerate(self.filter_active) if enabled)
        inputs = getattr(getattr(self._receiver, "_rx", None), "eeg_input", None)
        ref = "" if inputs is None else f" REF={int(inputs[0])} RLD={int(inputs[1])}"
        scale = "逐通道自动" if self.eeg_scale_auto else (self.cmb_scale.currentText() if "EEG" in self._custom_y or self._group_y.get("EEG") else f"±{self.eeg_scale:g} μV")
        self.eegDisplayChanged.emit(
            f"[EEG] 采集配置 MASK={mask:02X}{ref} fs={self.filter_fs:g}Hz "
            f"前置增益={self._preamp:g} 显示={self._voltage_view.currentText()} "
            f"{self._filter_view.currentText()} 分图量程={scale}")

    def _view_changed(self):
        self._filter_label()
        self._log_eeg_display()
        self._clear_comparison()
        self._eeg_scales.fill(0)
        self._range_history.clear()
        self._scale_key = self._last_draw = None
        self._tick(repaint_only=True)

    def _clear_comparison(self):
        for item in list(self._raw_compare.values()) + self._overlay_raw:
            item.hide()

    def _read_filtered(self, start, stop):
        def raw(a, b):
            return self._take(self.buf_eeg, a, b-a, self.fs_eeg, self._n_eeg, single=True)[1]
        return self._live_wave.read(start, stop, raw, self._filter_breaks)

    def _eeg_segment(self, first, count, fs, recv):
        x, raw = self._take(self.buf_eeg, first, count, fs, recv)
        mode = self._filter_mode()
        if raw is None:
            return x, None, None
        # raw 和 filtered 可能直接引用采集环和滤波缓存，禁止原地修改。
        data = raw
        if mode:
            start = int(round(x[0] * fs))
            data = self._read_filtered(start, start + len(x))
        compare = raw if mode == 2 else None
        if self._voltage_factor != 1.0:
            data = data * self._voltage_factor
            if compare is not None:
                compare = compare * self._voltage_factor
        return x, data, compare

    def _filtered_error(self, exc):
        self._rec_status_error = True
        self._filtered_file = None
        msg = f"滤波 CSV 失败，原始录制保留 · {exc}"
        self.lbl_store.setText(msg)
        self.recordStatusChanged.emit(msg)

    def _start_filtered_file(self):
        if self.save_filtered and self._filter_view.isEnabled():
            try:
                self._filtered_file = LiveCSV(self._csv_path, self.filter_cfg,
                                              self.filter_fs, self.filter_active)
            except Exception as exc:
                self._filtered_error(exc)

    def _flush_filtered_file(self, close=False):
        store = self._filtered_file
        if store is None:
            return
        try:
            store.flush(self._read_filtered)
            if close:
                store.writer.close()
                self._filtered_file = None
        except Exception as exc:
            try:
                store.writer.close()
            except OSError:
                pass
            self._filtered_error(exc)

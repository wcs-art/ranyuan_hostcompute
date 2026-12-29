"""F5 共用配置窗口。串口验证工具独立于窗口。"""
from __future__ import annotations


import json
from pathlib import Path
import re
import sys
import tempfile

from PyQt5 import QtCore, QtWidgets

import contract
from receivers import (LinkError, _open_serial_handle, _stop_optical_until_idle,
                       _send_eeg_command, _INPUT_STATUS,
                       engineering_reply, read_eeg_config, verify_eeg_config)


def _save_profile(rate, gain, mask, leds, **settings):
    root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
    path = root / "config" / "run.json"
    profile = (json.loads(path.read_text(encoding="utf-8")) if path.is_file()
               else contract.load_run_config())
    profile.update(settings)
    profile.update(eeg_rate_hz=rate, eeg_gain=gain, eeg_channel_mask=mask, optical_led_codes=leds)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as out:
            tmp = Path(out.name)
            json.dump(profile, out, ensure_ascii=False, indent=2)
            out.write("\n")
        tmp.replace(path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def _run_f5(com, baud, requested=None):
    log = []
    try:
        if requested is not None:
            rate, gain, mask, leds = requested
            if (rate not in (250, 500, 1000) or gain not in (1, 2, 4, 6, 8, 12, 24)
                    or mask not in range(1, 16) or len(leds) != 4
                    or any(len(pair) != 2 or any(code not in range(64) for code in pair)
                           for pair in leds)):
                raise LinkError("采样率、增益、通道使能或 LED 电流码超出范围")
        with _open_serial_handle(com, baud) as ser:
            if requested is None:
                return True, "", read_eeg_config(ser, log), log
            mode = contract.load_run_config().get("optical_mode")
            if mode not in ("SEQ", "PAR"):
                raise LinkError("LED 回读和配置保存支持当前四板 SEQ/PAR 模式")
            log.append(">>> STATUS")
            raw = _send_eeg_command(ser, "STATUS", _INPUT_STATUS, 2.0)
            status = _INPUT_STATUS.search(raw)
            if status:
                log.append(status[0].decode("ascii", "replace").strip())
                if status[2] != b"0":
                    raise LinkError("充电锁生效，请关闭充电，确认 STATUS 显示 lock=0 后再应用 F5")
                if status[1] == b"TEST" or re.search(rb" test=[A-Z]+", status[0]):
                    raise LinkError("自检正在运行，未修改参数")
            engineering_reply(ser, "STOP", "OK STOP IDLE", log)
            engineering_reply(ser, "EEG UART OFF", "OK EEG UART OFF", log)
            _stop_optical_until_idle(ser)
            engineering_reply(ser, "ENG EEG STOP", "OK ENG EEG STOP", log)
            engineering_reply(ser, f"EEG GAIN {gain}", "OK EEG CONFIG ", log)
            engineering_reply(ser, f"EEG CHANNELS {mask}", "OK EEG CONFIG ", log)
            engineering_reply(ser, f"EEG RATE {rate}", "OK EEG RATE ", log)
            engineering_reply(ser, f"FNIRS MODE {mode}", f"OK FNIRS MODE {mode}", log)
            for i, (wave1, wave2) in enumerate(leds, 1):
                engineering_reply(ser, f"FNIRS LED {i} {wave1} {wave2}",
                                  f"OK FNIRS LED source={i} wave1={wave1} wave2={wave2} preset=1", log)
                reply = engineering_reply(ser, f"FNIRS LED VERIFY {i}",
                                          f"OK FNIRS LED VERIFY source={i} ", log)
                fields = dict(re.findall(r"(\w+)=([^ ]+)", reply))
                applied = (wave1 << 6) | wave2
                if (fields.get("preset") != f"{wave1},{wave2}"
                        or int(fields.get("applied", "-1"), 16) != applied
                        or int(fields.get("cleared", "-1"), 16) != 0):
                    raise LinkError(f"S{i} LED 寄存器回读不符：{reply}")
            try:
                engineering_reply(ser, "ENG EEG RESUME", "OK ENG EEG RESUME", log)
                actual = verify_eeg_config(ser, rate, gain, mask, log)
            finally:
                engineering_reply(ser, "ENG EEG STOP", "OK ENG EEG STOP", log)
        _save_profile(rate, gain, mask, leds)
        log.append("EEG 与 LED 回读一致。已保存到采集配置，重新连接后启用。")
        return True, "", actual, log
    except Exception as exc:
        return False, str(exc), None, log


class _FactorSpinBox(QtWidgets.QDoubleSpinBox):
    def textFromValue(self, value):
        text = super().textFromValue(value)
        if self.decimals() and self.locale().decimalPoint() in text:
            return text.rstrip("0").rstrip(self.locale().decimalPoint())
        return text


class AcquisitionConfigDialog(QtWidgets.QDialog):
    def __init__(self, report, parent=None):
        super().__init__(parent)
        self.setObjectName("dialogWindow")
        self.setWindowTitle("F5 共用采集参数")
        self.report = report
        self.resize(690, 560)
        layout = QtWidgets.QVBoxLayout(self)
        tabs = QtWidgets.QTabWidget()
        tabs.setObjectName("f5Tabs")
        tabs.setStyleSheet("""
            QTabWidget#f5Tabs::pane {
                background: #07111f;
                border: 0;
            }
            QWidget#f5Page { background: #07111f; }
            QWidget#f5Page QLabel, QWidget#f5Page QCheckBox { color: #c6dbef; }
        """)
        layout.addWidget(tabs)
        def page(title):
            panel = QtWidgets.QWidget()
            panel.setObjectName("f5Page")
            panel.setAttribute(QtCore.Qt.WA_StyledBackground, True)
            tabs.addTab(panel, title)
            return QtWidgets.QFormLayout(panel)
        form = page("采集与折算")
        link = page("连接")
        advanced = page("高级")
        self.fields = {}

        def add(panel, key, label, default, options=None, limits=None):
            if options:
                w = QtWidgets.QComboBox()
                for text, value in options:
                    w.addItem(text, value)
            elif isinstance(default, bool):
                w = QtWidgets.QCheckBox()
            elif limits:
                w = _FactorSpinBox() if isinstance(default, float) else QtWidgets.QSpinBox()
                if isinstance(default, float):
                    w.setDecimals(8)
                w.setRange(*limits)
            else:
                w = QtWidgets.QLineEdit()
            w.setObjectName(key)
            w.setToolTip(key)
            self.fields[key] = (w, default)
            panel.addRow(label, w)

        add(link, "source", "默认数据源", "real", [("设备", "real"), ("文本串口", "text"), ("模拟数据", "sim")])
        add(link, "proto", "设备协议", "serial", [("二进制串口", "serial"), ("EEG UDP", "udp"), ("TCP 客户端", "tcp-client")])
        add(link, "protocol", "帧格式", "fw04", [(v,v) for v in ("fw04","fw100","v1","v1r5","compat90")])
        add(link, "com", "串口（可留空）", "")
        add(link, "baud", "波特率", 3000000, limits=(1, 2147483647))
        add(link, "target_ip", "ESP IPv4（可留空）", "")
        add(link, "host", "TCP 主机 / 监听地址", "0.0.0.0")
        add(link, "port", "网络端口", 5000, limits=(1,65535))
        add(advanced, "eeg_channels", "EEG 总通道数（重启）", 4, [(str(n), n) for n in contract.EEG_CHANNEL_CHOICES])
        advanced.addRow(QtWidgets.QLabel("通道数须与固件帧长一致。通道使能掩码仅用于四路样机。"))
        add(advanced, "fnirs_rate_hz", "fNIRS 标称采样率 Hz（重启）", 100, limits=(1,10000))
        add(advanced, "optical_mode", "光学模式", "SEQ", [("顺序 SEQ","SEQ"),("并行 PAR","PAR")])
        add(advanced, "extra_cols", "CSV 附加姿态和指标列", False)
        add(advanced, "raw_dump", "启动抓包路径（留空关闭）", "")
        advanced.addRow(QtWidgets.QLabel("启动抓包会覆盖同名文件，请使用新 .bin 路径或留空。"))
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)
        self.rate = QtWidgets.QComboBox()
        self.rate.addItems(["250", "500", "1000"])
        form.addRow("采样率 (SPS)", self.rate)
        self.gain = QtWidgets.QComboBox()
        self.gain.addItems(["1", "2", "4", "6", "8", "12", "24"])
        form.addRow("ADS1299 增益", self.gain)
        add(form, "eeg_preamp_gain", "EEG 前置增益（折算倍数）", 1000.0, limits=(0.00000001,1e8))
        add(form, "eeg_vref", "ADC 参考电压（V）", 4.5, limits=(0.00000001,100.0))
        form.addRow(QtWidgets.QLabel("折算参数须与硬件一致，影响 EEG 显示及记录电压。"))
        channels = QtWidgets.QHBoxLayout()
        self.channels = []
        for i in range(4):
            channel = QtWidgets.QCheckBox(f"EEG{i + 1}")
            self.channels.append(channel)
            channels.addWidget(channel)
        form.addRow("设备通道使能", channels)
        self.leds = []
        for i in range(1, 5):
            row = QtWidgets.QHBoxLayout()
            controls = []
            for wave in (1, 2):
                spin = QtWidgets.QSpinBox()
                spin.setRange(0, 63)
                row.addWidget(QtWidgets.QLabel(f"wave{wave}"))
                row.addWidget(spin)
                controls.append(spin)
            self.leds.append(controls)
            form.addRow(f"S{i} LED 电流码", row)
        form.addRow(QtWidgets.QLabel("四板 v04 支持 250 / 500 / 1000 SPS，默认 1000。低速档需新版 CFG 固件。"))
        form.addRow(QtWidgets.QLabel("所有数据源共用本地配置。保存后重新连接生效，不启动设备。"))
        actions = QtWidgets.QHBoxLayout()
        for title, callback in (("回读", self._read), ("保存", self._save)):
            button = QtWidgets.QPushButton(title)
            button.setObjectName("engAction")
            button.setMinimumHeight(38)
            button.setCursor(QtCore.Qt.PointingHandCursor)
            button.clicked.connect(callback)
            actions.addWidget(button)
            if title == "保存":
                self.save_btn = button
        layout.addLayout(actions)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self._read()

    def _read(self):
        self.save_btn.setEnabled(False)
        try:
            self._load_fields()
        except (ValueError, TypeError, OverflowError) as exc:
            self.status.setText(f"回读失败，请检查 config/run.json（{exc}）")

    def _load_fields(self):
        cfg = contract.load_run_config()
        if not cfg:
            self.status.setText("未读取到共用配置，请检查 config/run.json")
            return
        for key, (widget, default) in self.fields.items():
            value = cfg.get(key)
            if value is None:
                value = default
            if isinstance(widget, QtWidgets.QComboBox):
                if widget.findData(value) < 0:
                    widget.addItem(str(value), value)
                widget.setCurrentIndex(widget.findData(value))
            elif isinstance(widget, QtWidgets.QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QtWidgets.QLineEdit):
                widget.setText(str(value))
            else:
                number = type(default)(value)
                if not widget.minimum() <= number <= widget.maximum():
                    raise ValueError(f"{key} 超出范围")
                widget.setValue(number)
        for key, combo, default in (("eeg_rate_hz", self.rate, 1000), ("eeg_gain", self.gain, 24)):
            number = float(cfg.get(key, default))
            if not number.is_integer() or combo.findText(str(int(number))) < 0:
                raise ValueError(f"{key} 档位无效")
            combo.setCurrentText(str(int(number)))
        mask = int(cfg.get("eeg_channel_mask", 15))
        if not 1 <= mask <= 15:
            raise ValueError("四路 EEG 掩码无效")
        for i, channel in enumerate(self.channels):
            channel.setChecked(bool(mask & (1 << i)))
        leds = cfg.get("optical_led_codes") or [[0, 0] for _ in range(4)]
        if len(leds) != 4 or any(not isinstance(row, list) or len(row) != 2 for row in leds):
            self.status.setText("LED 配置格式错误，请检查 config/run.json")
            return
        for controls, pair in zip(self.leds, leds):
            for spin, value in zip(controls, pair):
                if type(value) is not int or not 0 <= value <= 63:
                    raise ValueError("LED 电流码应为 0～63 的整数")
                spin.setValue(value)
        self.save_btn.setEnabled(True)
        self.status.setText("已回读本地共用配置")

    def _save(self):
        mask = sum(1 << i for i, ch in enumerate(self.channels) if ch.isChecked())
        if not mask:
            self.status.setText("至少启用一个 EEG 通道")
            return
        try:
            from ipaddress import IPv4Address
            settings = {}
            for key, (widget, _) in self.fields.items():
                if isinstance(widget, QtWidgets.QComboBox):
                    settings[key] = widget.currentData()
                elif isinstance(widget, QtWidgets.QCheckBox):
                    settings[key] = widget.isChecked()
                elif isinstance(widget, QtWidgets.QLineEdit):
                    settings[key] = widget.text().strip()
                else:
                    settings[key] = widget.value()
            if settings["target_ip"]:
                IPv4Address(settings["target_ip"])
            if not settings["host"]:
                raise ValueError("主机地址不能为空")
            path = settings["raw_dump"]
            if path and Path(path).suffix.lower() != ".bin":
                raise ValueError("抓包路径请使用 .bin 文件")
            if path and path != contract.load_run_config().get("raw_dump"):
                if Path(path).exists() or Path(path + ".chunks.txt").exists():
                    raise ValueError("抓包文件已存在，请选择新文件名")
            _save_profile(int(self.rate.currentText()), int(self.gain.currentText()), mask,
                          [[spin.value() for spin in row] for row in self.leds], **settings)
        except Exception as exc:
            self.status.setText(f"保存失败 {exc}")
            self.report(self.status.text(), False)
            return
        self.status.setText("已保存。折算参数重连生效，通道数及启动默认项重启生效。")
        self.report(self.status.text(), True)

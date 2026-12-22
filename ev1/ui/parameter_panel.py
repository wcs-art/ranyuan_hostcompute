"""F5 串口采集参数：设置、独立读回与缓存已验证的配置。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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


def _save_profile(rate, gain, mask, leds):
    root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
    path = root / "config" / "run.json"
    profile = (json.loads(path.read_text(encoding="utf-8")) if path.is_file()
               else contract.load_run_config())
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


class AcquisitionConfigDialog(QtWidgets.QDialog):
    def __init__(self, com, baud, report, parent=None):
        super().__init__(parent)
        self.setObjectName("dialogWindow")
        self.setWindowTitle(f"F5 采集参数 · {com}")
        self.resize(690, 510)
        self.com, self.baud, self.report = com, baud, report
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._future = None
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._collect)
        self._applying = False
        config = contract.load_run_config()
        form = QtWidgets.QFormLayout(self)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)
        self.rate = QtWidgets.QComboBox()
        self.rate.addItems(["250", "500", "1000"])
        self.rate.setCurrentText(str(int(config.get("eeg_rate_hz") or 1000)))
        form.addRow("采样率 (SPS)", self.rate)
        self.gain = QtWidgets.QComboBox()
        self.gain.addItems(["1", "2", "4", "6", "8", "12", "24"])
        self.gain.setCurrentText(str(int(config.get("eeg_gain") or 24)))
        form.addRow("ADS1299 增益", self.gain)
        channels = QtWidgets.QHBoxLayout()
        self.channels = []
        mask = int(config.get("eeg_channel_mask", 15))
        for i in range(4):
            channel = QtWidgets.QCheckBox(f"EEG{i + 1}")
            channel.setChecked(bool(mask & (1 << i)))
            self.channels.append(channel)
            channels.addWidget(channel)
        form.addRow("设备通道使能", channels)
        self.leds = []
        led_codes = config.get("optical_led_codes") or []
        if (len(led_codes) != 4 or any(not isinstance(pair, list) or len(pair) != 2
                                      for pair in led_codes)):
            led_codes = [[0, 0] for _ in range(4)]
        for i, pair in enumerate(led_codes, 1):
            row = QtWidgets.QHBoxLayout()
            controls = []
            for wave, code in enumerate(pair, 1):
                spin = QtWidgets.QSpinBox()
                spin.setRange(0, 63)
                spin.setValue(code)
                row.addWidget(QtWidgets.QLabel(f"wave{wave}"))
                row.addWidget(spin)
                controls.append(spin)
            self.leds.append(controls)
            form.addRow(f"S{i} LED 电流码", row)
        form.addRow(QtWidgets.QLabel("四板 v04 支持 250 / 500 / 1000 SPS，默认 1000。低速档需新版 CFG 固件。"))
        form.addRow(QtWidgets.QLabel("LED 验证会短时点亮光源，请在台架上操作。"))
        actions = QtWidgets.QHBoxLayout()
        actions.setSpacing(10)
        self.read_btn = QtWidgets.QPushButton("回读设备 EEG 参数")
        self.apply_btn = QtWidgets.QPushButton("应用、回读并保存")
        for btn in (self.read_btn, self.apply_btn):
            btn.setObjectName("engAction")
            btn.setMinimumHeight(38)
            btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.read_btn.clicked.connect(lambda: self._start(False))
        self.apply_btn.clicked.connect(lambda: self._start(True))
        actions.addWidget(self.read_btn)
        actions.addWidget(self.apply_btn)
        form.addRow(actions)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        form.addRow(self.log)

    def _set_controls_enabled(self, enabled):
        for widget in (self.rate, self.gain, self.read_btn, self.apply_btn, *self.channels,
                       *(spin for pair in self.leds for spin in pair)):
            widget.setEnabled(enabled)

    def _start(self, apply):
        if self._future is not None:
            return
        requested = None
        if apply:
            mask = sum(1 << i for i, widget in enumerate(self.channels) if widget.isChecked())
            if not mask:
                self.log.setPlainText("至少启用一个 EEG 通道")
                return
            requested = (int(self.rate.currentText()), int(self.gain.currentText()), mask,
                         [[spin.value() for spin in pair] for pair in self.leds])
        self._applying = apply
        self._set_controls_enabled(False)
        self.log.setPlainText("等待设备回包…")
        self._future = self._pool.submit(_run_f5, self.com, self.baud, requested)
        self._timer.start(50)

    def _collect(self):
        if not self._future.done():
            return
        self._timer.stop()
        ok, error, actual, lines = self._future.result()
        self._future = None
        failure = [f"失败：{error}"] if error else []
        if error and self._applying and ">>> STOP" in lines:
            failure.append("未保存本次设置。设备可能已执行前面的命令，请回读确认。")
        status = "\n".join(lines + failure)
        if actual:
            self.rate.setCurrentText(str(actual["selected_rate"]))
            self.gain.setCurrentText(str(actual["selected_gain"]))
            for i, channel in enumerate(self.channels):
                channel.setChecked(bool(actual["selected_mask"] & (1 << i)))
        self.log.setPlainText(status)
        self.report(status, ok)
        self._set_controls_enabled(True)

    def done(self, result):
        if self._future is None:
            self._pool.shutdown(wait=False)
            super().done(result)

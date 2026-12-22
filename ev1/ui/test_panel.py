"""工程测试面板：脑电自检信号、灯珠强制点亮、读寄存器。"""
from __future__ import annotations

from PyQt5 import QtCore, QtWidgets

from commands import Cmd, encode


class TestPanel(QtWidgets.QGroupBox):
    def __init__(self, send=None, dev: int = 1):
        super().__init__("头带工程测试")
        self.setObjectName("tabCard")
        self.dev = int(dev)
        self.send = send or (lambda b: None)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 12, 12)
        lay.setSpacing(10)

        hint = QtWidgets.QLabel("命令经当前链路发送到设备，仅用于头带工程测试。")
        hint.setObjectName("dialogHint")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(10)
        self.b1 = QtWidgets.QPushButton("脑电自检信号")
        self.b2 = QtWidgets.QPushButton("头带灯珠点亮")
        for btn in (self.b1, self.b2):
            btn.setObjectName("engAction")
            btn.setMinimumHeight(40)
            btn.setCursor(QtCore.Qt.PointingHandCursor)
        row.addWidget(self.b1, 1)
        row.addWidget(self.b2, 1)
        lay.addLayout(row)

        reg_row = QtWidgets.QHBoxLayout()
        reg_row.setSpacing(10)
        reg_lbl = QtWidgets.QLabel("寄存器地址")
        reg_lbl.setObjectName("dialogField")
        self.reg = QtWidgets.QLineEdit("0x00")
        self.reg.setObjectName("regInput")
        self.reg.setAlignment(QtCore.Qt.AlignCenter)
        self.reg.setFixedWidth(96)
        self.b3 = QtWidgets.QPushButton("读取头带参数")
        self.b3.setObjectName("engAction")
        self.b3.setMinimumHeight(40)
        self.b3.setMinimumWidth(148)
        self.b3.setCursor(QtCore.Qt.PointingHandCursor)
        reg_row.addWidget(reg_lbl)
        reg_row.addWidget(self.reg)
        reg_row.addStretch(1)
        reg_row.addWidget(self.b3)
        lay.addLayout(reg_row)

        self.b1.clicked.connect(lambda: self.send(encode(self.dev, Cmd.TEST_SIGNAL, b"\x01")))
        # 灯珠恢复用同一条命令的 on=0
        self.b2.clicked.connect(lambda: self.send(encode(self.dev, Cmd.LED_FORCE, bytes([1, 1]))))
        self.b3.clicked.connect(self._read_reg)

    def _read_reg(self):
        """读取一个寄存器，地址填错时给中文提示，不把异常抛到界面。"""
        try:
            reg = int(self.reg.text().strip(), 0)
        except ValueError:
            self.b3.setText("地址无效")
            return
        self.b3.setText("读取头带参数")
        self.send(encode(self.dev, Cmd.REG_READ, bytes([0, reg & 0xFF])))


_TEST_RATES = {0x94: 1000, 0x95: 500, 0x96: 250}
_LED_CHANNELS = (6, 5, 4, 1)  # Firmware AppFnirs_VerifyLedPreset, S1..S4


def _test_config1(command, value, log):
    if value not in _TEST_RATES:
        raise ValueError("仅允许 CONFIG1 的三个采样率档位")

    def read():
        prefix = "OK ENG EEG REG READ reg=01 value="
        line = command("ENG EEG REG READ 1", prefix)
        v = int(line[len(prefix):len(prefix)+2], 16)
        if line != f"{prefix}{v:02X} readback={v:02X}":
            raise ValueError("CONFIG1 回读不一致")
        return v

    def write(v):
        prefix = "OK ENG EEG REG WRITE reg=01 "
        line = command(f"ENG EEG REG WRITE 1 {v}", prefix)
        if line != f"{prefix}value={v:02X} readback={v:02X}" or read() != v:
            raise ValueError("CONFIG1 写入校验失败")

    old = read()
    if old not in _TEST_RATES or old == value:
        raise ValueError("原值不在支持范围或与目标相同，未写入")
    try:
        write(value)
    finally:
        try:
            write(old)
            log.append(f"已恢复 CONFIG1=0x{old:02X} 并独立回读")
        except Exception as exc:
            raise RuntimeError(f"未确认恢复 CONFIG1=0x{old:02X}，请停止测试并通过 F5 恢复：{exc}") from exc


def _test_led(command, led, log):
    import time
    ch, tx, code = led
    if ch not in _LED_CHANNELS or tx not in (1, 2) or not 1 <= code <= 63:
        raise ValueError("单灯参数越界")
    expected = code << 6 if tx == 2 else code
    try:
        line = command(f"ENG LED ON {ch} {tx} {code} 2000", "OK ENG LED ON ")
        if line != (f"OK ENG LED ON ch={ch} tx={tx} code={code} ms=2000 "
                    f"reg22={expected:06X} pulse_us=800 period_us=10000"):
            raise ValueError("点亮回读与目标不符")
        time.sleep(1)
    finally:
        try:
            if command("ENG LED OFF", "OK ENG LED OFF ") != "OK ENG LED OFF reg22=000000":
                raise ValueError("电流未清零")
            log.append("已确认关灯，寄存器清零")
        except Exception as exc:
            raise RuntimeError(f"未确认关灯，请停止测试并检查设备：{exc}") from exc


def _run_ads_engineering(com, baud, register, *, config1=None, led=None):
    """在独占的串口会话中读寄存器或采集内部自检波形。"""
    import re
    import time
    from device_frame import LAYOUT_FW100, VariableFrameSlicer, _parse_frame, _parse_v04_frame
    from receivers import (LinkError, _open_serial_handle, _send_eeg_command,
                           _stop_optical_until_idle)

    log = []

    def command(text, success):
        # 保存完整应答，也用前缀筛出固件 ERR，避免把错误当超时。
        pattern = re.compile(rb"(?:"
                             + re.escape(success.encode("ascii"))
                             + rb"|ERR )[^\r\n]*\r?\n")
        log.append(">>> " + text)
        reply = _send_eeg_command(ser, text, pattern, 3.0)
        line = pattern.search(reply).group().decode("ascii", "replace").strip()
        log.append(line)
        if not line.startswith(success):
            raise LinkError(line)
        return line

    samples = []
    try:
        with _open_serial_handle(com, baud) as ser:
            try:
                command("STOP", "OK STOP IDLE")
            except LinkError as exc:
                # 旧板可没有 RUN/STOP 快捷命令，其余错误需要现场处理。
                if "ERR UNKNOWN COMMAND" not in str(exc):
                    raise
                log.append(str(exc))
            command("EEG UART OFF", "OK EEG UART OFF")
            _stop_optical_until_idle(ser)
            log.append("光学已停止（hal=0）")
            command("ENG EEG STOP", "OK ENG EEG STOP")
            if config1 is not None:
                _test_config1(command, config1, log)
            elif led is not None:
                _test_led(command, led, log)
            elif register is not None:
                line = command(f"ENG EEG REG READ {register}",
                               f"OK ENG EEG REG READ reg={register:02X} ")
                if not re.fullmatch(
                        r"OK ENG EEG REG READ reg=[0-9A-F]{2} value=[0-9A-F]{2} readback=[0-9A-F]{2}", line):
                    raise LinkError(f"寄存器回包不完整：{line}")
            else:
                # 即使串口在启动应答阶段出错，也尝试退出测试模式。
                try:
                    command("ENG EEG TEST START", "OK ENG EEG TEST rate=500 gain=1 source=INTERNAL")
                    command("EEG UART ON", "OK EEG UART ON")
                    slicer = VariableFrameSlicer(LAYOUT_FW100)
                    deadline = time.monotonic() + 3.0
                    first_tick = None
                    while time.monotonic() < deadline:
                        chunk = ser.read(min(max(1, ser.in_waiting), 4096))
                        for raw in slicer.feed(chunk):
                            frame = (_parse_v04_frame(raw) if raw[3] == 4
                                     else _parse_frame(raw, LAYOUT_FW100))
                            if frame.header_ok and frame.crc_ok and len(frame.eeg_raw) >= 4:
                                if first_tick is None:
                                    first_tick = frame.timestamp_ms
                                elapsed = ((frame.timestamp_ms - first_tick) & 0xFFFFFFFF) / 1000.0
                                samples.append((elapsed, *frame.eeg_raw[:4]))
                    log.append(f"收到 {len(samples)} 个 CRC 正确的 EEG 自检帧")
                    if not samples:
                        raise LinkError("已启动内部自检，未收到有效波形帧")
                except Exception as exc:
                    log.append(f"自检采集异常：{exc}")
                    raise
                finally:
                    try:
                        command("ENG EEG TEST STOP", "OK ENG EEG TEST STOP restored=normal")
                    except LinkError as cleanup:
                        log.append(f"退出自检未确认：{cleanup}")
                        raise
    except Exception as exc:
        return False, "\n".join(log + [f"测试失败：{exc}"]), samples
    return True, "\n".join(log), samples


class AdsEngineeringDialog(QtWidgets.QDialog):
    """USB 串口 ADS1299 工程测试，测试时由本窗口独占串口。"""

    def __init__(self, com, baud, report, parent=None):
        from concurrent.futures import ThreadPoolExecutor
        from PyQt5 import QtCore
        import pyqtgraph as pg

        super().__init__(parent)
        self.setWindowTitle(f"F4 ADS1299 工程测试 · {com}")
        self.setWindowModality(QtCore.Qt.ApplicationModal)
        self.resize(760, 570)
        self.com, self.baud, self.report = com, baud, report
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._future = None
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._collect)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        hint = QtWidgets.QLabel("自检采样约 3 秒并自动退出测试模式。完成后回到主界面重新连接采集。")
        hint.setObjectName("dialogHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(10)
        self.reg = QtWidgets.QLineEdit("0x00")
        self.reg.setObjectName("regInput")
        self.reg.setAlignment(QtCore.Qt.AlignCenter)
        self.reg.setFixedWidth(96)
        self.read_btn = QtWidgets.QPushButton("读取 ADS1299 寄存器")
        self.test_btn = QtWidgets.QPushButton("采集内部自检波形")
        self.read_btn.clicked.connect(self._read)
        self.test_btn.clicked.connect(lambda: self._start(None))
        for item in (self.reg, self.read_btn, self.test_btn):
            row.addWidget(item)
        layout.addLayout(row)
        self.plot = pg.PlotWidget()
        self.plot.setBackground("#081522")
        self.plot.showGrid(x=True, y=True, alpha=0.14)
        self.plot.getViewBox().setBorder(pg.mkPen("#16324c"))
        self.plot.setStyleSheet(
            "PlotWidget{background:#0c1d31;border:1px solid #1d3a56;border-radius:12px;}")
        for _ax in ("left", "bottom"):
            axis = self.plot.getAxis(_ax)
            axis.setPen(pg.mkPen("#2b4a65"))
            axis.setTextPen(pg.mkPen("#9fb8d0"))
        self.plot.addLegend()
        self.plot.setLabel("left", "ADC 原始码")
        self.plot.setLabel("bottom", "相对时间", units="s")
        self.curves = [self.plot.plot(pen=color, name=f"EEG{i + 1}") for i, color in
                       enumerate(("#e6b440", "#37cf88", "#56a9ff", "#dd73db"))]
        row = QtWidgets.QHBoxLayout()
        self.target = QtWidgets.QComboBox()
        for v in (0x95, 0x96, 0x94):
            self.target.addItem(f"CONFIG1 0x{v:02X} ({_TEST_RATES[v]} SPS)", v)
        self.write_btn = QtWidgets.QPushButton("试写、回读并恢复")
        self.write_btn.clicked.connect(self._try_write)
        for widget in (self.target, self.write_btn):
            row.addWidget(widget)
        layout.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.lamp = QtWidgets.QComboBox()
        for i, ch in enumerate(_LED_CHANNELS, 1):
            self.lamp.addItem(f"S{i} (AFE CH{ch})", ch)
        self.tx = QtWidgets.QComboBox()
        self.tx.addItem("wave1 / TX2", 2)
        self.tx.addItem("wave2 / TX1", 1)
        self.code = QtWidgets.QSpinBox()
        self.code.setRange(1, 63)
        self.code.setValue(10)
        self.code.setPrefix("电流码 ")
        self.light_btn = QtWidgets.QPushButton("单 LED 强制点亮（脉冲约 1 秒）")
        self.light_btn.clicked.connect(self._try_led)
        for widget in (self.lamp, self.tx, self.code, self.light_btn):
            row.addWidget(widget)
        layout.addLayout(row)
        for btn in (self.read_btn, self.test_btn, self.write_btn, self.light_btn):
            btn.setObjectName("engAction")
            btn.setMinimumHeight(38)
            btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.controls = (self.reg, self.target, self.write_btn, self.lamp,
                         self.tx, self.code, self.light_btn)
        layout.addWidget(self.plot, 1)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(180)
        layout.addWidget(self.log)

    def _read(self):
        try:
            register = int(self.reg.text().strip(), 0)
            if not 0 <= register <= 23:
                raise ValueError
        except ValueError:
            self.log.setPlainText("ADS1299 寄存器地址范围：0x00–0x17")
            return
        self._start(register)

    def _try_write(self):
        box = QtWidgets.QMessageBox
        if box.question(self, "受控写入", f"临时写入 {self.target.currentText()}，校验后恢复原值。继续？",
                        box.Yes | box.No, box.No) == box.Yes:
            self._start(None, config1=self.target.currentData())

    def _try_led(self):
        box = QtWidgets.QMessageBox
        if box.question(self, "仅限台架", f"请勿佩戴或直视光源。确认点亮 {self.lamp.currentText()} "
                        f"{self.tx.currentText()} {self.code.text()}？",
                        box.Yes | box.No, box.No) == box.Yes:
            self._start(None, led=(self.lamp.currentData(), self.tx.currentData(), self.code.value()))

    def _start(self, register, **options):
        if self._future is not None:
            return
        for widget in self.controls:
            widget.setEnabled(False)
        self.read_btn.setEnabled(False)
        self.test_btn.setEnabled(False)
        self.log.setPlainText("等待设备回包…")
        if register is None:
            for curve in self.curves:
                curve.clear()
        self._future = self._pool.submit(_run_ads_engineering, self.com, self.baud, register, **options)
        self._timer.start(50)

    def _collect(self):
        if not self._future.done():
            return
        self._timer.stop()
        ok, message, samples = self._future.result()
        self._future = None
        if samples:
            seconds, *signals = zip(*samples)
            for curve, data in zip(self.curves, signals):
                curve.setData(list(seconds), list(data))
        self.log.setPlainText(message)
        self.report(message, ok)
        for widget in self.controls:
            widget.setEnabled(True)
        self.read_btn.setEnabled(True)
        self.test_btn.setEnabled(True)

    def done(self, result):
        if self._future is None:
            self._pool.shutdown(wait=False)
            super().done(result)

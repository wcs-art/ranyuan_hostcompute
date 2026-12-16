"""工程测试面板：脑电自检信号、灯珠强制点亮、读寄存器。"""
from __future__ import annotations

from PyQt5 import QtWidgets

from commands import Cmd, encode


class TestPanel(QtWidgets.QGroupBox):
    def __init__(self, send=None, dev: int = 1):
        super().__init__("头带工程测试")
        self.dev = int(dev)
        self.send = send or (lambda b: None)
        lay = QtWidgets.QHBoxLayout(self)
        self.b1 = QtWidgets.QPushButton("脑电自检信号")
        self.b2 = QtWidgets.QPushButton("头带灯珠点亮")
        self.reg = QtWidgets.QLineEdit("0x00")
        self.reg.setMaximumWidth(60)
        self.b3 = QtWidgets.QPushButton("读取头带参数")
        for w in (self.b1, self.b2, self.reg, self.b3):
            lay.addWidget(w)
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


def _run_ads_engineering(com, baud, register):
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
            if register is not None:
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
        layout.addWidget(QtWidgets.QLabel("自检采样约 3 秒并自动退出测试模式。完成后回到主界面重新连接采集。"))
        row = QtWidgets.QHBoxLayout()
        self.reg = QtWidgets.QLineEdit("0x00")
        self.reg.setMaximumWidth(80)
        self.read_btn = QtWidgets.QPushButton("读取 ADS1299 寄存器")
        self.test_btn = QtWidgets.QPushButton("采集内部自检波形")
        self.read_btn.clicked.connect(self._read)
        self.test_btn.clicked.connect(lambda: self._start(None))
        for item in (self.reg, self.read_btn, self.test_btn):
            row.addWidget(item)
        layout.addLayout(row)
        self.plot = pg.PlotWidget()
        self.plot.addLegend()
        self.plot.setLabel("left", "ADC 原始码")
        self.plot.setLabel("bottom", "相对时间", units="s")
        self.curves = [self.plot.plot(pen=color, name=f"EEG{i + 1}") for i, color in
                       enumerate(("#e6b440", "#37cf88", "#56a9ff", "#dd73db"))]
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

    def _start(self, register):
        if self._future is not None:
            return
        self.read_btn.setEnabled(False)
        self.test_btn.setEnabled(False)
        self.log.setPlainText("等待设备回包…")
        if register is None:
            for curve in self.curves:
                curve.clear()
        self._future = self._pool.submit(_run_ads_engineering, self.com, self.baud, register)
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
        self.read_btn.setEnabled(True)
        self.test_btn.setEnabled(True)

    def done(self, result):
        if self._future is None:
            self._pool.shutdown(wait=False)
            super().done(result)

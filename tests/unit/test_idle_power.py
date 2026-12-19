"""EV1 04 帧充电互锁。分片串口、真实命令解析和 Qt 后台任务，完全离线。"""
from contextlib import nullcontext
import os
import time
from types import SimpleNamespace

import pytest
import serial
import receivers as r
from test_live_v04_perf import Port
from test_v04_cfg import mock_cfg

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtWidgets
import main_window


class PowerPort(Port):
    def __init__(self, enabled=True):
        super().__init__()
        self.set_power(enabled)
        self.update = True
        self.replies.update({"CHARGE OFF": b"OK CHARGE OFF result=0\r\n",
                             "CHARGE ON": b"OK CHARGE ON result=0\r\n"})

    def set_power(self, on, charge=None):
        val = int(on)
        self.replies["STATUS"] = (
            f"STATE=IDLE test=- id=1 lock={val} EEG=0 rate=0 FNIRS=0 mode=0 sync=0 "
            "groups=00 UART=0 UDP=0 WIFI=1 cfg=1 REF=- RLD=- v04=0\r\n").encode()
        self.replies["CONFIG POWER"] = (
            f"CONFIG POWER lock={val} requested={val} applied=1 result=0 telemetry=0 "
            f"vbus=1 charge={charge if charge is not None else 4 if on else 2}\r\n").encode()

    def write(self, data):
        super().write(data)
        if self.update and self.commands[-1].startswith("CHARGE ") and b"result=0" in self.buf:
            self.set_power(self.commands[-1] == "CHARGE ON")

    def close(self):
        pass


@pytest.fixture
def port(tmp_path, monkeypatch):
    p = PowerPort()
    monkeypatch.setattr(r, "DEVICE_ID_MAP_PATH", tmp_path / "devices.json")
    monkeypatch.setattr(r, "_open_serial_handle", lambda *args: nullcontext(p))
    monkeypatch.setattr(serial, "Serial", lambda *args, **kwargs: nullcontext(p))
    return p


@pytest.mark.parametrize("output", ["UART", "UDP"])
@pytest.mark.parametrize("custom", [False, True])
def test_start_requires_verified_pause(port, monkeypatch, output, custom):
    cfg = dict(eeg_rate_hz=1000, eeg_gain=24, eeg_channel_mask=1 if custom else 15,
               optical_mode="SEQ", optical_led_codes=[[25, 25]] * 4)
    if custom:
        port.replies.update(mock_cfg(cfg, output).replies)
        port.set_power(True)
    ask = []
    confirm = lambda: ask.append(True) or True
    if output == "UDP":
        assert r.request_eeg_udp_mode("COM8", 3000000, prefer_run=True, profile=cfg,
                                      eeg_input=(True, True) if custom else None, confirm_pause=confirm)
    else:
        monkeypatch.setattr(r.contract, "load_run_config", lambda: cfg)
        monkeypatch.setattr(r, "_open_serial_handle", lambda *args: port)
        rx = r.SerialReceiver("COM8")
        rx.prefer_run = True
        rx.eeg_input = (True, True) if custom else None
        rx.confirm_pause = confirm
        rx._probe_stream = lambda s: (b"", b"")
        assert rx._open() is port
        assert rx.confirm_pause is None
        # A background reconnect must not reuse the user's approval.
        port.set_power(True)
        with pytest.raises(r.ChargeLockError):
            rx._open()
        assert port.commands.pop() == "STATUS"
    assert ask == [True]
    assert port.commands[:7] == ["STATUS", "CONFIG POWER"] * 2 + [
        "CHARGE OFF", "STATUS", "CONFIG POWER"]
    assert port.commands[-1] == "RUN " + output + (" CFG" if custom else "")
    assert port.commands.count("CHARGE OFF") == 1 and "CHARGE ON" not in port.commands


@pytest.mark.parametrize("code", [0, 6, 7, 8, 9, 10, 99])
def test_fault_is_not_a_normal_lock(port, code):
    port.set_power(True, code)
    with pytest.raises(r.ChargeLockError):
        r._quick_run(port, "UART", confirm_pause=lambda: pytest.fail("unexpected prompt"))
    assert port.commands == ["STATUS", "CONFIG POWER"]


@pytest.mark.parametrize("failure", ["cancel", "stale", "not-applied", "still-locked",
                                     "telemetry", "unknown", "incomplete", "test", "busy"])
def test_no_config_or_run_on_failure(port, failure):
    if failure == "not-applied":
        port.replies["CHARGE OFF"] = b"OK CHARGE OFF result=8\r\n"
    if failure == "still-locked":
        port.update = False
    if failure == "telemetry":
        port.replies["CONFIG POWER"] = port.replies["CONFIG POWER"].replace(b"telemetry=0", b"telemetry=1")
    if failure == "unknown":
        port.replies["CONFIG POWER"] = b"ERR UNKNOWN COMMAND\r\n"
    if failure == "incomplete":
        port.replies["CONFIG POWER"] = b"CONFIG POWER lock=1\r\n"
    if failure == "test":
        port.replies["STATUS"] = port.replies["STATUS"].replace(b"test=-", b"test=DARK")
    if failure == "busy":
        port.replies["STATUS"] = port.replies["STATUS"].replace(b"FNIRS=0", b"FNIRS=1")

    def confirm():
        if failure == "stale":
            port.set_power(False)
        return failure != "cancel"

    with pytest.raises(r.LinkError):
        r._quick_run(port, "UDP", confirm_pause=confirm)
    assert set(port.commands) <= {"STATUS", "CONFIG POWER", "CHARGE OFF"}
    assert port.commands.count("CHARGE OFF") == int(failure in ("not-applied", "still-locked"))


def test_battery_and_unlocked(port):
    port.set_power(False)
    port.replies["CONFIG POWER"] = (
        b"CONFIG POWER lock=0 requested=1 applied=0 result=8 telemetry=8 vbus=0 charge=1\r\n")
    assert not r.idle_power_control("COM8", 3000000).usb
    r._quick_run(port, "UART", confirm_pause=lambda: pytest.fail("unexpected prompt"))
    assert not any(c.startswith("CHARGE") for c in port.commands)


def test_manual_restore_cannot_stop_a_running_device(port):
    port.set_power(False)
    p = r.idle_power_control("COM8", 3000000)
    port.replies["STATUS"] = port.replies["STATUS"].replace(b"EEG=0", b"EEG=1")
    with pytest.raises(r.ChargeLockError):
        r.idle_power_control("COM8", 3000000, p)
    assert "CHARGE ON" not in port.commands and "STOP" not in port.commands


@pytest.fixture(scope="session")
def qt_app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(qt_app):
    window = main_window.ClassicMainWindow(protocol="fw04")
    window.cmb_com.setCurrentText("COM8")
    yield window
    window.close()
    window.deleteLater()
    qt_app.processEvents()


def wait_until(done):
    deadline = time.monotonic() + 5
    while not done() and time.monotonic() < deadline:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.005)
    assert done()


@pytest.mark.parametrize("kind", ["serial", "udp"])
def test_stop_refresh_and_explicit_restore(port, win, monkeypatch, kind):
    win.cmb_src.setCurrentIndex(win.cmb_src.findData(kind))
    win._link_kind, win._link_com, win._link_baud = kind, "COM8", int(win.cmb_baud.currentText())
    port.set_power(False)
    win.source = SimpleNamespace(protocol="fw04", proto=kind, stop=lambda: None)
    win._update_charge_button()
    assert not win.btn_charge.isEnabled() and not win.btn_power.isEnabled()
    assert "采集中" in win.btn_charge.text()
    win._disconnect()
    wait_until(lambda: win._power_worker is None)
    assert port.commands == ["STATUS", "CONFIG POWER"]
    assert win.btn_charge.text() == "恢复充电" and win.btn_charge.isEnabled()
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a: QtWidgets.QMessageBox.Yes)
    win.btn_charge.click()
    wait_until(lambda: win._power_worker is None)
    assert port.commands[-5:] == ["STATUS", "CONFIG POWER", "CHARGE ON", "STATUS", "CONFIG POWER"]
    assert win.btn_charge.text() == "暂停充电"
    win.btn_charge.click()
    wait_until(lambda: win._power_worker is None)
    assert port.commands.count("CHARGE OFF") == 1
    assert win.btn_charge.text() == "恢复充电"
    win.cmb_com.setCurrentText("COM9")
    assert win.btn_charge.text() == "未连接" and not win.btn_charge.isEnabled()


@pytest.mark.parametrize("approve", [True, False])
def test_ui_worker_prompt(port, win, monkeypatch, approve):
    import source
    rx = SimpleNamespace()

    def start():
        r._quick_run(port, "UART", confirm_pause=rx.confirm_pause)

    fake = SimpleNamespace(_rx=rx, start=start, stop=lambda: None, proto="serial", protocol="fw04")
    monkeypatch.setattr(source, "make_source", lambda *a, **kw: fake)
    monkeypatch.setattr(win, "_install_source", lambda src: setattr(win, "source", src))

    def click(box):
        buttons = {b.text(): b for b in box.buttons()}
        buttons["暂停充电并采集" if approve else "取消"].click()
        return 0

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec_", click)
    win.btn_conn.click()
    wait_until(lambda: win._connection_worker is None)
    assert (win.source is fake) == approve
    assert ("CHARGE OFF" in port.commands) == approve
    assert ("RUN UART" in port.commands) == approve
    assert "CHARGE ON" not in port.commands


@pytest.mark.parametrize("reason", ["stop-error", "close", "link-loss"])
def test_never_restore_on_stop_failure_close_or_loss(port, win, reason):
    port.set_power(False)
    win._link_kind, win._link_com, win._link_baud = "udp", "COM8", int(win.cmb_baud.currentText())

    def stop():
        if reason == "stop-error":
            raise r.LinkError("STOP 未确认")

    win.source = SimpleNamespace(protocol="fw04", proto="udp", stop=stop,
                                 stats=lambda: {"link": "udp-eeg", "stall_s": 5.0,
                                                "error": "无线断流"})
    win._update_charge_button()
    if reason == "close":
        win.close()
    elif reason == "stop-error":
        win._disconnect()
        assert "未确认" in win.lbl_link.text()
    else:
        win._set_paused(True)
        win._refresh_link()
    assert win._power_worker is None and not win.btn_charge.isEnabled()
    assert port.commands == []


def test_manual_restore_needs_ack_and_state_readback(port, win, monkeypatch):
    port.set_power(False)
    win.btn_power.click()
    wait_until(lambda: win._power_worker is None)
    assert win.btn_charge.isEnabled()
    port.update = False
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a: QtWidgets.QMessageBox.Yes)
    win.btn_charge.click()
    wait_until(lambda: win._power_worker is None)
    assert port.commands.count("CHARGE ON") == 1
    assert not win.btn_charge.isEnabled() and "未确认" in win.lbl_link.text()


def test_power_fault_shown_and_read_only(port, win):
    port.set_power(True, 6)
    win.btn_power.click()
    wait_until(lambda: win._power_worker is None)
    assert not win.btn_charge.isEnabled() and win.btn_charge.text() == "电源状态异常"
    assert "温度保护" in win.lbl_link.text()
    assert port.commands == ["STATUS", "CONFIG POWER"]

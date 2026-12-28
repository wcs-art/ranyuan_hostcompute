"""Offline SRB1/RLD connection and persistence checks."""
import os
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import receivers
from test_live_v04_perf import Port


@pytest.mark.parametrize("output", ["UART", "UDP"])
@pytest.mark.parametrize("ref,rld", [(False, True), (True, True), (False, False), (True, False)])
def test_input_before_run(output, ref, rld, tmp_path, monkeypatch):
    monkeypatch.setattr(receivers, "DEVICE_ID_MAP_PATH", tmp_path / "ids.json")
    p = Port("RUN")
    p.replies["STATUS"] = b"STATE=RUN test=- lock=0 REF=OFF RLD=ON v04=1\r\n"
    a, b = ("ON" if v else "OFF" for v in (ref, rld))
    first, second = f"EEG REF {a}", f"EEG RLD {b}"
    p.replies[first] = f"OK {first} next REF={a} RLD=ON\r\n".encode()
    p.replies[second] = f"OK {second} next REF={a} RLD={b}\r\n".encode()
    receivers._quick_run(p, output, eeg_input=(ref, rld))
    assert p.commands[:4] == ["STATUS", "STOP", first, second]
    assert p.commands[-1] == "RUN " + output


def test_input_not_silently_ignored():
    p = Port()
    with pytest.raises(receivers.LinkError):
        receivers._quick_run(p, "UDP", eeg_input=(True, False))
    p.replies["STATUS"] = b"STATE=IDLE test=- lock=0 REF=- RLD=- v04=0\r\n"
    p.replies["EEG REF ON"] = b"OK EEG REF ON next REF=ON RLD=ON\r\n"
    for bad in (b"ERR BUSY\r\n", b"OK EEG RLD OFF next REF=ON RLD=ON\r\n"):
        p.replies["EEG RLD OFF"] = bad
        with pytest.raises(receivers.LinkError):
            receivers._quick_run(p, "UART", eeg_input=(True, False))
    assert not any(cmd.startswith("RUN ") for cmd in p.commands)


def test_f5_profile_uses_legacy_input_commands():
    """F5 的增益/掩码配置关闭快捷 RUN 时，REF/RLD 仍须先确认并应用。"""
    assert not receivers._run_profile({"eeg_channel_mask": 15,
                                       "optical_mode": "SEQ", "eeg_gain": 12,
                                       "eeg_rate_hz": 1000, "eeg_channels": 4,
                                       "optical_led_codes": [[25, 25]] * 4})
    port = Port()
    port.replies["STATUS"] = b"STATE=IDLE test=- lock=0 REF=OFF RLD=ON v04=1\r\n"
    port.replies["EEG REF ON"] = b"OK EEG REF ON next REF=ON RLD=ON\r\n"
    port.replies["EEG RLD OFF"] = b"OK EEG RLD OFF next REF=ON RLD=OFF\r\n"
    assert receivers._legacy_input_support(port, (True, False))
    receivers._set_eeg_input(port, (True, False), True)
    assert port.commands == ["STATUS", "EEG REF ON", "EEG RLD OFF"]


def test_saved_selection(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QApplication
    import main_window
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(receivers, "EEG_INPUT_PATH", tmp_path / "prefs.json")
    win = main_window.ClassicMainWindow(protocol="fw04")
    assert win._input_choices() == (False, True)
    win.chk_srb1.click()
    win.chk_rld.click()
    assert receivers.load_eeg_input() == (False, True)
    win.btn_save_input.click()
    win.close()
    again = main_window.ClassicMainWindow(protocol="fw04")
    assert again._input_choices() == (True, False)
    for kind in ("serial", "udp", "sim", "text"):
        again.cmb_src.setCurrentIndex(again.cmb_src.findData(kind))
        assert again.chk_srb1.isEnabled() == (kind in ("serial", "udp"))
    again.close()
    app.processEvents()


@pytest.mark.parametrize("kind", ["serial", "udp"])
def test_worker_passes_input_settings(kind, monkeypatch):
    import main_window
    import source
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    seen = {}

    class Device:
        def start(self):
            seen["started"] = True

        def stop(self):
            pass

    def make_source(name, **kw):
        seen["source"] = (name, kw.get("eeg_input"))
        return Device()

    def udp_mode(com, baud, **kw):
        seen["udp"] = (kw["prefer_run"], kw["eeg_input"])
        return True

    monkeypatch.setattr(source, "make_source", make_source)
    monkeypatch.setattr(receivers, "request_eeg_udp_mode", udp_mode)
    worker = main_window._ConnectionWorker(kind, "COM7", 3000000, 5000, "192.168.4.1", protocol="fw04")
    worker.eeg_input = (True, False)
    worker.run()
    assert seen["source"] == (kind, (True, False))
    assert seen["started"]
    if kind == "udp":
        assert seen["udp"] == (True, (True, False))
    app.processEvents()


def test_serial_source_input(monkeypatch):
    import source
    import device_frame
    previous = device_frame.get_layout().name
    try:
        src = source.make_source("serial", protocol="fw04", com="COM7", eeg_input=(False, False))
        assert src._rx.prefer_run and src._rx.eeg_input == (False, False)
    finally:
        device_frame.configure(layout=previous)


@pytest.mark.parametrize("suffix", [b"", b" ev1led=1 ev1rev=1"])
@pytest.mark.parametrize("lock", [0, 1])
def test_status_firmware_extensions(tmp_path, monkeypatch, suffix, lock):
    monkeypatch.setattr(receivers, "DEVICE_ID_MAP_PATH", tmp_path / "ids.json")
    port = Port()
    reply = (f"STATE=IDLE test=- id=1 lock={lock} EEG=0 rate=0 FNIRS=0 mode=0 "
             "sync=0 groups=00 UART=0 UDP=0 WIFI=10 cfg=1 REF=- RLD=- v04=0"
             ).encode() + suffix + b"\r\n"
    port.replies["STATUS"] = reply
    assert not receivers._INPUT_STATUS.search(reply[:-1])
    assert receivers._INPUT_STATUS.search(reply).groups() == (b"IDLE", str(lock).encode())
    if lock:
        with pytest.raises(receivers.ChargeLockError):
            receivers._quick_run(port, "UART")
        assert "RUN UART" not in port.commands
    else:
        receivers._quick_run(port, "UART")
        assert "RUN UART" in port.commands

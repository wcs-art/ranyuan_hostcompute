"""F5 CFG control handshake, including legacy refusal and USB-independent decode."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import serial
import receivers as r
import device_frame
import parameter_panel
from source import RealSource
from test_live_v04_perf import Port
from test_v04_frame import v04_frame


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "DEVICE_ID_MAP_PATH", tmp_path / "ids.json")
    return dict(eeg_rate_hz=1000, eeg_gain=24, eeg_channel_mask=1, optical_mode="SEQ",
                optical_led_codes=[[25, 25], [13, 7], [20, 21], [1, 0]])


def mock_cfg(p, output):
    port = Port()
    gain, mask, mode = p["eeg_gain"], p["eeg_channel_mask"], p["optical_mode"]
    tail = " WAIT HELLO/START" if output == "UDP" else ""
    port.replies.update({
        "STATUS": b"STATE=IDLE test=- id=1 lock=0 EEG=0 cfg=1 REF=- RLD=- v04=0",
        "EEG REF ON": b"OK EEG REF ON next REF=ON RLD=OFF",
        "EEG RLD ON": b"OK EEG RLD ON next REF=ON RLD=ON",
        f"EEG GAIN {gain}": f"OK EEG CONFIG gain={gain} mask=0F".encode(),
        f"EEG CHANNELS {mask}": f"OK EEG CONFIG gain={gain} mask={mask:02X}".encode(),
        "EEG RATE 1000": b"OK EEG RATE selected=1000 active=0",
        f"FNIRS MODE {mode}": f"OK FNIRS MODE {mode}".encode(),
        f"RUN {output} CFG": (f"OK RUN {output} CFG EEG=1000 GAIN={gain} MASK={mask:02X} "
                              f"REF=ON RLD=ON FNIRS={mode} FRAME=04 SYNC=OK{tail}").encode(),
    })
    for i, (a, b) in enumerate(p["optical_led_codes"], 1):
        port.replies[f"FNIRS LED {i} {a} {b}"] = (
            f"OK FNIRS LED source={i} wave1={a} wave2={b} preset=1 applied=0").encode()
    port.replies = {k: v.rstrip() + b"\r\n" for k, v in port.replies.items()}
    return port


@pytest.mark.parametrize("gain,mask,mode", [(24, 1, "SEQ"), (12, 5, "PAR"), (24, 15, "SEQ")])
def test_udp_cfg(profile, monkeypatch, gain, mask, mode):
    profile.update(eeg_gain=gain, eeg_channel_mask=mask, optical_mode=mode)
    port = mock_cfg(profile, "UDP")
    monkeypatch.setattr(serial, "Serial", lambda *a, **kw: nullcontext(port))
    assert r.request_eeg_udp_mode("fake", 3000000, True, (True, True), profile)
    assert port.commands[-1] == "RUN UDP CFG" and "RUN UDP" not in port.commands
    assert port.commands[1:3] == ["EEG REF ON", "EEG RLD ON"]
    assert f"EEG CHANNELS {mask}" in port.commands
    assert "FNIRS LED 2 13 7" in port.commands


def test_uart_cfg(profile):
    port = mock_cfg(profile, "UART")
    port.replies["RUN UART CFG"] += v04_frame(1)
    _, _, data = r._custom_uart_run(port, b"", SimpleNamespace(**profile, eeg_input=(True, True)))
    assert port.commands[-1] == "RUN UART CFG"
    assert (data + port.buf).endswith(v04_frame(1))


@pytest.mark.parametrize("bad", [b"MASK=0F", b"GAIN=12", b"REF=OFF", b"RLD=OFF"])
def test_mismatch_stops(profile, monkeypatch, bad):
    port = mock_cfg(profile, "UDP")
    field = bad.split(b"=")[0]
    old = next(x for x in port.replies["RUN UDP CFG"].split() if x.startswith(field + b"="))
    port.replies["RUN UDP CFG"] = port.replies["RUN UDP CFG"].replace(old, bad)
    monkeypatch.setattr(serial, "Serial", lambda *a, **kw: nullcontext(port))
    with pytest.raises(r.LinkError, match="回读不符"):
        r.request_eeg_udp_mode("fake", 3000000, True, (True, True), profile)
    assert port.commands[-1] == "STOP"


def test_old_udp_firmware(profile, monkeypatch):
    port = Port("RUN")
    port.replies["STATUS"] = b"STATE=RUN test=- id=1 lock=0 EEG=1 REF=ON RLD=ON v04=1\r\n"
    monkeypatch.setattr(serial, "Serial", lambda *a, **kw: nullcontext(port))
    with pytest.raises(r.LinkError, match="RUN UDP CFG"):
        r.request_eeg_udp_mode("fake", 3000000, True, (True, True), profile)
    assert port.commands == ["STATUS"]


def test_locked_f5(profile, monkeypatch):
    port = Port(lock=1)
    monkeypatch.setattr(parameter_panel, "_open_serial_handle", lambda *args: nullcontext(port))
    monkeypatch.setattr(r.contract, "load_run_config", lambda: profile)
    ok, error, _, _ = parameter_panel._run_f5("fake", 3000000, (1000, 24, 1, [[25, 25]] * 4))
    assert not ok and "充电锁" in error and port.commands == ["STATUS"]


def test_udp_gain_and_mode(profile, monkeypatch):
    profile.update(eeg_gain=12, optical_mode="PAR")
    src = RealSource(proto="udp", target_ip="127.0.0.1", com="fake")
    src.quick_udp, src.udp_profile = True, profile
    monkeypatch.setattr(src._rx, "start", lambda: None)
    seen = {}
    monkeypatch.setattr(device_frame, "configure", lambda **kw: seen.update(kw))
    src.start()
    assert seen["gain"] == 12 and src.joint_mode == "PAR"

"""四板联合开流回归，使用分片串口回执和真实帧格式，无需硬件。"""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import serial
import device_frame
import receivers as r
from source import RealSource
from test_live_v04_perf import Port
from test_v04_frame import v04_frame


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    profile = dict(optical_mode="SEQ", optical_led_codes=[[25, 25]] * 4,
                   eeg_rate_hz=1000, eeg_gain=24, eeg_channel_mask=15)
    monkeypatch.setattr(r.contract, "load_run_config", lambda: profile)
    monkeypatch.setattr(r, "DEVICE_ID_MAP_PATH", tmp_path / "ids.json")
    return profile


@pytest.mark.parametrize("mask", [None, 15])
def test_udp_reconnect(cfg, monkeypatch, mask):
    cfg["eeg_channel_mask"] = mask
    port = Port()
    port.replies.update({
        "STATUS": b"STATE=MANUAL test=- id=1 lock=0 EEG=1 REF=ON RLD=ON v04=0\r\n",
        "EEG REF OFF": b"OK EEG REF OFF next REF=OFF RLD=ON\r\n",
        "EEG RLD ON": b"OK EEG RLD ON next REF=OFF RLD=ON\r\n",
    })
    monkeypatch.setattr(serial, "Serial", lambda *a, **kw: nullcontext(port))
    assert r.request_eeg_udp_mode("fake", 3000000, True, (False, True))
    assert port.commands[:5] == ["STATUS", "STOP", "EEG REF OFF", "EEG RLD ON", "DEVICE UID"]
    assert port.commands[-1] == "RUN UDP"
    assert "EEG OUTPUT UDP" not in port.commands


@pytest.mark.parametrize("change", [dict(eeg_gain=3), dict(eeg_channel_mask=0),
                                    dict(eeg_rate_hz=750), dict(optical_mode="PAR3"),
                                    dict(optical_led_codes=[[64, 25]] * 4)])
def test_custom_udp_refused_before_open(cfg, monkeypatch, change):
    cfg.update(change)
    monkeypatch.setattr(serial, "Serial", lambda *a, **kw: pytest.fail("opened serial"))
    with pytest.raises(r.LinkError, match="F5"):
        r.request_eeg_udp_mode("fake", 3000000, True)


@pytest.mark.parametrize("active", ["05", "0F"])
def test_custom_uart_readback(cfg, active):
    cfg.update(eeg_channel_mask=5, eeg_gain=12, eeg_input=None)
    port = Port()
    port.replies.update({
        "EEG GAIN 12": b"OK EEG CONFIG gain=12 mask=0F",
        "EEG CHANNELS 5": b"OK EEG CONFIG gain=12 mask=05",
        "EEG RATE 1000": b"OK EEG RATE selected=1000 active=0",
        "FNIRS MODE SEQ": b"OK FNIRS MODE SEQ",
        "ENG EEG RESUME": b"OK ENG EEG RESUME",
        "FNIRS OPTICAL START": b"OK FNIRS OPTICAL START mode=1",
        "EEG CONFIG": (f"EEG CONFIG selected_rate=1000 selected_gain=12 selected_mask=05 "
                       f"active_rate=1000 active_gain=12 active_mask={active} applied=1").encode(),
        "EEG UART ON": b"OK EEG UART ON",
    })
    for i in range(1, 5):
        port.replies[f"FNIRS LED {i} 25 25"] = (
            f"OK FNIRS LED source={i} wave1=25 wave2=25 preset=1 applied=0").encode()
    port.replies = {k: v.rstrip() + b"\r\n" for k, v in port.replies.items()}
    write = port.write

    def respond(data):
        write(data)
        if data.strip() == b"FNIRS OPTICAL START":
            port.replies["STATUS"] = (b"STATE=MANUAL test=- id=1 lock=0 EEG=1 rate=1000 "
                                      b"FNIRS=1 mode=1 sync=1 groups=0F v04=1\r\n")
    port.write = respond
    if active == "05":
        r._custom_uart_run(port, b"", SimpleNamespace(**cfg))
        assert port.commands[-2:] == ["EEG CONFIG", "EEG UART ON"]
    else:
        with pytest.raises(r.LinkError, match="active"):
            r._custom_uart_run(port, b"", SimpleNamespace(**cfg))
        assert port.commands[-1] == "STOP" and "EEG UART ON" not in port.commands
    assert "EEG CHANNELS 5" in port.commands and "RUN UART" not in port.commands


@pytest.mark.parametrize("proto,mode,groups", [("serial", "SEQ", [1, 2, 3, 4]),
                                                ("serial", "PAR", [17, 2, 3]),
                                                ("udp", "SEQ", [1, 2, 3, 4]),
                                                ("udp", "SEQ", [0]),
                                                ("udp", "SEQ", [0, 255, 0]),
                                                ("serial", "PAR", [0, 255, 0])])
def test_confirm_and_preserve_frames(proto, mode, groups):
    old = device_frame.get_layout()
    try:
        device_frame.set_layout("fw04")
        src = RealSource(proto=proto, com="fake", target_ip="127.0.0.1", udp_replay=False)
        src.joint_mode = mode
        if 255 in groups:
            if proto == "udp":
                src.udp_profile = {"eeg_rate_hz": 250}
            else:
                src._rx.eeg_rate_hz = 250
        src._rx._push(b"".join(v04_frame(i, g) for i, g in enumerate(groups * 2)))
        if groups == [0]:
            with pytest.raises(RuntimeError, match="缺少组"):
                src.confirm_joint_stream(timeout=0.1)
        else:
            src.confirm_joint_stream(timeout=0.3)
            assert len(src.poll_frames()) == len(groups) * 2
            assert not src.poll_frames()
    finally:
        device_frame.set_layout(old)

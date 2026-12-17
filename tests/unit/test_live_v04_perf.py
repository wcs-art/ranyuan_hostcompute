"""v04 快捷命令、变长 UDP 和实时绘图回归。无需连接设备。"""
import time

import numpy as np
import pytest

import device_frame
import receivers
from monitor_14ch import peak_envelope
from source import RealSource
from test_v04_frame import v04_frame


class Port:
    """按固件 app_control.inc 提供分片回执。"""
    def __init__(self, state="IDLE", lock=0):
        self.commands = []
        self.buf = b""
        self.replies = {
            "STATUS": f"STATE={state} test=- id=1 lock={lock} EEG=0 v04=0\r\n".encode(),
            "DEVICE UID": b"DEVICE UID 0123456789ABCDEF01234567 id=0\r\n",
            "DEVICE ID SET 1": b"OK DEVICE ID id=1\r\n",
            "STOP": b"OK STOP IDLE\r\n",
            "RUN UART": b"OK RUN UART EEG=1000 FNIRS=SEQ FRAME=04 SYNC=OK\r\n" + v04_frame(1),
            "RUN UDP": b"OK RUN UDP EEG=1000 FNIRS=SEQ FRAME=04 SYNC=OK WAIT HELLO/START\r\n",
        }

    def reset_input_buffer(self):
        self.buf = b""

    def flush(self):
        pass

    def write(self, data):
        cmd = data.decode().strip()
        self.commands.append(cmd)
        self.buf = b"OK TIME SYNC\r\n" if cmd.startswith("TIME SYNC ") else self.replies[cmd]

    @property
    def in_waiting(self):
        return min(32, len(self.buf))

    def read(self, n):
        data, self.buf = self.buf[:n], self.buf[n:]
        return data


@pytest.mark.parametrize("mode", ["UART", "UDP"])
def test_quick_run_reconnect(mode, tmp_path, monkeypatch):
    monkeypatch.setattr(receivers, "DEVICE_ID_MAP_PATH", tmp_path / "ids.json")
    port = Port("RUN")
    uid, slot, pre = receivers._quick_run(port, mode)
    assert slot == 1 and uid == "0123456789ABCDEF01234567"
    assert port.commands[:4] == ["STATUS", "STOP", "DEVICE UID", "DEVICE ID SET 1"]
    assert port.commands[4].startswith("TIME SYNC ")
    assert port.commands[5:] == ["RUN " + mode]
    if mode == "UART":
        assert (pre + port.buf).endswith(v04_frame(1))


def test_idle_known_id(tmp_path, monkeypatch):
    monkeypatch.setattr(receivers, "DEVICE_ID_MAP_PATH", tmp_path / "ids.json")
    port = Port()
    port.replies["DEVICE UID"] = b"DEVICE UID 0123456789ABCDEF01234567 id=1\r\n"
    receivers._quick_run(port, "UART")
    assert port.commands[:2] == ["STATUS", "DEVICE UID"]
    assert port.commands[2].startswith("TIME SYNC ")
    assert port.commands[3:] == ["RUN UART"]


def test_refusal_and_old_firmware(monkeypatch, tmp_path):
    monkeypatch.setattr(receivers, "DEVICE_ID_MAP_PATH", tmp_path / "ids.json")
    port = Port(lock=1)
    with pytest.raises(receivers.ChargeLockError):
        receivers._quick_run(port, "UART")
    assert port.commands == ["STATUS"]
    port.replies["STATUS"] = b"ERR UNKNOWN COMMAND; send HELP\r\n"
    assert receivers._quick_run(port, "UART") is None
    port = Port()
    port.replies["RUN UDP"] = b"ERR RUN WIFI AP timeout/error\r\n"
    with pytest.raises(receivers.LinkError, match="WIFI AP"):
        receivers._quick_run(port, "UDP")
    assert "STOP" not in port.commands


def test_udp_variable_frames_background():
    old = device_frame.get_layout().name
    device_frame.set_layout("fw04")
    src = RealSource(proto="udp", target_ip="127.0.0.1", com="", udp_replay=False)
    rx = src._rx
    try:
        rx.test_sequences = set(range(10))
        rx.running = True
        src.enable_background_decode()
        stream = b"".join(v04_frame(i, i % 5) for i in range(1, 101))
        rx._handle_datagram(stream, ("127.0.0.1", 5000))
        frames = []
        deadline = time.monotonic() + 2
        while len(frames) < 100 and time.monotonic() < deadline:
            frames.extend(src.poll_frames())
            time.sleep(0.005)
        assert [fr["seq"] for fr in frames] == list(range(1, 101))
        assert not rx.invalid_packets
    finally:
        src.stop()
        device_frame.set_layout(old)
    assert src._decoder is None


def test_peak_and_gap():
    x = np.arange(25000)
    y = np.zeros(len(x))
    y[31], y[32], y[320] = 26, -13, np.nan
    xx, yy = peak_envelope(x, y, 700)
    assert len(xx) < 2200 and xx[0] == 0 and xx[-1] == len(x)-1
    assert np.all(np.diff(xx) >= 0)
    assert {31, 32, 320}.issubset(xx)
    np.testing.assert_equal(y[xx], yy)

def test_serial_decoder_drains_on_stop():
    old = device_frame.get_layout().name
    device_frame.set_layout("fw04")
    src = RealSource(proto="serial")
    rx = src._rx
    try:
        rx.running = True  # 仅模拟队列，不打开串口
        src.enable_background_decode()
        data = b"".join(v04_frame(i, i % 5) for i in range(1, 301))
        for first in range(0, len(data), 307):
            rx._push(data[first:first + 307])
        src.stop()
        assert [fr["seq"] for fr in src.poll_frames()] == list(range(1, 301))
        assert not src.poll_frames()
        assert src._decoder is None
    finally:
        src.stop()
        device_frame.set_layout(old)

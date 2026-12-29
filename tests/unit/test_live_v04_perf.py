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


@pytest.mark.parametrize("pixels", [724, 1366, 1440])
def test_no_long_tail_or_duplicate_points(pixels):
    x = np.arange(10000)
    y = np.repeat(np.sin(np.arange(1000)), 10)
    xx, yy = peak_envelope(x, y, pixels)
    assert xx[0] == 0 and xx[-1] == 9999
    assert 0 < np.diff(xx).min() <= np.diff(xx).max() <= 2*np.ceil(len(x)/pixels)
    np.testing.assert_equal(yy, y[xx])


def test_multiple_gaps_in_one_bucket():
    x = np.arange(10000)
    y = np.ones(10000)
    y[[3, 7]] = np.nan
    xx, yy = peak_envelope(x, y, 700)
    assert {2, 3, 4, 6, 7, 8}.issubset(xx)
    assert np.isnan(yy).sum() == 2


def test_v04_placeholder_holds_display_but_not_real_loss():
    from monitor_14ch import Monitor14, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    m = Monitor14()
    m.timer.stop()
    m.n_baseline = 2
    try:
        def push(seq, new):
            m.push_frame(seq, [0.]*4, [np.nan]*10, [np.nan]*10,
                         raw=[100000., 120000.]*10 if new else [0.]*20,
                         fnirs_version=4, fnirs_new=new, slot_mask=tuple(range(10)) if new else ())
        push(1, True)
        push(2, True)
        push(3, False)
        assert not m._slot_real_now.any()
        for buf in (m.buf_hbo, m.buf_hbr):
            assert np.isfinite(buf[:, 1]).all()
            np.testing.assert_equal(buf[:, 1], buf[:, 2])
        push(5, True)
        assert np.isnan(m.buf_hbo[:, 3]).all()
    finally:
        m.close()


def test_gap_hints_only_for_bounded_short_optical_gaps():
    from monitor_14ch import short_optical_gaps
    x = np.arange(200) / 1000.
    y = np.arange(200, dtype=float)
    for start, end in [(0, 4), (10, 20), (30, 40), (50, 101), (130, 140), (190, 200)]:
        y[start:end] = np.nan
    before = y.copy()
    xx, yy = short_optical_gaps(x, y, 1000., [36])
    np.testing.assert_equal(yy, [9, 20, 129, 140])
    np.testing.assert_equal(xx, yy/1000.)
    np.testing.assert_equal(y, before)


def test_optical_hint_is_separate_from_measured_curve():
    from monitor_14ch import Monitor14, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    m = Monitor14()
    m.timer.stop()
    try:
        m.fs_fnirs = 1000.
        x = np.arange(100) / 1000.
        y = np.ones(100)
        y[30:50] = np.nan
        for view, curve in [(m.plots[8], m.curves[8]), (m._big, m._big_curve),
                            (m._overlay_fnirs_vb, m._overlay_curves[8])]:
            m._draw_gap_hint(view, curve, x, y)
            hint = m._gap_hints[curve]
            np.testing.assert_equal(hint.getData()[0], [0.029, 0.05])
            assert hint.opts["connect"] == "pairs"
        assert np.isnan(y[30:50]).all()
    finally:
        m.close()


def test_late_baseline_recovers_independently():
    from monitor_14ch import Monitor14, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    m = Monitor14()
    m.timer.stop()
    try:
        m.n_baseline = 2
        for seq in range(1, 5):
            raw = [100000.] * 20
            raw[9] = -1000. if seq <= 2 else 120000.
            m.push_frame(seq, [0.]*4, [np.nan]*10, [np.nan]*10, raw=raw,
                         fnirs_version=4, fnirs_new=True, slot_mask=tuple(range(10)))
        assert np.isfinite(m.buf_hbo[0, 1:4]).all()
        assert np.isnan(m.buf_hbo[4, :3]).all()
        assert np.isfinite(m.buf_hbo[4, 3])
        assert (m._base_count == 2).all()
        m.reset_buffers()
        assert not m._base_count.any() and m._base_rows is None
    finally:
        m.close()

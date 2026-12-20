"""RC05 interoperability vectors from AppEegLink_BuildCBatch and BuildFrame."""
import struct
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

import device_frame as df
from receivers import EspUdpReceiver
from source import UdpReplayBuffer


# Synthetic group 1, signed 24-bit limits, opt_dt_us=17, tick wrap,
# then an EEG-only sample with a soft event at tick 0.
PACKET = bytes.fromhex(
    "52430501020c510000000000ffffffff0068e5cf8b010000"
    "0003010c000080ffff7fffffff00000011000000000100000200000300007bff"
    "01820000000080ffff7fffffff0100000300000000734e9a44")
RAW = bytes.fromhex(
    "aa5501040300000000ffffffff0068e5cf8b0100000c0c01"
    "000080ffff7fffffff000000110000000001000002000003000000000000007bff"
    "aa5501040201000000000000000168e5cf8b0100000c0000"
    "000080ffff7fffffff0100000300000000734e")


def test_firmware_vector(monkeypatch):
    monkeypatch.setattr(df, "_LAYOUT", df.LAYOUT_FW04)
    assert df.expand_rc05(PACKET) == RAW
    frames = list(df.parse_stream(bytearray(RAW)))
    assert [f.seq for f in frames] == [0, 1]
    assert all(f.crc_ok and f.header_ok for f in frames)


def with_crc(b):
    return bytes(b[:-2]) + struct.pack("<H", df.crc16_modbus(b[:-2]))


def test_crc_layers_and_structural_checks():
    bad = bytearray(PACKET)
    bad[-5] ^= 1
    with pytest.raises(ValueError, match="packet CRC"):
        df.expand_rc05(bytes(bad))
    with pytest.raises(ValueError, match="frame CRC"):
        df.expand_rc05(with_crc(bad))
    for index in (3, 4, 5, 6, 24, 25, 26, 27):
        bad = bytearray(PACKET)
        bad[index] ^= 1
        with pytest.raises(ValueError):
            df.expand_rc05(with_crc(bad))
    for length in range(len(PACKET)):
        with pytest.raises(ValueError):
            df.expand_rc05(PACKET[:length])


def test_negotiation_recovery_and_fallback():
    rx = EspUdpReceiver("192.168.4.1")
    sent = []
    rx._send = lambda payload: sent.append(payload) or True
    rx.running = True
    for capability, cmd in [(b"C\x05", b"STARTC"), (b"\0\0", b"START"), (b"P\x04", b"START")]:
        rx._hello(reset_tests=True)
        for seq in range(10):
            hdr = struct.pack("<4sIII", b"RY\x01\x01", seq, 1000 + seq, 0xA55A3CC3)
            rx._handle_datagram(hdr + bytes(18) + capability + bytes(12), rx.target)
        assert sent[-2:] == [b"HELLO", cmd]
        if cmd == b"STARTC":
            rx._handle_datagram(PACKET[:-1] + b"\0", rx.target)
            assert rx.pop() is None and rx.rc05_bad == 1
            rx._handle_datagram(PACKET, rx.target)
            assert rx.rc05_ok == 1
        else:
            rx._handle_datagram(PACKET, rx.target)
            assert rx.pop() is None
            rx._handle_datagram(RAW, rx.target)
        item = rx.pop()
        assert item == RAW and item.rc05 == (cmd == b"STARTC")
        rx._check_idle(rx._last_eeg + 1.1)
        assert sent[-1] == cmd

def test_rc05_repair_keeps_socket_and_orders_only_once():
    rx = EspUdpReceiver("192.168.4.1")
    sent = []
    rx._send = lambda data: sent.append(data) or True
    rx.running = rx._streaming = True
    rx._start_command = b"STARTC"
    rx._last_eeg = 1.
    rx._check_idle(3.5)
    assert rx._epoch == 0 and b"HELLO" not in sent
    rx._check_idle(6.)
    assert rx._epoch == 1 and b"HELLO" in sent

    def batch(n):
        return [dict(seq=i & 0xffffffff) for i in range(n, n+50)]

    requests, out = [], []
    buf = UdpReplayBuffer(lambda a, b: requests.append((a, b)))
    buf.set_rc05(True)
    with patch("source.time.monotonic") as clock:
        for tm, frames in [(0., batch(-75)), (.05, batch(25)), (.4, []),
                           (.8, batch(-25)), (.85, batch(-25))]:
            clock.return_value = tm
            out.extend(buf.feed(frames))
        out.extend(buf.flush())
    assert requests[0] == (0xffffffff-24, 24)
    assert [f["seq"] for f in out] == [i & 0xffffffff for i in range(-75, 75)]
    assert buf.nack_recovered == buf.nack_dups == 50 and not buf.nack_giveup_frames


def test_rc05_expired_gap_has_sequence_range():
    buf = UdpReplayBuffer(lambda a, b: True, latency_frames=1)
    buf.set_rc05(True)
    with patch("source.time.monotonic") as clock:
        clock.return_value = 0.
        assert buf.feed([{"seq": 100}, {"seq": 151}]) == [{"seq": 100}]
        clock.return_value = 1.3
        assert buf.feed([{"seq": 152}]) == [{"seq": 151}, {"seq": 152}]
    assert buf.nack_giveup_frames == 50
    assert buf.stats()["nack_last_abandoned"] == (101, 150)



def test_missing_whole_batch_replayed_before_gap_timeout():
    def batch(start):
        return [dict(seq=i, device_id=1) for i in range(start, start + 50)]

    requests = []
    buf = UdpReplayBuffer(lambda a, b: requests.append((a, b)), rate_hz=1000)
    out = []
    with patch("source.time.monotonic") as clock:
        for t, start in [(0, 0), (.1, 100), (.15, 150), (.20, 200),
                         (.25, 250), (.31, 300), (.32, 50)]:
            clock.return_value = t
            out.extend(buf.feed(batch(start)))
    out.extend(buf.flush())
    assert requests[0][0] == 50
    assert [f["seq"] for f in out] == list(range(350))
    assert buf.nack_recovered == 50 and not buf.nack_giveup_frames

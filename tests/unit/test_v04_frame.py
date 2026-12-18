"""固件 v04 分组帧经过串口切帧、组装后到达现有波形界面。"""
import os
import struct
import sys
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

import numpy as np
from PyQt5 import QtWidgets

import device_frame
import receivers
from monitor_14ch import Monitor14
from source import RealSource


# 独立按固件 AppDataFrame_BuildV04 的字段顺序生成串口字节。
GROUP_SLOTS = {
    0: (), 1: (0, 1), 2: (2, 3, 4), 3: (5, 6, 7),
    4: (8, 9), 0x11: (0, 1, 8, 9), 0xFF: tuple(range(10)),
}


def _s24(value):
    return (value & 0xFFFFFF).to_bytes(3, "little")


def _crc(data):
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
    return crc.to_bytes(2, "little")


def v04_frame(seq, group=0, *, event=0, ts=None, pairs=None):
    slots = GROUP_SLOTS[group]
    body = (bytes((7, 4, 3 if group else 2)) +
            struct.pack("<IIQ", seq, 1000 + seq if ts is None else ts, 0x0102030405060708) +
            bytes((12, 6 * len(slots), group)) +
            b"".join(_s24(v) for v in (-1, 22, 33, 44)))
    if group:
        body += struct.pack("<H", 321)
        for i, slot in enumerate(slots):
            a, b = pairs[i] if pairs is not None else (1000 + slot, 2000 + slot)
            body += _s24(a) + _s24(b)
    body += struct.pack("<BI", event, 9000 + seq)
    return b"\xAA\x55" + body + _crc(body)


class V04FrameTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        device_frame.configure(layout="fw04", gain=24, vref=4.5,
                               preamp_gain=1000)

    def tearDown(self):
        device_frame.set_layout("v1")

    def test_lengths_fields_and_fragmented_old_new_stream(self):
        self.assertEqual([len(v04_frame(i, g)) for i, g in enumerate(GROUP_SLOTS)],
                         [43, 57, 63, 63, 57, 69, 105])
        old = device_frame.pack_frame(7, 1, 1001, [1, 2, 3, 4],
                                      [[0, 0]] * 10, flags=2,
                                      layout=device_frame.LAYOUT_FW100)
        stream = b"OK FNIRS OPTICAL START\r\n" + old + v04_frame(2, 1, event=3)
        buf = bytearray(stream[:49])
        self.assertEqual(device_frame.parse_stream(buf), [])
        buf.extend(stream[49:139])
        first = device_frame.parse_stream(buf)
        self.assertEqual([f.proto_ver for f in first], [1])
        buf.extend(stream[139:])
        second = device_frame.parse_stream(buf)
        self.assertEqual([f.proto_ver for f in second], [4])
        frame = second[0]
        self.assertTrue(frame.crc_ok and frame.header_ok)
        self.assertEqual(frame.eeg_raw, [-1, 22, 33, 44])
        self.assertEqual(frame.fnirs_raw[:2], [[1000, 2000], [1001, 2001]])
        self.assertEqual((frame.fnirs_group_id, frame.opt_dt_us), (1, 321))
        self.assertEqual((frame.event_type, frame.event_ts), (3, 9002))

    def test_ten_slots_reach_eeg_and_fnirs_waveforms(self):
        old = device_frame.pack_frame(7, 1, 1001, [1, 2, 3, 4],
                                      [[0, 0]] * 10, flags=2,
                                      layout=device_frame.LAYOUT_FW100)
        stream = old + b"".join(v04_frame(2 + i, group)
                                for i, group in enumerate((1, 2, 3, 4)))

        class FakeReceiver:
            chunks = [stream[:77], stream[77:151], stream[151:]]

            def pop(self):
                return self.chunks.pop(0) if self.chunks else None

            def stats(self):
                return {"link": "serial"}

        source = RealSource(proto="serial")
        source._rx = FakeReceiver()
        packets = source.poll_frames()
        self.assertEqual(len(packets), 5)
        self.assertEqual([p["fnirs_version"] for p in packets], [1, 4, 4, 4, 4])
        self.assertEqual([p["fnirs_new"] for p in packets],
                         [False, False, False, False, True])
        self.assertEqual(source.stats()["fnirs_new_frames"], 1)
        self.assertTrue(packets[-1]["v04"])
        self.assertEqual(packets[-1]["group_id"], 4)
        self.assertEqual(packets[-1]["slot_mask"], tuple(range(10)))
        self.assertEqual(packets[-1]["raw"],
                         [v for slot in range(10)
                          for v in (float(1000 + slot), float(2000 + slot))])

        monitor = Monitor14()
        monitor.timer.stop()
        try:
            monitor._set_wave_view(True)
            for packet in packets:
                monitor.push_frame(**packet)
            self.assertEqual(monitor.fnirs_version, 4)
            self.assertEqual(monitor._n_eeg, 5)
            self.assertTrue(np.isfinite(monitor.buf_eeg[:, -1]).all())
            self.assertTrue(all(monitor._ch_ok[4:14]))
            np.testing.assert_array_equal(monitor.buf_hbo[:, 4],
                                          [1000 + i for i in range(10)])
        finally:
            monitor.close()

    def test_bad_crc_does_not_hide_next_good_frame(self):
        bad = bytearray(v04_frame(1, 1))
        bad[25] ^= 1
        good = v04_frame(2, 1)

        class FakeReceiver:
            chunks = [bytes(bad) + good]

            def pop(self):
                return self.chunks.pop(0) if self.chunks else None

        source = RealSource(proto="serial")
        source._rx = FakeReceiver()
        packets = source.poll_frames()
        self.assertEqual([p["seq"] for p in packets], [2])
        self.assertGreaterEqual(source.n_crc_bad, 1)

    def test_default_concentration_view_receives_complete_rounds(self):
        stream = b"".join(v04_frame(i * 4 + j + 1, group)
                          for i in range(3)
                          for j, group in enumerate((1, 2, 3, 4)))

        class FakeReceiver:
            chunks = [stream]

            def pop(self):
                return self.chunks.pop(0) if self.chunks else None

        source = RealSource(proto="serial")
        source._rx = FakeReceiver()
        packets = source.poll_frames()
        monitor = Monitor14()
        monitor.timer.stop()
        monitor.n_baseline = 2
        monitor.fnirs_quality = None
        try:
            for packet in packets:
                monitor.push_frame(**packet)
            self.assertFalse(monitor.wave_view)
            self.assertEqual(sum(p["fnirs_new"] for p in packets), 3)
            self.assertTrue(np.isfinite(
                monitor.buf_hbo[:, (monitor._n_fn - 1) % monitor.buf_hbo.shape[1]]).all())
        finally:
            monitor.close()

    def test_fallback_requests_fresh_status_without_stopping_eeg(self):
        old = device_frame.pack_frame(7, 2, 1002, [1, 2, 3, 4],
                                      [[0, 0]] * 10, flags=2,
                                      layout=device_frame.LAYOUT_FW100)

        class FakeReceiver:
            chunks = [v04_frame(1) + old]
            requests = 0

            def pop(self):
                return self.chunks.pop(0) if self.chunks else None

            def request_optical_status(self):
                self.requests += 1

            def stats(self):
                return {"link": "serial"}

        source = RealSource(proto="serial")
        source._rx = FakeReceiver()
        packets = source.poll_frames()
        self.assertEqual([p["seq"] for p in packets], [1, 2])
        self.assertEqual(source._rx.requests, 1)
        self.assertEqual(source.stats()["optical_fallback_seq"], 2)

    def test_receiver_queries_fault_details_on_same_handle(self):
        receiver = receivers.SerialReceiver(com="COM17")
        receiver.optical_status_raw = "FNIRS OPTICAL active=1 invalid=0"
        receiver._optical_status_queried = True
        receiver._eeg_status_queried = True
        receiver._last_query_t = time.monotonic()

        class FakeSerial:
            written = []

            def write(self, data):
                self.written.append(data)

            def flush(self):
                pass

        serial = FakeSerial()
        receiver.request_optical_status()
        self.assertEqual(receiver.optical_status_raw, "")
        receiver._poll_if_due(serial, time.monotonic())
        self.assertEqual(serial.written, [b"FNIRS STATUS\r\n"])
        receiver._consume_bytes(
            b"FNIRS OPTICAL active=0 mode=1 invalid=1 overrun=0 i2c_errors=0 err=00000000\r\n"
            b"FNIRS EEG_CONTROL rev=1 fault_reason=5 fault_age_us=2001\r\n")
        self.assertIn("active=0", receiver.stats()["optical_status_raw"])
        self.assertIn("fault_reason=5", receiver.stats()["optical_control_raw"])


if __name__ == "__main__":
    unittest.main()

"""Version 03 serial bytes must reach the EEG and seven optical plots."""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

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


def frame(seq, values, new, unlocked=False):
    raw = bytearray(device_frame.pack_frame(
        dev=1, seq=seq, ts=seq, eeg=[11 + seq, 22, 33, 44],
        fnirs=values, flags=1 if new else 0))
    raw[3] = 3
    if unlocked:
        raw[4] |= device_frame.FLAG_FNIRS_EEG_UNLOCKED
    raw[98:100] = device_frame.crc16_modbus(raw[2:98]).to_bytes(2, "little")
    return bytes(raw)


class ThreeBoardSerialDisplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_fragmented_serial_frames_reach_seven_waveforms(self):
        device_frame.configure(layout="fw100", gain=24, vref=4.5,
                               preamp_gain=1000)
        first = [[1000 + i, 2000 + i] for i in range(7)] + [[999, 999]] * 3
        second = [[1100 + i, 2100 + i] for i in range(7)] + [[999, 999]] * 3
        stream = (b"OK FNIRS OPTICAL START\r\n" + frame(1, first, True) +
                  frame(2, [[0, 0]] * 10, False, unlocked=True) +
                  frame(3, second, True, unlocked=True))

        class FakeReceiver:
            chunks = [stream[:43], stream[43:165], stream[165:]]
            def pop(self):
                return self.chunks.pop(0) if self.chunks else None
            def stats(self):
                return {"link": "serial"}

        source = RealSource(proto="serial")
        source._rx = FakeReceiver()
        packets = source.poll_frames()
        self.assertEqual(len(packets), 3)
        self.assertEqual([p["fnirs_new"] for p in packets], [True, False, True])
        self.assertEqual([p["fnirs_version"] for p in packets], [3, 3, 3])
        self.assertEqual(source.stats()["fnirs_version"], 3)
        self.assertEqual(source.stats()["fnirs_new_frames"], 2)
        self.assertTrue(source.stats()["fnirs_phase_unlocked"])
        self.assertEqual(source.stats()["fnirs_phase_unlocked_frames"], 2)
        self.assertEqual(packets[0]["raw"][14:], [0.0] * 6)

        monitor = Monitor14()
        monitor.timer.stop()
        try:
            monitor._set_wave_view(True)
            for packet in packets:
                monitor.push_frame(**packet)
            self.assertEqual(monitor.fnirs_version, 3)
            self.assertTrue(all(monitor._ch_ok[4:11]))
            self.assertFalse(any(monitor._ch_ok[11:14]))
            self.assertIn("三板七槽试验", monitor.fnirs_state())
            self.assertEqual(monitor._n_eeg, 3)
            self.assertTrue(np.isfinite(monitor.buf_eeg[0, 0]))
            np.testing.assert_array_equal(monitor.buf_hbo[0, :3],
                                          [1000, 1000, 1100])
            self.assertTrue(np.isnan(monitor.buf_hbo[7:10, :3]).all())
            monitor._tick(force=True)
            self.assertTrue(len(monitor.curves[4].getData()[0]) > 0)
        finally:
            monitor.close()

    def test_default_concentration_view_uses_seven_real_slots(self):
        monitor = Monitor14()
        monitor.timer.stop()
        monitor.n_baseline = 2
        monitor.fnirs_quality = None
        base = [100000.0, 110000.0] * 7 + [0.0] * 6
        changed = [90000.0, 99000.0] * 7 + [0.0] * 6
        nan10 = [float("nan")] * 10
        try:
            for seq, raw in ((1, base), (2, base), (3, changed)):
                monitor.push_frame(seq=seq, eeg_uv=[1.0] * 4,
                                   hbo=nan10, hbr=nan10, raw=raw,
                                   fnirs_version=3, fnirs_new=True)
            self.assertFalse(monitor.wave_view)
            self.assertIn("三板七槽试验", monitor.fnirs_state())
            self.assertTrue(np.isfinite(monitor.buf_hbo[:7, 2]).all())
            self.assertTrue(np.isnan(monitor.buf_hbo[7:10, 2]).all())
            self.assertTrue(np.isnan(monitor.buf_hbr[7:10, 2]).all())
            previous = monitor.buf_hbo[:, 2].copy()
            monitor.push_frame(seq=4, eeg_uv=[1.0] * 4,
                               hbo=nan10, hbr=nan10, raw=None,
                               fnirs_version=3, fnirs_new=False)
            np.testing.assert_allclose(monitor.buf_hbo[:7, 3], previous[:7])
            self.assertTrue(np.isnan(monitor.buf_hbo[7:10, 3]).all())
        finally:
            monitor.close()

    def test_optional_serial_setup_checks_charge_before_optical_start(self):
        class FakeSerial:
            def __init__(self, *args, **kwargs):
                self.commands = []
                self.pending = b""
                self.probe = b"\xAA\x55x\xAA\x55y"

            @property
            def in_waiting(self):
                return len(self.pending or self.probe)

            def read(self, count):
                if self.pending:
                    reply, self.pending = self.pending, b""
                    return reply
                reply, self.probe = self.probe, b""
                return reply

            def write(self, data):
                command = data.decode("ascii").strip()
                self.commands.append(command)
                if command == "DEVICE UID":
                    self.pending = b"DEVICE UID 00112233445566778899AABB id=0\r\n"
                elif command.startswith("DEVICE ID SET "):
                    self.pending = (f"OK DEVICE ID id={command[14:]}\r\n"
                                    .encode("ascii"))
                elif command == "FNIRS OPTICAL STOP":
                    self.pending = b"OK FNIRS OPTICAL STOP hal=0\r\n"
                elif command == "EEG RATE 1000":
                    self.pending = b"OK EEG RATE selected=1000 active=1000 uart_baud=3000000\r\n"
                else:
                    self.pending = f"OK {command} result=0\r\n".encode("ascii")
                return len(data)

            def flush(self):
                pass

            def reset_input_buffer(self):
                self.probe = b""

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as temp_dir:
            serial_module = types.ModuleType("serial")
            serial_module.Serial = FakeSerial
            with patch.dict(sys.modules, {"serial": serial_module}), \
                 patch.object(receivers.contract, "load_run_config",
                              return_value={"optical_mode": "PAR3"}), \
                 patch.object(receivers, "DEVICE_ID_MAP_PATH",
                              Path(temp_dir) / "device_ids.json"):
                rx = receivers.SerialReceiver(com="COM_TEST", baud=3_000_000)
                ser = rx._open()
                commands = ser.commands
                self.assertLess(commands.index("FNIRS OPTICAL STOP"),
                                commands.index("FNIRS MODE PAR3"))
                self.assertLess(commands.index("FNIRS MODE PAR3"),
                                commands.index("FNIRS OPTICAL START"))
                self.assertEqual(commands.count("EEG UART ON"), 2)
                self.assertLess(commands.index("EEG UART ON"),
                                commands.index("FNIRS OPTICAL START"))
                self.assertEqual(commands[-1], "EEG UART ON")
                self.assertFalse(any(cmd.startswith("FNIRS LED ") for cmd in commands))
                self.assertIn("PAR3 启动命令已确认", rx.mode_note)
                ser.close()

    def test_optical_status_is_queried_once_and_kept_for_diagnosis(self):
        with patch.object(receivers.contract, "load_run_config",
                          return_value={"optical_mode": "SEQ3"}):
            rx = receivers.SerialReceiver(com="COM_TEST")
        rx._opened_at = 10.0

        class FakeSerial:
            def __init__(self):
                self.writes = []
            def write(self, data):
                self.writes.append(data)
            def flush(self):
                pass

        ser = FakeSerial()
        rx._poll_if_due(ser, 10.6)
        rx._poll_if_due(ser, 10.7)
        rx._poll_if_due(ser, 11.1)
        rx._poll_if_due(ser, 11.2)
        self.assertEqual(ser.writes.count(b"FNIRS STATUS\r\n"), 1)
        self.assertEqual(ser.writes.count(b"EEG STATUS\r\n"), 1)
        rx._consume_bytes(b"\xaa\x55xFNIRS OPTICAL active=0 mode=3 sync=0 ")
        rx._consume_bytes(b"rdy=0 cycles=0 invalid=1\r\n\xaa\x55y")
        rx._consume_bytes(b"FNIRS EEG_ANCHOR pending=0 start_us=80 phase_valid=1 ")
        rx._consume_bytes(b"phase_err_us=1001 phase_max_us=1001 phase_faults=1\r\n")
        rx._consume_bytes(b"FNIRS TIME rounds=42 eeg_pairs=42 eeg_ms=1234 ")
        rx._consume_bytes(b"optical_ms=1233 eeg_minus_rdy_us=45..350\r\n")
        self.assertEqual(rx.stats()["optical_status_raw"],
                         "FNIRS OPTICAL active=0 mode=3 sync=0 rdy=0 cycles=0 invalid=1")
        self.assertIn("phase_faults=1", rx.stats()["optical_anchor_raw"])
        self.assertIn("optical_ms=1233", rx.stats()["optical_time_raw"])
        rx._consume_bytes(b"EEG acquisition=1 frames=250 missed_drdy=2 dropped=0\r\n")
        self.assertEqual(rx.stats()["mcu_missed_drdy"], 2)


if __name__ == "__main__":
    unittest.main()

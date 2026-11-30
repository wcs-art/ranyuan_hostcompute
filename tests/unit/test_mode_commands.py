"""串口模式切换命令的顺序和确认，无需连接真实设备。"""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

from receivers import (LinkError, SerialReceiver, request_eeg_udp_mode,
                       parse_battery_reply, parse_status_reply, POLL_COMMANDS)
from contract import battery_status_text


class FakeSerial:
    def __init__(self, replies=None):
        self.writes = []
        self.pending = b""
        self.closed = False
        self.replies = replies or {}

    @property
    def in_waiting(self):
        return len(self.pending)

    def reset_input_buffer(self):
        self.pending = b""

    def write(self, data):
        self.writes.append(data)
        default = {
            b"EEG OUTPUT UART\r\n": b"OK EEG OUTPUT UART result=0\r\n",
            b"EEG UART ON\r\n": b"OK EEG UART ON\r\n",
            b"EEG OUTPUT UDP\r\n": b"OK EEG OUTPUT UDP result=0\r\n",
        }
        response = self.replies.get(data, default.get(data, b""))
        self.pending = response.pop(0) if isinstance(response, list) else response
        return len(data)

    def flush(self):
        pass

    def read(self, size):
        chunk, self.pending = self.pending[:size], self.pending[size:]
        return chunk

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class ModeCommandTest(unittest.TestCase):
    def test_uart_mode_uses_receiver_port_before_reading(self):
        port = FakeSerial()
        with mock.patch("serial.Serial", return_value=port) as factory:
            opened = SerialReceiver(com="COM17", baud=921600)._open()
        self.assertIs(opened, port)
        factory.assert_called_once_with("COM17", 921600, timeout=0.2, write_timeout=2)
        self.assertEqual(port.writes,
                         [b"EEG OUTPUT UART\r\n", b"EEG UART ON\r\n"])
        self.assertFalse(port.closed)

    def test_udp_mode_releases_control_port(self):
        port = FakeSerial()
        with mock.patch("serial.Serial", return_value=port):
            request_eeg_udp_mode("COM17", 921600)
        self.assertEqual(port.writes, [b"EEG OUTPUT UDP\r\n"])
        self.assertTrue(port.closed)

    def test_uart_charge_lock_is_cleared_before_retry(self):
        port = FakeSerial({
            b"EEG UART ON\r\n": [
                b"ERR EEG UART blocked by charge lock; send CHARGE OFF\r\n",
                b"OK EEG UART ON\r\n"],
            b"CHARGE OFF\r\n": b"OK CHARGE OFF result=0\r\n",
        })
        with mock.patch("serial.Serial", return_value=port):
            SerialReceiver(com="COM17", baud=921600)._open()
        self.assertEqual(port.writes, [b"EEG OUTPUT UART\r\n", b"EEG UART ON\r\n",
                                       b"CHARGE OFF\r\n", b"EEG UART ON\r\n"])

    def test_udp_charge_lock_is_cleared_before_retry(self):
        port = FakeSerial({
            b"EEG OUTPUT UDP\r\n": [b"ERR EEG OUTPUT UDP result=6\r\n",
                                        b"OK EEG OUTPUT UDP result=0\r\n"],
            b"CHARGE OFF\r\n": b"OK CHARGE OFF result=0\r\n",
        })
        with mock.patch("serial.Serial", return_value=port):
            request_eeg_udp_mode("COM17", 921600)
        self.assertEqual(port.writes, [b"EEG OUTPUT UDP\r\n", b"CHARGE OFF\r\n",
                                       b"EEG OUTPUT UDP\r\n"])
        self.assertTrue(port.closed)

    def test_pending_charge_off_is_reported_as_failure(self):
        port = FakeSerial({
            b"EEG UART ON\r\n": b"ERR EEG UART blocked by charge lock; send CHARGE OFF\r\n",
            b"CHARGE OFF\r\n": b"OK CHARGE OFF result=8\r\n",
        })
        with mock.patch("serial.Serial", return_value=port):
            with self.assertRaisesRegex(LinkError, "未实际生效"):
                SerialReceiver(com="COM17", baud=921600)._open()
        self.assertTrue(port.closed)


class BatteryStatusQueryTest(unittest.TestCase):
    """按 README_UART_COMMANDS.md 回包格式解析；read_result 不是电量字段。"""

    def test_battery_percent_is_parsed(self):
        # 权威回包前缀是 IP5356M CHARGE；电量只在明确带 % 时取。
        self.assertEqual(parse_battery_reply(b"IP5356M CHARGE soc=87% vbus=0"),
                         (87.0, "IP5356M CHARGE soc=87% vbus=0"))
        self.assertEqual(parse_battery_reply(b"IP5356M CHARGE pct=42.5%\r"),
                         (42.5, "IP5356M CHARGE pct=42.5%"))

    def test_read_result_is_not_battery_percent(self):
        # 2026-11-30 现场更正：read_result=8 不是 8% 电量，不能显示成百分比。
        line = b"IP5356M CHARGE STANDBY read_result=8 int=0"
        self.assertEqual(parse_battery_reply(line), (-1.0, line.decode()))
        self.assertEqual(battery_status_text(line.decode()),
                         "非电量字段 read_result=8")

    def test_unknown_battery_format_keeps_raw_and_reports_unknown(self):
        # 文档未给百分比字段名；vbus(mV)/裸数字/超范围不得当成百分比。
        for raw in (b"IP5356M CHARGE request=ON applied=1 vbus=3700 chg=0",
                    b"IP5356M CHARGE battery=87", b"IP5356M CHARGE soc=150%"):
            pct, text = parse_battery_reply(raw)
            self.assertEqual(pct, -1.0, raw)
            self.assertIn("IP5356M CHARGE", text)

    def test_status_dropped_is_parsed(self):
        # README:49/73 EEG STATUS 的 dropped 是链路累计丢样数。
        line = b"EEG acquisition=1 output=UART uart=1 dropped=3 uart_sent=900"
        self.assertEqual(parse_status_reply(line),
                         (3, line.decode()))
        self.assertEqual(parse_status_reply(b"EEG uart=1"), (None, "EEG uart=1"))

    def test_split_ascii_reply_across_reads_is_assembled(self):
        rx = SerialReceiver(com="COM17")
        rx._consume_bytes(b"\xaa\x55\x00\x01IP5356M CHARGE soc=6")
        self.assertEqual(rx.battery_pct, -1.0)          # 半行不猜
        rx._consume_bytes(b"7%\r\n")
        self.assertEqual(rx.battery_pct, 67.0)
        self.assertEqual(rx.battery_raw, "IP5356M CHARGE soc=67%")

    def test_status_line_updates_mcu_dropped(self):
        rx = SerialReceiver(com="COM17")
        rx._consume_bytes(b"EEG acquisition=1 output=UART dropped=12\r\n")
        self.assertEqual(rx.mcu_dropped, 12)
        self.assertEqual(rx.stats()["mcu_dropped"], 12)

    def test_query_writes_bat_read_and_reports_write_failure(self):
        port = FakeSerial()
        rx = SerialReceiver(com="COM17")
        rx._query_commands(port)
        self.assertEqual(port.writes, [POLL_COMMANDS[0]])
        self.assertEqual(rx.stats()["query_error"], "")

        # 按权威命令表轮换 BAT READ / EEG STATUS
        alt_port = FakeSerial()
        alt_rx = SerialReceiver(com="COM17")
        for _ in range(len(POLL_COMMANDS)):
            alt_rx._query_commands(alt_port)
        self.assertEqual(alt_port.writes, list(POLL_COMMANDS))
        self.assertIn(b"BAT READ\r\n", alt_port.writes)
        self.assertIn(b"EEG STATUS\r\n", alt_port.writes)
        self.assertEqual(alt_rx.stats()["last_query"],
                         POLL_COMMANDS[-1].decode().strip())

        # UI 点"读电量"强制问 BAT READ
        force_port = FakeSerial()
        force_rx = SerialReceiver(com="COM17")
        force_rx._query_commands(force_port, force_battery=True)
        self.assertEqual(force_port.writes, [b"BAT READ\r\n"])

        class BrokenPort:
            def write(self, _):
                raise OSError("port gone")

            def flush(self):
                pass

        rx._query_commands(BrokenPort())
        self.assertIn("发送失败", rx.stats()["query_error"])

    def test_ascii_reply_glued_to_binary_tail_is_parsed(self):
        """回包贴在 AA55 帧二进制尾后也能抓到；纯二进制残片不当回包。"""
        rx = SerialReceiver(com="COM17")
        rx._consume_bytes(b"\xaa\x55\x01\x02\x03IP5356M CHARGE soc=87%\r\n")
        self.assertEqual(rx.battery_pct, 87.0)
        self.assertEqual(rx.battery_raw, "IP5356M CHARGE soc=87%")

        rx2 = SerialReceiver(com="COM17")
        rx2._consume_bytes(b"\xaa\x55\x01\xff\x00EEG acquisition=1 dropped=5\r\n")
        self.assertIn("EEG acquisition=", rx2.status_raw)
        self.assertEqual(rx2.mcu_dropped, 5)

        rx3 = SerialReceiver(com="COM17")
        rx3._consume_bytes(b"\xaa\x55\x01\xff\x00\x0a\xff")
        self.assertEqual(rx3.battery_raw, "")
        self.assertEqual(rx3.battery_pct, -1.0)


if __name__ == "__main__":
    unittest.main()

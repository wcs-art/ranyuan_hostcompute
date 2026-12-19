# -*- coding: utf-8 -*-
"""充电命令：只发下位机 README_UART_COMMANDS.md:43-44 已确认的 CHARGE ON/OFF。
待机时允许用户经状态核验后手动操作，采集期间禁止通过界面改变充电。

期望来源（[规格]，非从实现反推）：
  - `CHARGE ON` -> `OK/ERR CHARGE ON result=<u>\r\n`
  - result=0 应用成功；result=8 也回 OK，但只是请求记录，PMIC 未应用
  - 开启充电触发 CHARGE LOCK，固件停止 EEG 采集/发送
证据等级：[E1] 假串口对象自测 + [E2] 离屏 UI；真机 [E3] 未验证。
"""
from __future__ import annotations

import threading
import time

import pytest

from receivers import (CHARGE_COMMANDS, SerialReceiver, _send_charge_text,
                       parse_charge_reply)


class FakeSer:
    """最小串口替身：记录写出的命令，按块吐回包。"""

    def __init__(self, reply=b"OK CHARGE ON result=0\r\n", step=0):
        self.reply = bytes(reply)
        self.step = int(step) or len(self.reply) or 1
        self.pos = 0
        self.writes = []

    def reset_input_buffer(self):
        self.pos = 0

    def write(self, data):
        self.writes.append(bytes(data))
        return len(data)

    def flush(self):
        pass

    @property
    def in_waiting(self):
        return max(0, len(self.reply) - self.pos)

    def read(self, n):
        if self.pos >= len(self.reply):
            return b""
        part = self.reply[self.pos:self.pos + min(n, self.step)]
        self.pos += len(part)
        return part


# 1 -----------------------------------------------------------------------
@pytest.mark.parametrize("on,name", [(True, "ON"), (False, "OFF")])
def test_charge_command_names(on, name):
    """[规格] 命令字固定 CHARGE ON / CHARGE OFF，不是 AA56 帧。"""
    assert CHARGE_COMMANDS[on] == f"CHARGE {name}"


# 2 -----------------------------------------------------------------------
def test_parse_charge_reply_result_zero_is_applied():
    ok, msg = parse_charge_reply(b"OK CHARGE ON result=0\r\n", True)
    assert ok is True
    assert "已应用" in msg


def test_parse_charge_reply_result_eight_is_not_applied():
    """[规格] result=8 虽回 OK，但 PMIC 未应用，不能当充电已开启。"""
    ok, msg = parse_charge_reply(b"OK CHARGE ON result=8\r\n", True)
    assert ok is False
    assert "未应用" in msg


def test_parse_charge_reply_error_and_no_reply():
    ok, msg = parse_charge_reply(b"ERR CHARGE OFF result=1\r\n", False)
    assert ok is False and "result=1" in msg
    ok, msg = parse_charge_reply(b"IP5356M CHARGE STANDBY vbat=4170mV soc=88%\r\n", True)
    assert ok is False and "明确回包" in msg


# 3 -----------------------------------------------------------------------
def test_send_charge_text_waits_for_full_result():
    """[规格] result 分块到达时不能拿半行判失败。"""
    ser = FakeSer(b"OK CHARGE OFF result=0\r\n", step=3)
    ok, msg = _send_charge_text(ser, False, 1.0)
    assert ok is True
    assert ser.writes == [b"CHARGE OFF\r\n"]


def test_send_charge_text_timeout_is_visible():
    ser = FakeSer(b"", step=1)
    ok, msg = _send_charge_text(ser, True, 0.05)
    assert ok is False
    assert "没有收到明确回包" in msg


# 4 -----------------------------------------------------------------------
def test_serial_receiver_send_charge_reuses_handle():
    """[规格] 串口链路复用已打开句柄，回包由读线程转交，不被状态解析吃掉。"""
    ser = FakeSer(b"OK CHARGE ON result=0\r\n", step=5)
    rx = SerialReceiver(com="COM9")
    rx._ser = ser
    rx.running = True

    def feeder():
        while rx._text_waiter is None:
            time.sleep(0.001)
        time.sleep(0.01)
        with rx._text_waiter["lock"]:
            rx._text_waiter["buf"].extend(b"OK CHARGE ON result=0\r\n")

    threading.Thread(target=feeder, daemon=True).start()
    ok, msg = rx.send_charge(True, 1.0)
    assert ok is True
    assert ser.writes == [b"CHARGE ON\r\n"]
    assert rx._text_waiter is None          # 事务结束必须清空，不能污染下一条命令


def test_serial_receiver_send_charge_requires_open_port():
    rx = SerialReceiver(com="COM9")
    with pytest.raises(RuntimeError, match="未打开或已断开"):
        rx.send_charge(True)


# 5 -----------------------------------------------------------------------
def test_idle_charge_button_and_legacy_command_path(tmp_path, monkeypatch):
    """[E2 离屏] 未连接及采集中均禁止手动充电。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
    pytest.importorskip("pyqtgraph")
    import main_window

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = main_window.ClassicMainWindow()
    assert w.btn_charge.text() == "未连接" and not w.btn_charge.isEnabled()
    assert w._charge_control_available() is False

    sent = {}

    class FakeRx:
        def send_charge(self, on):
            sent["on"] = on
            return True, f"CHARGE {'ON' if on else 'OFF'} result=0 已应用"

    w.source = type("S", (), {"_rx": FakeRx()})()
    w._link_kind = "serial"
    w._link_com = "COM9"
    w._link_baud = 921600
    w.mon.battery_raw = "IP5356M CHARGE DISABLED vbat=3800mV soc=1%"
    w._update_charge_button()
    assert not w.btn_charge.isEnabled() and not w.btn_power.isEnabled()
    w.btn_charge.click()
    assert not sent
    assert w._charge_control_available() is True

    ok = w._send_charge_command(True)
    assert ok is True
    assert sent["on"] is True
    assert any("[CHARGE]" in w.log.item(i).text() for i in range(w.log.count()))
    # result=0 已应用：即使 BAT 原文还没变，状态缓存也必须记下来。
    assert w._charge_override is True


def test_charge_lock_hint_states_no_auto_charge():
    """自动充电已关停；提示不得再承诺"上位机会自动 CHARGE OFF"。"""
    rx = SerialReceiver(com="COM9")

    class LockSer(FakeSer):
        def read(self, n):
            rx.running = False
            return b"CHARGE LOCK: EEG TX disabled\r\n"

    rx._ser = LockSer(b"")
    rx.running = True
    rx._read_loop(rx._ser)
    assert "充电禁传" in rx.error
    assert "EEG UART ON" in rx.error
    assert "非上位机下发" in rx.error
    assert "自动发 CHARGE OFF" not in rx.error   # 自动充电已停用，不能再假承诺
    assert "点底部" not in rx.error


def test_offline_source_has_no_charge_control():
    """[E2 离屏] 离线回放没有设备，自动充电也不下发。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
    pytest.importorskip("pyqtgraph")
    import main_window

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = main_window.ClassicMainWindow()
    w.source = object()
    w._link_kind = "text-file"
    w._link_com = ""
    assert w._charge_control_available() is False
    w._maybe_auto_charge_on()
    assert any("CHARGE-AUTO" in w.log.item(i).text()
               for i in range(w.log.count())) is False

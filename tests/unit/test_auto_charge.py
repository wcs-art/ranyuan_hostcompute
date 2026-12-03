"""自动充电：连接即 CHARGE ON，电量达阈值自动 CHARGE OFF。

[规格] 用户 2026-12-03 选择「上位机自动下发」：数据线接上就默认充电、
充满电就停止。只验证上位机下发与状态机，充电物理过程属下位机/PMIC，
真机 [E3] 未验证。
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
pytest.importorskip("pyqtgraph")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app):
    import main_window
    w = main_window.ClassicMainWindow()
    yield w
    w.close()


def _wire_serial(win, replies=None, enable_auto=True):
    """装一个假串口链路；enable_auto 显式控制自动充电开关（默认交付是 False）。"""
    sent = []
    resumed = []
    win._auto_charge_enabled = enable_auto

    class FakeRx:
        def send_charge(self, on):
            sent.append(on)
            return True, f"CHARGE {'ON' if on else 'OFF'} result=0 已应用"

        def resume_eeg_uart(self):
            resumed.append("EEG UART ON")
            return True, "EEG UART ON 已确认，固件恢复 EEG 发送"

    win.source = type("S", (), {"_rx": FakeRx()})()
    win._link_kind = "serial"
    win._link_com = "COM9"
    win._link_baud = 921600
    win._update_charge_button()
    win._resumed = resumed
    return sent


def _log_has(win, text):
    return any(text in win.log.item(i).text() for i in range(win.log.count()))


def test_default_auto_charge_is_off(win, monkeypatch):
    """交付默认：连接不自动下发 CHARGE，EEG 不会被充电禁传停发。"""
    import main_window
    assert main_window.AUTO_CHARGE_ON_CONNECT is False
    sent = _wire_serial(win, enable_auto=False)
    win._maybe_auto_charge_on()
    assert sent == [], "默认不该发 CHARGE ON"
    assert win._auto_charge_sent is False


def test_connect_auto_sends_charge_on_once(win):
    sent = _wire_serial(win)
    win._maybe_auto_charge_on()
    win._maybe_auto_charge_on()          # 重复调用不能连发两条
    assert sent == [True]
    assert win._charge_override is True
    assert _log_has(win, "[CHARGE-AUTO]")


def test_full_battery_auto_sends_charge_off_once(win):
    sent = _wire_serial(win)
    win._maybe_auto_charge_on()
    win.mon.set_battery(96.0, "IP5356M CHARGE CHARGING vbat=4170mV soc=96%")

    win._tick_proxy()
    win._tick_proxy()                    # 第二次不能重复关
    assert sent == [True, False]
    assert win._auto_charge_stopped is True
    assert _log_has(win, "自动发 CHARGE OFF")


def test_no_auto_off_below_threshold_or_without_soc(win):
    sent = _wire_serial(win)
    win._maybe_auto_charge_on()
    win.mon.set_battery(88.0, "IP5356M CHARGE CHARGING vbat=4100mV soc=88%")
    win._tick_proxy()
    assert sent == [True]

    win.mon.set_battery(-1.0, "IP5356M CHARGE STANDBY read_result=8 int=0")
    win._tick_proxy()
    assert sent == [True], "没有电量百分比时不能猜满电"


def test_auto_off_resumes_eeg_uart(win):
    """停充后必须补发 EEG UART ON，否则固件禁传解除但波形仍断。"""
    sent = _wire_serial(win)
    win._maybe_auto_charge_on()
    win.mon.set_battery(96.0, "IP5356M CHARGE CHARGING vbat=4170mV soc=96%")
    win._tick_proxy()
    assert sent == [True, False]
    assert win._resumed == ["EEG UART ON"], "CHARGE OFF 后没有补发 EEG 启动命令"
    assert _log_has(win, "[EEG-RESUME]")


def test_resume_failure_is_visible(win):
    """补发失败必须留红字，不许静默——现场波形断了要能查到原因。"""
    _wire_serial(win)
    win.source._rx.resume_eeg_uart = lambda: (False, "EEG UART ON 被固件拒绝")
    assert win._resume_eeg_uart() is False
    assert _log_has(win, "[EEG-RESUME!]")


def test_offline_link_does_not_auto_charge(win):
    win.source = object()
    win._link_kind = "text-file"
    win._link_com = ""
    win._maybe_auto_charge_on()
    assert _log_has(win, "CHARGE-AUTO") is False


def test_conflicting_soc_does_not_auto_stop(win, monkeypatch):
    """电量计自洽性存疑时不能贸然停充；失败必须可见。"""
    import main_window
    monkeypatch.setattr(main_window, "AUTO_CHARGE_OFF_PCT", 0.0)
    sent = _wire_serial(win)
    win._maybe_auto_charge_on()
    win.mon.set_battery(0.0, "IP5356M CHARGE DISABLED vbat=4500mV soc=0%")
    win._tick_proxy()
    assert sent == [True]
    assert _log_has(win, "未自动停止充电")

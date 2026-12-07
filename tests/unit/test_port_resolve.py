"""控制串口动态解析回归。

[规格] 来自用户要求：端口不能写死，按当前实际端口自动切换；候选不唯一时不猜。
电量走同一串口的 BAT READ，端口解析错就必然没有电量读数，所以把选口规则钉死在这里。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from source import resolve_com


class _Ports:
    """替换 serial.tools.list_ports.comports，避免测试碰真机串口。"""

    def __init__(self, monkeypatch, entries):
        import serial.tools.list_ports as lp
        self.entries = entries
        monkeypatch.setattr(lp, "comports", lambda: [SimpleNamespace(**e) for e in entries])


def test_preferred_port_exists_kept(monkeypatch):
    """[规格] 指定口真实存在就原样用，不做多余切换。"""
    _Ports(monkeypatch, [{"device": "COM4", "description": "CP210x"}])
    assert resolve_com("COM4") == ("COM4", "")


def test_missing_preferred_falls_back_to_only_port(monkeypatch):
    """[规格] 预设口消失、本机只剩一个口：自动切过去，且必须留下说明。"""
    _Ports(monkeypatch, [{"device": "COM4", "description": "Silicon Labs CP210x"}])
    com, note = resolve_com("COM3")
    assert com == "COM4"
    assert "自动选用唯一串口" in note and "COM3" in note


def test_missing_preferred_picks_single_usb_uart(monkeypatch):
    """[规格] 多口时只认唯一 USB-UART 描述，不按编号猜。"""
    _Ports(monkeypatch, [
        {"device": "COM4", "description": "Silicon Labs CP210x USB to UART Bridge"},
        {"device": "COM9", "description": "Bluetooth Serial Port"},
    ])
    com, note = resolve_com("COM3")
    assert com == "COM4"
    assert "USB-UART" in note


def test_ambiguous_ports_defer_to_ui(monkeypatch):
    """[规格] 候选不唯一且无法判别时返回空，交给界面选，绝不猜错设备。"""
    _Ports(monkeypatch, [
        {"device": "COM4", "description": "USB Serial Device"},
        {"device": "COM5", "description": "USB Serial Device"},
    ])
    com, note = resolve_com("COM3")
    assert com == ""
    assert "多个候选" in note


def test_no_port_reports_empty(monkeypatch):
    """[规格] 一个口都没有：返回空并记录原因，不能假装 COM3 还在。"""
    _Ports(monkeypatch, [])
    com, note = resolve_com("COM3")
    assert com == ""
    assert "未发现任何串口" in note

"""串口断线自动重连: 板子复位 / Type-C 松动后必须自己回来。

为什么单独测:
    原实现在 read() 抛异常时直接 break 退出线程, 但 self.running 仍是 True,
    于是 start() 的 `if self.running: return` 永远拦住重开, 而全项目没有任何
    重连入口 —— 现场只能关掉整个程序, 表现成"链路不通"。
"""
from __future__ import annotations

import sys
import time
import types

import pytest

from receivers import LinkError, SerialReceiver
import receivers as receivers_module


class _FakeSerial:
    """可编程假串口: 读 fail_after 次后抛"设备已移除", 模拟板子复位。"""

    def __init__(self, com: str, baud: int, timeout: float = 0.2, fail_after: int = 3):
        self.com = com
        self.baud = baud
        self.timeout = timeout
        self.fail_after = fail_after
        self.reads = 0
        self.closed = False
        # 两个 AA55 帧头：真实新板子就是"上电已连续发帧"，探测到即停，
        # 不会在探测窗口里把断线计数耗尽。
        self._payload = b"\xAA\x55" + bytes(10) + b"\xAA\x55" + bytes(10)
        self._left = 10
        self._pending_ack = b""   # 握手阶段待读的 "OK ... result=0"

    @property
    def in_waiting(self) -> int:
        return len(self._pending_ack or self._payload)

    def read(self, n: int) -> bytes:
        # 启动握手：_send_eeg_command 写完命令后立刻 read 等固件确认。
        # 这一段不计入 fail_after —— 那个计数是给"读帧时设备被拔掉"用的。
        if self._pending_ack:
            ack, self._pending_ack = self._pending_ack, b""
            return ack
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            raise OSError("ClearCommError failed (device removed)")
        time.sleep(0.002)      # 像真的串口一样持续有数据, 但不空转吃满 CPU
        return self._payload

    def close(self) -> None:
        self.closed = True

    def reset_input_buffer(self) -> None:
        # 源码在发模式命令前会清接收缓冲（避免残留帧被当成命令应答）。
        self._pending_ack = b""

    def flush(self) -> None:
        pass

    def write(self, data: bytes) -> int:
        # 源码现在要跟固件做命令握手：发 "EEG OUTPUT UART" / "EEG UART ON"
        # 并等 "OK ... result=0"。假串口按命令回一段确认，否则 start() 直接
        # 抛 LinkError，根本走不到"读帧->断线重连"这条被测路径。
        cmd = data.decode("ascii", "replace").strip()
        if cmd:
            if cmd == "DEVICE UID":
                self._pending_ack = b"DEVICE UID 00112233445566778899AABB id=0\r\n"
            elif cmd.startswith("DEVICE ID SET "):
                self._pending_ack = f"OK DEVICE ID id={cmd[14:]}\r\n".encode("ascii")
            elif cmd.startswith("FNIRS OPTICAL STOP"):
                # 真实固件回 "hal="(0=清理完成, 2=暂忙)，不是通用的 "result="。
                self._pending_ack = b"OK FNIRS OPTICAL STOP hal=0\r\n"
            elif cmd.startswith("EEG RATE "):
                rate = cmd.split()[-1]
                self._pending_ack = (f"OK EEG RATE selected={rate} "
                                     f"active={rate}\r\n").encode("ascii")
            elif cmd.startswith("FNIRS LED "):
                _, _, src, w1, w2 = cmd.split()
                self._pending_ack = (f"OK FNIRS LED source={src} wave1={w1} "
                                     f"wave2={w2} preset=1\r\n").encode("ascii")
            else:
                self._pending_ack = f"OK {cmd} result=0\r\n".encode("ascii")
        return len(data)


@pytest.fixture()
def fake_serial(monkeypatch, tmp_path):
    """把 serial.Serial 换成假实现, 返回"造出来的串口句柄"列表。

    第一个句柄读 3 次后抛"设备已移除"(模拟板子复位), 之后重开的句柄都正常 ——
    这才是真实情形: 重连成功后就该恢复收数, 而不是一直故障。
    """
    # Legacy handshake fixture has no F5 gain/mask replies. Keep the stub
    # independent of the operator's saved gain, mask and selected EEG rate.
    monkeypatch.setattr(receivers_module.contract, "load_run_config", lambda: {
        "optical_mode": "SEQ", "eeg_rate_hz": 500, "optical_led_codes": [[25, 25]] * 4,
    })
    made: list[_FakeSerial] = []
    monkeypatch.setattr(receivers_module, "DEVICE_ID_MAP_PATH",
                        tmp_path / "device_ids.json")

    def factory(com, baud, timeout=0.2, write_timeout=None, **kwargs):
        # 源码 new 了 write_timeout=2（写命令要限时），mock 必须收下这个参数，
        # 否则测试报 "unexpected keyword argument 'write_timeout'" —— 那是 mock 落后，
        # 不是串口链路坏了。其余未知关键字一并吞掉，避免以后加参数又挂。
        # fail_after 取 20 而不是 3：启动握手现在要发 STOP 重试 + EEG RATE + 4×LED，
        # 途中偶尔会多读一次 payload；阈值太小会把"握手还没完"误判成"设备被拔"，
        # 于是 stop() 的停流确认偶发失败。断线仍发生在读帧阶段，语义不变。
        fs = _FakeSerial(com, baud, timeout, fail_after=20 if not made else None)
        made.append(fs)
        return fs

    mod = types.ModuleType("serial")
    mod.Serial = factory
    monkeypatch.setitem(sys.modules, "serial", mod)
    return made


def _wait(pred, timeout: float = 2.0, step: float = 0.02) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(step)
    return False


def test_serial_reconnects_after_device_removed(fake_serial):
    """读中断后应自动重开串口, 而不是让线程死掉。"""
    rx = SerialReceiver(com="COM_TEST", baud=921600, retry_s=0.1)
    rx.start()
    try:
        assert _wait(lambda: len(fake_serial) >= 2), (
            f"断线后应重新打开串口, 实际只打开过 {len(fake_serial)} 次; error={rx.error!r}"
        )
        # 重连成功后 error 应被清掉, 链路行回到绿色
        assert _wait(lambda: rx.error is None), f"重连成功但 error 未清: {rx.error!r}"
        # 重连后必须继续收字节(不是空转): 字节数要能继续增长
        before = rx.n_bytes
        assert _wait(lambda: rx.n_bytes > before), "重连后没有继续收数据"
        assert rx.running is True
    finally:
        rx.stop()


def test_stop_does_not_reconnect(fake_serial):
    """主动停止后不得再重连(否则关窗口会留下反复开串口的幽灵线程)。"""
    rx = SerialReceiver(com="COM_TEST", retry_s=0.1)
    rx.start()
    rx.stop()
    time.sleep(0.4)
    assert len(fake_serial) == 1, f"stop() 后仍重连了 {len(fake_serial)} 次"
    assert rx.running is False


def test_open_failure_still_raises_link_error(monkeypatch):
    """首次打开失败必须同步抛 LinkError —— 现场靠它弹窗, 不能静默进重连。"""

    def boom(*a, **k):
        raise OSError("拒绝访问, 端口被占用")

    mod = types.ModuleType("serial")
    mod.Serial = boom
    monkeypatch.setitem(sys.modules, "serial", mod)

    rx = SerialReceiver(com="COM9")
    with pytest.raises(LinkError) as ei:
        rx.start()
    assert "COM9" in str(ei.value)
    assert rx.running is False

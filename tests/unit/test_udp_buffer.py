"""UDP 接收缓冲与队列溢出可见性: 防丢包的第一层(纯本机, 不依赖固件)。

为什么单独测:
    Windows 默认 UDP 内核接收缓冲只有几十 KB。100Hz 批帧在 UI 卡顿/导出文件
    时会把整包丢在内核层 —— 应用层连"收到过"都不知道, 现场只看到丢包率升高。
    esp_communication_test.py 用 SO_RCVBUF=1MB 规避, 上位机此前没有设。
    用户态队列 deque(maxlen) 满了也是静默丢最老的包, 同样不可见。
    这两条都违反"失败必须可见", 这里锁住: 缓冲必须设、丢包必须计数。

    注意: 真正的 NACK 重传需要固件支持 RY/AA55 帧重发窗口, 属于另一回事,
    本文件不测也不假设固件具备该能力。
"""
from __future__ import annotations

import socket

import receivers
from receivers import UDP_RCVBUF, UdpReceiver, EspUdpReceiver


class _FakeSock:
    """仅记录 setsockopt/bind 顺序的假 UDP socket, 不碰真实网络。"""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self._rcvbuf = 0

    def setsockopt(self, level, optname, value) -> None:
        self.calls.append(("setsockopt", level, optname, value))
        self._rcvbuf = int(value)

    def getsockopt(self, level, optname) -> int:
        self.calls.append(("getsockopt", level, optname))
        return self._rcvbuf

    def bind(self, addr) -> None:
        self.calls.append(("bind", addr))

    def settimeout(self, value) -> None:
        self.calls.append(("settimeout", value))

    def getsockname(self):
        return ("0.0.0.0", 55000)

    def recvfrom(self, n):
        raise OSError("fake socket: stop receive loop")

    def sendto(self, payload, target) -> None:
        self.calls.append(("sendto", payload, target))

    def close(self) -> None:
        self.calls.append(("close",))


def _first_index(calls, name: str) -> int:
    return next(i for i, c in enumerate(calls) if c[0] == name)


def test_rcvbuf_is_set_before_bind(monkeypatch) -> None:
    """[规格] 内核缓冲放大必须在 bind 之前, 且回读实际值供现场核对。"""
    fake = _FakeSock()
    monkeypatch.setattr(receivers.socket, "socket", lambda *a, **k: fake)

    rx = UdpReceiver(port=0)
    rx.start()
    try:
        assert rx.rcvbuf == UDP_RCVBUF
        sock_calls = [c for c in fake.calls if c[0] == "setsockopt"]
        assert any(c[1] == socket.SOL_SOCKET and c[2] == socket.SO_RCVBUF
                   and c[3] == UDP_RCVBUF for c in sock_calls)
        assert _first_index(fake.calls, "setsockopt") < _first_index(fake.calls, "bind")
        assert rx.stats()["rcvbuf"] == UDP_RCVBUF
    finally:
        rx.stop()


def test_esp_udp_receiver_also_sets_rcvbuf(monkeypatch) -> None:
    """[规格] ESP 批帧链路同样要放大缓冲, 不能只改通用 UDP 接收器。"""
    fake = _FakeSock()
    monkeypatch.setattr(receivers.socket, "socket", lambda *a, **k: fake)
    monkeypatch.setattr(EspUdpReceiver, "_wireless_ip", lambda self: "192.168.1.2")

    rx = EspUdpReceiver(target_ip="192.168.4.1")
    rx.start()
    try:
        assert rx.rcvbuf == UDP_RCVBUF
        assert _first_index(fake.calls, "setsockopt") < _first_index(fake.calls, "bind")
        assert rx.stats()["rcvbuf"] == UDP_RCVBUF
    finally:
        rx.stop()


def test_queue_overflow_counts_dropped_packets(monkeypatch) -> None:
    """[规格] 队列满丢包必须可见: 记录丢了几包、多少字节, 不能静默吞掉。"""
    monkeypatch.setattr(receivers, "QUEUE_MAX", 2)
    rx = receivers._ByteReceiver()

    rx._push(b"aaa")     # 队列 [aaa]
    rx._push(b"bbbb")    # 队列 [aaa, bbbb] —— 满
    rx._push(b"cc")      # 丢最老 aaa, 队列 [bbbb, cc]

    assert [len(x) for x in rx.q] == [4, 2]
    assert rx.n_queue_dropped == 1
    assert rx.n_queue_dropped_bytes == 3      # 被丢的 b"aaa"

    st = rx.stats()
    assert st["queue_dropped"] == 1
    assert st["queue_dropped_bytes"] == 3
    assert st["packets"] == 3                 # 3 次 _push 都算收到, 与丢弃分开记


def test_no_drop_when_queue_has_room(monkeypatch) -> None:
    """[现状] 没满时不产生丢弃计数, 避免把正常接收误报成丢包。"""
    monkeypatch.setattr(receivers, "QUEUE_MAX", 4)
    rx = receivers._ByteReceiver()
    for i in range(4):
        rx._push(bytes([i]))

    assert rx.n_queue_dropped == 0
    assert rx.n_queue_dropped_bytes == 0
    assert len(rx.q) == 4

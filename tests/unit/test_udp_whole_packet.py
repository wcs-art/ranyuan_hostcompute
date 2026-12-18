"""整报丢失、NACK 调度和录制链回归。固定序号取自 EV1 的 112..138 缺包案例。"""
import csv
import os
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtWidgets

import device_frame
import receivers
import source
from monitor_14ch import Monitor14
from test_udp_eeg_source import FakeSocket
from test_v04_frame import v04_frame


def frames(first, end, epoch=1):
    return [{"seq": i & 0xFFFFFFFF, "_epoch": epoch} for i in range(first, end)]


def seqs(items):
    return [f["seq"] for f in items]


@pytest.fixture
def clock(monkeypatch):
    # 只替换接收算法的时钟，不影响 Qt 和 pytest。
    timer = SimpleNamespace(now=0.0)
    monkeypatch.setattr(source, "time", SimpleNamespace(monotonic=lambda: timer.now))
    return timer


@pytest.mark.parametrize("rate,packet,lag", [(1000, 28, .112), (500, 24, .192), (250, 20, .320)])
def test_replay_after_four_more_packets(clock, rate, packet, lag):
    # 缺失一整包。后续实时包继续到达，不能在收到下一包时立即放弃。
    req = []
    buf = source.UdpReplayBuffer(lambda a, b: req.append((a, b)), rate_hz=rate)
    output = buf.feed(frames(0, packet))
    for i in range(5):
        clock.now = i * packet / rate
        output += buf.feed(frames((2+i)*packet, (3+i)*packet))
        assert buf.nack_giveup_frames == 0
    clock.now = lag + .005
    output += buf.feed(frames(packet, 2*packet))
    output += buf.flush()
    assert seqs(output) == list(range(7*packet))
    assert all(packet <= a <= b < 2*packet and b-a < 20 for a, b in req)
    assert buf.nack_detected == buf.nack_recovered == packet
    assert not buf.stats()["nack_missing"]


def test_two_missing_packets_reverse_order_and_duplicate(clock):
    requests = []
    buf = source.UdpReplayBuffer(lambda a, b: requests.append((a, b)))
    output = buf.feed(frames(0, 28))
    output += buf.feed(frames(82, 110))
    assert buf.stats()["nack_missing"] == 54
    clock.now = .041
    output += buf.feed(frames(55, 82))
    output += buf.feed(frames(55, 82))
    clock.now = .084
    output += buf.feed(frames(28, 55))
    output += buf.flush()
    assert seqs(output) == list(range(110))
    assert buf.nack_dups == 27 and buf.nack_late == 0
    assert buf.nack_recovered == 54 and buf.nack_giveup_frames == 0
    assert requests == [(28, 47), (48, 54)]


def test_retry_without_new_data_is_bounded_and_stops_after_recovery(clock):
    requests = []
    buf = source.UdpReplayBuffer(lambda a, b: requests.append((a, b)), latency_frames=1)
    assert seqs(buf.feed(frames(9, 11))) == [9, 10]
    assert not buf.feed(frames(12, 20))
    for clock.now in (.01, .041, .082, .130, .180):
        assert not buf.feed([])
    assert requests == [(11, 11)] * 3
    assert buf.nack_retries == 2
    assert seqs(buf.feed(frames(11, 12))) == list(range(11, 20))
    clock.now = .300
    assert not buf.feed([])
    assert len(requests) == 3 and buf.nack_recovered == 1


def test_deadline_not_extended_by_live_data_and_late_is_not_duplicate(clock):
    req = []
    buf = source.UdpReplayBuffer(lambda a, b: req.append((a, b)))
    output = buf.feed(frames(0, 112))
    output += buf.feed(frames(139, 167))
    for i in range(1, 9):
        clock.now = .028*i
        output += buf.feed(frames(167+(i-1)*28, 167+i*28))
        if i <= 7:
            assert buf.nack_giveup_frames == 0
    assert buf.nack_giveup_frames == 27 and not buf.nack_timeout
    assert not buf.feed(frames(112, 139))
    assert buf.nack_late == 27 and buf.nack_dups == 0
    assert not buf.feed(frames(112, 139))
    assert buf.nack_late == buf.nack_dups == 27
    output += buf.flush()
    assert seqs(output) == list(range(112)) + list(range(139, 391))
    assert not buf.nack_recovered and not buf.stats()["nack_missing"]


def test_wrap_stop_and_new_handshake(clock):
    req = []
    buf = source.UdpReplayBuffer(lambda a, b: req.append((a, b)), latency_frames=1)
    assert seqs(buf.feed(frames(-3, -2))) == [0xFFFFFFFD]
    assert not buf.feed(frames(2, 4))
    assert req == [(0xFFFFFFFE, 1)]
    assert seqs(buf.feed(frames(-2, 2))) == [0xFFFFFFFE, 0xFFFFFFFF, 0, 1, 2, 3]
    assert not buf.feed(frames(7, 10))
    assert seqs(buf.feed(frames(0, 2, epoch=2))) == [7, 8, 9, 0, 1]
    assert buf.nack_giveup_frames == 3
    assert buf.nack_resets == 1 and buf.resync_count == 1
    assert not buf.feed(frames(6, 8, epoch=2), request=False)
    assert seqs(buf.flush()) == [6, 7]
    assert not buf.flush()
    assert buf.nack_giveup_frames == 7
    assert len(req) == 1


def test_same_socket_error_twice_counts_both_failures():
    rx = receivers.EspUdpReceiver("127.0.0.1")
    rx.running = True
    def fail(*args):
        raise OSError("udp unavailable")
    rx._sk = SimpleNamespace(sendto=fail)
    assert not rx.request_replay(112, 131)
    assert not rx.request_replay(112, 131)
    assert rx.nack_send_fail == 2 and rx.nack_sent == 0


def test_old_v04_replay_does_not_restart_stream(clock):
    # 固件 64 报缓存覆盖约 1760 帧，可能重放早于 640 帧重建阈值的数据。
    buf = source.UdpReplayBuffer(lambda a, b: True, latency_frames=1)
    buf.feed(frames(0, 28))
    buf.feed(frames(55, 83))
    clock.now = .21
    for first in range(83, 1500, 28):
        buf.feed(frames(first, first+28))
    assert not buf.feed(frames(28, 55))
    assert buf.nack_late == 27 and buf.nack_resets == 0
    assert seqs(buf.feed(frames(first+28, first+29))) == [first+28]


def test_esp_decoder_retries_and_drains_on_stop():
    old = device_frame.get_layout()
    device_frame.set_layout("fw04")
    src = source.RealSource(proto="udp", target_ip="127.0.0.1", com="")
    rx = src._rx
    rx.running = True
    rx.test_sequences.update(range(10))
    rx._sk = sk = FakeSocket()
    try:
        src.enable_background_decode()
        rx._handle_datagram(b"".join(v04_frame(i) for i in range(27)), rx.target)
        rx._handle_datagram(b"".join(v04_frame(i) for i in range(28, 55)), rx.target)
        # 首条请求丢失。等解码线程自行重试，不由 GUI poll 驱动。
        timeout = time.monotonic() + 1
        while len(sk.sent) < 2 and time.monotonic() < timeout:
            time.sleep(.002)
        assert sk.sent[:2] == [(b"NACK,27,27", rx.target)] * 2
        rx._handle_datagram(v04_frame(27), rx.target)
        src.stop()
        assert seqs(src.poll_frames()) == list(range(55))
        assert not src.poll_frames()
        assert src.stats()["nack_recovered"] == 1 and src.stats()["nack_retries"] >= 1
    finally:
        if rx.running:
            src.stop()
        device_frame.set_layout(old)


def test_v04_whole_packet_recovers_marker_and_csv(monkeypatch, tmp_path):
    """真实 ESP 接收队列 → v04 解码 → Monitor14 → 临时 CSV。无网络或实板。"""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setenv("EV1_RECORDS_DIR", str(tmp_path))
    previous = device_frame.get_layout()
    device_frame.set_layout("fw04")
    src = source.RealSource(proto="udp", target_ip="127.0.0.1", com="")
    rx = src._rx
    rx._sk = sk = FakeSocket()
    rx.running = True
    rx.test_sequences.update(range(10))
    monitor = Monitor14()
    monitor.timer.stop()
    def packet(first, end):
        return b"".join(v04_frame(i, (1, 0, 0, 2, 0, 3, 0, 0, 4, 0)[i % 10],
                                  event=3 if i == 123 else 0) for i in range(first, end))
    try:
        for start, end in [(0, 28), (28, 56), (56, 84), (84, 112), (139, 167)]:
            rx._handle_datagram(packet(start, end), rx.target)
        received = src.poll_frames()
        assert sk.sent[0] == (b"NACK,112,131", rx.target)
        assert src.stats()["nack_missing"] == 27
        rx._handle_datagram(packet(167, 194), rx.target)
        rx._handle_datagram(packet(112, 139), rx.target)
        rx._handle_datagram(packet(112, 139), rx.target)
        received += src.poll_frames()
        src.stop()
        received += src.poll_frames()
        assert seqs(received) == list(range(194))
        assert src.stats()["nack_recovered"] == 27
        assert src.stats()["nack_dups"] == 27
        assert not src.stats()["nack_giveup_frames"]
        monitor.btn_record.setChecked(True)
        for frame in received:
            monitor.push_frame(**frame)
        monitor.btn_record.setChecked(False)
        with monitor._csv_path.open(encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if int(r["seq"]) >= 0]
        assert [int(r["seq"]) for r in rows] == list(range(194))
        assert [(int(r["seq"]), int(r["event_ts"])) for r in rows
                if int(r["event_type"]) == 3] == [(123, 9123)]
    finally:
        if rx.running:
            src.stop()
        monitor.btn_record.setChecked(False)
        monitor.close()
        app.processEvents()
        device_frame.set_layout(previous)

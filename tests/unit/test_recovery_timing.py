"""恢复时序的离线检查。仅使用假时钟与内存命令列表，不启动收发线程或打开端口。"""
import receivers


def controller(monkeypatch):
    clock = [100.0]
    sent = []
    monkeypatch.setattr(receivers, "time", type("Clock", (), {"monotonic": lambda: clock[0]}))
    rx = receivers.EspUdpReceiver("192.0.2.1")
    rx._send = sent.append
    rx.running = rx._streaming = True
    rx.test_sequences.update(range(10))
    rx._last_eeg = clock[0]
    return rx, clock, sent


def test_wait_start_gives_bounded_resume_before_hello(monkeypatch):
    rx, clock, sent = controller(monkeypatch)
    rx._event("firmware", "ESP8285 UDP WAIT_START ms=700")
    for now in (100.7, 101.1, 101.5, 101.9, 102.1, 102.3, 102.6):
        clock[0] = now
        rx._check_idle(now)
    assert sent == [b"START", b"START", b"HELLO"]
    assert rx.reconnects == 1 and not rx.test_sequences
    assert rx.stats()["fw_wait_start"] == 1


def test_initial_grace_and_recovery_progress(monkeypatch):
    rx, clock, sent = controller(monkeypatch)
    rx._hello(reset_tests=True)
    rx._advance_handshake(102)
    assert sent == [b"HELLO"]
    rx._stall = 99.0
    rx._last_test_rx = 101.5
    rx._advance_handshake(102.9)
    assert len(sent) == 1
    clock[0] = 103.1
    rx._advance_handshake(clock[0])
    assert sent == [b"HELLO", b"HELLO"]
    rx.test_sequences.update(range(10))
    rx._start_stream()
    clock[0] += 0.6
    rx._advance_handshake(clock[0])
    clock[0] += 1.5
    rx._advance_handshake(clock[0])
    assert sent[-3:] == [b"START", b"START", b"HELLO"]


def test_no_periodic_feedback_or_resume_after_stop(monkeypatch):
    rx, clock, sent = controller(monkeypatch)
    rx._event("firmware", "ESP8285 UDP RETRY_OK ms=100")
    rx._check_idle(100.8)
    assert rx.stats()["fw_retry_ok"] == 1
    rx.running = False
    rx._check_idle(104)
    assert not sent

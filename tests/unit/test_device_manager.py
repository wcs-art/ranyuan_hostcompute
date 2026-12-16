"""H4 多设备状态与同步判定：禁止用模拟/缺失的时钟样本报通过。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

import pytest
from device_manager import DeviceManager, SEQ_MODULUS
from lsl_sync import check_alignment, check_device_alignment


def test_device_ids_keep_independent_sequence_state():
    manager = DeviceManager()
    a, b = manager.discover(1), manager.discover(2)
    a.feed_seq(10)
    b.feed_seq(0)
    a.feed_seq(12)
    assert (a.lost, b.lost) == (1, 0)
    assert (a.last_seq, b.last_seq) == (12, 0)


def test_uint32_sequence_wrap_is_not_a_reboot_or_packet_loss():
    d = DeviceManager().discover(7)
    for seq in (SEQ_MODULUS - 2, SEQ_MODULUS - 1, 0, 1):
        d.feed_seq(seq)
    assert (d.recv, d.lost, d.reboots) == (4, 0, 0)


def test_duplicate_is_not_counted_as_a_new_received_packet():
    d = DeviceManager().discover(1)
    d.feed_seq(55)
    d.feed_seq(55)
    assert (d.recv, d.duplicates, d.loss_rate) == (1, 1, 0.0)


def test_check_alignment_rejects_too_few_or_nonfinite_offsets():
    assert check_alignment([])[0] is False
    assert check_alignment([0.2])[0] is False
    assert check_alignment([0.0, float("nan")])[0] is False
    assert check_alignment([0.2, 0.8]) == (True, pytest.approx(0.6))


def test_cross_device_check_requires_two_fresh_real_clock_samples():
    manager = DeviceManager()
    a, b = manager.discover(1), manager.discover(2)
    manager.connect(1)
    with pytest.raises(ValueError, match="至少需要 2 台"):
        check_device_alignment(manager.online)

    manager.connect(2)
    with pytest.raises(ValueError, match="尚无 5 秒内"):
        check_device_alignment(manager.online)

    a.feed_clock(dev_ts_ms=1000, pc_ts_ms=1005)
    b.feed_clock(dev_ts_ms=1000, pc_ts_ms=1005.5)
    assert check_device_alignment(manager.online) == (True, pytest.approx(0.5))

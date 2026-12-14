"""无线 v04 变长分组帧离线验收（下位机 2026-12-14 交接 §3/§6）。

期望值来源均为交接文档原文 [规格]，不是由本工程的解码器反推：
  帧长: group 00/01或04/02或03/11/FF = 43/57/63/69/105 B
  组槽: 01=(1,2) 02=(3,4,5) 03=(6,7,8) 04=(9,10)
        11=(1,2,9,10) FF=(1..10)
  帧内顺序: 每槽先 TX2 后 TX1；组号 00 无 opt_dt_us 两字节
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

import device_frame as df


def _opt(slots):
    """按组槽序给一组可手算的值；真实 ADC 码 0 是合法样本，故意放在槽 2。"""
    return [[1000 + 10 * i, 2000 + 20 * i] if i != 1 else [0, 0]
            for i in range(len(slots))]


def test_v04_frame_lengths_match_spec():
    # [规格] 交接文档 §3 帧长表
    expected = {0x00: 43, 0x01: 57, 0x02: 63, 0x03: 63,
                0x04: 57, 0x11: 69, 0xFF: 105}
    for group, n in expected.items():
        slots = df.V04_GROUPS[group]
        f = df.pack_v04_frame(1, 7, 1234, 0, [1, 2, 3, 4], group, _opt(slots))
        assert len(f) == n, (group, len(f), n)
        assert f[:2] == b"\xAA\x55"
        assert f[3] == 0x04


def test_v04_mixed_batch_decodes_every_frame():
    # [规格] 一个 UDP 数据报 = 多条完整帧直接拼接，无应用层包头
    groups = (0x00, 0x01, 0x02, 0x03, 0x04, 0x11, 0xFF)
    batch = b"".join(df.pack_v04_frame(
        2, 100 + i, 5000 + i, 1700000000000 + i,
        [10 * i, 20 * i, 30 * i, 40 * i], g, _opt(df.V04_GROUPS[g]),
        opt_dt_us=700 + i, ev_t=3 if i == 2 else 0, ev_ts=99 if i == 2 else 0)
        for i, g in enumerate(groups))
    res = df.decode_v04_datagram(batch)
    assert not res.errors, res.errors
    assert len(res.frames) == len(groups)
    for i, (fr, g) in enumerate(zip(res.frames, groups)):
        assert fr.v04 and fr.crc_ok and fr.header_ok
        assert fr.group_id == g and fr.device_id == 2
        assert fr.seq == 100 + i and fr.timestamp_ms == 5000 + i
        assert fr.timestamp_abs_ms == 1700000000000 + i
        assert fr.eeg_raw == [10 * i, 20 * i, 30 * i, 40 * i]
        assert tuple(s + 1 for s in fr.slot_mask) == df.V04_GROUPS[g]
        assert fr.fnirs_is_new == (g != 0)
        assert fr.opt_dt_us == (0 if g == 0 else 700 + i)
        assert fr.event_type == (3 if i == 2 else 0)
        assert fr.event_ts == (99 if i == 2 else 0)
    # 组 01 的第 2 槽真实码为 0：保留原值，不因 "value == 0" 被当成缺席
    assert res.frames[1].fnirs_raw[1] == [0, 0]
    assert 1 in res.frames[1].slot_mask
    # 组 FF 十槽顺序 = S1-D1…S4-D4
    assert len(res.frames[-1].fnirs_raw) == 10


def test_v04_rejects_bad_frames_by_category():
    good = df.pack_v04_frame(1, 1, 10, 0, [1, 2, 3, 4], 0x01, _opt((1, 2)))
    cases = {
        "bad_head": b"\x00\x55" + good[2:],
        "bad_device": good[:2] + b"\x09" + good[3:],
        "bad_version": good[:3] + b"\x03" + good[4:],
        "bad_group": good[:23] + b"\x05" + good[24:],
        "bad_eeg_len": good[:21] + b"\x0f\x0c" + good[23:],  # L_eeg 15，合法值 12
        "flags_group_mismatch": good[:4] + b"\x02" + good[5:],
        "truncated_frame": good[:-1],
        "bad_datagram_len": good[:40],
    }
    broken = dict(cases)
    broken["crc"] = good[:-1] + bytes([good[-1] ^ 0x01])
    for kind, data in broken.items():
        res = df.decode_v04_datagram(data)
        assert res.error_counts.get(kind, 0) == 1, (kind, res.errors)
        assert not res.frames, (kind, "坏帧不得产出数据")
    # flags 高四位保留位非零
    hi = good[:4] + b"\x11" + good[5:]
    assert df.decode_v04_datagram(hi).error_counts.get("bad_flags") == 1


def test_v04_never_reassembles_truncated_tail_from_next_datagram():
    # [规格] §3：不可把截断 UDP 报文尾部拼到下一报文凑成"有效"帧
    a = df.pack_v04_frame(1, 1, 10, 0, [1, 2, 3, 4], 0x01, _opt((1, 2)))
    b = df.pack_v04_frame(1, 2, 11, 0, [5, 6, 7, 8], 0x01, _opt((1, 2)))
    first = df.decode_v04_datagram(a[:-3])
    second = df.decode_v04_datagram(a[-3:] + b)
    assert first.error_counts.get("truncated_frame") == 1
    assert second.error_counts.get("bad_head") == 1 and not second.frames


def test_v04_seq_wrap_and_late_replay_via_existing_buffer():
    # 复用现有 UdpReplayBuffer：u32 回绕、迟到重复不触发假复位
    from source import UdpReplayBuffer

    sent = []
    rb = UdpReplayBuffer(lambda a, b: sent.append((a, b)), latency_frames=2)
    frames = [{"seq": s} for s in (0xFFFFFFFE, 0xFFFFFFFF, 0, 1)]
    out = rb.feed(frames[:3])
    assert [f["seq"] for f in out] == [0xFFFFFFFE, 0xFFFFFFFF]  # latency=2
    out += rb.feed(frames[3:] + [{"seq": 0}])   # 迟到的重复 0
    assert [f["seq"] for f in out] == [0xFFFFFFFE, 0xFFFFFFFF, 0]
    assert rb.stats()["nack_resets"] == 0
    assert rb.stats()["nack_dups"] >= 1


def test_receiver_handshake_then_v04_datagram_with_bad_packet_accounting():
    from receivers import EspUdpReceiver

    rx = EspUdpReceiver(target_ip="192.168.4.1", protocol=df.V04_PROTOCOL_NAME)
    assert rx.v04
    good = df.pack_v04_frame(1, 1, 10, 0, [1, 2, 3, 4], 0x01, _opt((1, 2)))
    rx._handle_datagram(good, ("192.168.4.1", 5000))
    assert rx.invalid_packets == 1 and not rx.q     # 未完成 10/10 握手不进流

    for i in range(10):
        test = b"RY\x01\x01" + i.to_bytes(4, "little") + (0).to_bytes(4, "little") \
               + (0xA55A3CC3).to_bytes(4, "little")
        rx._handle_datagram(test, ("192.168.4.1", 5000))
    assert len(rx.test_sequences) == 10
    rx._handle_datagram(good, ("192.168.4.1", 5000))
    pkt = rx.pop()
    assert pkt is not None and len(pkt.frames) == 1 and pkt.raw == good

    bad = good[:3] + b"\x03" + good[4:]
    rx._handle_datagram(bad, ("192.168.4.1", 5000))
    assert rx.v04_bad_packets == 1
    assert rx.v04_error_counts.get("bad_version") == 1
    assert rx.pop() is None                      # 坏包不进解析队列
    assert "fw_v04_udp" in rx.stats()["protocol"]


def test_source_v04_pipeline_keeps_absent_slots_empty():
    from unittest.mock import patch
    from source import RealSource

    g1 = df.pack_v04_frame(3, 9, 123, 1700000000123,
                           [100, 200, 300, 400], 0x01, _opt((1, 2)))
    res = df.decode_v04_datagram(g1)
    res.raw = g1

    class _Rx:
        v04 = True
        protocol = df.V04_PROTOCOL_NAME
        def __init__(self):
            self.q = [res]
        def pop(self):
            return self.q.pop(0) if self.q else None
        def stats(self):
            return {"link": "udp-eeg", "protocol": self.protocol}

    with patch("receivers.make_receiver", return_value=_Rx()):
        src = RealSource(proto="udp", target_ip="192.168.4.1",
                         protocol=df.V04_PROTOCOL_NAME, udp_replay=False)
    assert src.v04
    frames = src.poll_frames()
    assert len(frames) == 1
    fr = frames[0]
    assert fr["fnirs_version"] == 4 and fr["group_id"] == 1
    assert fr["slot_mask"] == (0, 1) and fr["opt_dt_us"] == 0
    assert fr["seq"] == 9 and fr["t_dev_ms"] == 123
    assert fr["ts_abs_ms"] == 1700000000123
    assert fr["raw"][:2] == [1000.0, 2000.0]
    assert fr["raw"][2] == 0.0 and fr["raw"][3] == 0.0   # 真实 0 保留
    assert all(isinstance(v, float) and v != v for v in fr["raw"][4:])  # 缺席槽 NaN

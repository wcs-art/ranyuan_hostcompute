"""交接文档 §3 多设备序号分离 + §5 FNIRS STATUS 计数解析。

序号分离：多块板共用一条 UDP 链路，各自的 seq 都从 0 起。旧实现一套 expected，
第二块板第一帧就被判成"序号复位"，把第一块板压着的缓存清空（波形无故丢一段）。
本文件验：两台设备交替到包时不互相判复位，且各自按序出帧；单设备行为不变。

计数解析：只认 `key=<int>`，抽不到的键不出现 —— "固件不报这个字段"和
"报了 0"在现成是两个结论，不能都显示成 0。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

import source


def _frame(dev, seq):
    return {"device_id": dev, "seq": seq}


def _buffer(latency=2):
    nacks = []
    buf = source.UdpReplayBuffer(lambda s, e: nacks.append((s, e)),
                                 latency_frames=latency, hold_s=10.0)
    return buf, nacks


def test_two_devices_do_not_reset_each_other():
    buf, nacks = _buffer()
    # 交替：A0 B0 A1 B1 A2 B2 A3 B3
    frames = []
    for seq in range(4):
        frames.append(_frame(1, seq))
        frames.append(_frame(2, seq))
    out = buf.feed(frames)
    st = buf.stats()
    assert st["nack_resets"] == 0, "第二块板的第一帧被判成了序号复位"
    assert st["nack_devices"] == 2
    assert not nacks, f"不该产生缺口请求: {nacks}"
    # 每台各放行 latency-1 帧（共 4 帧到、各压 1 帧），且来自两台设备
    assert len(out) == 6
    assert sorted({f["device_id"] for f in out}) == [1, 2]


def test_single_device_behaviour_unchanged():
    buf, _ = _buffer()
    out = buf.feed([_frame(1, s) for s in range(4)])
    st = buf.stats()
    assert st["nack_devices"] == 1
    assert [f["seq"] for f in out] == [0, 1, 2]
    assert st["nack_giveup_frames"] == 0


def test_gap_is_nacked_per_device():
    buf, nacks = _buffer()
    buf.feed([_frame(1, 0), _frame(1, 1)])
    buf.feed([_frame(2, 0), _frame(2, 1)])
    buf.feed([_frame(1, 5)])          # 设备 1 缺 2..4
    assert nacks, "设备 1 的缺口应当发 NACK"
    start, end = nacks[-1]
    assert start == 2 and end == 4


def test_parse_fnirs_counters_reads_documented_fields():
    text = ("FNIRS STATUS active=4 sync=1 phase_err_us=2 phase_max_us=3 "
            "invalid=1 overrun=0 i2c_errors=5 phase_faults=2 group_overwritten=7")
    got = source.parse_fnirs_counters(text)
    assert got == {"invalid": 1, "overrun": 0, "i2c_errors": 5,
                   "phase_faults": 2, "group_overwritten": 7}


def test_parse_fnirs_counters_absent_keys_stay_absent():
    # 固件没报这些字段：不能补 0（否则等于说"查过了，确实没溢出"）
    assert source.parse_fnirs_counters("bus_hal=3") == {}
    assert source.parse_fnirs_counters("") == {}
    # 同步偏移不是计数，不能被吞进计数表
    assert source.parse_fnirs_counters("phase_err_us=2 skew2_us=-3") == {}

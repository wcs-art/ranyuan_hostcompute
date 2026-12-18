"""v04 分组帧 CSV 追溯列（交接文档 §4.5 导出 / §6 设备时间）。

要求原文：「导出…额外保存 group_id、opt_dt_us、原始帧 seq 与原始 UDP 报文」，
「导出保留原始 seq、设备时间、绝对时间与光学有效掩码」，「不要用 0 填缺席槽」。
本文件只验这四列的开关语义与值语义：
  1. 旧定长协议表头一列不变（甲方按旧列名读 CSV 的脚本不能错位）；
  2. trace=True 时追加 group_id / opt_dt_us / slot_mask / t_dev_ms，行长度与表头恒等；
  3. 非 v04 帧四列写空串，不写 0（group_id=0 在 v04 里是"本帧无光学组"的有效值）；
  4. 槽掩码用 1-based 槽号，与协议组表（01=(1,2) 等）同一套编号；
  5. 真实 ADC 码 0 仍是已收到的样本，不能因为 0 被判成缺席；
  6. t_dev_ms 是帧内设备毫秒，与 timestamp_s（上位机接收时刻）分开落盘。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

import contract
import device_frame as df

N_TRACE = len(contract.V04_TRACE_COLUMNS)


def _opt(slots):
    """槽 2 故意写真实码 0：0 是合法样本。"""
    return [[1000 + 10 * i, 2000 + 20 * i] if i != 1 else [0, 0]
            for i in range(len(slots))]


def _frame(group, seq=1, ts=1000):
    from test_v04_frame import GROUP_SLOTS, v04_frame
    raw = v04_frame(seq, group, ts=ts, pairs=_opt(GROUP_SLOTS[group]))
    frame = df._parse_v04_frame(raw)
    assert frame.crc_ok and frame.header_ok
    return contract.from_protocol(frame, t_host_s=1.0)


def test_header_unchanged_without_trace():
    # 旧协议/旧会话：91 列，一个不多一个不少
    assert len(contract.csv_header(optional=True)) == 91
    for name in contract.V04_TRACE_COLUMNS:
        assert name not in contract.csv_header(optional=True)


def test_trace_header_appends_four_columns():
    h = contract.csv_header(optional=True, trace=True)
    assert h[-N_TRACE:] == list(contract.V04_TRACE_COLUMNS)
    assert h[-N_TRACE:] == ["group_id", "opt_dt_us", "slot_mask", "t_dev_ms"]
    assert len(h) == 91 + N_TRACE


def test_row_length_matches_trace_header():
    header = contract.csv_header(optional=True, trace=True)
    for group in (0x00, 0x01, 0x02, 0x11, 0xFF):
        row = contract.frame_to_row(_frame(group), optional=True, trace=True)
        assert len(row) == len(header), group


def test_non_v04_frame_writes_blank_not_zero():
    fr = contract.Frame(device_id=1, seq=1, t_device_ms=0, t_host_s=0.0)
    row = contract.frame_to_row(fr, optional=True, trace=True)
    # 不适用写空串：group_id=0 在 v04 里是有含义的值，不能和"旧协议"混为一谈
    assert row[-N_TRACE:] == [""] * N_TRACE


def test_v04_group00_has_no_optical_slots():
    row = contract.frame_to_row(_frame(0x00, ts=1234), optional=True, trace=True)
    assert row[-4] == 0          # group_id
    assert row[-3] == 0          # opt_dt_us
    assert row[-2] == ""         # 无组 -> 无新槽，掩码空
    assert row[-1] == 1234       # 设备毫秒照写，与有没有光学组无关


def test_v04_group01_mask_is_one_based_and_keeps_real_zero():
    fr = _frame(0x01)
    row = contract.frame_to_row(fr, optional=True, trace=True)
    header = contract.csv_header(optional=True, trace=True)
    assert row[-4] == 0x01
    assert row[-2] == "1;2"        # 组表 01 = 槽 1,2
    i_zero = header.index("fnirs2_760_raw")
    assert row[i_zero] == 0        # 真实码 0 保留
    assert row[i_zero] != ""       # 不等于"缺席"


def test_v04_group_par_mask_order():
    row = contract.frame_to_row(_frame(0x02), optional=True, trace=True)
    assert row[-2] == "3;4;5"      # 组表 02 = 槽 3,4,5


def test_t_dev_ms_is_device_clock_not_host_time():
    fr = _frame(0x01, ts=98765)
    row = contract.frame_to_row(fr, optional=True, trace=True)
    header = contract.csv_header(optional=True, trace=True)
    assert row[header.index("t_dev_ms")] == 98765
    # timestamp_s 仍是上位机接收时刻（本用例传给 from_protocol 的是 1.0）
    assert row[header.index("timestamp_s")] == 1.0


def test_csv_writer_accepts_trace_rows(tmp_path):
    import csv

    from exporters import CsvWriter
    header = contract.csv_header(optional=True, trace=True)
    w = CsvWriter(tmp_path / "trace.csv", header=header)
    for group in (0x00, 0x01, 0x11):
        w.write_row(contract.frame_to_row(_frame(group), optional=True, trace=True))
    w.close()
    with open(tmp_path / "trace.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 4
    assert rows[0] == header
    assert all(len(r) == len(header) for r in rows)

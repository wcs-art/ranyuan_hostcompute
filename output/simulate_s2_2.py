"""S2② 模拟真机测试：开关 ON/OFF 两遍，验 OD/ΔHbO/ΔHbR 列存在且逐通道分开存。

[E2] 本机真跑：真协议帧字节 → 真切帧解析 → 真界面录制路径 → 真 CSV 写盘。
数据自造（send_fake_frames 同款帧生成器），不是真机帧，不冒充 [E3]。

数据流刻意走完整链路，不走捷径构造 contract.Frame：
    pack_frame → parse_stream → from_protocol → frame_to_ui_dict → push_frame → _rec_row → CSV

用法： .venv/Scripts/python.exe output/simulate_s2_2.py
"""
from __future__ import annotations

import csv
import math
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from ev1_paths import install  # noqa: E402
install()

import contract  # noqa: E402
import device_frame as df  # noqa: E402
from exporters import CsvWriter  # noqa: E402
from PyQt5 import QtWidgets  # noqa: E402
import monitor_14ch  # noqa: E402

OUT = ROOT / "output"
N_FRAMES = 260          # > 200 帧基线，保证基线后能算出非零 OD/Hb
BASELINE = 200
CSV_ON = OUT / "s2_2_sim_optional_on.csv"
CSV_OFF = OUT / "s2_2_sim_optional_off.csv"
REPORT = OUT / "s2_2_sim_report.txt"

OD_COLS = [f"fnirs{c}_{w}_od" for c in range(1, 11) for w in (760, 850)]
HBO_COLS = [f"hbo_{c}" for c in range(1, 11)]
HBR_COLS = [f"hbr_{c}" for c in range(1, 11)]
INT_COLS = [f"fnirs{c}_{w}_intensity" for c in range(1, 11) for w in (760, 850)]


def build_frame(i: int) -> bytes:
    """与 tools/send_fake_frames.py 同款：每通道相位不同，便于验证逐通道分开存。"""
    gain = df.EEG_GAIN_UV_PER_LSB
    ph = i / 100.0
    eeg = [int(20 * math.sin(2 * math.pi * 10 * ph) / gain),
           int(10 * math.sin(2 * math.pi * 5 * ph) / gain), 0, 0]
    fnirs = [[int(2000 + 200 * math.sin(2 * math.pi * 0.5 * ph + c)) for _ in range(2)]
             for c in range(10)]
    return df.pack_frame(dev=7, seq=i & 0xFFFFFFFF, ts=i * 10, eeg=eeg, fnirs=fnirs)


def run(optional_on: bool, csv_path: Path) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    mon = monitor_14ch.Monitor14()
    mon.chk_optional_cols.setChecked(optional_on)
    mon.btn_record.setChecked(True)
    assert mon._writer is not None, "录制未启动，_writer 为空"

    # 一次性喂全部真实帧字节，再走真实切帧/解析层
    buf = bytearray()
    for i in range(N_FRAMES):
        buf.extend(build_frame(i))
    frames = df.parse_stream(buf)
    assert len(frames) == N_FRAMES, f"解析帧数 {len(frames)} != 发送 {N_FRAMES}"

    skipped = 0
    for fd in frames:
        fr = contract.from_protocol(fd)
        kwargs = contract.frame_to_ui_dict(fr)
        mon.push_frame(**kwargs)
        skipped = getattr(mon, "_csv_shape_bad", 0)
    header_len = len(mon._writer.header) if mon._writer else -1
    mon.btn_record.setChecked(False)   # 内部会 close writer
    assert skipped == 0, f"出现 {skipped} 行列错位，已停写"
    real = mon._csv_path
    assert real is not None and real.exists(), f"未生成录制文件 {real}"
    shutil.copyfile(real, csv_path)
    real.unlink()   # 模拟测试数据不留脏文件在 records/
    print(f"[write] {csv_path.name}: {N_FRAMES} 帧, 跳帧={skipped}, 表头={header_len}列")


def read(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


lines: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))


# ---------- 开关 ON ----------
run(True, CSV_ON)
cols, rows = read(CSV_ON)
missing = [c for c in OD_COLS + HBO_COLS + HBR_COLS if c not in cols]
check("S2②-1 开开关后 20 OD+10 HbO+10 HbR 列齐全", not missing,
      f"表头{len(cols)}列, 缺={missing[:5]}" if missing else f"表头{len(cols)}列, 40列全在")

# 基线后的行才有 OD/Hb 真值；取最后一行
last = rows[-1]
blank_od = [c for c in OD_COLS if last[c].strip() == ""]
check("S2②-2 基线后 20 列 OD 已写入真值", not blank_od,
      f"空列={blank_od[:5]}" if blank_od else "20 列全非空")

hbo_vals = [float(last[c]) for c in HBO_COLS]
hbr_vals = [float(last[c]) for c in HBR_COLS]
distinct = len({round(v, 6) for v in hbo_vals})
check("S2②-3 HbO 按通道分开存（10 路值不全相同）", distinct > 1,
      f"不同值个数={distinct}, 样例={[round(v,4) for v in hbo_vals[:4]]}")
check("S2②-4 HbR 负值正确落位", any(v < 0 for v in hbr_vals),
      f"负值数={sum(1 for v in hbr_vals if v < 0)}")

od_vals = [float(last[c]) for c in OD_COLS]
check("S2②-5 OD 20 路逐通道分开（非单一均值复制）",
      len({round(v, 6) for v in od_vals}) > 1,
      f"不同值个数={len({round(v,6) for v in od_vals})}")

blank_int = [c for c in INT_COLS if last[c].strip() != ""]
check("S2①联动 未标定时 20 列 intensity 留空", not blank_int,
      f"非空={blank_int[:5]}" if blank_int else "20 列全空")

# 前 200 帧基线未建完时 OD/Hb 应为空（不是拿首帧当结果）
first = rows[0]
early_od_blank = all(first[c].strip() == "" for c in OD_COLS)
early_hb_zero = all(float(first[c]) == 0.0 for c in HBO_COLS + HBR_COLS)
check("S2②-6 基线建立前 OD 留空 / Hb 为 0（不伪造结果）",
      early_od_blank and early_hb_zero,
      f"OD首行空={early_od_blank}, Hb首行全0={early_hb_zero}")

# ---------- 开关 OFF 对照 ----------
run(False, CSV_OFF)
cols_off, rows_off = read(CSV_OFF)
leftover = [c for c in cols_off if c.endswith("_od") or c.startswith("hbo_") or c.startswith("hbr_")]
check("S2②-7 关开关后 OD/HbO/HbR 列消失", not leftover,
      f"残留={leftover[:5]}" if leftover else f"表头{len(cols_off)}列, 无可选列")

report = "\n".join(lines)
REPORT.write_text(
    "S2② 模拟真机测试报告\n"
    "证据等级: [E2] 本机真跑（真协议帧→真解析→真录制→真 CSV 写盘；帧数据自造，非真机 [E3]）\n"
    f"帧数: {N_FRAMES}（基线 {BASELINE} 帧 @100Hz）\n"
    f"开关心: ON={CSV_ON.name}  OFF={CSV_OFF.name}\n"
    + "-" * 60 + "\n" + report + "\n",
    encoding="utf-8",
)
print("\n" + report)
print(f"\n报告: {REPORT}")

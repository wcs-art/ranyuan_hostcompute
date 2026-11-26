"""S2 CSV 现场项自检：列是否齐、未标定处是否留空。

[E1] 本机自测。数据为构造值，不冒充真机验证。
"""
from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ev1_paths import install  # noqa: E402
install()

import contract  # noqa: E402
from exporters import CsvWriter  # noqa: E402

OUT = ROOT / "output"
CSV_A = OUT / "csv_item_writer_check.csv"
CSV_B = OUT / "csv_item_rec_row_check.csv"

RAW_FLAT = [1000.0 + c * 10 + wl for c in range(10) for wl in (760, 850)]
RAW_NESTED = [RAW_FLAT[i:i + 2] for i in range(0, 20, 2)]
INTEN = [v * 1.0 for v in RAW_FLAT]

lines: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


# --- A. CsvWriter/contract 层：显式 None 是否留空 ---------------------------
header = contract.csv_header(optional=True)
w = CsvWriter(CSV_A, header=header)
base = dict(device_id=1, seq=0, t_device_ms=0, t_host_s=0.0,
            eeg_uv=[1.0, 2.0, 3.0, 4.0], fnirs_raw=RAW_NESTED)
w.write_row(contract.frame_to_row(
    contract.Frame(**{**base, "seq": 1, "t_host_s": 0.0, "t_abs_ms": 1_763_000_000_000,
                      "fnirs_intensity": INTEN, "od": [0.01] * 20,
                      "hbo": [0.1] * 10, "hbr": [-0.05] * 10}), optional=True))
w.write_row(contract.frame_to_row(
    contract.Frame(**{**base, "seq": 2, "t_host_s": 0.01, "t_abs_ms": 0,
                      "fnirs_intensity": None, "od": None,
                      "hbo": None, "hbr": None}), optional=True))
w.close()

cols, rows = read_rows(CSV_A)
need = ["timestamp_s", "time_abs_ms"] + [f"eeg{i}_uv" for i in range(1, 5)]
need += [f"fnirs{c}_{wl}_raw" for c in range(1, 11) for wl in (760, 850)]
need += [f"fnirs{c}_{wl}_intensity" for c in range(1, 11) for wl in (760, 850)]
need += [f"fnirs{c}_{wl}_od" for c in range(1, 11) for wl in (760, 850)]
need += [f"hbo_{c}" for c in range(1, 11)] + [f"hbr_{c}" for c in range(1, 11)]
missing = [c for c in need if c not in cols]
check("A1 必需列+可选列齐全", not missing,
      f"缺列={missing}" if missing else f"表头{len(cols)}列；本项核对{len(need)}列")

r1, r2 = rows[0], rows[1]
check("A2 已标定行光强可复算",
      all(abs(float(r1[f"fnirs{c}_{wl}_intensity"]) - float(r1[f"fnirs{c}_{wl}_raw"])) < 1e-6
          for c in range(1, 11) for wl in (760, 850)),
      "lux_per_lsb=1.0 占位值，仅验证字段可写")
blank_int = [c for c in cols if c.endswith("_intensity") and r2[c] != ""]
blank_opt = [c for c in cols if (c.endswith("_od") or c.startswith("hbo_") or c.startswith("hbr_"))
             and r2[c] != ""]
check("A3 显式未标定时光强列留空", not blank_int, f"非空={blank_int[:5]}")
check("A4 显式未计算时OD/Hb列留空", not blank_opt, f"非空={blank_opt[:5]}")
check("A5 未对时 time_abs_ms 留空", r2["time_abs_ms"] == "", f"值={r2['time_abs_ms']!r}")

# --- B. 实际录制路径 Monitor14._rec_row ------------------------------------
from PyQt5 import QtWidgets  # noqa: E402
import monitor_14ch  # noqa: E402

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
mon = monitor_14ch.Monitor14()
mon._writer = CsvWriter(CSV_B, header=contract.csv_header(optional=True))
mon._t0 = time.time()
mon._t_sampling0 = None
mon._t_sampling = 0.0
mon._csv_shape_bad = 0
mon._rec_row(seq=1, eeg_uv=[1.0, 2.0, 3.0, 4.0],
             hbo=[0.1] * 10, hbr=[-0.05] * 10,
             raw=RAW_FLAT, battery=90.0, ts_abs_ms=0, t_sample=0.0)
mon._writer.close()

cols_b, rows_b = read_rows(CSV_B)
rb = rows_b[0]
filled = [c for c in cols_b if c.endswith("_intensity") and rb[c] != ""]
check("B1 实际录制行未标定时光强列留空", not filled,
      f"非空{len(filled)}列，示例 {filled[0]}={rb[filled[0]] if filled else ''}"
      if filled else "")
check("B2 实际录制行 time_abs_ms 留空", rb["time_abs_ms"] == "",
      f"值={rb['time_abs_ms']!r}")
check("B3 默认OD未算时留空",
      all(rb[f"fnirs{c}_760_od"] == "" for c in range(1, 11)),
      "lux_per_lsb=1.0 占位，未做积分球定标")

report = "\n".join(lines)
(OUT / "csv_item_check_report.txt").write_text(report + "\n", encoding="utf-8")
print(report)
print(f"\nCSV_A={CSV_A}\nCSV_B={CSV_B}")

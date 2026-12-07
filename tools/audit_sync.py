"""H4/A2 合同验收核算：对已录制的 CSV 出三项指标报告。

用法：
    .venv/Scripts/python.exe tools/audit_sync.py ev1/records/xxx.csv
    .venv/Scripts/python.exe tools/audit_sync.py            # 默认取最新一份记录

只读 CSV，不改数据。结论里会标明哪些指标因时间戳分辨率不足而不可判定。
"""
from __future__ import annotations

import csv
import glob
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ev1_paths import install as _ev1_install  # noqa: E402

_ev1_install()

import contract  # noqa: E402
import sync_audit  # noqa: E402


def _pick_latest() -> str:
    fs = (glob.glob(str(ROOT / "ev1/records/*.csv"))
          + glob.glob(str(ROOT / "datarecord/*.csv")))
    if not fs:
        raise SystemExit("找不到任何 CSV 记录；请显式传入路径")
    return max(fs, key=os.path.getmtime)


def load(path: str) -> dict:
    """读 CSV，取三项核算需要的列。"""
    raw_cols = contract.fnirs_column_names("_raw")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        head = rd.fieldnames or []
        rows = list(rd)
    out = {"rows": len(rows), "head": head,
           "t_dev_ms": [], "t_abs_ms": [], "device_id": [], "seq": [],
           "t_sample_s": [], "optical": []}
    has_abs = "time_abs_ms" in head
    for x in rows:
        seq = x.get("seq", "").strip()
        ts = x.get("timestamp_s", "").strip()
        if not seq or not ts:
            continue
        out["seq"].append(int(seq))
        # CSV 的 timestamp_s 由 t_dev_ms/1000 推出（monitor_14ch._rec_row），
        # 量化步长就是设备时钟的 1 ms。
        out["t_sample_s"].append(float(ts))
        out["t_dev_ms"].append(int(round(float(ts) * 1000)))
        out["device_id"].append(int(x.get("device_id") or 0))
        absv = x.get("time_abs_ms", "").strip() if has_abs else ""
        out["t_abs_ms"].append(int(absv) if absv else 0)
        # 真实光学帧 = 该帧任一 raw 列有值（占位帧写空串，见 _rec_row）
        out["optical"].append(any(x.get(c, "").strip() for c in raw_cols))
    return out


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    switch_hz = None
    for a in sys.argv[1:]:
        if a.startswith("--switch-hz="):
            switch_hz = float(a.split("=", 1)[1])
    path = args[0] if args else _pick_latest()
    d = load(path)
    print(f"记录：{path}")
    print(f"有效行 {d['rows']}，解析出 {len(d['seq'])} 帧")
    print()
    jitter = sync_audit.measure_jitter(d["t_dev_ms"], d["seq"])
    align = sync_audit.measure_alignment(d["t_abs_ms"], d["device_id"], d["seq"])
    switch = sync_audit.measure_switch_rate(d["t_sample_s"], d["optical"])
    print(sync_audit.format_report(jitter, align, switch))
    if switch_hz is not None:
        print()
        print("[A2 频率规划核算（切换频率由下位机提供）]")
        plan = sync_audit.audit_switch_plan(switch_hz)
        print(f"  输入切换频率 {switch_hz:g} Hz")
        print(f"  结论：{plan.verdict}")
    print()
    print("说明：以上为离线核算，不改数据。抖动/对齐受 1 ms 时间戳量化限制，"
          "不可判定的项已在结论里写明，不能当作达标证据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

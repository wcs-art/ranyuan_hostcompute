"""S2② 生成最新 EDF/BDF 产物：用当前 exporters 从模拟真机 CSV 导出，并回读核对。

[E2] 本机真跑：当前代码真导出 + pyedflib 真回读；源数据自造（模拟帧），非真机 [E3]。
EDFbrowser 本体打开未做（[E0]）——本脚本不冒充第三方工具验证。

用法： .venv/Scripts/python.exe output/generate_edf_bdf.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from ev1_paths import install  # noqa: E402
install()

import pyedflib  # noqa: E402
from pyedflib import highlevel  # noqa: E402
from exporters import export_edf, export_bdf  # noqa: E402

OUT = ROOT / "output"
SRC = OUT / "s2_2_sim_optional_on.csv"      # 上一轮模拟真机 260 帧录制
EDF = OUT / "s2_2_sim_latest.edf"
BDF = OUT / "s2_2_sim_latest.bdf"
REPORT = OUT / "s2_2_edf_bdf_report.txt"

assert SRC.exists(), f"源 CSV 不存在: {SRC}"

lines: list[str] = []

def check(name: str, ok: bool, detail: str = "") -> None:
    lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))

results = {}
for name, fn, path in (("EDF", export_edf, EDF), ("BDF", export_bdf, BDF)):
    # 故意传错 fs_eeg=999，验证导出器以 CSV 时间戳为准（与 test_s2_4 同口径）
    fn(SRC, path, fs_eeg=999.0)
    sig, hdr, _ = highlevel.read_edf(str(path))
    fs = hdr[0]["sample_frequency"]
    n = len(sig[0])
    dur = path.stat().st_size and n / fs
    results[name] = (len(sig), fs, n, dur, path.stat().st_size)
    print(f"[{name}] {path.name}: {path.stat().st_size} B, {len(sig)} 通道, "
          f"fs={fs:.2f} Hz, {n} 点, {dur:.2f} s")

for name, (nch, fs, n, dur, size) in results.items():
    check(f"{name} 通道数=4（仅 EEG）", nch == 4, f"实际 {nch}")
    check(f"{name} 采样率≈100Hz（以 CSV 时间戳为准，忽略误传的 999Hz）",
          abs(fs - 100.0) < 0.5, f"实际 {fs:.2f} Hz")
    check(f"{name} 无补点：260 点 / 2.6s", n == 260 and abs(dur - 2.6) < 0.01,
          f"实际 {n} 点 / {dur:.2f} s")
    check(f"{name} 文件非空", size > 0, f"{size} B")

report = "\n".join(lines)
REPORT.write_text(
    "S2② EDF/BDF 最新产物报告\n"
    "证据等级: [E2] 当前代码真导出 + pyedflib 真回读；源数据为模拟真机 CSV（自造，非真机 [E3]）\n"
    "边界: 未用 EDFbrowser 本体打开核对（[E0]）；本回读只证明格式自洽\n"
    f"源 CSV: {SRC.name} (260 帧 @100Hz)\n"
    f"产物: {EDF.name}, {BDF.name}\n"
    + "-" * 60 + "\n" + report + "\n",
    encoding="utf-8",
)
print("\n" + report)
print(f"\n报告: {REPORT}")

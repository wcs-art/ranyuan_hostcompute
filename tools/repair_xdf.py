"""把 datarecord 里由旧版 xdf_writer 写出的 xdf 重写成合规版本。

背景：旧 writer 在每个样本时间戳前写标志字节 0x01，pyxdf 宽容能读，
但 SCCN 官方 MATLAB load_xdf 会报 "Parsing error in the file format."，
MoBILAB 也就读不进来（合同要求 XDF 必须能被 MoBI/pyxdf 等第三方工具读取）。

做法：用 pyxdf 把原文件解析成 streams（数据 + 真实逐样本时间戳），
再用修好的 ev1.storage.xdf_writer 原样重写——时间戳不重采样、不丢帧。

用法：
    python tools/repair_xdf.py            # 处理 datarecord/*.xdf -> datarecord_fixed/
    python tools/repair_xdf.py --in-place # 覆盖原文件（先备份到 *.xdf.bak）
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pyxdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ev1.storage.xdf_writer import write_xdf  # noqa: E402

DATA_DIR = ROOT / "datarecord"
OUT_DIR = ROOT / "datarecord_fixed"


def repair_one(src: Path, dst: Path) -> None:
    streams, _ = pyxdf.load_xdf(str(src), verbose=False)
    if not streams:
        raise RuntimeError(f"{src.name}: pyxdf 读到 0 个 stream，无法修复")

    payload = {}
    for s in streams:
        name = s["info"]["name"][0]
        ts = np.asarray(s["time_stamps"], dtype=np.float64)
        data = np.asarray(s["time_series"], dtype=np.float32).T          # -> (ch, n)
        fs = float(s["info"]["nominal_srate"][0])
        stype = s["info"]["type"][0]
        if ts.size == 0 or data.shape[1] != ts.size:
            # 静默截断等于偷改数据，直接报出来。
            raise RuntimeError(
                f"{src.name}/{name}: 样本数不一致 data={data.shape}, ts={ts.size}")
        payload[name] = (data, fs, stype, float(ts[0]), ts)

    dst.parent.mkdir(parents=True, exist_ok=True)
    write_xdf(dst, payload)

    # 修完立刻用 pyxdf 复读，确认样本数一致，失败就不算修好。
    back, _ = pyxdf.load_xdf(str(dst), verbose=False)
    got = {s["info"]["name"][0]: len(s["time_stamps"]) for s in back}
    want = {k: v[0].shape[1] for k, v in payload.items()}
    if got != want:
        raise RuntimeError(f"{dst.name}: 复读样本数不符 want={want} got={got}")

    total = sum(want.values())
    print(f"  OK {src.name} -> {dst.name}  streams={len(want)} samples={total}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-place", action="store_true", help="覆盖原文件（自动备份 .xdf.bak）")
    args = ap.parse_args()

    files = sorted(p for p in DATA_DIR.glob("*.xdf") if not p.name.startswith("_"))
    if not files:
        print(f"没有找到 xdf：{DATA_DIR}")
        return 1

    print(f"待修复 {len(files)} 个文件")
    failed = []
    for src in files:
        try:
            if args.in_place:
                bak = src.with_suffix(src.suffix + ".bak")
                if not bak.exists():
                    shutil.copy2(src, bak)
                tmp = src.with_name(src.stem + "._tmp.xdf")
                repair_one(src, tmp)
                tmp.replace(src)
                print(f"      已覆盖原文件（备份 {bak.name}）")
            else:
                repair_one(src, OUT_DIR / src.name)
        except Exception as e:                       # 失败必须可见
            failed.append((src.name, str(e)))
            print(f"  FAIL {src.name}: {e}")

    print(f"\n完成：{len(files) - len(failed)} 成功 / {len(failed)} 失败")
    if not args.in_place:
        print(f"输出目录：{OUT_DIR}")
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())

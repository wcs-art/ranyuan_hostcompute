"""从功率计同步测量 CSV 拟合 10×2 fNIRS 光功率密度系数。"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ev1_paths import install as _ev1_install; _ev1_install()
from power_calibration import fit_power_density_coefficients


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("measurements", help="测量 CSV：slot,wave,raw,dark,power_density_mw_cm2")
    ap.add_argument("--out", default="build/fnirs_power_density_fit.json")
    ap.add_argument("--apply", action="store_true", help="把完整 dark/k 表写入光学配置；不启用 calibrated")
    ap.add_argument("--instrument", default="", help="已校准功率计型号/编号（--apply 时必填）")
    ap.add_argument("--operator", default="")
    args = ap.parse_args(argv)

    path = Path(args.measurements)
    if not path.is_file():
        ap.error(f"找不到测量文件: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"slot", "wave", "raw", "dark", "power_density_mw_cm2"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            ap.error("CSV 表头必须包含: " + ",".join(sorted(required)))
        try:
            result = fit_power_density_coefficients(reader)
        except ValueError as exc:
            ap.error(str(exc))

    output = {**result, "source_csv": str(path.resolve()),
              "fitted_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              "instrument": args.instrument or None, "operator": args.operator or None,
              "partner_confirmation": False}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    for item in result["diagnostics"]:
        print(f"slot {item['slot']:02d}/wave{item['wave']}: k={item['k']:.9g} "
              f"{result['k_unit']}  R²={item['r2']:.6f}  n={item['n']}")
    print(f"拟合结果写入: {out.resolve()}")

    if args.apply:
        if not args.instrument.strip():
            ap.error("--apply 必须同时提供 --instrument，记录功率计型号/编号")
        from config_loader import save_per_channel
        save_per_channel(dark=result["dark"], k=result["k"],
                         measured_at=output["fitted_at"], instrument=args.instrument,
                         operator=args.operator or None,
                         note=f"拟合源 {path.name}; units={result['k_unit']}; "
                              "写入拟合值但未由甲方确认启用")
        print("系数表已写入配置；optical.calibrated 保持原状态，需甲方确认后才能进入记录链。")
    else:
        print("当前为预览模式；如要写入配置，增加 --apply --instrument <型号/编号>。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

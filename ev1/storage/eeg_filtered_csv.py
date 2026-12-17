"""原始 CSV 不改列。派生文件沿用原帧编号和采样时间，旁存参数。"""
from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path
import re
import numpy as np

from eeg_filter import EEGFilter

CLOCK = ["timestamp_s", "time_abs_ms", "device_id", "seq"]


def write_metadata(path, cfg, fs, active, mode):
    params = dict(filter=asdict(cfg), sample_rate_hz=fs, mode=mode,
                  active_channels=[i+1 for i, ok in enumerate(active) if ok],
                  timestamp_basis="input_sample", zero_phase=(mode == "zero_phase"))
    path.with_suffix(".json").write_text(json.dumps(params, indent=2), encoding="utf-8")


def columns(n):
    return CLOCK + [f"eeg{i+1}_filtered_uv" for i in range(n)]


class LiveCSV:
    def __init__(self, raw_path, cfg, fs, active):
        from exporters import CsvWriter
        self.path = raw_path.with_suffix(".filtered.csv")
        self.pending = []
        self.writer = CsvWriter(self.path, columns(len(active)))
        try:
            write_metadata(self.path, cfg, fs, active, "causal")
        except Exception:
            self.writer.close()
            raise

    def flush(self, read_filtered):
        if not self.pending:
            return
        first = self.pending[0][0]
        values = read_filtered(first, self.pending[-1][0] + 1)
        for pos, clock in self.pending:
            row = [round(float(x), 6) if np.isfinite(x) else "" for x in values[:, pos-first]]
            self.writer.write_row(clock + row)
        self.pending.clear()


def raw_columns(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
    names = [c for c in header if re.fullmatch(r"eeg\d+_uv", c)]
    if not names or not set(CLOCK).issubset(header):
        raise ValueError("请选择本程序录制的原始 CSV，需含 EEG 电压列、时间戳及序号。")
    return names


def export_offline(source, target, cfg, fs, active):
    """长记录分块，两侧附带 30 s 上下文。每个断点独立做双向滤波。"""
    import pandas as pd
    names = raw_columns(source)
    if len(active) != len(names) or not cfg.enabled:
        raise ValueError("请确认通道数并开启滤波。")
    target = Path(target)
    if target.exists() or target.with_suffix(".json").exists():
        raise FileExistsError("输出文件已存在，请更换文件名。")
    proc = EEGFilter(cfg, fs, active)
    margin = int(fs * 30)
    total = 0
    with pd.read_csv(source, usecols=CLOCK + names, chunksize=4*margin,
                     dtype={c: str for c in CLOCK}, keep_default_na=False) as chunks:
        previous, current = None, next(chunks, None)
        if current is None or current.empty:
            raise ValueError("没有可处理的数据行。")
        with target.open("x", newline="", encoding="utf-8-sig") as f:
            while current is not None:
                following = next(chunks, None)
                window = pd.concat([previous, current, following.head(margin)
                                    if following is not None else None], ignore_index=True)
                seq = window["seq"].to_numpy(dtype=np.int64)
                ids = window["device_id"].to_numpy()
                times = window["timestamp_s"].to_numpy(dtype=float)
                dt = np.diff(times)
                cuts = np.flatnonzero(((np.diff(seq) & 0xffffffff) != 1) |
                                      (ids[1:] != ids[:-1]) | (dt < 0) | (dt > 3 / fs)) + 1
                raw = window[names].replace("", np.nan).to_numpy(dtype=float).T
                raw[:, seq < 0] = np.nan
                filtered = proc.apply(raw, cuts, offline=True)
                start = 0 if previous is None else len(previous)
                data = filtered[:, start:start+len(current)].T
                total += int(np.isfinite(data).any(axis=1).sum())
                result = current[CLOCK].copy()
                result[columns(len(names))[4:]] = data
                result.to_csv(f, header=previous is None, index=False, float_format="%.6f")
                previous, current = current.tail(margin), following
    write_metadata(target, cfg, fs, active, "zero_phase")
    return total

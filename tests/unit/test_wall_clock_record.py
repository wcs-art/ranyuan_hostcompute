"""记录文件时长必须等于「点开始 -> 点停止」的墙钟时长。

[规格] 用户 2026-12-03 明确要求：点击开始记录到点击停止记录这段时间是多少，
文件就展现多少。设备停发帧时不能把文件截断在最后一帧。

实现口径(不是期望值来源)：
  - 真实帧仍按设备采样时刻写；
  - 停发段按实测采样率补空值行，测量列全空、seq=-1，绝不写 0；
  - 通用格式把空值当 NaN/占位，不能画成"实测 0 µV"。
"""
from __future__ import annotations

import csv
import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import contract  # noqa: E402
from exporters import (CsvWriter, _cols_nan, _read_csv_rows,  # noqa: E402
                       export_edf, pad_csv_to_wall)


def _make_csv(path, n=10, fs=500.0):
    header = contract.csv_header(optional=True)
    w = CsvWriter(path, header=header)
    w.close()
    rows = []
    for i in range(n):
        fr = contract.Frame(
            device_id=1, seq=i + 1,
            t_device_ms=int(round(i / fs * 1000.0)),
            t_host_s=i / fs,
            eeg_uv=[10.0] * contract.N_EEG,
            fnirs_raw=[[1000.0, 1000.0]] * contract.N_FNIRS,
            battery_pct=50.0,
        )
        rows.append(contract.frame_to_row(fr, optional=True))
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow(r)
    return header


# 1 -----------------------------------------------------------------------
def test_pad_rows_cover_wall_clock_and_leave_measurements_empty(tmp_path):
    """[规格] 补行后 timestamp_s 跨度覆盖墙钟；补行里没有任何测量值。"""
    path = tmp_path / "rec.csv"
    header = _make_csv(path, n=10, fs=100.0)   # 真实数据 0.09 s
    pad, total = pad_csv_to_wall(path, 5.0, 100.0,
                                 header=header, device_id=1)
    assert pad == 491, f"应补 5.00-0.09=4.91s×100Hz=491 点，实际 {pad}"
    assert total == 501

    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    assert len(rows) == 501
    assert float(rows[-1]["timestamp_s"]) == pytest.approx(5.0, abs=0.01)

    tail = rows[-1]
    assert int(tail["seq"]) == -1, "占位行必须能被识别，不能伪装成真实帧"
    for c in ["eeg1_uv", "eeg4_uv", "fnirs1_760_raw", "fnirs10_850_raw"]:
        assert tail[c] == "", f"{c} 是测量列，占位行必须留空而不是写 0"
    assert tail["battery_pct"] == "-1.0", "未上报电量不能写成 0%"


# 2 -----------------------------------------------------------------------
def test_pad_is_noop_when_device_never_stops(tmp_path):
    """[规格] 设备一直发到点停止时不能凭空多写行。"""
    path = tmp_path / "rec.csv"
    header = _make_csv(path, n=10, fs=100.0)
    pad, total = pad_csv_to_wall(path, 0.09, 100.0, header=header)
    assert pad == 0 and total == 10


# 3 -----------------------------------------------------------------------
def test_blanks_become_nan_not_zero(tmp_path):
    """[规格] 空值在通用格式里是 NaN，0 是合法码值不能混用。"""
    path = tmp_path / "rec.csv"
    _make_csv(path, n=10, fs=100.0)
    pad_csv_to_wall(path, 1.0, 100.0)
    cols, blanks = _read_csv_rows(path)
    nan_cols = _cols_nan(cols, blanks)
    import math
    assert blanks["eeg1_uv"][-1] is True
    assert math.isnan(nan_cols["eeg1_uv"][-1]), "占位行 EEG 不能导出成 0 µV"
    assert nan_cols["eeg1_uv"][0] == 10.0, "真实帧不能被误伤"


# 4 -----------------------------------------------------------------------
def test_edf_duration_matches_wall_clock(tmp_path):
    """[规格] EDF 打开看到的时长 == 墙钟时长（用户截图里只有 10s 的根源）。"""
    pytest.importorskip("pyedflib")
    path = tmp_path / "rec.csv"
    _make_csv(path, n=10, fs=100.0)
    pad_csv_to_wall(path, 5.0, 100.0)
    out = tmp_path / "rec.edf"
    export_edf(path, out, fs_eeg=100.0)

    import pyedflib
    r = pyedflib.EdfReader(str(out))
    try:
        assert r.getFileDuration() == pytest.approx(5.0, abs=0.05), (
            f"EDF 时长 {r.getFileDuration()}s，墙钟 5.0s")
    finally:
        r.close()


# 5 -----------------------------------------------------------------------
def test_monitor_stop_pads_to_wall_clock(tmp_path, monkeypatch):
    """[规格] 界面点停止时自动补齐；E2 离屏真跑 _toggle_record 全路径。"""
    QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
    pytest.importorskip("pyqtgraph")
    import time

    import monitor_14ch
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = monitor_14ch.Monitor14()
    monkeypatch.chdir(tmp_path)
    w.btn_record.setChecked(True)
    for i in range(30):
        w.push_frame(i, [10.0] * contract.N_EEG, [0.0] * contract.N_FNIRS,
                     [0.0] * contract.N_FNIRS, raw=[1000.0] * 20,
                     t_dev_ms=i * 2)
    # 模拟设备 0.06s 后停发、用户又等了 3s 才点停止
    w._t0 = time.time() - 3.06
    w.btn_record.setChecked(False)

    path = w._csv_path
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    span = float(rows[-1]["timestamp_s"]) - float(rows[0]["timestamp_s"])
    assert span == pytest.approx(3.06, abs=0.02), (
        f"文件只覆盖 {span}s，墙钟 3.06s；停止时必须补占位行")
    assert rows[-1]["eeg1_uv"] == ""
    assert int(rows[-1]["seq"]) == -1
    app.processEvents()

# -*- coding: utf-8 -*-
"""S2 通用格式导出：ΔOD / ΔHbO / ΔHbR 必须进 EDF/BDF/SNIRF/XDF。

期望来源：用户 2026-12-02 S2 条款截图原文
  「显示：原始 EEG、2 波长数据，ΔHbO，通用格式保存。
    保存数据：原始数据，ΔOD、ΔHbO、ΔHbR。」
以及 SNIRF 1.0 规范（dataType=99999 时 dataTypeLabel/sourceIndex/
detectorIndex/wavelengthIndex 均必填）。

证据等级：[E1] 本机自造数据 + 脚本回读；EDFbrowser/Homer3/MoBI 本体 [E0] 未验证。
"""
from __future__ import annotations

import csv
import math

import pytest

import contract
from exporters import (CsvWriter, export_edf, export_bdf, export_snirf,
                       export_xdf_from_csv, processed_columns_summary)


N = 60
FS = 100.0


def _probe():
    """测试用非零坐标；真实 S4 坐标未冻结，不能从实现里取。"""
    return {
        "source": [[0.0, 0.0, 30.0]],
        "detector": [[i * 10.0, 0.0, 0.0] for i in range(10)],
    }


def _write_csv(path, blank_od=False, partial_od=False):
    w = CsvWriter(path, header=contract.csv_header(optional=True))
    for i in range(N):
        t = i / FS
        od = [0.01 * (c + 1) for c in range(20)]
        if blank_od:
            od = [None] * 20
        elif partial_od and i == 0:
            od[0] = None                       # 只有第 1 帧空，其余照常
        fr = contract.Frame(
            device_id=1, seq=i, t_device_ms=int(t * 1000), t_host_s=t,
            t_abs_ms=1_763_000_000_000 + int(t * 1000),
            eeg_uv=[20.0 * math.sin(2 * math.pi * 10 * t + k) for k in range(4)],
            fnirs_raw=[[1000 + 10 * c + wl for wl in (760, 850)] for c in range(10)],
            fnirs_intensity=[1000.0 + c for c in range(20)],
            od=od,
            hbo=[0.1 * (c + 1) for c in range(10)],
            hbr=[-0.05 * (c + 1) for c in range(10)],
        )
        w.write_row(contract.frame_to_row(fr, optional=True))
    w.close()
    return path


def _edf_labels(path):
    from pyedflib import highlevel

    sig, hdr, _ = highlevel.read_edf(str(path))
    return sig, [h["label"] for h in hdr]


# 1 -----------------------------------------------------------------------
def test_edf_carries_all_derived_channels(tmp_path):
    """[规格 S2] EDF 除 4EEG 外要带 20ΔOD+10ΔHbO+10ΔHbR，且值不被裁剪。"""
    csv_path = _write_csv(tmp_path / "a.csv")
    out = tmp_path / "a.edf"
    export_edf(csv_path, out, fs_eeg=999.0)

    sig, labels = _edf_labels(out)
    assert labels[:4] == ["EEG1", "EEG2", "EEG3", "EEG4"]
    assert sum(x.startswith("dOD") for x in labels) == 20
    assert sum(x.startswith("HbO") for x in labels) == 10
    assert sum(x.startswith("HbR") for x in labels) == 10
    assert len(sig) == 44
    idx = labels.index("dOD_760_ch1")
    assert sig[idx][0] == pytest.approx(0.01, abs=1e-3)
    assert sig[labels.index("dOD_850_ch1")][0] == pytest.approx(0.02, abs=1e-3)
    assert sig[labels.index("HbO_ch1")][0] == pytest.approx(0.1, abs=1e-3)
    assert sig[labels.index("HbR_ch1")][0] == pytest.approx(-0.05, abs=1e-3)


# 2 -----------------------------------------------------------------------
def test_bdf_carries_all_derived_channels(tmp_path):
    """[规格 S2] BDF 与 EDF 同源，同样带齐结果列。"""
    csv_path = _write_csv(tmp_path / "b.csv")
    edf, bdf = tmp_path / "b.edf", tmp_path / "b.bdf"
    export_edf(csv_path, edf)
    export_bdf(csv_path, bdf)

    se, le = _edf_labels(edf)
    sb, lb = _edf_labels(bdf)
    assert le == lb
    assert len(sb) == len(se) == 44


# 3 -----------------------------------------------------------------------
def test_snirf_has_processed_data2(tmp_path):
    """[规格 SNIRF 1.0] data2 = processed，40 列，必填字段一个不少。"""
    import h5py

    csv_path = _write_csv(tmp_path / "c.csv")
    out = tmp_path / "c.snirf"
    export_snirf(csv_path, out, probe=_probe())

    with h5py.File(out, "r") as f:
        assert "nirs/data2" in f
        d2 = f["nirs/data2"]
        assert d2["dataTimeSeries"].shape == (N, 40)
        assert len(d2["time"]) == N
        # h5py 的 key 是字符串序（measurementList10 排在 2 前面），
        # 校验 dataTypeIndex 必须按数字序读，否则是测试自己看错顺序。
        ml = sorted((k for k in d2.keys() if k.startswith("measurementList")),
                    key=lambda k: int(k.replace("measurementList", "")))
        assert len(ml) == 40
        labels = []
        seen = {}
        for k in ml:
            g = d2[k]
            assert int(g["dataType"][()]) == 99999
            assert int(g["sourceIndex"][()]) >= 1
            assert int(g["detectorIndex"][()]) >= 1
            assert int(g["wavelengthIndex"][()]) >= 1
            label = g["dataTypeLabel"][()]
            if isinstance(label, bytes):
                label = label.decode("utf-8")
            labels.append(label)
            seen[label] = seen.get(label, 0) + 1
            assert int(g["dataTypeIndex"][()]) == seen[label]
        assert labels.count("dOD") == 20
        assert labels.count("HbO") == 10
        assert labels.count("HbR") == 10
        # 第 1 列就是 dOD_1@760，值应与 CSV 一致
        assert float(d2["dataTimeSeries"][0, 0]) == pytest.approx(0.01, abs=1e-9)


# 4 -----------------------------------------------------------------------
def test_xdf_has_third_stream_with_derived_channels(tmp_path):
    """[规格 S2] XDF 在原 EEG/光强两条流之外，再加一条结果流。"""
    import pyxdf

    csv_path = _write_csv(tmp_path / "d.csv")
    out = tmp_path / "d.xdf"
    export_xdf_from_csv(csv_path, out, fs_eeg=FS)

    streams, _ = pyxdf.load_xdf(str(out), verbose=False)
    names = {s["info"]["name"][0] for s in streams}
    assert names == {"Aidsleep_EEG_1", "Aidsleep_fNIRS_1", "Aidsleep_fnirs_derived_1"}
    s = next(x for x in streams if x["info"]["name"][0] == "Aidsleep_fnirs_derived_1")
    assert len(s["time_stamps"]) == N
    ch = s["info"]["desc"][0]["channels"][0]["channel"]
    labels = [c["label"][0] for c in ch]
    assert len(labels) == 40
    assert labels[0] == "dOD_760_ch1"
    assert labels[20] == "HbO_ch1"
    assert labels[30] == "HbR_ch1"
    assert float(s["time_series"][0][0]) == pytest.approx(0.01, abs=1e-6)


# 5 -----------------------------------------------------------------------
def test_xdf_fnirs_stream_falls_back_to_raw_when_intensity_all_blank(tmp_path):
    """[规格 S2] 未标定记录的 intensity 20 列全空, XDF 必须退回 raw, 不能全 NaN。

    真机 `sleep_record_20261205_100732.csv` 就是这种: intensity 0/215940 有值、
    raw 2140/215940 有值。pyxdf 打开时旧代码显示"全部通道均为 NaN"。
    """
    import pyxdf

    csv_path = tmp_path / "uncal.csv"
    w = CsvWriter(csv_path, header=contract.csv_header(optional=True))
    for i in range(N):
        t = i / FS
        fr = contract.Frame(
            device_id=1, seq=i, t_device_ms=int(t * 1000), t_host_s=t,
            t_abs_ms=1_763_000_000_000 + int(t * 1000),
            eeg_uv=[1.0] * 4,
            fnirs_raw=[[1000.0 + c * 10 + wl for wl in (760, 850)]
                       for c in range(10)],
            fnirs_intensity=None,                 # 未标定: 20 列全空
            od=[0.01 * (c + 1) for c in range(20)],
            hbo=[0.1] * 10, hbr=[0.05] * 10,
        )
        w.write_row(contract.frame_to_row(fr, optional=True))
    w.close()

    out = tmp_path / "uncal.xdf"
    export_xdf_from_csv(csv_path, out, fs_eeg=FS)
    streams, _ = pyxdf.load_xdf(str(out), verbose=False)
    s = next(x for x in streams if x["info"]["name"][0] == "Aidsleep_fNIRS_1")
    import numpy as _np
    data = _np.asarray(s["time_series"], dtype=float)
    assert data.shape[1] == 20
    assert _np.isfinite(data).any(), "fNIRS 流不能整条 NaN"
    labels = [c["label"][0] for c in
              s["info"]["desc"][0]["channels"][0]["channel"]]
    assert labels[0] == "raw_760_ch1"
    assert labels[-1] == "raw_850_ch10"

    # 有标定值时仍优先 intensity, 标签随之切换
    cal_path = _write_csv(tmp_path / "cal.csv")
    out2 = tmp_path / "cal.xdf"
    export_xdf_from_csv(cal_path, out2, fs_eeg=FS)
    streams2, _ = pyxdf.load_xdf(str(out2), verbose=False)
    s2 = next(x for x in streams2 if x["info"]["name"][0] == "Aidsleep_fNIRS_1")
    labels2 = [c["label"][0] for c in
               s2["info"]["desc"][0]["channels"][0]["channel"]]
    assert labels2[0] == "intensity_760_ch1"


def test_blank_od_columns_are_not_exported_as_zero(tmp_path):
    """[工程纪律] CSV 的 OD 全空时，通用格式不许写 20 列 0 冒充实测。"""
    import h5py

    csv_path = _write_csv(tmp_path / "e.csv", blank_od=True)
    assert processed_columns_summary(csv_path) == {"dOD": 0, "HbO": 10, "HbR": 10}

    export_edf(csv_path, tmp_path / "e.edf")
    _, labels = _edf_labels(tmp_path / "e.edf")
    assert not any(x.startswith("dOD") for x in labels)
    assert sum(x.startswith("HbO") for x in labels) == 10

    export_snirf(csv_path, tmp_path / "e.snirf", probe=_probe())
    with h5py.File(tmp_path / "e.snirf", "r") as f:
        d2 = f["nirs/data2"]
        vals = []
        for k in d2.keys():
            if k.startswith("measurementList"):
                v = d2[k]["dataTypeLabel"][()]
                vals.append(v.decode("utf-8") if isinstance(v, bytes) else v)
        assert "dOD" not in vals
        assert d2["dataTimeSeries"].shape == (N, 20)


# 6 -----------------------------------------------------------------------
def test_partial_blank_column_is_skipped_with_message(tmp_path, capsys):
    """[工程纪律] 结果列里有空值就整列跳过，并把跳过原因打出来。"""
    csv_path = _write_csv(tmp_path / "f.csv", partial_od=True)
    assert processed_columns_summary(csv_path) == {"dOD": 19, "HbO": 10, "HbR": 10}

    export_edf(csv_path, tmp_path / "f.edf")
    msg = capsys.readouterr().out
    assert "fnirs1_760_od 有 1 个空值" in msg
    assert "不写 0 冒充实测" in msg
    _, labels = _edf_labels(tmp_path / "f.edf")
    assert "dOD_760_ch1" not in labels          # 整列跳过，不能换成 850 的名字顶上
    assert "dOD_850_ch1" in labels


# 7 -----------------------------------------------------------------------
def test_export_ui_reports_actual_derived_column_count(tmp_path):
    """[E2 离屏] 导出汇总要显示实际写入的结果列数，不让用户误以为已导全。"""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
    pytest.importorskip("pyqtgraph")
    import monitor_14ch

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = monitor_14ch.Monitor14()
    csv_path = _write_csv(tmp_path / "ui.csv")
    w._csv_path = csv_path
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    w._export_all(only=["EDF"], out_dir=out_dir)
    assert "EDF[OK+40结果列(dOD20/HbO10/HbR10)]" in w.lbl_store.text()
    w.close()

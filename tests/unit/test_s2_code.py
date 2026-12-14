"""S2「数据存储」代码层 + 功能层验收自检（[E1] 本机自测，非真机、非第三方 GUI 工具本体）。

逐项对应合同 S2 六条测试点（用户 2026-11-24 截图原文）：
  ① CSV 必需列（时间戳/4×EEG µV/20×fNIRS 原始码值/暗修正 ADC 光强）；占位/非正点留空
  ② CSV 可选存 OD 与 ΔHbO/ΔHbR，按通道分开存
  ③ 换算系数随协议交付，甲方凭系数从原始码值独立复算，跟 CSV 对得上
  ④ EDF/BDF 导出，回读通道数/采样率/时长
  ⑤ SNIRF 导出，回读波长与源探坐标
  ⑥ 多设备 XDF 导出，回读各设备数据与时钟校正

纪律（conftest.py 第五节）：
  - 期望值来自合同/SNIRF 1.0/XDF 1.x 规范，不从实现反推；
  - 不满足的项**如实写 FAIL**，不用 xfail 掩盖，也不用实现值去凑期望；
  - 「脚本回读通过」只证明格式自洽，不等于 EDFbrowser/Homer3/MoBI 本体可读——那是 [E0]，
    本文件不冒充。
"""
from __future__ import annotations

import csv
import json
import math
import os

import pytest

import contract
from derive import default_params, optical_calibration_status, raw_to_lux
from exporters import (
    CsvWriter, export_edf, export_bdf, export_snirf, export_xdf,
    export_xdf_from_csv, _read_csv_columns,
)


def _frame(i, fs=100.0, amplitude=20.0):
    """一帧构造数据；光强/OD/HbO/HbR 都填，便于检查列落位。"""
    t = i / fs
    return contract.Frame(
        device_id=1, seq=i, t_device_ms=int(t * 1000), t_host_s=t,
        t_abs_ms=1_763_000_000_000 + int(t * 1000),
        eeg_uv=[amplitude * math.sin(2 * math.pi * 10 * t + k) for k in range(4)],
        fnirs_raw=[[1000 + 10 * c + wl for wl in (760, 850)] for c in range(10)],
        fnirs_intensity=[1000.0 + c for c in range(20)],
        od=[0.01 * (c + 1) for c in range(20)],
        hbo=[0.1 * (c + 1) for c in range(10)],
        hbr=[-0.05 * (c + 1) for c in range(10)],
    )


def _write_csv(path, n=200, fs=100.0, optional=True):
    w = CsvWriter(path, header=contract.csv_header(optional=optional))
    for i in range(n):
        w.write_row(contract.frame_to_row(_frame(i, fs), optional=optional))
    w.close()
    return path


# ---------------------------------------------------------------- ① CSV 必需列
def test_s2_1a_csv_required_columns_present(tmp_path):
    """[规格 S2①] 时间戳/4 EEG/20 raw/20 光强必须在表头。"""
    header = contract.csv_header(optional=True)
    need = (["timestamp_s", "time_abs_ms"]
            + [f"eeg{i}_uv" for i in range(1, 5)]
            + [f"fnirs{c}_{w}_raw" for c in range(1, 11) for w in (760, 850)]
            + [f"fnirs{c}_{w}_intensity" for c in range(1, 11) for w in (760, 850)])
    missing = [c for c in need if c not in header]
    assert not missing, f"S2① 缺列: {missing}"


def test_s2_1b_uncalibrated_intensity_is_adc_dark_corrected(tmp_path):
    """[文档 §3.1] 未标定时 intensity 写暗修正 ADC，不乘 lux_per_lsb。

    验收标准 S2① 原文「换算光强/光功率密度」用户已确认可再改；算法口径
    以 fnirs_760_850_HbO_HbR.docx §3.1 为准：I=Raw-Dark，单位 ADC。
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
    pytest.importorskip("pyqtgraph")
    import monitor_14ch

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = monitor_14ch.Monitor14()
    assert w.optical_calibrated is False, "默认配置仍待定标，不能写成已标定"

    w.btn_record.setChecked(True)
    for i in range(3):
        w.push_frame(i, [1.0, 2.0, 3.0, 4.0], [0.0] * 10, [0.0] * 10,
                     raw=[1000.0 + i for _ in range(20)])
    # §3.1：修正后 <=0 的点无效，必须留空，不能写 0 或钳制成曲线。
    w.push_frame(3, [1.0, 2.0, 3.0, 4.0], [0.0] * 10, [0.0] * 10,
                 raw=[-27.0] * 20)
    w.btn_record.setChecked(False)

    path = w._csv_path
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    cols = [c for c in rows[0] if c.endswith("_intensity")]
    assert len(cols) == 20
    for row in rows:
        seq = int(row["seq"])
        if seq < 0:          # 墙钟占位行, 不是采样帧
            continue
        if seq == 3:
            assert all(row[c] == "" for c in cols), "负码点必须留空"
        else:
            want = 1000.0 + int(row["seq"])
            assert all(float(row[c]) == pytest.approx(want) for c in cols), (
                "intensity 必须是 §3.1 的暗修正 ADC，不是 lux/占位系数"
            )
    path.unlink(missing_ok=True)


# ---------------------------------------------------------------- ② 可选列
def test_s2_2a_optional_od_hbo_hbr_columns_per_channel(tmp_path):
    """[规格 S2②] OD/ΔHbO/ΔHbR 可选列存在且逐通道（10 路）分开存。"""
    header = contract.csv_header(optional=True)
    need = ([f"fnirs{c}_{w}_od" for c in range(1, 11) for w in (760, 850)]
            + [f"hbo_{c}" for c in range(1, 11)]
            + [f"hbr_{c}" for c in range(1, 11)])
    missing = [c for c in need if c not in header]
    assert not missing, f"S2② 缺可选列: {missing}"

    path = _write_csv(tmp_path / "opt.csv", n=5, optional=True)
    cols = _read_csv_columns(path)
    # 逐通道值应随通道号递增（c+1 倍），不是均值压缩成一个数
    hbo1 = cols["hbo_1"][0]
    hbo10 = cols["hbo_10"][0]
    assert hbo10 == pytest.approx(hbo1 * 10, rel=1e-3), "HbO 未按通道分开存"
    assert cols["hbr_1"][0] < 0, "HbR 列未落位"


def test_s2_2b_optional_switch_in_ui(tmp_path):
    """[规格 S2②] 取消勾选后 OD/HbO/HbR 不应出现在 CSV。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
    pytest.importorskip("pyqtgraph")
    import monitor_14ch

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = monitor_14ch.Monitor14()
    w.chk_optional_cols.setChecked(False)
    w.btn_record.setChecked(True)
    for i in range(2):
        w.push_frame(i, [1.0] * 4, [0.0] * 10, [0.0] * 10, raw=[1000.0] * 20)
    w.btn_record.setChecked(False)

    path = w._csv_path
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    optional = [c for c in header if c.endswith("_od") or c.startswith("hbo_")
                or c.startswith("hbr_")]
    assert optional == [], f"取消可选开关后仍写入列: {optional[:5]}"
    # 2026-12-03: 停止记录时会按墙钟补空值占位行(seq=-1), 真实帧数仍为 2。
    # 本用例验证的是"可选列不落盘", 不是总行数；占位行同样不能有可选列。
    real = [r for r in rows if int(r["seq"]) != -1]
    pad = [r for r in rows if int(r["seq"]) == -1]
    assert len(real) == 2
    assert all(r["eeg1_uv"] == "" for r in pad), "占位行不得带测量值"
    path.unlink(missing_ok=True)


# ---------------------------------------------------------------- ③ 系数复算
def test_s2_3_recompute_chain_ready_when_calibrated(tmp_path):
    """[代码层] 一旦系数确认，raw -> lux -> CSV 复算链与写盘一致。"""
    from dataclasses import replace

    p = replace(default_params(), optical_calibrated=True, lux_per_lsb=2.0)
    fr = _frame(0)
    flat_raw = [v for ch in fr.fnirs_raw for v in ch]
    fr.fnirs_intensity = list(raw_to_lux(flat_raw, p))
    row = contract.frame_to_row(fr, optional=True)
    header = contract.csv_header(optional=True)
    for i, raw in enumerate(flat_raw):
        name = header[header.index("fnirs1_760_intensity") + i]
        assert row[header.index(name)] == pytest.approx(raw * 2.0, rel=1e-6)


def test_s2_3_coefficients_delivered_and_recompute(tmp_path):
    """[规格 S2③] 真实系数必须已确认交付。当前未定标 → FAIL，不用 xfail 掩盖。"""
    status = optical_calibration_status()
    assert status["calibrated"] is True and status["lux_per_lsb"] is not None, (
        "optical.calibrated=false 且 lux_per_lsb=null：甲方确认的定标系数未交付，"
        "代码层通道已就绪，但不能冒充 S2③ 已完成"
    )


# ---------------------------------------------------------------- ④ EDF/BDF
def test_s2_4_edf_bdf_code_readback(tmp_path):
    """[规格 S2④] 代码层回读 EDF/BDF：4 通道、采样率正确、时长不补点。

    注意：这是 pyedflib 回读，不是 EDFbrowser 本体打开（后者 [E0] 未验证）。
    """
    from pyedflib import highlevel

    csv_path = _write_csv(tmp_path / "e.csv", n=500, fs=100.0)
    for name, fn in (("e.edf", export_edf), ("e.bdf", export_bdf)):
        out = tmp_path / name
        fn(csv_path, out, fs_eeg=999.0)  # 故意传错，验证以时间戳为准
        sig, hdr, _ = highlevel.read_edf(str(out))
        # 旧断言 len(sig)==4 作废（2026-12-02 ②）。依据：用户在 S2 截图明确要求
        # 「通用格式保存」且「保存数据：原始数据、ΔOD、ΔHbO、ΔHbR」，
        # EDF/BDF 不能只装 4 路 EEG。编号与函数名保留，不删号。
        labels = [h["label"] for h in hdr]
        assert labels[:4] == ["EEG1", "EEG2", "EEG3", "EEG4"], f"{name} EEG 前 4 路被改动"
        assert any(x.startswith("dOD") for x in labels), f"{name} 缺 ΔOD 通道"
        assert any(x.startswith("HbO") for x in labels), f"{name} 缺 ΔHbO 通道"
        assert any(x.startswith("HbR") for x in labels), f"{name} 缺 ΔHbR 通道"
        assert len(sig) == 44, f"{name} 通道数 {len(sig)}≠4EEG+40结果列"
        assert hdr[0]["sample_frequency"] == pytest.approx(100.0, abs=0.5)
        assert len(sig[0]) == 500, f"{name} 时长被补点: {len(sig[0])}≠500"


# ---------------------------------------------------------------- ⑤ SNIRF
def test_s2_5_snirf_code_readback(tmp_path):
    """[代码层] 传入有效源探坐标时，SNIRF 结构与数据回读正确。

    Homer3 本体打开 [E0] 未验证。
    """
    import h5py

    probe = {
        "source": [[0.0, 0.0, 30.0]],
        "detector": [[i * 10.0, 0.0, 0.0] for i in range(10)],
    }
    csv_path = _write_csv(tmp_path / "s.csv", n=100)
    out = tmp_path / "s.snirf"
    export_snirf(csv_path, out, probe=probe)
    with h5py.File(out, "r") as f:
        assert "nirs" in f, "根组必须叫 nirs（SNIRF 1.0）"
        d = f["nirs/data1"]
        assert d["dataTimeSeries"].shape == (100, 20)
        assert f["nirs/probe/wavelengths"][:].tolist() == [760.0, 850.0]
        assert not (f["nirs/probe/sourcePos3D"][:] == 0).all()
        n_ml = sum(1 for k in d.keys() if k.startswith("measurementList"))
        assert n_ml == 20, f"measurementList {n_ml}≠20"


def test_s2_5a_four_by_four_channel_map(tmp_path):
    """[规格, 甲方 Figure S3] 4 LED × 4 PD 的 10 条有效配对写进 measurementList。

    旧代码写死 sourceIndex=1、detectorIndex=k//2+1，甲方实际是时分复用
    4×4 拓扑，这样 Homer3 画的源探连线是错的。这里钉住配对表驱动的口径。
    坐标为自造数据，只验证结构(E1)，不是 S4 真实布局。
    """
    import h5py

    probe = {
        "source": [[i * 10.0, 0.0, 30.0] for i in range(4)],
        "detector": [[i * 10.0, 0.0, 0.0] for i in range(4)],
        "channel_map": [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3),
                        (3, 2), (3, 3), (3, 4), (4, 3), (4, 4)],
    }
    csv_path = _write_csv(tmp_path / "m.csv", n=40)
    out = tmp_path / "m.snirf"
    export_snirf(csv_path, out, probe=probe)

    with h5py.File(out, "r") as f:
        d = f["nirs/data1"]
        got = [(int(d[f"measurementList{k}"]["sourceIndex"][()]),
                int(d[f"measurementList{k}"]["detectorIndex"][()]))
               for k in range(1, 21)]
        expected = [pair for pair in probe["channel_map"] for _ in range(2)]
        assert got == expected, f"配对表未写进 measurementList: {got}"
        assert f["nirs/probe/sourcePos3D"].shape == (4, 3)
        assert f["nirs/probe/detectorPos3D"].shape == (4, 3)


def test_s2_5b_no_zero_probe_fallback(tmp_path):
    """[工程纪律] S4 坐标未冻结时显式报错，不再写全零矩阵冒充真实布局。"""
    csv_path = _write_csv(tmp_path / "p.csv", n=20)
    out = tmp_path / "p.snirf"
    with pytest.raises(ValueError, match="S4 源探坐标未冻结"):
        export_snirf(csv_path, out)


def test_s2_5c_probe_coordinates_delivered(tmp_path):
    """[规格 S2⑤] 真实源探坐标应已配置交付。当前未冻结 → FAIL。"""
    import config_loader

    probe = config_loader.probe_from_config()
    assert probe is not None, "S4 布局坐标表未冻结；SNIRF 不能算全部完成"


def test_probe_config_accepts_filled_coordinates(tmp_path, monkeypatch):
    """甲方填完 probe_coordinates.json 后，SNIRF 应拿到 1 光源 + 10 探测器。"""
    import config_loader

    probe_file = tmp_path / "probe_coordinates.json"
    probe_file.write_text(json.dumps({
        "schema_version": 1,
        "probe": {
            "confirmed": True,
            "sourcePos3D": [[0.0, 0.0, 30.0]],
            "detectorPos3D": [[i * 10.0, 0.0, 0.0] for i in range(10)],
        },
    }, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(config_loader, "PROBE_FILE", probe_file)

    probe = config_loader.probe_from_config()
    assert probe["source"] == [[0.0, 0.0, 30.0]]
    assert len(probe["detector"]) == 10


def test_probe_config_rejects_placeholder(tmp_path, monkeypatch):
    """confirmed=true 但坐标还是 null 时必须显式报错，不能静默导出假布局。"""
    import config_loader

    probe_file = tmp_path / "probe_coordinates.json"
    probe_file.write_text(json.dumps({
        "schema_version": 1,
        "probe": {
            "confirmed": True,
            "sourcePos3D": [[None, None, None]],
            "detectorPos3D": [[None, None, None] for _ in range(10)],
        },
    }), encoding="utf-8")
    monkeypatch.setattr(config_loader, "PROBE_FILE", probe_file)

    with pytest.raises(ValueError, match="null"):
        config_loader.probe_from_config()


# ---------------------------------------------------------------- ⑥ 多设备 XDF
def test_s2_6_xdf_multi_device_code_readback(tmp_path):
    """[规格 S2⑥] 代码层构造多设备会话导 XDF，pyxdf 回读各设备数据与时钟校正。

    注意：这是代码层多流构造，不是真机多设备联合记录（后者 [E0] 未验证）。
    """
    import numpy as np
    import pyxdf

    fs = 100.0
    eeg_a = np.sin(np.arange(120) / 10.0)[None, :]
    eeg_b = np.cos(np.arange(120) / 10.0)[None, :]
    sessions = {
        "devA": (eeg_a, fs, "EEG", 1000.0),
        "devB": (eeg_b, fs, "EEG", 1000.5),
    }
    offsets = {
        "devA": [(1000.0, 1_763_000_000.0)],
        "devB": [(1000.5, 1_763_000_000.5)],
    }
    out = tmp_path / "multi.xdf"
    export_xdf(sessions, out, clock_offsets=offsets)
    streams, _ = pyxdf.load_xdf(str(out), verbose=False)
    names = {s["info"]["name"][0] for s in streams}
    assert names == {"devA", "devB"}, f"设备流不全: {names}"
    for s in streams:
        assert len(s["time_stamps"]) == 120
        assert len(s["clock_values"]) == 1, f"{s['info']['name'][0]} 时钟校正缺失"


def test_s2_6b_xdf_single_csv_clock_offset(tmp_path):
    """[规格 S2⑥] 真实 CSV 导 XDF：整份行 + 对时信息（pyxdf 回读）。"""
    import pyxdf

    csv_path = _write_csv(tmp_path / "g.csv", n=250, fs=250.0)
    out = tmp_path / "g.xdf"
    export_xdf_from_csv(csv_path, out, fs_eeg=250.0)
    streams, _ = pyxdf.load_xdf(str(out), verbose=False)
    eeg = next(s for s in streams if s["info"]["name"][0] == "Aidsleep_EEG_1")
    assert len(eeg["time_stamps"]) == 250
    assert eeg["clock_values"][0] > 1_000_000_000.0

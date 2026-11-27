import numpy as np
import pytest

import contract

_RAW_BASE = 1000    # fNIRS 源码值基线
_RAW_CH_STEP = 10   # 相邻通道间隔
_RAW_WL_STEP = 150  # 760/850 两波长间隔，拉开才好判别列错位
_RAW_DRIFT = 7      # 逐帧变化量，用来验时间轴是否对齐
_EEG_BASELINES = (0.0, 1000.0, 2000.0, 3000.0)
_PREC_STEP = 5e-4  # 高精度用例的逐点增量：远小于 16bit 步长，远大于 24bit 步长

# 夹具假坐标：仅让 probe 非空，不代表真实布局。真值 pending_s4_layout（甲方坐标表未冻结）
_FAKE_PROBE = {
    "source": [[float(i) * 10.0, 0.0, 0.0] for i in range(10)],
    "detector": [[float(i) * 10.0, 30.0, 0.0] for i in range(10)],
}
_REL_TOL = 1e-6


# ========================================== 数据构造与回读 ==========================================

def _raw(c, wl, i):
    return _RAW_BASE + c * _RAW_CH_STEP + wl * _RAW_WL_STEP + i % _RAW_DRIFT


def _source_fnirs(n=200):
    # 列序 c1-760, c1-850, c2-760…，与 CSV 列序一致；错位检测依赖此序
    # -> list[list[int]] 200×20，首行 [1000,1150,1010,1160,...]
    return [
        [_raw(c, wl, i) for c in range(10) for wl in range(2)]
        for i in range(n)
    ]


def _write_csv(path, n=200, fs=500.0):
    from exporters import CsvWriter

    # csv_header() -> ['timestamp_s','time_abs_ms','device_id','seq','battery_pct','eeg1_uv',...]
    # frame_to_row() -> [0.0,'',1,0,-1.0,0.0,1000.0,2000.0,...]
    w = CsvWriter(path, header=contract.csv_header())
    for i in range(n):
        t = i / fs
        fr = contract.Frame(
            device_id=1,
            seq=i,
            t_device_ms=int(t * 1000),
            t_host_s=t,
            eeg_uv=[float(i), float(i) + 1000.0, float(i) + 2000.0, float(i) + 3000.0],
            fnirs_raw=[[_raw(c, wl, i) for wl in range(2)] for c in range(10)],
        )
        w.write_row(contract.frame_to_row(fr))
    w.close()
    return path


def _step(h):
    # h -> {'label':'EEG1','dimension':'uV','sample_frequency':500.0,
    #       'physical_max':219.0,'physical_min':-219.0,'digital_max':32767,'digital_min':-32768,...}
    # 码位跨度按文件自报值算，不用实现常量，也就不用猜位数
    return (h["physical_max"] - h["physical_min"]) / (
        h["digital_max"] - h["digital_min"] + 1
    )


def _write_precise_csv(path, n=200, fs=500.0):
    # 高精度 EEG：每点递增 0.0005µV + 通道错开 0.02µV；16bit 装不下、24bit 才装得下
    from exporters import CsvWriter

    w = CsvWriter(path, header=contract.csv_header())
    for i in range(n):
        t = i / fs
        fr = contract.Frame(
            device_id=1,
            seq=i,
            t_device_ms=int(t * 1000),
            t_host_s=t,
            eeg_uv=[i * _PREC_STEP + ch * 0.02 for ch in range(4)],
            fnirs_raw=[[_raw(c, wl, i) for wl in range(2)] for c in range(10)],
        )
        w.write_row(contract.frame_to_row(fr))
    w.close()
    return path


def _eeg_roundtrip(artifacts, ext):
    # pyedflib 与 EDFbrowser 同用 EDFlib 内核，回读口径一致
    from pyedflib import highlevel

    from exporters import export_bdf, export_edf

    csv_path = _write_csv(artifacts / "in.csv")
    out = artifacts / f"out.{ext}"
    (export_edf if ext == "edf" else export_bdf)(csv_path, out)
    # read_edf() -> (sigs, hdrs, _)
    # sigs -> ndarray[4][200] float64, sigs[0][:5]=[0.0033,0.9992,1.9950,2.9975,3.9934]
    # hdrs -> list[dict]×4，每项见 _step(h)
    sigs, hdrs, _ = highlevel.read_edf(str(out))
    return sigs, hdrs


def _snirf_roundtrip(artifacts):
    from exporters import export_snirf

    csv_path = _write_csv(artifacts / "in.csv")
    snirf_path = artifacts / "out.snirf"
    export_snirf(csv_path, snirf_path, probe=_FAKE_PROBE)
    return snirf_path


def _load_snirf(artifacts):
    import snirf

    # loadSnirf().nirs -> Nirs[1]
    # nirs[0].data[0].dataTimeSeries[:] -> ndarray (200,20) float64
    nirs = snirf.loadSnirf(str(_snirf_roundtrip(artifacts))).nirs
    # 库把 nirs 标成 Nirs | _AbsentDatasetType（占位类），收窄后才能索引
    assert isinstance(nirs, snirf.Nirs), f"文件里没有 /nirs 组，实际是 {type(nirs).__name__}"
    return nirs[0]


# ========================================== 测试用例 ==========================================

@pytest.mark.blackbox
def test_export_eeg_series_matches_source(artifacts):
    # EV1-S2-01/02：EDF 与 BDF 都要装得下真数据，不做缩放、不串通道
    bad = []
    for ext in ("edf", "bdf"):
        sigs, hdrs = _eeg_roundtrip(artifacts, ext)
        for ch, baseline in enumerate(_EEG_BASELINES[: len(hdrs)]):
            head = [float(v) for v in sigs[ch][:5]]
            err = max(abs(v - (i + baseline)) for i, v in enumerate(head))
            step = _step(hdrs[ch])
            if err > step:
                bad.append(
                    f"{ext.upper()} 通道{ch + 1} 前 5 点最大偏差 {err:.3g}，超 1 个码位 {step:.3g}"
                )
            if max(sigs[ch]) == min(sigs[ch]):
                bad.append(f"{ext.upper()} 通道{ch + 1} 全程恒定，等于没采到信号")
    assert not bad, "EDF/BDF 数据问题：\n  " + "\n  ".join(bad)

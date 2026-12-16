"""存储导出：CSV + EDF + SNIRF + XDF，统一时间轴。"""
from __future__ import annotations
from typing import Optional, Union
from pathlib import Path
import csv, datetime

import contract  # 表头单一事实源: 不在本文件复制列定义(列数/列名改一处漏一处)
import config_loader  # 源探坐标单一事实源; 未冻结时不允许写全零占位
import core_events  # event_type 编码表的唯一出处; 标记名不在这里另写一份

_RUN_CFG = contract.load_run_config()
DEFAULT_FS_EEG = float(_RUN_CFG.get("eeg_rate_hz") or 1000.0)


#: 默认表头直接取契约层(S2 要求列 + 可选 OD/HbO/HbR), 不再另写一份。
CSV_HEADER = contract.csv_header(optional=True)

class CsvWriter:
    def __init__(self, path: Union[str, Path], header: Optional[list[str]] = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header = list(header) if header else list(CSV_HEADER)
        self.f = self.path.open("w", newline="", encoding="utf-8-sig")
        self.w = csv.writer(self.f)
        self.w.writerow(self.header)
    def write_row(self, row: list):
        if len(row) != len(self.header):
            raise ValueError(f"CSV 列数不一致: 行 {len(row)} 列, 表头 {len(self.header)} 列")
        self.w.writerow(row)
    def close(self):
        self.f.close()


def coefficients_sidecar_path(csv_path: Union[str, Path]) -> Path:
    """系数快照文件名：与 CSV 同名、加 .coefficients.json 后缀。"""
    p = Path(csv_path)
    return p.with_name(p.stem + ".coefficients.json")


def write_coefficients_sidecar(csv_path: Union[str, Path],
                               baseline_samples: Optional[int] = None,
                               baseline_i0=None) -> Path:
    """S2③：写系数快照，甲方可凭它 + CSV 原始码列独立复算。

    只写本次记录实际生效的值，全部取自单一事实源；不复制数值、不编系数：
      - 换算系数（暗电流/ε/DPF/L/滤波/数值下限）来自 derive.export_coefficients()；
      - 通道/波长来自 contract，采样率来自 config/run.json；
      - 基线窗口由调用方给实际帧数（界面按 fnirs_rate×2s 算），不从代码复制；
      - baseline_i0 是录制开始时**已经生效**的 20 路基线 I0（界面 _base_rows）。
        它通常在录制之前就建好了，CSV 里不含这段基线样本；不交付它，甲方
        光凭系数无法逐格复算 OD/Hb。未建基线时写 null，绝不拟合或编造。
    lux_per_lsb 未标定时写 null，并在 note 里写明光功率密度列为何留空——
    绝不把 display_placeholder 当成已标定的 mW/cm² per LSB 交付。
    """
    import json
    import math
    import derive  # 延迟导入，避免导出模块与算法模块的加载顺序耦合
    cfg = contract.load_run_config()
    p = coefficients_sidecar_path(csv_path)
    coeff = derive.export_coefficients()
    status = derive.optical_calibration_status()
    # 录制时刻已生效的基线 I0：真实计算值转 list，非有限点写 null（JSON 无 NaN）。
    # 基线未建时保持 None，不拟合、不用 CSV 前 N 帧冒充。
    i0 = None
    if baseline_i0 is not None:
        vals = [float(v) for v in list(baseline_i0)]
        i0 = [v if math.isfinite(v) else None for v in vals]
    doc = {
        "schema": "ev1.coefficients.v1",
        "purpose": "S2③ 甲方凭本文件系数 + 同名 CSV 的原始码列独立复算，需与 CSV 对得上",
        "csv_file": Path(csv_path).name,
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "layout": {
            "eeg_channels": int(contract.N_EEG),
            "fnirs_channels": int(contract.N_FNIRS),
            "fnirs_wavelengths_nm": [int(w) for w in contract.FNIRS_WLS],
            "eeg_rate_hz": float(cfg.get("eeg_rate_hz") or 0) or None,
            "fnirs_rate_hz": float(cfg.get("fnirs_rate_hz") or 0) or None,
        },
        "baseline_samples": int(baseline_samples) if baseline_samples else None,
        # 20 路 I0（760/850 交替，顺序同 fnirs*_raw）。录制前已建好，CSV 不含这段样本。
        "baseline_i0": i0,
        "baseline_i0_note": (
            "录制开始时已生效的 20 路基线 I0；甲方按 log10(I0/I) 复算时直接用它，"
            "不要用 CSV 前 baseline_samples 帧另建一份（那是录制之前的数据）。"
            "null 表示当时基线未建，该次记录的 od/hbo/hbr 列不可逐格复算。"
            if i0 is not None else
            "本次录制开始时基线尚未建立，故无 I0 可交付；od/hbo/hbr 列为空或不可逐格复算。"
        ),
        "coefficients": coeff,
        "column_semantics": {
            "fnirs*c_760_raw / fnirs*c_850_raw": "下位机原始 ADC 码值（未换算），甲方复算起点",
            "fnirs*c_*_intensity": (
                "E=(Raw-Dark)*k，单位 mW/cm²；逐槽/逐波位 k 见 coefficients.optical.per_channel"
                if status["calibrated"] and status.get("power_density_unit") == "mW/cm^2"
                else "未标定时为空；原始 ADC 码见 *_raw，dark 与 k 不可用于冒充绝对光功率密度"),
            "fnirs*c_*_od": "ΔOD = log10(I0/I)，I0 取本文件 baseline_i0；已过因果中值+滑动平均（文档 §3.3/§3.4）",
            "hbo_* / hbr_*": "ΔHbO/ΔHbR，µM，MBLL 解出 mM 后 ×1000（文档 §3.6）",
            "eeg*_uv": "EEG 电压 µV（24bit 补码 × 增益换算）",
        },
        "calibration_note": (
            "逐通道光功率密度系数未由甲方确认；CSV intensity 列留空，不能把 ADC 码当作 mW/cm²。"
            if not status["calibrated"] else
            ("已确认逐通道 k：intensity = (raw-dark)*k，单位 mW/cm²。"
             if status.get("power_density_unit") == "mW/cm^2" else
             "已确认旧标量系数；请核对其单位，逐通道表优先时以 per_channel.k 为准。")
        ),
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def _read_csv_rows(csv_path: Union[str, Path]):
    """CSV -> (列字典, 空值标记字典)。

    空串在 cols 里仍是 0.0（兼容既有 EEG/raw 导出），但在 blanks 里记为 True。
    S2 新增的 ΔOD/ΔHbO/ΔHbR 属于"算出来才有"的结果，不能拿这个 0.0 冒充实测值。
    """
    import csv as _csv

    cols: dict[str, list[float]] = {}
    blanks: dict[str, list[bool]] = {}
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in _csv.DictReader(f):
            for k, v in row.items():
                empty = v in ("", None)
                cols.setdefault(k, []).append(0.0 if empty else float(v))
                blanks.setdefault(k, []).append(empty)
    return cols, blanks


def _read_csv_columns(csv_path: Union[str, Path]) -> dict[str, list[float]]:
    """CSV -> 列字典。空串(未标定/未对时)记为 0.0, 只用于数值导出。"""
    cols, _ = _read_csv_rows(csv_path)
    return cols


def _cols_nan(cols: dict, blanks: dict, names=None) -> dict:
    """把空串位置还原为 NaN, 供通用格式导出使用。

    `_read_csv_rows` 为兼容历史 EEG/raw 导出把空串记成 0.0, 但 0 是合法测量值:
    设备停发后按墙钟补出的占位行若以 0 落进 EDF/XDF, 查看器会画成一条"实测 0 µV"
    的平线, 与"无数据"完全无法区分。所有通用格式必须用这份 NaN 版本。
    """
    out: dict = {}
    for name in cols if names is None else names:
        if name not in cols:
            continue
        vals = cols[name]
        marks = blanks.get(name, [])
        if any(marks):
            nan = float("nan")
            out[name] = [nan if empty else v for v, empty in zip(vals, marks)]
        else:
            out[name] = vals
    return out


def pad_csv_to_wall(csv_path: Union[str, Path], target_t: float, fs: float,
                    header: Optional[list] = None, device_id: int = 1, *,
                    last_timestamp_s: Optional[float] = None,
                    row_count: Optional[int] = None) -> tuple:
    """把 CSV 尾部补空值行, 使 timestamp_s 跨度覆盖 [开始, 停止] 整段墙钟时间。

    背景: 记录按"收到一帧写一行"工作。设备停发(充电锁/链路断)后到用户点停止
    之间的时间原本不进文件, EDF 打开只有前一段。补的行**不带任何测量值**:
    EEG/fNIRS/OD/HbO/HbR 全留空, seq=-1 标记为占位, battery_pct=-1 表示未上报。
    绝不写 0 —— 0 是合法码值, 下游会当成真实采样。

    返回 ``(补行数, 补后总行数)``。fs 用记录时的实测采样率, 保持导出后的时间轴
    与真实采样段同一口径, 不引入第二种节奏。
    """
    # 录制端已经知道末行和行数，结束记录时不用在界面线程重新解析整份 CSV。
    if last_timestamp_s is None or row_count is None:
        cols, _ = _read_csv_rows(csv_path)
        t = cols.get("timestamp_s") or []
        row_count = len(t)
        last_timestamp_s = t[-1] if t else None
    if not row_count or last_timestamp_s is None:
        return 0, 0
    last_t = float(last_timestamp_s)
    fs = float(fs) if fs and float(fs) > 0 else DEFAULT_FS_EEG
    n = max(0, int(round((float(target_t) - last_t) * fs)))
    if n <= 0:
        return 0, row_count

    hdr = list(header) if header else list(CSV_HEADER)
    optional = any(c.endswith("_od") or c.startswith("hbo_") or c.startswith("hbr_")
                   for c in hdr)
    extra = any(c in contract.EXTRA_COLUMNS for c in hdr)
    nan = float("nan")
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for i in range(1, n + 1):
            tt = last_t + i / fs
            fr = contract.Frame(
                device_id=int(device_id), seq=-1,
                t_device_ms=int(round(tt * 1000.0)), t_host_s=tt,
                eeg_uv=[], fnirs_raw=[[nan, nan] for _ in range(contract.N_FNIRS)],
                battery_pct=-1.0,
            )
            row = contract.frame_to_row(fr, optional=optional, extra=extra)
            if len(row) != len(hdr):
                raise ValueError(
                    f"补占位行列数不一致: 行{len(row)}列, 表头{len(hdr)}列")
            w.writerow(row)
    return n, row_count + n


#: S2 截图(2026-12-02)要求通用格式也保存 ΔOD/ΔHbO/ΔHbR。
#: 列定义只从契约层取，不在此复制列名/列数（单一事实源）。
def _processed_column_specs() -> list[tuple[str, str, int]]:
    """返回 [(CSV列名, SNIRF dataTypeLabel, 源探通道号), ...]，顺序固定。"""
    #: 列名只从契约层取，不在本文件复制一份（单一事实源）。
    header = contract.csv_header(optional=True)
    wl_n = len(contract.FNIRS_WLS)
    specs: list[tuple[str, str, int]] = []
    for i, name in enumerate(c for c in header if c.endswith("_od")):
        specs.append((name, "dOD", (i // wl_n) + 1))
    for label, prefix in (("HbO", "hbo_"), ("HbR", "hbr_")):
        for i, name in enumerate(c for c in header if c.startswith(prefix)):
            specs.append((name, label, i + 1))
    return specs


def _usable_processed(cols: dict, blanks: dict, where: str, quiet: bool = False):
    """只返回全段有值的结果列；有空值就跳过并打印，绝不写 0 冒充实测。"""
    usable = []
    for name, label, ch in _processed_column_specs():
        if name not in cols:
            continue
        if not cols[name]:
            continue
        n_blank = blanks.get(name, []).count(True)
        if n_blank:
            if not quiet:
                print(f"[{where}] {name} 有 {n_blank} 个空值，未写入通用格式（不写 0 冒充实测）")
            continue
        usable.append((name, label, ch))
    return usable


def _channel_label(name: str, label: str, ch: int) -> str:
    """EDF/XDF 的通道名：ΔOD 带波长，跳过某列时也不会和后一列撞名。"""
    if label == "dOD":
        return f"dOD_{name.split('_')[1]}_ch{ch}"   # fnirs{c}_{w}_od -> w
    return f"{label}_ch{ch}"


def processed_columns_summary(csv_path: Union[str, Path], *, csv_data=None) -> dict[str, int]:
    """给界面显示用：CSV 里能进通用格式的 dOD/HbO/HbR 各几路。"""
    cols, blanks = csv_data if csv_data is not None else _read_csv_rows(csv_path)
    counts = {"dOD": 0, "HbO": 0, "HbR": 0}
    for name, label, ch in _usable_processed(cols, blanks, "S2", quiet=True):
        counts[label] = counts.get(label, 0) + 1
    return counts


def _fs_from_time(cols: dict, fs_eeg: Optional[float] = None) -> float:
    """从 timestamp_s 反推采样率：用**总跨度**，绝不用相邻间隔中位数。

    台账 M1/P13 的实测：40 ms 定时器每拍批量取 8~20 帧，写盘时刻几乎相同，
    批内相邻间隔 ≈ 单帧处理耗时(1 ms)，批间才有 40 ms；中位数被批内值主导，
    500 fps 的记录算出 996~2237 Hz，EDF 时间轴被压缩 2~4.5 倍。
    跨度法 (n-1)/(t末-t首) 对批内台阶免疫，只认整段记录的平均节奏。

    非单调时间戳（对时跳变/回放乱序）不猜采样率，返回 0 让调用方用显式 fs 兜底。
    """
    t = cols.get("timestamp_s") or []
    if len(t) < 3:
        return 0.0
    if any(b < a for a, b in zip(t, t[1:])):
        return 0.0
    gaps = [b - a for a, b in zip(t, t[1:])]
    span = float(t[-1]) - float(t[0])
    if span <= 0:
        return 0.0
    fs = (len(t) - 1) / span
    # 超过半数相邻时间戳相同 = 批量写盘。跨度法在"均匀分批"时仍可用，
    # 在乱速回放时会算出几千 Hz；用调用方实测帧率做合理性闸门。
    if sum(1 for g in gaps if g == 0) > len(gaps) / 2:
        if fs_eeg and 0.5 <= fs / float(fs_eeg) <= 2.0:
            return round(fs, 3)
        return 0.0
    return round(fs, 3)


def _time_from_cols(cols: dict, fs: float):
    """SNIRF/XDF 的时间向量。正常用记录时间戳；旧记录的"台阶"用等间隔重建。

    台阶判据：相邻间隔最大值 > 4×中位数。批量写盘的记录里批内 1 ms、批间 40 ms，
    比值 40，一眼就能识别；真实丢包只跳过个别间隔，不会整段呈两种节奏。
    """
    import numpy as np

    t = np.asarray(cols.get("timestamp_s") or [], dtype=np.float64)
    if t.size == 0:
        return t
    if fs <= 0 or t.size < 3:
        return t - t[0]
    dt = np.diff(t)
    pos = dt[dt > 0]
    duplicated = float((dt == 0).sum()) / max(1, dt.size) > 0.5
    stepped = bool(pos.size) and float(np.max(pos)) > 4.0 * float(np.median(pos))
    if duplicated or stepped:
        print(f"[时间轴] 时间戳含批量写盘台阶/重复值，SNIRF/XDF 改用等间隔 {fs:g} Hz")
        return np.arange(t.size, dtype=np.float64) / fs
    return t - t[0]


def _optical_frame_slice(data, t, fs: float, tag: str = "fNIRS"):
    """把 (通道, 采样) 的光学数据按非空行抽成光学帧，返回 (数据, 时间轴, 采样率)。

    CSV 一行 = 1 ms（EEG 1000 Hz），而 fNIRS 每 10 行才落一个真值。整表按 1000 Hz
    写进 SNIRF/XDF，下游会读到"1000 Hz + 约 90% NaN"（实测 2234 点含 42162 个
    NaN），低通滤波与 MBLL 全按错采样率算。EEG 流不经此函数，CSV 一个字节不改。

    抽不出光学帧（数据本来稀疏程度不对）时原样返回，绝不擅自改变采样率。
    """
    import numpy as np

    arr = np.asarray(data, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0 or t.size != arr.shape[1]:
        return arr, t, float(fs)
    live = np.any(~np.isnan(arr), axis=0)
    n_live = int(live.sum())
    if not (2 <= n_live < arr.shape[1]):
        return arr, t, float(fs)
    t_live = t[live]
    dt = float(np.median(np.diff(t_live)))
    fs_live = 1.0 / dt if dt > 0 else float(fs) * n_live / arr.shape[1]
    print(f"[XDF] {tag} 只写光学帧: {n_live}/{arr.shape[1]} 行 "
          f"(CSV 每行 1 ms，fNIRS 实测 {fs_live:.2f} Hz)")
    return arr[:, live], t_live, fs_live


def _safe_peak(s) -> float:
    """量程峰值：忽略 NaN 占位点；整列无数据时返回 0，避免 NaN 污染量程。"""
    import numpy as np
    a = np.asarray(s, dtype=float)
    if a.size == 0:
        return 0.0
    finite = np.abs(a[np.isfinite(a)])
    return float(finite.max()) if finite.size else 0.0


def _eeg_signals(cols: dict, fs_eeg: Optional[float]):
    """CSV -> (contract.N_EEG 路信号, 采样率, 信号头)。EDF/BDF 共用。"""
    import math

    import numpy as np
    from pyedflib import highlevel

    eeg_cols = contract.eeg_column_names()
    missing = [c for c in eeg_cols if c not in cols]
    if missing:
        raise KeyError(f"CSV 缺少 EEG 列: {missing}")
    sigs = [np.asarray(cols[c], dtype=float) for c in eeg_cols]
    if not sigs[0].size:
        raise ValueError("CSV 里没有数据行")

    fs = _fs_from_time(cols, fs_eeg)
    if fs <= 0:
        fs = float(fs_eeg or DEFAULT_FS_EEG)
    elif fs_eeg and abs(fs - fs_eeg) / fs > 0.05:
        print(f"[EDF/BDF] 采样率按时间戳跨度取 {fs} Hz, 调用方传的是 {fs_eeg} Hz; 以时间戳为准")

    chs = []
    for i, s in enumerate(sigs):
        peak = _safe_peak(s)
        # 留 10% 余量, 下限 ±100 µV; 这样 16bit 量化在 ±100µV 时约 0.003 µV/LSB
        lim = max(100.0, math.ceil(peak * 1.1))
        chs.append(highlevel.make_signal_header(
            f"EEG{i+1}", dimension="uV", sample_frequency=fs,
            physical_min=-lim, physical_max=lim,
            digital_min=-32768, digital_max=32767,
        ))
    return sigs, fs, chs


def _fnirs_edf_signals(cols: dict, blanks: dict, fs: float, where: str):
    """S2 截图(2026-12-02)：ΔOD/ΔHbO/ΔHbR 也要进通用格式，不只留在 CSV。

    EEG 仍排在前 4 路，保持既有第三方配置可用；fNIRS 结果列附在后面。
    列全空或含空值时不写该通道（不写 0 冒充实测），并打印跳过原因。
    """
    import math

    import numpy as np
    from pyedflib import highlevel

    sigs = []
    chs = []
    for name, label, ch in _usable_processed(cols, blanks, where):
        s = np.asarray(cols[name], dtype=float)
        peak = _safe_peak(s)
        lim = max(1e-3, math.ceil(peak * 1.1 * 1000) / 1000.0)
        unit = "a.u." if label == "dOD" else "uM"
        chs.append(highlevel.make_signal_header(
            _channel_label(name, label, ch), dimension=unit, sample_frequency=fs,
            physical_min=-lim, physical_max=lim,
            digital_min=-32768, digital_max=32767,
        ))
        sigs.append(s)
    return sigs, chs


def _write_edf_family(csv_path, out_path, fs_eeg, file_type: int, *, csv_data=None):
    """EDF/BDF 共用的低层写出：显式控制 record 长度，避免尾部补点。

    pyedflib 默认 1 s/record，300 点 @200Hz 会被补成 400 点，
    第三方工具里时长多出 0.5 s。按 gcd(n, fs) 定每 record 样本数即可整除。
    """
    import math

    import pyedflib
    from pyedflib import highlevel

    cols, blanks = csv_data if csv_data is not None else _read_csv_rows(csv_path)
    eeg_cols = contract.eeg_column_names()
    n_blank = sum(1 for c in eeg_cols
                  for b in blanks.get(c, []) if b)
    sigs, fs, chs = _eeg_signals(
        _cols_nan(cols, blanks, [*eeg_cols, "timestamp_s"]), fs_eeg)
    extra_sigs, extra_chs = _fnirs_edf_signals(
        cols, blanks, fs, "EDF/BDF" if file_type == pyedflib.FILETYPE_EDF else "BDF")
    sigs = sigs + extra_sigs
    chs = chs + extra_chs
    n = len(sigs[0])
    spr = math.gcd(n, max(1, round(fs)))
    # pyedflib 硬限制: record 时长必须在 0.001~60 s。实测 fs 常带小数(如 1000.05),
    # 当 gcd(n, round(fs))==1 时 spr/fs=0.00099995 会被判越界, 整份 EDF/BDF 导不出
    # (真实案例: 2026-12-11 18:48 的 18533 点 @≈1000.05 Hz)。此时退化为 1 s/record,
    # 尾部补 NaN 到整数个 record。补点不是实测, stdout 写出点数; CSV 一个字节不改。
    pad = 0
    if spr / fs < 0.001:
        spr = max(1, round(fs))
        pad = (-n) % spr
        if pad:
            import numpy as np
            sigs = [np.concatenate([np.asarray(s, dtype=float), np.full(pad, np.nan)])
                    for s in sigs]
            print(f"[EDF/BDF] record 下限保护: 尾部补 {pad} 点(≈{pad / fs:.3f} s)到整数个 "
                  f"record({spr} 点/条)，补点为 NaN 非实测; CSV 未改动")
    if n_blank:
        # EDF/BDF 没有 NaN 通道值: pyedflib 把 NaN 写成 physical_min, 查看器里
        # 是一条贴底平线。pyedflib 0.1.42 的普通 EDF/BDF 不保留自由文本头字段
        # (只有 EDF+ 保留), 所以不在这里假装写了标注 —— 占位事实由 CSV 的
        # seq=-1 和界面日志承载, 对照 CSV 就能确认哪一段是非实测。
        print(f"[EDF/BDF] 含 {n_blank} 点无数据占位段(贴底平线, 非实测 0 uV); "
              f"CSV 中以 seq=-1 标记")
    header = highlevel.make_header(patientname="aidsleep")
    with pyedflib.EdfWriter(str(out_path), n_channels=len(sigs),
                            file_type=file_type) as w:
        w.setDatarecordDuration(float(spr) / fs)
        w.setSignalHeaders(chs)
        w.setHeader(header)
        w.writeSamples(sigs)
    return out_path


def export_edf(csv_path: Union[str, Path], out_path: Union[str, Path],
               fs_eeg: Optional[float] = None, *, csv_data=None):
    """CSV -> EDF，第三方可用 EDFbrowser / MNE 打开验证。"""
    import pyedflib
    return _write_edf_family(csv_path, out_path, fs_eeg, pyedflib.FILETYPE_EDF,
                             csv_data=csv_data)


def export_bdf(csv_path: Union[str, Path], out_path: Union[str, Path],
               fs_eeg: Optional[float] = None, *, csv_data=None):
    """CSV -> BDF（24-bit EEG 欧洲数据格式），合同 S2 ②要求 EDF/BDF 两种格式。

    必须手写 EdfWriter 而不是 highlevel.write_edf(file_type=BDF)：
    pyedflib 默认 1 s 一个 data record，300 点 @200Hz 会被补成 400 点，
    Homer/EDFbrowser 读到的时长比真实记录多 0.5 s。这里按样本数选 record 长度，
    使 记录数 × 每记录样本数 == 真实样本数，一点不多一点不少。
    """
    import pyedflib

    return _write_edf_family(csv_path, out_path, fs_eeg, pyedflib.FILETYPE_BDF,
                             csv_data=csv_data)

_FNIRS_SUFFIXES = ("_intensity", "_raw", "")


def _resolve_fnirs_columns(cols: dict, blanks: Optional[dict] = None) -> list[str]:
    """定位 20 列 fNIRS 数据。优先"光强"列, 退回"原始码值"列。

    兼容三套命名: 契约命名 fnirs1_760_intensity / fnirs1_760_raw, 以及历史命名 fnirs1_760。

    blanks 传入时跳过**整组全空**的候选。真机未标定记录里 intensity 20 列全空、
    raw 20 列有真值; 不跳过就会把一条全 NaN 的流写进 XDF, pyxdf 显示"全部通道
    均为 NaN"，现场会误以为没有 fNIRS 数据。导出端应记录所选数据来源。
    """
    for suffix in _FNIRS_SUFFIXES:
        cand = contract.fnirs_column_names(suffix)
        if not all(k in cols for k in cand):
            continue
        if blanks is not None and all(cols[k] and all(blanks.get(k, [])) for k in cand):
            continue                       # 整组全空 -> 退回下一个候选
        return cand
    for suffix in _FNIRS_SUFFIXES:          # 全空也返回一组, 保持流名稳定
        cand = contract.fnirs_column_names(suffix)
        if all(k in cols for k in cand):
            return cand
    raise KeyError(
        "CSV 里找不到 20 列 fNIRS 数据; 期望 fnirs1_760_intensity / fnirs1_760_raw / fnirs1_760 之一"
    )


def export_snirf(csv_path: Union[str, Path], out_path: Union[str, Path],
                 subject_id: str = "aidsleep", probe: Optional[dict] = None,
                 fs_eeg: Optional[float] = None,
                 allow_unverified_probe: bool = False, *, csv_data=None):
    """CSV -> SNIRF 1.0 (HDF5), 可用 Homer3 打开验证。需 h5py。

    结构对照 SNIRF 1.0 规范(https://fnirs.github.io/snirf/):
      根组必须叫 nirs —— 规范原文 "a single root-level group named /nirs",
        写成 nirs1 时 Homer3 / MNE 都找不到, 直接报 object 'nirs' doesn't exist;
      多组数据用 nirs/data1, nirs/data2 区分, 而不是 nirs1/nirs2。
      nirs/metaDataTags/{SubjectID,MeasurementDate,MeasurementTime,
                          LengthUnit,TimeUnit,FrequencyUnit}   均必填
      nirs/data1/dataTimeSeries   形状 (time, 通道)
      nirs/data1/time             从 0 起算(相对文件原点)
      nirs/data1/measurementList{k}/{sourceIndex,detectorIndex,
                                     wavelengthIndex,dataType,dataTypeIndex}
      nirs/probe/{wavelengths,sourcePos3D,detectorPos3D}

    两处易错点:
      - measurementList{k} 必须直接挂在 data1 下, 不要多套一层容器组;
      - dataType=1 表示 CW 原始幅度; dataTypeLabel 只在 dataType=99999(processed) 时才填,
        写 dataType=1 + dataTypeLabel="dOD" 会被 Homer3 当成光密度解释。
    """
    import datetime

    import h5py
    import numpy as np

    cols, blanks = csv_data if csv_data is not None else _read_csv_rows(csv_path)

    names = _resolve_fnirs_columns(cols, blanks)
    nan_cols = _cols_nan(cols, blanks, names)
    data = np.array([nan_cols[c] for c in names], dtype=np.float64).T   # (time, 20)
    # 规范: time 相对原点。旧记录的时间戳是"写盘时刻"，批量写盘时呈台阶，
    # 直接 t-t[0] 会让 Homer3 读到一串几乎重复的采样点；这里统一走台阶检测。
    t = _time_from_cols(cols, _fs_from_time(cols, fs_eeg))

    # 只保留光学帧：CSV 一行 = 1 ms（EEG 1000 Hz），fNIRS 每 10 行才有一个真值。
    # 整表写入会被 Homer3/MNE 读成 1000 Hz + 90% NaN（实测 5444×20，NaN 90.6%），
    # 下游低通/MBLL/HRF 全按错采样率算。这里按 fNIRS 数据的非空行定位光学帧，
    # 时间轴同步抽取，采样率回到真实的 ~100 Hz；CSV 本身一个字节不改。
    live = np.any(np.isfinite(data), axis=1)
    n_live = int(live.sum())
    if n_live < 2:
        raise ValueError("CSV 中至少需要两行有效的 fNIRS 数据才能导出 SNIRF")
    if 2 <= n_live < len(data):
        if t.size != live.size:
            raise ValueError(f"时间轴长度 {t.size} 与数据行数 {live.size} 不一致，不能导出 SNIRF")
        data = data[live]
        t = t[live] - t[live][0]
        print(f"[SNIRF] 只写光学帧: {n_live}/{live.size} 行 "
              f"(CSV 每行 1 ms，fNIRS 实测约 100 Hz)，时间轴同步抽取")

    wl = np.asarray(contract.FNIRS_WLS, dtype=float)
    now = datetime.datetime.now()

    # S4 坐标未冻结时禁止写全零矩阵冒充真实布局。要导出就必须显式给
    # probe={"source":..., "detector":...}，或填写 ev1/config/probe_coordinates.json。
    # allow_unverified_probe=True 时不拒绝，但坐标必须是填过的（_coords 会挡全零），
    # 且几何状态会写进 metaDataTags —— 导出可用 ≠ S4 验收通过。
    if probe is None:
        probe = config_loader.probe_from_config(
            allow_unverified=bool(allow_unverified_probe))
    if not probe:
        raise ValueError(
            "S4 源探坐标未冻结：请填写 ev1/config/probe_coordinates.json，"
            "把 confirmed 改为 true 并填好 4 光源 + 4 探测器坐标；不再写全零占位。"
            "（若只是先验证 SNIRF 结构，把该文件的 allow_unverified_export 设为 true）"
        )
    src_pos = np.asarray(probe["source"], dtype=np.float64)
    det_pos = np.asarray(probe["detector"], dtype=np.float64)
    if src_pos.size == 0 or det_pos.size == 0 or not np.any(src_pos) or not np.any(det_pos):
        raise ValueError("源探坐标为空或全零，不能作为 S4 真实布局导出")
    # 通道配对：甲方 Figure S3 的 4 LED × 4 PD 拓扑。没有配对表时按旧口径
    # (1 光源 × 10 探测器顺序配对)，保持既有配置与测试兼容。
    ch_map = probe.get("channel_map")
    if ch_map is None:
        if len(src_pos) != 1 or len(det_pos) != 10:
            raise ValueError("无 channelMap 时必须 1 光源 + 10 探测器")
        ch_map = [(1, d) for d in range(1, 11)]
    if len(ch_map) != contract.N_FNIRS:
        raise ValueError(f"channelMap 必须 {contract.N_FNIRS} 项，实际 {len(ch_map)}")
    for s, d in ch_map:
        if not (1 <= s <= len(src_pos)) or not (1 <= d <= len(det_pos)):
            raise ValueError(f"channelMap 项 [{s},{d}] 越界：源 1..{len(src_pos)} 探 1..{len(det_pos)}")

    with h5py.File(str(out_path), "w") as f:
        f.attrs["formatVersion"] = "1.0"
        nirs = f.create_group("nirs")   # 规范: 根组必须是 nirs

        tags = nirs.create_group("metaDataTags")
        tags.create_dataset("SubjectID", data=subject_id)
        tags.create_dataset("MeasurementDate", data=now.strftime("%Y-%m-%d"))
        tags.create_dataset("MeasurementTime", data=now.strftime("%H:%M:%S"))
        tags.create_dataset("LengthUnit", data="mm")
        tags.create_dataset("TimeUnit", data="s")
        tags.create_dataset("FrequencyUnit", data="Hz")
        if names[0].endswith("_raw"):
            tags.create_dataset("OpticalDataSource", data="Raw ADC codes (uncalibrated)")
            tags.create_dataset("OpticalDataUnit", data="ADC code")
        # 几何来源：坐标不是甲方冻结值时，必须写进文件，不能让它看起来像正式布局。
        geom = str(probe.get("geometry_status") or "")
        if geom and geom != "confirmed":
            tags.create_dataset("ProbeGeometryStatus", data=geom)
            tags.create_dataset(
                "ProbeGeometryNote",
                data=("NOT for acceptance: source/detector positions are not "
                      "partner-frozen 3D coordinates. " + geom))

        d = nirs.create_group("data1")
        d.create_dataset("dataTimeSeries", data=data)
        d.create_dataset("time", data=t)
        for k in range(data.shape[1]):
            # 每通道两列(760/850)，共用同一对源探；索引按 channelMap 写真实值。
            s_idx, d_idx = ch_map[k // 2]
            g = d.create_group(f"measurementList{k + 1}")
            g.create_dataset("sourceIndex", data=np.int32(s_idx))
            g.create_dataset("detectorIndex", data=np.int32(d_idx))
            g.create_dataset("wavelengthIndex", data=np.int32((k % 2) + 1))
            g.create_dataset("dataType", data=np.int32(1))           # 1 = CW 原始幅度
            g.create_dataset("dataTypeIndex", data=np.int32(1))      # 规范必填

        # S2 截图(2026-12-02)：processed 的 ΔOD/ΔHbO/ΔHbR 也要进通用格式。
        # SNIRF 1.0 规定 dataType=99999 时 dataTypeLabel 必填，且
        # sourceIndex/detectorIndex/wavelengthIndex 仍是 required（无例外）。
        # processed 结果没有波长语义，wavelengthIndex 固定写 1，仅满足结构要求，
        # 不代表该浓度值属于 760 nm。
        usable = _usable_processed(cols, blanks, "SNIRF")
        if usable:
            d2 = nirs.create_group("data2")
            processed = np.array([cols[n] for n, _, _ in usable], dtype=np.float64).T
            d2.create_dataset("dataTimeSeries",
                              data=processed[live])
            d2.create_dataset("time", data=t)
            d2.create_dataset("name", data="S2 derived: dOD / HbO / HbR from recorded CSV")
            seen = {}
            for k, (name, label, ch) in enumerate(usable, start=1):
                idx = seen.get(label, 0) + 1
                seen[label] = idx
                g = d2.create_group(f"measurementList{k}")
                slot, wave = divmod(ch - 1, len(wl)) if label == "dOD" else (ch - 1, 0)
                s_idx, d_idx = ch_map[slot]
                g.create_dataset("sourceIndex", data=np.int32(s_idx))
                g.create_dataset("detectorIndex", data=np.int32(d_idx))
                g.create_dataset("wavelengthIndex", data=np.int32(wave + 1))
                g.create_dataset("dataType", data=np.int32(99999))
                g.create_dataset("dataTypeIndex", data=np.int32(idx))
                g.create_dataset("dataTypeLabel", data=label)

        pr = nirs.create_group("probe")
        pr.create_dataset("wavelengths", data=wl)
        pr.create_dataset("sourcePos3D", data=src_pos)
        pr.create_dataset("detectorPos3D", data=det_pos)
    return out_path

# ---- 最小纯Python XDF写出器 (XDF 1.x, pyxdf/MoBI可读) ----
#: 标记流名。导出、验收脚本、文档都引用这一个名字。
MARKER_STREAM_NAME = "Aidsleep_Markers_1"


def export_xdf(sessions: dict, out_path: Union[str, Path],
               clock_offsets: Optional[dict] = None,
               markers: Optional[list] = None):
    """多设备联合 -> XDF。sessions={name:(data[ch,time], fs, stype?, t0?)}。

    clock_offsets={name:[(t, off)..]}：LSL 时钟校正信息，**没有真实来源就不传**，
    writer 不再替你写一条假的 0 偏移（那会让下游误以为已经对时）。
    markers=[(t, "SOFT")..]：来自 CSV 的真实事件，无事件就不传。
    """
    from xdf_writer import write_xdf
    norm = {}
    for name, val in sessions.items():
        item = (val[0], float(val[1]), val[2] if len(val) > 2 else "EEG")
        if len(val) > 3:
            item += (float(val[3]),)          # 真实起始时间戳（秒）
        if len(val) > 4:
            item += (val[4],)                 # 逐样本真实时间戳（无则 None）
        if len(val) > 5:
            item += (val[5],)                 # 通道标签（无则 ch1..chN）
        norm[name] = item
    return write_xdf(out_path, norm, clock_offsets=clock_offsets, markers=markers,
                     marker_name=MARKER_STREAM_NAME,
                     marker_labels=core_events.EV_LABELS)


def _events_from_cols(cols: dict, t) -> list:
    """CSV 的 event_type/event_ts -> [(t_row, 标签), ...]。

    时间取**该行自己的时刻**：事件是设备在那一帧里回的 event_type，行时刻就是
    事件被采到的时刻。event_ts 是设备上电毫秒，与 timestamp_s 不同源，
    这里不拿它当时间轴（那会把事件挪到另一个时基上）。
    同一事件若被固件连续若干帧锁存，这里就会连着写几条——按文件原样转录，
    不做推测性去重；要确认锁存行为看下位机文档，不在导出层猜。
    """
    ev = cols.get("event_type") or []
    if not ev:
        return []
    try:
        n = len(t)
    except TypeError:
        return []
    if n != len(ev):
        # 时间轴与行数对不上时宁可丢掉标记也不能标错位置，但要留痕。
        print(f"[XDF] 事件列 {len(ev)} 行与时间轴 {n} 行不一致，本次未写 Markers 流")
        return []
    out = []
    for i, code in enumerate(ev):
        c = int(round(float(code)))
        if c != 0:
            out.append((float(t[i]), core_events.ev_label(c)))
    return out


def export_xdf_from_csv(csv_path: Union[str, Path], out_path: Union[str, Path],
                        fs_eeg: Optional[float] = None, *, csv_data=None):
    """把**已记录的那份 CSV** 导成 XDF（而不是界面缓冲区里的最后 2000 点）。

    时钟校正：CSV 的 time_abs_ms 是设备对时后的 Unix ms；用它减去同行的
    timestamp_s（记录内相对秒）得到这台设备的时钟偏移，写进 XDF tag=4。
    未对时（time_abs_ms 全空）就不写 tag=4，明确表示"无校正信息"。
    事件标记：CSV 的 event_type 非 0 行原样转成一条 Markers 流（tag/字符串样本），
    时间取该行自己的时刻；没有事件就不写这条流。
    多设备联合记录需由调用方把各设备的 CSV 分别导出后合并，本函数不伪造多设备流。
    """
    import statistics

    import numpy as np

    cols, blanks = csv_data if csv_data is not None else _read_csv_rows(csv_path)
    fs = _fs_from_time(cols, fs_eeg)
    if fs <= 0:
        fs = float(fs_eeg or DEFAULT_FS_EEG)
    t = _time_from_cols(cols, fs)
    eeg_cols = contract.eeg_column_names()
    intensity_cols = _resolve_fnirs_columns(cols, blanks)
    nan_cols = _cols_nan(cols, blanks, [*eeg_cols, *intensity_cols])
    eeg = np.asarray([nan_cols[c] for c in eeg_cols if c in nan_cols], dtype=np.float64)
    if eeg.size == 0:
        raise ValueError("CSV 里没有 EEG 列，无法导出 XDF")
    streams = {"Aidsleep_EEG_1": (eeg, fs, "EEG", float(t[0]) if t.size else 0.0)}
    fn = np.asarray([nan_cols[c] for c in intensity_cols], dtype=np.float64)
    if fn.size:
        # 通道标签写明来源: 未标定记录实际写的是 raw 码值, 不是光功率密度,
        # 下游不能把这条流当 intensity 做定量反演。
        src = "intensity" if intensity_cols[0].endswith("_intensity") else "raw"
        wl = list(contract.FNIRS_WLS)
        ch_labels = [f"{src}_{wl[i % len(wl)]}_ch{i // len(wl) + 1}"
                     for i in range(len(intensity_cols))]
        # 只写光学帧并给出真实采样率(约 100 Hz)。整表按 EEG 的 1000 Hz 写会让
        # 下游读到"1000 Hz + 90% NaN"(实测 2234 点含 42162 个 NaN)，滤波与 MBLL
        # 全按错采样率算 —— 文件能打开、看起来正常，比导不出来更难查。
        fn_live, t_fn, fs_fn = _optical_frame_slice(fn, t, fs)
        streams["Aidsleep_fNIRS_1"] = (fn_live, fs_fn, "fNIRS",
                                       float(t_fn[0]) if t_fn.size else 0.0,
                                       None, ch_labels)
    # S2 截图(2026-12-02)：ΔOD/ΔHbO/ΔHbR 也要进通用格式，单独一条 stream，
    # 通道标签写清来源，避免下游把原始光强和浓度混为一谈。
    usable = _usable_processed(cols, blanks, "XDF")
    if usable:
        derived = np.asarray([cols[n] for n, _, _ in usable], dtype=np.float64)
        labels = [_channel_label(name, label, ch) for name, label, ch in usable]
        d_live, t_d, fs_d = _optical_frame_slice(derived, t, fs, "结果列")
        streams["Aidsleep_fnirs_derived_1"] = (
            d_live, fs_d, "fNIRS", float(t_d[0]) if t_d.size else 0.0, None, labels)
    abs_ms = [v for v in cols.get("time_abs_ms", []) if v > 0]
    offsets = None
    if abs_ms and t.size == len(cols.get("time_abs_ms", [])):
        diff = [a / 1000.0 - float(s) for a, s in zip(cols["time_abs_ms"], t)
                if a > 0]
        if diff:
            off = float(statistics.median(diff))
            offsets = {name: [(float(t[0]), off)] for name in streams}
    markers = _events_from_cols(cols, t)
    if markers:
        print(f"[XDF] 事件标记 {len(markers)} 条 -> {MARKER_STREAM_NAME}"
              f"（{', '.join(sorted({m[1] for m in markers}))}）")
        if offsets:
            # 标记流与数据流同一台上位机时间戳，共用同一条校正信息。
            first_off = next(iter(offsets.values()))[0][1]
            offsets[MARKER_STREAM_NAME] = [(float(markers[0][0]), first_off)]
    elif "event_type" in cols:
        # 有事件列但全 0 = 本次确实没触发过事件。静默不写流也可以，但现场
        # 会以为"导出漏了标记"，所以这里明确打一行。
        print("[XDF] 本次记录无事件（event_type 全为 0），未写 Markers 流")
    return export_xdf(streams, out_path, clock_offsets=offsets, markers=markers)

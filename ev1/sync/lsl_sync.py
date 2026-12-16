"""LSL 持续时钟校正与统一时间轴。"""
from __future__ import annotations
import time
import math
import numpy as np

ALIGN_MS = 1.0  # 验收门限

def check_alignment(offsets_ms: list[float]) -> tuple[bool, float]:
    """至少两台设备且偏移均为有限数，最大两两差≤1ms才通过。"""
    vals = [float(v) for v in offsets_ms]
    if len(vals) < 2 or not all(math.isfinite(v) for v in vals):
        return False, math.inf
    gap = float(np.max(vals) - np.min(vals))
    return gap <= ALIGN_MS, gap


def check_device_alignment(devices) -> tuple[bool, float]:
    """只用至少两台且近期实际采到时钟校正的设备判定对齐。"""
    devices = list(devices)
    if len(devices) < 2:
        raise ValueError(f"至少需要 2 台在线设备才能判定跨设备同步；当前 {len(devices)} 台")
    stale = [str(d.device_id) for d in devices if not d.has_fresh_clock]
    if stale:
        raise ValueError("设备尚无 5 秒内的时钟校正样本: " + ",".join(stale))
    return check_alignment([d.offset_ms for d in devices])

def poll_lsl_corrections(device_ids: list[int]) -> dict[int, float]:
    """真机轮询, 无流时返回空(由调用方跳过判定)."""
    try:
        from pylsl import resolve_streams, StreamInlet
    except Exception: return {}
    out = {}
    for did in device_ids:
        for s in resolve_streams(2.0):
            if f"SleepEEG_{did}" in s.name():
                try: out[did] = StreamInlet(s).time_correction(timeout=2.0)*1000.0
                except Exception: pass
    return out

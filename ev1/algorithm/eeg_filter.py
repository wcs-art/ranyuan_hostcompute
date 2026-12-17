"""EEG 派生波形。矩阵约定 (通道, 时间)，原始采样始终只读。"""
from __future__ import annotations

from bisect import bisect_left
from copy import copy
from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, sosfiltfilt, tf2sos


@dataclass(frozen=True)
class FilterSettings:
    enabled: bool = True
    highpass: float = 0.5
    lowpass: float = 40
    notch: float = 50
    q: int = 30
    order: int = 4
    reference: int = 0   # 0 关闭，-1 CAR，正数为 1 起算的通道号


def design(cfg, fs):
    if not cfg.enabled:
        return None
    if not np.isfinite(fs) or fs <= 0 or max(cfg.highpass, cfg.lowpass, cfg.notch) >= fs / 2:
        raise ValueError("滤波频率必须低于采样率的一半，请调整采样率或关闭相应滤波。")
    if cfg.highpass and cfg.lowpass and cfg.highpass >= cfg.lowpass:
        raise ValueError("高通频率必须低于低通频率。")
    sections = []
    if cfg.highpass:
        sections.append(butter(cfg.order, cfg.highpass, "highpass", fs=fs, output="sos"))
    if cfg.notch:
        sections.append(tf2sos(*iirnotch(cfg.notch, cfg.q, fs=fs)))
    if cfg.lowpass:
        sections.append(butter(cfg.order, cfg.lowpass, "lowpass", fs=fs, output="sos"))
    return np.vstack(sections) if sections else None


class EEGFilter:
    """连续段保留 SOS 状态，缺失值、跨设备或序号断点处重新初始化。"""
    def __init__(self, cfg, fs, active):
        self.cfg = cfg
        self.active = np.asarray(active, dtype=bool)
        ref = cfg.reference if cfg.enabled else 0
        if ref and self.active.sum() < 2:
            raise ValueError("重参考需要至少两路已启用的 EEG 通道，请核对采集掩码。")
        if ref > 0 and (ref > self.active.size or not self.active[ref - 1]):
            raise ValueError("参考通道未启用，请选择已采集的通道。")
        self.sos = design(cfg, fs)
        self.initial = sosfilt_zi(self.sos) if self.sos is not None else None
        self.reset()

    def reset(self):
        self.state = None
        self.last_channels = None

    def apply(self, data, breaks=(), offline=False):
        x = np.asarray(data, dtype=float)
        if not self.cfg.enabled:
            return x.copy()
        out = np.full_like(x, np.nan)
        if not x.shape[1]:
            return out
        valid = np.isfinite(x) & self.active[:, None]
        changes = np.flatnonzero(np.any(valid[:, 1:] != valid[:, :-1], axis=0)) + 1
        cuts = sorted(set(changes).union(breaks))
        start = 0
        for end in cuts + [x.shape[1]]:
            if end > start:
                channels = valid[:, start]
                ref = self.cfg.reference
                usable = channels.any() and (not ref or channels.sum() >= 2)
                if usable and (ref <= 0 or channels[ref - 1]):
                    y = x[channels, start:end]
                    if ref:
                        y -= y.mean(axis=0) if ref == -1 else x[ref - 1, start:end]
                    if self.sos is not None:
                        if offline:
                            # 与 SciPy 默认 padlen 一致，过短的段留空，禁止跨断点借数据。
                            pad = 3 * (2 * len(self.sos) + 1 - min(
                                (self.sos[:, 2] == 0).sum(), (self.sos[:, 5] == 0).sum()))
                            if y.shape[1] > pad:
                                y = sosfiltfilt(self.sos, y, axis=1)
                            else:
                                y.fill(np.nan)
                        else:
                            if self.state is None or not np.array_equal(channels, self.last_channels):
                                self.state = self.initial[:, None, :] * y[None, :, :1]
                            y, self.state = sosfilt(self.sos, y, axis=1, zi=self.state)
                            self.last_channels = channels.copy()
                    out[channels, start:end] = y
                else:
                    self.reset()
            if end < x.shape[1]:
                self.reset()
            start = end
        return out


class LiveWave:
    """每批新样本只滤一次。保留最近一段，历史回看从原始归档预热重算。"""
    def __init__(self, processor, fs, capacity):
        self.processor = processor
        self.warmup = max(int(30 * fs), capacity)
        self.capacity = capacity
        self.cache = np.empty((processor.active.size, capacity))
        self.first = self.end = 0

    @staticmethod
    def _cuts(breaks, start, stop):
        return [v - start for v in breaks[bisect_left(breaks, start):bisect_left(breaks, stop)]]

    def read(self, start, stop, read_raw, breaks):
        if start < self.first or stop - start > self.capacity:
            # 历史查询不能改变实时状态。
            left = max(0, start - self.warmup)
            p = self.processor
            replay = copy(p)
            replay.reset()
            return replay.apply(read_raw(left, stop), self._cuts(breaks, left, stop))[:, start-left:]
        if stop > self.end:
            if start - self.end > self.warmup:
                self.processor.reset()
                self.first = self.end = start - self.warmup
            data = self.processor.apply(read_raw(self.end, stop), self._cuts(breaks, self.end, stop))
            n = min(data.shape[1], self.capacity)
            pos = (stop - n) % self.capacity
            part = min(self.capacity - pos, n)
            self.cache[:, pos:pos+part] = data[:, -n:][:, :part]
            if part < n:
                self.cache[:, :n-part] = data[:, -(n-part):]
            self.end = stop
            self.first = max(self.first, stop - self.capacity)
        col = start % self.capacity
        limit = col + stop - start
        if limit <= self.capacity:
            return self.cache[:, col:limit]
        return np.concatenate((self.cache[:, col:], self.cache[:, :limit-self.capacity]), axis=1)

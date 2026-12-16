"""多设备管理：发现/接入/断开、跨设备时钟偏移、统一时间轴。"""
from __future__ import annotations
from typing import Optional
import time
from dataclasses import dataclass, field

MAX_DEVICES = 8
SEQ_MODULUS = 1 << 32
MAX_CLOCK_AGE_S = 5.0
@dataclass
class DeviceState:
    device_id: int
    connected: bool = False
    last_seq: int = -1
    lost: int = 0
    recv: int = 0
    offsets: list = field(default_factory=list)  # 最近N次时钟偏移(s)
    clock_updated_at: float = 0.0
    last_seen: float = 0.0
    reboots: int = 0
    duplicates: int = 0
    reordered: int = 0
    def feed_seq(self, seq: int):
        seq = int(seq)
        if not 0 <= seq < SEQ_MODULUS:
            raise ValueError(f"32位包序号越界: {seq}")
        now = time.time()
        if self.last_seq >= 0:
            if seq == self.last_seq:
                self.duplicates += 1
                self.last_seen = now
                return
            if seq < self.last_seq:
                # uint32 自然回绕：只在序号位于首尾四分之一时认作回绕，
                # 普通复位（例如 100 -> 0）仍按设备重启处理。
                wraps = (self.last_seq >= 3 * SEQ_MODULUS // 4 and
                         seq < SEQ_MODULUS // 4)
                if wraps:
                    self.lost += (SEQ_MODULUS - self.last_seq - 1) + seq
                else:
                    # 线协议没有 boot/run ID，无法区分迟到旧帧与设备复位；
                    # 沿用复位计数语义，避免虚构丢包。
                    self.reboots += 1
            elif seq - self.last_seq > SEQ_MODULUS // 2:
                # 回绕前的迟到帧，不回退当前序号、不污染丢包数。
                self.reordered += 1
                self.last_seen = now
                return
            else:
                advance = seq - self.last_seq
                if advance > 1:
                    self.lost += advance - 1
        self.last_seq = seq
        self.recv += 1
        self.last_seen = now

    def feed_clock(self, dev_ts_ms: int, pc_ts_ms: Optional[int] = None):
        pc = time.time()*1000 if pc_ts_ms is None else pc_ts_ms
        self.offsets.append((pc - dev_ts_ms)/1000.0)
        self.offsets = self.offsets[-120:]
        self.clock_updated_at = time.monotonic()

    @property
    def has_fresh_clock(self) -> bool:
        return bool(self.offsets) and time.monotonic() - self.clock_updated_at <= MAX_CLOCK_AGE_S

    @property
    def offset_ms(self) -> float:
        if not self.offsets: return 0.0
        s = sorted(self.offsets)
        return s[len(s)//2]*1000.0

    @property
    def loss_rate(self) -> float:
        d = self.lost + self.recv
        return self.lost/d if d else 0.0

class DeviceManager:
    def __init__(self):
        self.devs: dict[int, DeviceState] = {}
    def discover(self, device_id: int) -> DeviceState:
        device_id = int(device_id)
        if not 0 <= device_id <= 255:
            raise ValueError(f"Device ID 必须在 0..255: {device_id}")
        if device_id not in self.devs and len(self.devs) >= MAX_DEVICES:
            raise ValueError(f"最多管理 {MAX_DEVICES} 台设备")
        return self.devs.setdefault(device_id, DeviceState(device_id))
    def connect(self, device_id: int): self.discover(device_id).connected = True
    def disconnect(self, device_id: int):
        if device_id in self.devs: self.devs[device_id].connected = False
    @property
    def online(self) -> list[DeviceState]:
        return [d for d in self.devs.values() if d.connected]
    def table(self) -> str:
        lines = [f"{'头带':<4}{'在线':<5}{'整夜丢包率':<8}{'睡眠时钟差ms':<10}{'包序号':<8}"]
        for d in sorted(self.devs.values(), key=lambda x: x.device_id):
            lines.append(f"{d.device_id:<4}{('是' if d.connected else '否'):<5}"
                         f"{d.loss_rate:<8.2%}{d.offset_ms:<10.2f}{d.last_seq:<8}")
        return "\n".join(lines)

"""同步事件：SYNC IN 事件标记、SYNC OUT 脉冲、软标记。"""
from __future__ import annotations
import time
EV_NONE=0; EV_SYNC_IN=1; EV_EXT_TRIG=2; EV_SOFT=3; EV_SYNC_OUT=4
EEG_SATURATION = 0x10
EEG_LEAD_OFF = 0x20
EEG_LEAD_RESTORED = 0x30


def eeg_quality_event(code: int):
    """ADS1299 四路状态事件：高四位为类型，低四位为从 1 开始的通道号。"""
    kind, channel = int(code) & 0xF0, int(code) & 0x0F
    if kind in (EEG_SATURATION, EEG_LEAD_OFF, EEG_LEAD_RESTORED) and 1 <= channel <= 4:
        return kind, channel
    return None
#: event_type -> 短标签。CSV/EDF/XDF 的标记名都从这里取，别处不许再抄一份。
#: 0 不进标记流（0 表示"本帧无事件"），保留在这里只是让编码表完整。
EV_LABELS: dict[int, str] = {
    EV_NONE: "NONE",
    EV_SYNC_IN: "SYNC_IN",      # 外部同步输入
    EV_EXT_TRIG: "EXT_TRIG",    # 外部触发
    EV_SOFT: "SOFT",            # 上位机软件标记
    EV_SYNC_OUT: "SYNC_OUT",    # 同步输出脉冲
}

def ev_label(code: int) -> str:
    """未定义的编码不猜含义，原样写成 EVENT_<code>，避免把别人的事件张冠李戴。"""
    c = int(code)
    quality = eeg_quality_event(c)
    if quality:
        kind, channel = quality
        label = {EEG_SATURATION: "EEG_SATURATION", EEG_LEAD_OFF: "EEG_LEAD_OFF",
                 EEG_LEAD_RESTORED: "EEG_LEAD_RESTORED"}[kind]
        return f"{label}_CH{channel}"
    return EV_LABELS.get(c) or f"EVENT_{c}"

_T0=time.monotonic()
def dev_ms()->int: return int((time.monotonic()-_T0)*1000)
class EventBus:
    def __init__(self): self.evs:list[tuple[int,int,int]]=[]
    def push(self, typ:int)->tuple[int,int]:
        ts=dev_ms(); self.evs.append((typ,ts,len(self.evs))); return typ,ts
    def soft_mark(self)->tuple[int,int]: return self.push(EV_SOFT)
    def sync_in(self)->tuple[int,int]: return self.push(EV_SYNC_IN)
class SyncOutGen:
    """SYNC OUT可配置周期脉冲0.5/1/2Hz."""
    def __init__(self, hz=1.0): self.hz=hz; self._last=0.0
    def set_hz(self,hz):
        assert hz in (0.5,1.0,2.0); self.hz=hz
    def poll(self, now_s:float)->bool:
        if now_s-self._last>=1.0/self.hz: self._last=now_s; return True
        return False

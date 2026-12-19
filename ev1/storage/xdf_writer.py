"""最小 XDF v1 写出器（纯 Python，无第三方依赖）。"""
from __future__ import annotations
from typing import Optional, Union
import struct
from pathlib import Path

def _varlen(n: int) -> bytes:
    if n < 256: return b"\x01" + struct.pack("B", n)
    if n < 2**32: return b"\x04" + struct.pack("<I", n)
    return b"\x08" + struct.pack("<Q", n)

def _chunk(tag: int, stream_id: Optional[int], payload: bytes) -> bytes:
    body = struct.pack("<H", tag)
    if stream_id is not None: body += struct.pack("<I", stream_id)
    body += payload
    return _varlen(len(body)) + body

_HDR = '<?xml version="1.0"?><info><version>1.0</version></info>'

def _markers_xml(name: str, labels: dict[int, str]) -> bytes:
    """Markers 流：type=Markers / channel_format=string / 1 通道。

    事件编码表写进 <desc>，下游拿到 "SOFT" 这种短标签也知道它等于 event_type=3，
    不必回来翻上位机源码。
    """
    codes = "".join(f"<event><code>{c}</code><label>{l}</label></event>"
                    for c, l in sorted(labels.items()))
    return (f'<?xml version="1.0"?><info><name>{name}</name><type>Markers</type>'
            f"<channel_count>1</channel_count><nominal_srate>0</nominal_srate>"
            f"<channel_format>string</channel_format><desc><channels>"
            f"<channel><label>event</label></channel></channels>"
            f"<event_codes>{codes}</event_codes></desc></info>").encode()

def _stream_xml(name: str, stype: str, nch: int, fs: float, fmt: str,
                labels: Optional[list[str]] = None) -> bytes:
    if labels is None:
        labels = [f"ch{i+1}" for i in range(nch)]
    chs = "".join(f"<channel><label>{l}</label></channel>" for l in labels)
    return (f'<?xml version="1.0"?><info><name>{name}</name><type>{stype}</type>'
            f"<channel_count>{nch}</channel_count><nominal_srate>{fs}</nominal_srate>"
            f"<channel_format>{fmt}</channel_format><desc><channels>{chs}</channels></desc></info>").encode()

def write_xdf(path: Union[str, Path], streams: dict, clock_offsets: Optional[dict] = None,
              markers: Optional[list] = None,
              marker_name: str = "Aidsleep_Markers_1",
              marker_labels: Optional[dict] = None) -> Path:
    """streams={name:(data[ch,time] float32, fs, type, ts0[, timestamps])};
    clock_offsets={name:[(t,off)..]}。第 5 位 timestamps 给逐样本真实时间戳（秒），
    有就原样写出，没有才按 ts0 + k/fs 合成。

    markers=[(t, "SOFT"), ...]：事件标记，写成一条独立的 Markers 流（字符串通道）。
    时间戳与数据流同一套时基（都来自记录的行时刻），调用方**不许**在这里补事件：
    没有真实事件就不要传，宁可文件里没有 Markers 流，也不要凭空造一个。
    """
    import numpy as np
    out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray(b"XDF:")
    buf += _chunk(1, None, _HDR.encode())
    for sid, (name, val) in enumerate(streams.items(), start=1):
        data, fs, stype = val[:3]
        # 第 4 位是调用方给的真实起始时间戳(s)。没有就明确用合成时间戳，
        # 不能再把 1000+sid 当成"设备时间"——下游拿它对齐会整体错开。
        ts0 = float(val[3]) if len(val) > 3 else 1000.0 + sid
        # 第 5 位：逐样本真实时间戳。给了就用，避免重写时丢掉原始时基。
        ts_arr = val[4] if len(val) > 4 else None
        data = np.asarray(data, dtype=np.float32)
        nch, n = data.shape
        labels = val[5] if len(val) > 5 and val[5] else [f"ch{i+1}" for i in range(nch)]
        buf += _chunk(2, sid, _stream_xml(name, stype, nch, fs, "float32", labels))
        step = 1.0/fs if fs > 0 else 0.02
        samp = bytearray(_varlen(n))
        for k in range(n):
            # XDF 规范：每个样本前的标志字节必须是 0x08（表示后跟 8 字节 double 时间戳）。
            # 原来写 0x01 是错的：pyxdf 宽容能读，但 MATLAB load_xdf 的 C 加速器
            # 在 load_xdf_innerloop.c:150 严格校验 bytes!=8 就报 Parsing error。
            ts = float(ts_arr[k]) if ts_arr is not None else ts0 + k*step
            samp += b"\x08" + struct.pack("<d", ts)
            samp += data[:, k].astype("<f4").tobytes()
        buf += _chunk(3, sid, bytes(samp))
        # 只有调用方真的给了校正信息才写 tag=4；静默写 0 等于谎报"已对时"。
        for t, off in (clock_offsets or {}).get(name, []):
            buf += _chunk(4, sid, struct.pack("<dd", t, off))
        # footer 的 first/last 必须和实际写出的样本时间戳一致，否则下游拿它算时长会偏。
        ts_first = float(ts_arr[0]) if ts_arr is not None and n > 0 else ts0
        ts_last = float(ts_arr[-1]) if ts_arr is not None and n > 0 else ts0 + (n-1)*step
        foot = (f'<?xml version="1.0"?><info><first_timestamp>{ts_first}</first_timestamp>'
                f"<last_timestamp>{ts_last}</last_timestamp><sample_count>{n}</sample_count></info>").encode()
        buf += _chunk(6, sid, foot)
    if markers:
        # 事件标记单独一条流：XDF 规范里字符串样本 = 时间戳标志(0x08) + double + 变长字符串。
        # 与数据流分开写是通行做法（MoBI/EEGLAB 都按 type=Markers 找事件），
        # 塞进数值流的某一列反而没人认。
        sid = len(streams) + 1
        evs = sorted(((float(t), str(lab)) for t, lab in markers), key=lambda m: m[0])
        buf += _chunk(2, sid, _markers_xml(marker_name, marker_labels or {}))
        samp = bytearray(_varlen(len(evs)))
        for t, lab in evs:
            raw = lab.encode("utf-8")
            samp += b"\x08" + struct.pack("<d", t) + _varlen(len(raw)) + raw
        buf += _chunk(3, sid, bytes(samp))
        # 标记与数据流同一台上位机打的时间戳，就跟着主流用同一条时钟校正信息；
        # 没有校正信息时一条都不写（不能只给标记流补 0，那等于谎报已对时）。
        for correction_time, off in (clock_offsets or {}).get(marker_name, []):
            buf += _chunk(4, sid, struct.pack("<dd", correction_time, off))
        foot = (f'<?xml version="1.0"?><info><first_timestamp>{evs[0][0]}</first_timestamp>'
                f"<last_timestamp>{evs[-1][0]}</last_timestamp>"
                f"<sample_count>{len(evs)}</sample_count></info>").encode()
        buf += _chunk(6, sid, foot)
    out.write_bytes(bytes(buf))
    return out

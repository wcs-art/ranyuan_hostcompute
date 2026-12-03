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

def _stream_xml(name: str, stype: str, nch: int, fs: float, fmt: str,
                labels: Optional[list[str]] = None) -> bytes:
    if labels is None:
        labels = [f"ch{i+1}" for i in range(nch)]
    chs = "".join(f"<channel><label>{l}</label></channel>" for l in labels)
    return (f'<?xml version="1.0"?><info><name>{name}</name><type>{stype}</type>'
            f"<channel_count>{nch}</channel_count><nominal_srate>{fs}</nominal_srate>"
            f"<channel_format>{fmt}</channel_format><desc><channels>{chs}</channels></desc></info>").encode()

def write_xdf(path: Union[str, Path], streams: dict, clock_offsets: Optional[dict] = None) -> Path:
    """streams={name:(data[ch,time] float32, fs, type, ts0[, timestamps])};
    clock_offsets={name:[(t,off)..]}。第 5 位 timestamps 给逐样本真实时间戳（秒），
    有就原样写出，没有才按 ts0 + k/fs 合成。"""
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
    out.write_bytes(bytes(buf))
    return out

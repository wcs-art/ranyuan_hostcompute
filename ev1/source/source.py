"""数据源三态：sim / real / dry，统一 poll_frames() 接口。"""
from __future__ import annotations

import math
import random
import threading
import queue
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from device_frame import pack_frame, parse_stream
import device_frame
import contract
from receivers import DEFAULT_BAUD

_RUN_CFG = contract.load_run_config()
DEFAULT_COM = str(_RUN_CFG.get("com") or "")
DEFAULT_PORT = int(_RUN_CFG.get("port") or 5000)

#: 自动选口时用于识别 USB-UART 的描述关键字。只做候选排序，不猜多个设备。
_USB_UART_HINTS = ("cp210x", "ch340", "ch9102", "usb to uart", "usb uart",
                   "usb serial")


def resolve_com(preferred: str = "") -> tuple[str, str]:
    """把配置里的 COM 口预设解析成当前机器上真实存在的口。

    设备换 USB 口后 COM 编号会变，配置里的口名只是"上次用过的"，不能当
    启动条件。规则：指定口存在就用；不存在且**只有一个**候选才自动选；
    多个候选宁可交给界面选，也不猜错设备。任何自动切换都返回说明文字，
    由调用方写日志 —— 失败和降级都必须可见。

    返回 (实际口名, 说明)；说明为空表示按原预设走，无需额外日志。
    """
    preferred = str(preferred or "").strip()
    try:
        from serial.tools import list_ports
        ports = [(p.device, str(getattr(p, "description", "") or ""))
                 for p in list_ports.comports()]
    except Exception as e:  # noqa: BLE001 - 没装 pyserial 时不能假装口还在
        return preferred, (f"串口列表不可用({type(e).__name__})，"
                           f"无法校验预设口 {preferred or '空'}")
    devices = [d for d, _ in ports]
    if not devices:
        return "", (f"未发现任何串口；预设口 {preferred or '空'} 当前不可用，"
                    "请在界面插好后点「刷新端口」")
    if preferred and preferred.upper() in [d.upper() for d in devices]:
        return preferred, ""
    note = (f"预设串口 {preferred} 当前不存在" if preferred
            else "配置未预设控制串口")
    note += f"（本机：{', '.join(devices)}）"
    if len(ports) == 1:
        dev, desc = ports[0]
        return dev, f"{note}；自动选用唯一串口 {dev}（{desc}）"
    matches = [(d, desc) for d, desc in ports
               if any(h in desc.lower() for h in _USB_UART_HINTS)]
    if len(matches) == 1:
        dev, desc = matches[0]
        return dev, f"{note}；按 USB-UART 描述自动选用 {dev}（{desc}）"
    return "", f"{note}；多个候选无法自动判定，请在界面明确选择，避免猜错设备"
DEFAULT_HOST = str(_RUN_CFG.get("host") or "0.0.0.0")
DEFAULT_EEG_FS = float(_RUN_CFG.get("eeg_rate_hz") or 1000)
DEFAULT_FNIRS_FS = float(_RUN_CFG.get("fnirs_rate_hz") or 100)


# --------------------------------------------------------------------------
# 基类
# --------------------------------------------------------------------------
class Source:
    """三种来源的共同接口。界面只认这三个方法。"""

    kind = "base"

    def start(self) -> None:  # noqa: D401
        pass

    def stop(self) -> None:
        pass

    def poll_frames(self) -> list[dict]:
        raise NotImplementedError

    def stats(self) -> dict:
        """链路统计；纯离线/模拟来源没有底层收发器时返回空字典。"""
        return {}


# --------------------------------------------------------------------------
# UDP 定点续传：帧序号缺口 -> NACK -> 按序补回
# --------------------------------------------------------------------------
# 640 帧是重建序号窗口的阈值。固件缓存的是 64 个变长数据报。
NACK_REPLAY_WINDOW_FRAMES = 640
NACK_REPLAY_LATENCY_FRAMES = 30   # 无缺口时保持原显示节奏
NACK_REPLAY_HOLD_S = 0.20         # 整条链路停发后释放尾帧
NACK_GAP_WAIT_S = 0.20            # 仍有实时数据时，缺口等待时间下限
NACK_RETRY_S = 0.04               # 整条链路两次请求的最短间隔
NACK_MAX_REQUEST_FRAMES = 20
NACK_MAX_ATTEMPTS = 3             # 含首发，失败也占用次数
NACK_MAX_PENDING = 4096
_U32_MASK = 0xFFFFFFFF
_U32_HALF = 0x80000000
_HISTORY_FRAMES = 64 * 50         # 旧补包可能比重建阈值更远，不能误作设备复位


def parse_fnirs_counters(text: str) -> dict[str, int]:
    """区分板上光学异常和 UDP 缺口。只使用已有回包，缺报项不推断为零。"""
    keys = {"invalid", "overrun", "i2c_errors", "phase_faults", "group_overwritten"}
    counters = {}
    for token in text.split():
        key, _, value = token.partition("=")
        if key in keys and value.isascii() and value.isdecimal() and len(value) <= 10:
            counters[key] = int(value)
    return counters


@dataclass
class _MissingFrame:
    deadline: float
    attempts: int = 0


@dataclass
class _ReplayTrack:
    """一台设备的一段序号。missing 按发现顺序排列，包括跨 0 的缺口。"""
    expected: int
    newest: int
    last_rx: float
    pending: dict[int, dict] = field(default_factory=dict)
    missing: dict[int, _MissingFrame] = field(default_factory=dict)
    abandoned: dict[int, None] = field(default_factory=dict)


class UdpReplayBuffer:
    """正常流按固定帧深度放行。只有未补齐的缺口会短暂挡住后续帧。

    每个缺失序号有独立的首次发现期限。新数据、重发和重复包均不续期。
    feed([]) 由已有解码循环驱动，停流也能重试和超时，无额外线程。
    """

    def __init__(self, send_nack,
                 latency_frames: int = NACK_REPLAY_LATENCY_FRAMES,
                 hold_s: float = NACK_REPLAY_HOLD_S,
                 retry_s: float = NACK_RETRY_S,
                 window_frames: int = NACK_REPLAY_WINDOW_FRAMES,
                 max_request: int = NACK_MAX_REQUEST_FRAMES,
                 rate_hz: int = 1000):
        self._send_nack = send_nack
        self._latency = max(1, int(latency_frames))
        self._hold_s = float(hold_s)
        self._retry_s = float(retry_s)
        self._window = max(1, int(window_frames))
        self._max_request = max(1, int(max_request))
        self._rc05 = False
        self._legacy_limits = self._window, self._max_request, self._retry_s
        self.last_abandoned = None
        self._rate = max(1, int(rate_hz))
        self._epoch = None
        self._tracks: dict[int, _ReplayTrack] = {}
        self._last_nack_t = None
        self.nack_recovered = self.nack_late = self.nack_dups = 0
        self.nack_resets = self.nack_timeout = self.nack_giveup_frames = 0
        self.nack_retries = self.nack_depth_max = self.nack_detected = 0
        self.resync_gaps = self.resync_count = 0

    @staticmethod
    def _delta(seq: int, expected: int) -> int:
        return (seq - expected) & _U32_MASK

    def set_rc05(self, enabled: bool) -> None:
        """Select limits from the queued datagram, never a later handshake."""
        self._rc05 = enabled
        if enabled:
            self._window, self._max_request, self._retry_s = _HISTORY_FRAMES, 50, 0.12
        else:
            self._window, self._max_request, self._retry_s = self._legacy_limits

    def _request(self, now: float) -> None:
        # 一个 socket 共用节流。优先尚未请求的区间，再轮到相同区间的重试。
        if self._send_nack is None or (self._last_nack_t is not None and
                                       now - self._last_nack_t < self._retry_s):
            return
        candidate = None
        for track in self._tracks.values():
            for seq, hole in track.missing.items():
                if now >= hole.deadline or hole.attempts >= (8 if self._rc05 else NACK_MAX_ATTEMPTS):
                    continue
                if candidate is None or hole.attempts < candidate[0]:
                    candidate = (hole.attempts, track, seq)
                if hole.attempts == 0:
                    break
        if candidate is None:
            return
        attempts, track, first = candidate
        last = first
        for i in range(self._max_request):
            seq = (first + i) & _U32_MASK
            hole = track.missing.get(seq)
            if hole is None or now >= hole.deadline or hole.attempts != attempts:
                break
            hole.attempts += 1
            last = seq
        self._last_nack_t = now
        if attempts:
            self.nack_retries += 1
        self._send_nack(first, last)

    def _release(self, track: _ReplayTrack, now: float, out: list[dict],
                 *, force: bool = False) -> None:
        if not track.pending:
            return
        # A missing packet can be in AT recovery. Healthy tails still flush at 200 ms.
        hold = 4.5 if self._rc05 and track.missing else self._hold_s
        stalled = not force and now - track.last_rx >= hold
        if stalled:
            self.nack_timeout += 1
        keep = 0 if force or stalled else self._latency - 1
        count = self._delta(track.newest, track.expected) + 1 - keep
        for _ in range(count):
            seq = track.expected
            hole = track.missing.get(seq)
            if hole is not None:
                if (not force and not stalled and self._send_nack is not None
                        and (now < hole.deadline or
                             (self._rc05 and now - track.last_rx >= self._hold_s))):
                    break
                del track.missing[seq]
                track.abandoned[seq] = None
                self.nack_giveup_frames += 1
                if self.last_abandoned and (self.last_abandoned[1] + 1) & _U32_MASK == seq:
                    self.last_abandoned = (self.last_abandoned[0], seq)
                else:
                    self.last_abandoned = (seq, seq)
            else:
                out.append(track.pending.pop(seq))
            track.expected = (seq + 1) & _U32_MASK
        # 仅保留固件历史范围内的放弃记录，第一次迟到后再到才算重复。
        while track.abandoned:
            oldest = next(iter(track.abandoned))
            if self._delta(track.expected, oldest) <= max(_HISTORY_FRAMES, self._window):
                break
            del track.abandoned[oldest]

    def flush(self, out: Optional[list[dict]] = None) -> list[dict]:
        """停采或重握手时排空已收帧，仍缺失的序号只记一次。"""
        own = out is None
        if own:
            out = []
        for track in self._tracks.values():
            self._release(track, 0.0, out, force=True)
        return out if own else []

    def feed(self, frames: list[dict], *, request: bool = True) -> list[dict]:
        now = time.monotonic()
        out = []
        # ESP 在有积压时可每 4 个实时包插入 1 个补包。给低采样率留出
        # 5 个包周期，按当前数据报估算，每包最多 50 帧。正常出帧不增加延迟。
        wait = max(1.2 if self._rc05 else NACK_GAP_WAIT_S, 5 * min(len(frames), 50) / self._rate)
        for fr in frames:
            seq = int(fr["seq"]) & _U32_MASK
            epoch = fr.get("_epoch")
            device = fr.get("device_id", 0)
            track = self._tracks.get(device)
            if self._tracks and epoch != self._epoch:
                self.flush(out)
                if track is not None:
                    self._record_boundary(seq, track)
                self._tracks.clear()
                self._last_nack_t = None
                track = None
            self._epoch = epoch
            if track is not None:
                jump = self._delta(seq, track.newest)
                back = self._delta(track.expected, seq)
                if 0 < back <= max(self._window, _HISTORY_FRAMES):
                    if seq in track.abandoned:
                        del track.abandoned[seq]
                        self.nack_late += 1
                    else:
                        self.nack_dups += 1
                    continue
                if 0 < back < _U32_HALF or self._window + 1 < jump < _U32_HALF:
                    self._release(track, now, out, force=True)
                    self._record_boundary(seq, track)
                    track = None
            if track is None:
                track = self._tracks[device] = _ReplayTrack(seq, seq, now)
            elif seq in track.pending:
                self.nack_dups += 1
                continue
            elif seq in track.missing:
                del track.missing[seq]
                self.nack_recovered += 1
            else:
                # 根据最高已收序号只登记新缺口。每次请求上限仅限制单次 NACK，
                # 不能截断待恢复集合，否则整包重放时会漏计前面的帧。
                if not 1 <= jump <= self._window + 1:
                    self.nack_dups += 1
                    continue
                if jump > 1:
                    for i in range(1, jump):
                        track.missing[(track.newest + i) & _U32_MASK] = _MissingFrame(now + wait)
                    self.nack_detected += jump - 1
                track.newest = seq
            track.pending[seq] = fr
            track.last_rx = now
            self.nack_depth_max = max(self.nack_depth_max, len(track.pending))
            if len(track.pending) + len(track.missing) >= NACK_MAX_PENDING:
                self._release(track, now, out, force=True)

        for track in self._tracks.values():
            self._release(track, now, out)
        if request:
            self._request(now)
        return out

    def _record_boundary(self, seq: int, track: _ReplayTrack) -> None:
        gap = self._delta(seq, track.expected)
        if gap < _U32_HALF:
            self.resync_gaps += gap
        else:
            self.nack_resets += 1
        self.resync_count += 1

    def stats(self) -> dict:
        tracks = tuple(self._tracks.values())
        return {
            "nack_devices": len(tracks),
            "nack_detected": self.nack_detected,
            "nack_retries": self.nack_retries,
            "nack_recovered": self.nack_recovered,
            "nack_late": self.nack_late,
            "nack_dups": self.nack_dups,
            "nack_resets": self.nack_resets,
            "nack_timeout": self.nack_timeout,
            "nack_giveup_frames": self.nack_giveup_frames,
            "nack_last_abandoned": self.last_abandoned,
            "nack_pending": sum(len(t.pending) for t in tracks),
            "nack_missing": sum(len(t.missing) for t in tracks),
            "nack_depth_max": self.nack_depth_max,
            "replay_resyncs": self.resync_count,
            "replay_resync_gaps": self.resync_gaps,
        }


# --------------------------------------------------------------------------
# sim: 合成字节流, 但走真实解析
# --------------------------------------------------------------------------
class SimSource(Source):
    """合成数据。

    速率口径(未冻结, 见未决事项 #2): EEG 500 Hz 逐帧出新值, fNIRS 100 Hz,
    即每 5 帧 fNIRS 才更新一次, 其余帧沿用上一值。
    协议目前每帧固定 4 路 EEG + 10x2 fNIRS, 没有"本帧哪些通道有效"的字段,
    所以双速率在实际协议下无法表达 —— 这是待固件组冻结的项, 不是本文件的实现选择。
    """

    kind = "sim"

    def __init__(self, eeg_fs: float = DEFAULT_EEG_FS,
                 fnirs_fs: float = DEFAULT_FNIRS_FS, seed: int = 0):
        self.eeg_fs = float(eeg_fs)
        self.fnirs_fs = float(fnirs_fs)
        self._ratio = max(1, int(round(self.eeg_fs / self.fnirs_fs)))
        self._rng = random.Random(seed)
        self._seq = 0
        self._n = 0
        self._raw = bytearray()
        self._t0 = time.monotonic() if hasattr(time, "monotonic") else time.time()
        self._sent = 0

    def _time_now(self) -> float:
        return (time.monotonic() if hasattr(time, "monotonic") else time.time()) - self._t0

    def _make_one(self) -> dict:
        self._n += 1
        ph = self._n / max(1.0, self.eeg_fs)
        # 增益折算系数与真机同源: 改 gain 时仿真值跟着变, 不会"仿真绿真机红"
        gain = device_frame.EEG_GAIN_UV_PER_LSB

        eeg_codes = [
            int((20.0 * math.sin(2 * math.pi * 10.0 * ph) + self._rng.gauss(0, 3)) / gain)
            for _ in range(contract.N_EEG)
        ]
        # fNIRS 每 ratio 帧更新一次
        if self._n % self._ratio == 1 or not hasattr(self, "_fnirs_cache"):
            self._fnirs_cache = [
                [int(1000 + self._rng.gauss(0, 10) + 100 * math.sin(2 * math.pi * 0.1 * ph))
                 for _ in contract.FNIRS_WLS]
                for _ in range(contract.N_FNIRS)
            ]
        body = pack_frame(
            dev=1, seq=self._seq, ts=int(self._n * 1000 / self.eeg_fs),
            eeg=eeg_codes, fnirs=self._fnirs_cache,
            # 仿真也走绝对时间戳字段, 让 CSV 的 time_abs_ms 列在自检时就有值
            ts_abs=int(time.time() * 1000),
        )
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        self._raw += body
        out = parse_stream(self._raw)
        return out[0] if out else None

    def poll_frames(self) -> list[dict]:
        # 按真实时间推进, 每次调用补齐"到现在应该有多少帧"
        target = int(self._time_now() * self.eeg_fs)
        frames: list[dict] = []
        guard = 0
        while self._n < target and guard < int(self.eeg_fs):
            df = self._make_one()
            guard += 1
            if df is None:
                continue
            frames.append(contract.frame_to_ui_dict(contract.from_protocol(df)))
        return frames


# --------------------------------------------------------------------------
# real: 真实接收器 + 累积缓冲 + 切帧
# --------------------------------------------------------------------------
class RawDumper:
    """把收到的原始字节原样落盘, 用于"帧格式还没冻结时"先抓证据。

    产物两个:
      <path>.bin         连续字节流, 直接用 tools/hexdump_frames.py 分析
      <path>.chunks.txt  每次 recv 的 (偏移, 长度, 到达时刻), 用于判断
                         模组是否按帧边界分包、有没有把多帧粘成一个大包
    """

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("wb")
        # 行缓冲: 程序被强杀时记录不至于全丢
        self._idx = self.path.with_suffix(self.path.suffix + ".chunks.txt").open(
            "w", encoding="utf-8", buffering=1)
        self._idx.write("# offset\tlength\tt_arrive_s\n")
        self._off = 0
        self._writes = 0
        self._t0 = time.time()

    def write(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._f.write(chunk)
        self._idx.write(f"{self._off}\t{len(chunk)}\t{time.time() - self._t0:.6f}\n")
        self._off += len(chunk)
        self._writes += 1
        if self._writes % 50 == 0:
            self._f.flush()

    def close(self) -> None:
        for f in (self._f, self._idx):
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass


class RealSource(Source):
    """真机收包 -> 累积 -> 切帧 -> contract.frame_to_ui_dict。

    支持四种链路(见 receivers.make_receiver): udp / tcp / tcp-client / serial。
    缓冲按实例持有, 不跨调用丢弃半帧 —— 这是原 parse_stream(buf.clear()) 丢帧的根因。
    """

    kind = "real"

    def __init__(self, port: int = DEFAULT_PORT, proto: str = "udp",
                 host: str = DEFAULT_HOST,
                 com: str = DEFAULT_COM, baud: int = DEFAULT_BAUD,
                 raw_dump: Optional[Union[str, Path]] = None,
                 target_ip: Optional[str] = None,
                 udp_replay: bool = True, eeg_input=None):
        from receivers import make_receiver

        self.proto = proto
        self.protocol = device_frame.get_layout().name
        self.com = com
        self.baud = int(baud)
        self.target_ip = target_ip
        self._rx = make_receiver(proto, port=port, host=host, com=com, baud=baud,
                                 target_ip=target_ip)
        self._buf = bytearray()
        self._v04_assembler = device_frame.V04RoundAssembler()
        self._decoder = None
        self._halt = threading.Event()
        self._batches = queue.Queue(maxsize=128)
        self._tail = []
        self._decode_error = None
        self.quick_udp = False
        self.udp_profile = contract.load_run_config() if proto == "udp" else None
        self.joint_mode = None
        self._v04_fixed_count = 0
        self._v04_counts = {}
        self._v04_warning = ""
        if proto == "serial":
            self._rx.prefer_run = self.protocol == "fw04"
            self._rx.eeg_input = eeg_input
        self._dump = RawDumper(raw_dump) if raw_dump else None
        self.n_frames = 0
        self.n_crc_bad = 0
        self.n_hdr_bad = 0        # 帧头自报的通道数与配置不符: 说明切帧边界本身就是错的
        self.fnirs_version_seen = 0
        self.fnirs_new_frames = 0
        self.optical_fallbacks = 0
        self.optical_fallback_seq = None
        self.optical_fallback_t_dev_ms = None
        self.fnirs_phase_unlocked = False
        self.fnirs_phase_unlocked_frames = 0
        self._t_first = None
        self._t_last = None
        self._first_dev_seq = self._first_dev_tick = None
        self._last_dev_seq = self._last_dev_tick = None
        self._ordered_epoch = None
        self._ordered_seq = None
        # ESP 的 v04 与 fw100 都先按序补包，之后再组光学轮次。
        self._replay = (UdpReplayBuffer(self._rx.request_replay,
                                        rate_hz=self.udp_profile.get("eeg_rate_hz") or 1000)
                        if udp_replay and self.proto == "udp" and target_ip
                        and hasattr(self._rx, "request_replay") else None)

    def start(self) -> None:
        if self.quick_udp:
            # Use the same snapshot as the RUN acknowledgement, even after an F5 edit.
            device_frame.configure(gain=int(self.udp_profile.get("eeg_gain", 24)))
            self.joint_mode = self.udp_profile["optical_mode"]
        self._rx.start()
        if self.proto == "serial" and (getattr(self._rx, "quick_run", False)
                                       or getattr(self._rx, "custom_run", False)):
            self.joint_mode = self._rx.optical_mode

    def confirm_joint_stream(self, timeout=None):
        """连接线程确认真实数据，保留通过检查的首批帧交给绘图线程。"""
        if not self.joint_mode:
            return
        rate = ((self.udp_profile or {}).get("eeg_rate_hz", 1000) if self.proto == "udp"
                else getattr(self._rx, "eeg_rate_hz", 1000))
        expected = {1, 2, 3, 4} if self.joint_mode == "SEQ" else {0x11, 2, 3}
        if rate == 250:
            # 250 帧/s 无法逐帧携带 300/400 组/s，按完整十槽轮次确认。
            expected = {0xFF}
        deadline = time.monotonic() + (timeout if timeout is not None else
                                       (10.0 if self.proto == "udp" else 3.0))
        pending = []
        while time.monotonic() < deadline:
            pending.extend(self._decode())
            if self._v04_warning:
                raise RuntimeError(self._v04_warning)
            if all(self._v04_counts.get(g, 0) >= 2 for g in expected):
                self._batches.put_nowait(pending)
                return
            if len(pending) >= 1000:
                break
            time.sleep(0.005)
        if not pending:
            detail = getattr(self._rx, "error", None) or "未收到有效数据，请检查连接和握手"
            raise RuntimeError(f"v04 联合开流未确认，{detail}")
        missing = sorted(g for g in expected if self._v04_counts.get(g, 0) < 2)
        raise RuntimeError(f"v04 {self.joint_mode} 光学组未持续更新，缺少组 {missing}")

    def enable_background_decode(self):
        """Qt 专用。API 和离线测试仍可同步调用 poll_frames。"""
        if self._decoder is not None or not getattr(self._rx, "running", False):
            return
        self._halt.clear()
        self._decode_error = None
        self._decoder = threading.Thread(target=self._decode_loop, daemon=True,
                                         name="frame-decoder")
        self._decoder.start()

    def _decode_loop(self):
        try:
            while not self._halt.is_set():
                batch = self._decode()
                if batch:
                    while not self._halt.is_set():
                        try:
                            self._batches.put(batch, timeout=0.05)
                            break
                        except queue.Full:
                            continue
                    else:
                        # 退出时满队列不能阻塞 join，也不能丢刚解出的一批。
                        self._tail.extend(batch)
                self._halt.wait(0.005)
        except Exception as exc:
            self._decode_error = str(exc)
            self._rx.error = "解帧失败: " + str(exc)

    def stop(self) -> None:
        try:
            self._rx.stop()
        finally:
            self._halt.set()
            if self._decoder is not None:
                self._decoder.join()
                self._decoder = None
                # 串口确认 STOP 期间仍可能收到末尾数据。先排空，再关闭原始文件。
                if not self._decode_error:
                    try:
                        self._tail.extend(self._decode())
                    except Exception as exc:
                        self._decode_error = str(exc)
            if self._dump:
                self._dump.close()
                self._dump = None
            if self.quick_udp:
                from receivers import stop_run_udp
                self.quick_udp = False
                try:
                    stop_run_udp(self.com, self.baud)
                except Exception as exc:
                    raise RuntimeError(f"未确认设备停采，请接回控制串口并发送 STOP，"
                                       f"确认 OK STOP IDLE。{exc}") from exc

    def poll_frames(self) -> list[dict]:
        if self._decoder is None:
            frames = []
            while not self._batches.empty():
                frames.extend(self._batches.get_nowait())
            frames.extend(self._tail)
            self._tail.clear()
            if self._decode_error and not frames:
                raise RuntimeError(self._decode_error)
            return frames or self._decode()
        frames = []
        while len(frames) < 96:
            try:
                frames.extend(self._batches.get_nowait())
            except queue.Empty:
                break
        if self._decode_error and not frames:
            raise RuntimeError(self._decode_error)
        return frames

    def _ordered_udp(self):
        """在光学组装前完成排序，禁止补包或重握手把不同轮次拼成一轮。"""
        ordered = []
        total = 0
        while True:
            chunk = self._rx.pop()
            if chunk is None:
                break
            if self._dump:
                self._dump.write(chunk)
            epoch = getattr(chunk, "epoch", 0)
            # ESP 一个数据报内包含多条完整 AA55 帧。残尾不与下一个包拼接。
            if self._buf:
                self._buf.clear()
                parse_stream(self._buf)  # 清除解码器内部保存的半帧镜像
            self._buf.extend(chunk)
            batch = []
            received = time.time()
            for df in parse_stream(self._buf):
                if not df.crc_ok:
                    self.n_crc_bad += 1
                elif not getattr(df, "header_ok", True):
                    self.n_hdr_bad += 1
                else:
                    batch.append({"seq": df.seq, "device_id": df.device_id,
                                  "_epoch": epoch, "frame": df, "at": received})
            if self._replay is None:
                ordered.extend(batch)
            else:
                self._replay.set_rc05(getattr(chunk, "rc05", False))
                ordered.extend(self._replay.feed(batch, request=not self._halt.is_set()))
            total += len(chunk)
            if self._decoder is not None and total >= 4096:
                break
        if self._replay is not None:
            if self._halt.is_set():
                self._replay.flush(ordered)
            else:
                ordered.extend(self._replay.feed([]))
        for item in ordered:
            seq, epoch = item["seq"], item["_epoch"]
            previous = self._ordered_seq
            if previous is not None:
                step = (seq - previous) & _U32_MASK
                changed = self._ordered_epoch != epoch
                if changed or step != 1:
                    self._v04_assembler = device_frame.V04RoundAssembler()
                    missing = step - 1 if 0 < step < _U32_HALF else None
                    event = getattr(self._rx, "_event", None)
                    if event and missing and not changed:
                        event("sequence_gap", f"未补回 {missing} 帧，序号 {(previous+1)&_U32_MASK}～{(seq-1)&_U32_MASK}",
                              missing=missing, previous_seq=previous, seq=seq, epoch=epoch)
                    if changed or step == 0 or step > NACK_REPLAY_WINDOW_FRAMES + 1:
                        self._first_dev_seq = self._first_dev_tick = None
                        self._last_dev_seq = self._last_dev_tick = None
                        if event:
                            label = f"缺口 {missing} 帧" if missing is not None else "序号回退或重复"
                            event("sequence_boundary", f"序号 {previous} → {seq}，{label}",
                                  previous_seq=previous, seq=seq, missing=missing,
                                  handshake_changed=changed, epoch=epoch)
            self._ordered_epoch, self._ordered_seq = epoch, seq
            yield item["frame"], item["at"]

    def _decoded_frames(self):
        if self.proto == "udp" and self.target_ip:
            yield from self._ordered_udp()
            return
        while True:
            chunk = self._rx.pop()
            if chunk is None:
                break
            if self._dump:
                self._dump.write(chunk)
            self._buf += chunk
            if self._decoder is not None and len(self._buf) >= 4096:
                break
        for df in parse_stream(self._buf):
            if not df.crc_ok:
                self.n_crc_bad += 1
                continue
            if not getattr(df, "header_ok", True):
                self.n_hdr_bad += 1
                continue
            yield df, time.time()

    def _decode(self) -> list[dict]:
        frames = []
        for df, received in self._decoded_frames():
            if self.joint_mode:
                if df.proto_ver != 4:
                    self._v04_fixed_count += 1
                    if self._v04_fixed_count >= 16:
                        self._v04_warning = (f"联合采集要求 v04，连续收到 v{df.proto_ver:02d} "
                                             "固定帧，请检查固件和光学启动状态")
                    continue
                self._v04_fixed_count = 0
                group = df.fnirs_group_id
                if group:
                    self._v04_counts[group] = self._v04_counts.get(group, 0) + 1
            df = self._v04_assembler.consume(df)
            self.fnirs_phase_unlocked = bool(
                int(getattr(df, "proto_ver", 0)) in (3, 4) and
                int(getattr(df, "flags", 0)) & device_frame.FLAG_FNIRS_EEG_UNLOCKED)
            if self.fnirs_phase_unlocked:
                self.fnirs_phase_unlocked_frames += 1
            fr = contract.frame_to_ui_dict(contract.from_protocol(df, t_host_s=received))
            frames.append(fr)
            # 逐帧更新设备时钟。即使一次解码跨越重连，也不会把旧段时间带入新段。
            if fr.get("fnirs_version"):
                version = int(fr["fnirs_version"])
                if (self.proto == "serial" and
                        self.fnirs_version_seen == 4 and version == 1):
                    self.optical_fallbacks += 1
                    self.optical_fallback_seq = int(fr["seq"])
                    self.optical_fallback_t_dev_ms = int(fr.get("t_dev_ms") or 0)
                    request_status = getattr(self._rx, "request_optical_status", None)
                    if request_status is not None:
                        request_status()
                self.fnirs_version_seen = version
            if fr.get("fnirs_new"):
                self.fnirs_new_frames += 1
            seq, tick = int(fr["seq"]), int(fr.get("t_dev_ms") or 0)
            if tick <= 0:
                continue
            if self._first_dev_seq is None:
                self._first_dev_seq, self._first_dev_tick = seq, tick
            elif ((seq - self._last_dev_seq) & 0xFFFFFFFF) > 0x7FFFFFFF:
                self._first_dev_seq, self._first_dev_tick = seq, tick
            self._last_dev_seq, self._last_dev_tick = seq, tick
        if frames:
            self.n_frames += len(frames)
            now = time.time()
            if self._t_first is None:
                self._t_first = now
            self._t_last = now
        return frames

    def measured_fps(self) -> float:
        """实测帧率：优先用帧内设备时钟, 没有才回退挂钟。

        设备时钟口径 = 帧序号跨度 / 帧内单调毫秒跨度, 反映设备真实出帧率,
        与 PC 侧 UI 调度/成批出队无关。旧实现只对 UDP+target_ip 用它,
        串口链路退回挂钟, 真机 1000SPS 板卡被显示成 993.9Hz —— 现场误判
        为下位机丢帧, 但同段记录 seq 零缺口、设备时钟算出 998Hz。

        注意这里不把值凑到 1000：设备真发多少就显示多少。要改变真实采样率
        是下位机固件的事, 上位机只能准确测量, 不能伪造帧或抹平抖动。
        """
        if self._first_dev_seq is not None and self._last_dev_seq is not None:
            seq_span = (self._last_dev_seq - self._first_dev_seq) & 0xFFFFFFFF
            tick_span = (self._last_dev_tick - self._first_dev_tick) & 0xFFFFFFFF
            if seq_span and tick_span:
                return seq_span * 1000.0 / tick_span
        if self._t_first is None or self._t_last is None or self.n_frames < 2:
            return 0.0
        span = self._t_last - self._t_first
        return (self.n_frames - 1) / span if span > 0 else 0.0

    def stats(self) -> dict:
        d = self._rx.stats()
        optical = " ".join(d.get(k) or "" for k in
                           ("optical_status_raw", "optical_anchor_raw", "optical_time_raw"))
        if optical.strip():
            d["fnirs_counters"] = parse_fnirs_counters(optical)
        if self._v04_warning:
            d["error"] = self._v04_warning
        d.update({
            "frames": self.n_frames,
            "pending_batches": self._batches.qsize(),
            "crc_bad": self.n_crc_bad,
            "hdr_bad": self.n_hdr_bad,
            "fnirs_version": self.fnirs_version_seen,
            "fnirs_new_frames": self.fnirs_new_frames,
            "optical_fallbacks": self.optical_fallbacks,
            "optical_fallback_seq": self.optical_fallback_seq,
            "optical_fallback_t_dev_ms": self.optical_fallback_t_dev_ms,
            "fnirs_phase_unlocked": self.fnirs_phase_unlocked,
            "fnirs_phase_unlocked_frames": self.fnirs_phase_unlocked_frames,
            "fps": round(self.measured_fps(), 1),
            "buffered_bytes": len(self._buf),
            "dump": str(self._dump.path) if self._dump else None,
        })
        if self._replay is not None:
            d.update(self._replay.stats())
        return d


# --------------------------------------------------------------------------
# dry: 录制字节回放(B1 脱机门禁的输入)
# --------------------------------------------------------------------------
class DrySource(Source):
    """回放一个录制好的原始字节文件, 按可配置的分块大小喂解析器。

    chunk_sizes 默认故意不是帧长的整数倍, 用来复现"帧头被 recv 边界切开"这个真实故障。
    """

    kind = "dry"

    def __init__(self, path: Union[str, Path], chunk_sizes: tuple[int, ...] = (1471, 37, 2048, 5, 900)):
        self.path = Path(path)
        self._data = self.path.read_bytes()
        self._pos = 0
        self._buf = bytearray()
        self._v04_assembler = device_frame.V04RoundAssembler()
        self._chunk_idx = 0
        self._chunk_sizes = list(chunk_sizes) or [1024]
        self.frames_read = 0

    @property
    def exhausted(self) -> bool:
        return self._pos >= len(self._data)

    def poll_frames(self) -> list[dict]:
        if self.exhausted:
            return []
        n = self._chunk_sizes[self._chunk_idx % len(self._chunk_sizes)]
        self._chunk_idx += 1
        self._buf += self._data[self._pos:self._pos + n]
        self._pos += n
        frames = [contract.frame_to_ui_dict(contract.from_protocol(
                      self._v04_assembler.consume(df)))
                  for df in parse_stream(self._buf) if df.crc_ok and df.header_ok]
        self.frames_read += len(frames)
        return frames


# --------------------------------------------------------------------------
# 工厂 + CLI
# --------------------------------------------------------------------------
def make_source(kind: str = "real", **kw) -> Source:
    # 帧布局与增益折算在这里统一设定: 三种来源(sim/real/dry)都必须同源,
    # 否则仿真按 4 通道组帧、真机按 6 通道切帧, 现场会对不上还找不到原因。
    device_frame.configure(
        layout=kw.get("protocol") or None,
        gain=kw.get("eeg_gain") or None,
        vref=kw.get("eeg_vref") or None,
        preamp_gain=kw.get("eeg_preamp_gain") or None,
    )
    kind = (kind or "real").lower()
    if kind == "sim":
        return SimSource(**{k: v for k, v in kw.items() if k in ("eeg_fs", "fnirs_fs", "seed")})
    # real 之外, 也允许直接写链路名: --source=tcp-client / --source=serial
    if kind in ("real", "udp", "tcp", "tcp-client", "serial", "uart", "com"):
        opts = {k: v for k, v in kw.items()
                if k in ("port", "proto", "host", "com", "baud", "raw_dump",
                         "target_ip", "udp_replay", "eeg_input")}
        if kind != "real":
            opts["proto"] = kind
        return RealSource(**opts)
    if kind == "dry":
        if "path" not in kw or not kw["path"]:
            raise SystemExit("--source=dry 需要 --replay=<录制字节文件路径>")
        return DrySource(kw["path"])
    # 文本行链路(有线固件的 ASCII 输出)。不是 AA55 二进制帧, 解析路径完全不同,
    # 因此不经过 device_frame.configure 的布局/增益折算。
    if kind in ("text", "serial-text", "firewater"):
        # 给了 --replay 就走文件回放, 否则开串口
        if kw.get("path"):
            from text_source import TextFileSource
            return TextFileSource(kw["path"])
        from text_source import TextSource
        return TextSource(com=kw.get("com") or DEFAULT_COM, baud=kw.get("baud") or DEFAULT_BAUD,
                          raw_dump=kw.get("raw_dump"))
    if kind in ("text-file", "textfile"):
        from text_source import TextFileSource
        if "path" not in kw or not kw["path"]:
            raise SystemExit("--source=text-file 需要 --replay=<文本文件路径>")
        return TextFileSource(kw["path"])
    raise SystemExit(f"未知 --source={kind}, 可选 sim / real / dry / text / text-file")


def parse_argv(argv: list[str], base: Optional[dict] = None) -> dict:
    """极简参数解析, 不引入 argparse 依赖(3 档 source + 四种链路 + 回放文件)。

    base: 来自 config/run.json 的默认值, 命令行参数覆盖它。这样"双击 exe"
          也能连真机, 不必每次都敲命令行。
    """
    # 默认四板 v04 变长帧；同一解码器兼容启动期间的旧 100B 帧。
    # 合成数据必须显式 --source=sim,
    # 避免现场"看到波形在动就以为板子通了"。(2026-11-12)
    out = {"source": "real", "port": DEFAULT_PORT, "proto": "serial", "replay": None,
           "extra_cols": False, "headless": False,
           "host": DEFAULT_HOST, "target_ip": "", "com": DEFAULT_COM, "baud": DEFAULT_BAUD,
           "raw_dump": None,
           # 帧布局与 ADS1299 增益: 合同 F2 要求折算系数随增益联动, 所以增益必须是配置项
           "protocol": "fw04", "eeg_gain": 24.0, "eeg_vref": 4.5,
           # 合同 A3 前置 INA333 G=1000±5%（硬件固定值）。显示值要折算到电极端,
           # 必须除以它; 漏除就是所有 EEG 数值大 1000 倍。
           "eeg_preamp_gain": 1000.0,
           # 默认不启动即连，参数预填后等"连接并采集"按钮；要旧行为需显式 --auto-connect。
           "auto_connect": False}
    if base:
        for k, v in base.items():
            if k in out and v is not None:
                out[k] = type(out[k])(v) if isinstance(out[k], (int, float)) and not isinstance(out[k], bool) else v
    for a in argv:
        if a.startswith("--source="):
            out["source"] = a.split("=", 1)[1]
        elif a.startswith("--port="):
            out["port"] = int(a.split("=", 1)[1])
        elif a.startswith("--proto="):
            out["proto"] = a.split("=", 1)[1]
        elif a.startswith("--host="):
            out["host"] = a.split("=", 1)[1]
        elif a.startswith("--target-ip="):
            out["target_ip"] = a.split("=", 1)[1]
        elif a.startswith("--com="):
            out["com"] = a.split("=", 1)[1]
        elif a.startswith("--baud="):
            out["baud"] = int(a.split("=", 1)[1])
        elif a.startswith("--raw-dump="):
            out["raw_dump"] = a.split("=", 1)[1]
        elif a.startswith("--protocol="):
            out["protocol"] = a.split("=", 1)[1]
        elif a.startswith("--eeg-gain="):
            out["eeg_gain"] = float(a.split("=", 1)[1])
        elif a.startswith("--eeg-vref="):
            out["eeg_vref"] = float(a.split("=", 1)[1])
        elif a.startswith("--preamp-gain="):
            out["eeg_preamp_gain"] = float(a.split("=", 1)[1])
        elif a.startswith("--replay="):
            out["replay"] = a.split("=", 1)[1]
        elif a == "--extra-cols":
            out["extra_cols"] = True
        elif a == "--headless":
            out["headless"] = True
        elif a == "--auto-connect":
            out["auto_connect"] = True
    return out

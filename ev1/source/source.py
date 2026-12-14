"""数据源三态：sim / real / dry，统一 poll_frames() 接口。"""
from __future__ import annotations

import math
import random
import re
import time
from pathlib import Path
from typing import Optional, Union

from device_frame import pack_frame, parse_stream
import device_frame
import contract
from receivers import DEFAULT_BAUD
from receivers import (OPTICAL_DARK_WATCHDOG_S, OPTICAL_OK_RESET_S)

_RUN_CFG = contract.load_run_config()
DEFAULT_COM = str(_RUN_CFG.get("com") or "")
DEFAULT_PORT = int(_RUN_CFG.get("port") or 5000)

#: 自动选口时用于识别 USB-UART 的描述关键字。只做候选排序，不猜多个设备。
_USB_UART_HINTS = ("cp210x", "ch340", "ch9102", "usb to uart", "usb uart",
                   "usb serial")


def sync_tolerance_us(default: int = 2000) -> int:
    """允许的 EEG/光学同步偏移容差(µs)，来自 config/run.json。

    2026-12-10：下位机主循环与 I²C 完成中断存在超时竞态（交接文档 §1/§7），
    同步抖动会偶尔超差。用户决定先**接收容差内的偏移照常显示**，把竞态排查
    留到后面；这里只是给显示层一个"多大偏移算可接受"的判据，
    **不改任何采样值，也不隐藏超差**——超容差照样告警，只是不再把
    容差内的偏移报成故障。写 0 或留空=关闭容差（任何偏移都算不合格）。
    """
    raw = contract.load_run_config().get("fnirs_sync_tolerance_us", default)
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return default


_SYNC_KEYS = (r"phase_err_us", r"phase_max_us",
              r"skew2_us", r"skew3_us", r"skew4_us")


def parse_sync_offset_us(text: str) -> Optional[int]:
    """从 FNIRS STATUS 回包里取本轮最大同步偏移(µs)；取不到返回 None。

    实测回包字段名见交接文档 §1：`phase_err_us=2`、`phase_max_us=2`、
    `skew2..skew4_us=-2..4`。取各字段绝对值的最大值，任缺一项不影响其余。
    """
    if not text:
        return None
    vals = []
    for key in _SYNC_KEYS:
        for m in re.finditer(rf"\b{key}\s*=\s*(-?\d+)", str(text)):
            vals.append(abs(int(m.group(1))))
    return max(vals) if vals else None


#: 交接文档 §5 要求可见的固件光学计数。按"键名归一化后包含"匹配：
#: 固件可能写 i2c_errors / i2c_err / I2C ERR，写死全名会在换固件版本后
#: 静默变成"一个都没抽到"，现场反而以为没有错误。
_FNIRS_COUNTER_PATTERNS = (
    ("invalid", "invalid"),
    ("overrun", "overrun"),
    ("i2c", "i2c_errors"),
    ("phase_fault", "phase_faults"),
    ("overwrit", "group_overwritten"),
)


def parse_fnirs_counters(text: str) -> dict[str, int]:
    """从 FNIRS STATUS 原文抽 §5 点名的计数；抽不到的键**不出现**。

    不补 0：固件没报这个字段，和报了 0 是两件事。补 0 会让人以为
    "查过了、确实没有溢出"，而实际是这一版固件根本不报。
    """
    out: dict[str, int] = {}
    if not text:
        return out
    for m in re.finditer(r"([A-Za-z][A-Za-z0-9_]*)\s*=\s*(\d+)", str(text)):
        key = m.group(1).lower()
        for frag, name in _FNIRS_COUNTER_PATTERNS:
            if frag in key and name not in out:
                out[name] = int(m.group(2))
                break
    return out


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


# --------------------------------------------------------------------------
# UDP 定点续传：帧序号缺口 -> NACK -> 按序补回
# --------------------------------------------------------------------------
#: 固件 RAM 缓存最近 64 个 UDP 数据报，每报最多 10 个 100B 帧（见
#: 《燃元PCB上下位机通信20261123》V00R01:279-281）。NACK 只请求这个窗口内的帧，
#: 更早的缺口请求了也补不回，只会给 2.4G 链路添堵。
NACK_REPLAY_WINDOW_FRAMES = 64 * 10
#: 固定延迟(帧)。按 config 的 EEG 速率折算毫秒（旧注释写死 500 SPS）。
#: 这里是"恒定延迟"而不是"有缺口才等"：延迟恒定，波形节拍就不会一顿一顿。
NACK_REPLAY_LATENCY_FRAMES = 30
#: 时间兜底：链路速率很低或彻底停发时，按时间把已收帧放出去，不能永久扣住。
NACK_REPLAY_HOLD_S = 0.20
NACK_RETRY_S = 0.04
#: 一次 NACK 最多请求多少帧。请求过大(旧版会一次要几百帧)会让固件把带宽全用来
#: 重传，实时流被挤停——现场表现就是"板子已停发"。
NACK_MAX_REQUEST_FRAMES = 20
NACK_MAX_PENDING = 4096
_U32_MASK = 0xFFFFFFFF
_U32_HALF = 0x80000000


class _ReplayStream:
    """一台设备（一个 Device ID）的序号/补包/停发状态。

    多块板共用一条 UDP 链路时，各自的 seq 都从 0 起。旧实现只有一套 expected，
    第二块板的第一帧就会被判成"序号复位"，把第一块板压着的缓存全部作废 ——
    波形上表现为无故丢一段。交接 §3 要求"不同设备 ID 应分别维护序号、补包"，
    这里就是那份按 ID 分开的状态；补包请求仍走链路级 `NACK,start,end`，
    固件回包不带设备号，这一点不在上位机侧假装解决。
    """

    __slots__ = ("expected", "newest", "pending", "missing",
                 "last_rx_t", "last_nack_t")

    def __init__(self) -> None:
        self.expected: Optional[int] = None
        self.newest: Optional[int] = None
        self.pending: dict[int, dict] = {}
        self.missing: set[int] = set()
        #: 最近一次收到本设备新帧的时刻。停发超过 hold_s 就把缓冲全放出去，
        #: 不能让"板子刚好在缺口处停发"变成永久扣帧。
        self.last_rx_t = 0.0
        self.last_nack_t = 0.0


class UdpReplayBuffer:
    """固定延迟抖动缓冲：按 fw100 帧序号排序，缺口发 NACK，补包插回后整段按序出队。

    固件按帧序号回应 `NACK,start,end`（同文档 V00R01:279-281），并把重传包与
    实时包穿插发送。若直接把乱序补包推给 Monitor14，它会被判成"序号复位"，
    波形和丢包窗口都会被打乱；所以这里先缓冲，按序后再出队。

    关键设计：**延迟恒定**，不是"发现缺口才等"。
    旧写法一遇缺口就把后面所有帧扣住、等 250 ms 超时才一次性放出，
    实测 87% 的取帧节拍拿到 0 帧、单拍一次灌 641 帧，现场就是"一卡一卡"。
    现在缓冲深度恒定在 ``latency_frames`` 帧（按 config 的 EEG 速率折算毫秒），每一拍都稳定出帧；
    缺口在这 60 ms 内补到就插回，补不到就直接跳过去往前推，绝不为了等一帧停住波形。
    """

    def __init__(self, send_nack,
                 latency_frames: int = NACK_REPLAY_LATENCY_FRAMES,
                 hold_s: float = NACK_REPLAY_HOLD_S,
                 retry_s: float = NACK_RETRY_S,
                 window_frames: int = NACK_REPLAY_WINDOW_FRAMES,
                 max_request: int = NACK_MAX_REQUEST_FRAMES):
        self._send_nack = send_nack
        self._latency = max(1, int(latency_frames))
        self._hold_s = float(hold_s)
        self._retry_s = float(retry_s)
        self._window = max(1, int(window_frames))
        self._max_request = max(1, int(max_request))
        #: 每台设备一套序号/补包状态（交接 §3：不同 Device ID 分别维护序号与补包）。
        #: 单设备时只有一个桶，行为与旧实现逐帧一致。
        self._streams: dict[int, "_ReplayStream"] = {}
        self.nack_recovered = 0
        self.nack_late = 0
        self.nack_dups = 0
        self.nack_resets = 0
        self.nack_timeout = 0
        self.nack_giveup_frames = 0
        #: 曾经压住多少帧（诊断"卡顿"用：正常应 <= latency_frames）。
        self.nack_depth_max = 0

    @staticmethod
    def _delta(seq: int, expected: int) -> int:
        return (int(seq) - int(expected)) & _U32_MASK

    def _note_gap(self, st: "_ReplayStream", seq: int, now: float) -> None:
        """记录 expected..seq-1 的缺口，节流发送 NACK（只请求缓存窗口内）。"""
        delta = self._delta(seq, st.expected)
        # expected=10、先看到 seq=11，说明缺的是 10 这一帧：delta 本身就是缺口数。
        if delta <= 0:
            return
        # 一次只请求最近的 max_request 帧：请求过大固件会把带宽全拿去重传，
        # 实时流反而被挤停（现场"板子已停发"）。
        count = min(delta, self._window, self._max_request)
        first_missing = last_missing = None
        # 只把真正没见过的序号记成缺口：同一数据报里靠后的帧已在 pending，
        # 不能因为“先看到 12、后看到 11”就把 11 错记成丢失。
        for k in range(delta - count, delta):
            s = (st.expected + k) & _U32_MASK
            if s in st.pending or s in st.missing:
                continue
            st.missing.add(s)
            if first_missing is None:
                first_missing = s
            last_missing = s
        if first_missing is None:
            return
        start, end = first_missing, last_missing
        # 首次缺口立即发，之后按 retry_s 节流；请求范围已由 max_request 夹住。
        if st.last_nack_t and now - st.last_nack_t < self._retry_s:
            return
        if self._send_nack is not None:
            self._send_nack(start, end)
        st.last_nack_t = now

    def _release(self, st: "_ReplayStream", now: float, out: list[dict]) -> None:
        """按恒定延迟出队：深度到 latency 帧就放，补不到的缺口直接跳过。

        放行的上界是 ``newest - (latency - 1)``，即"最新收到的帧要再压 latency-1 帧"，
        这样无论链路是否有缺口，每一拍吐出的帧数都等于这段时间新到的帧数——
        节拍稳定，不会有"冻住 250 ms 再灌 600 帧"的跳变。
        """
        if not st.pending:
            st.missing.clear()
            return
        depth = self._delta(st.newest, st.expected) + 1
        self.nack_depth_max = max(self.nack_depth_max, depth)
        # 兜底只看"多久没有新帧进来"，不看缓冲里哪个位置有洞：
        # 深处的洞正常下一拍就被追上，用它判断会误整段倾倒，稳态反而抽搐。
        stalled = (now - st.last_rx_t) >= self._hold_s
        if depth < self._latency and not stalled:
            return
        self.nack_timeout += 1 if stalled else 0
        # 兜底时把缺口全部放弃，直接推到最新；否则保留满 latency 帧的缓冲。
        keep = 0 if stalled else (self._latency - 1)
        limit = (st.newest - keep) & _U32_MASK
        span = self._delta(limit, st.expected)
        if span >= _U32_HALF:          # 上界落在 expected 之前，没有可放行的
            return
        for _ in range(span + 1):
            seq = st.expected
            fr = st.pending.pop(seq, None)
            if fr is None:
                # 这一帧在等的时间里没补回来：跳过，时间轴继续往前，不能停住波形。
                st.missing.discard(seq)
                self.nack_giveup_frames += 1
            else:
                if seq in st.missing:
                    st.missing.discard(seq)
                    self.nack_recovered += 1
                out.append(fr)
            st.expected = (seq + 1) & _U32_MASK
        if not st.pending:
            st.missing.clear()

    def flush(self, out: Optional[list[dict]] = None) -> list[dict]:
        """把已收帧立即全部放行（停止采集/切换链路时用，避免尾帧丢在缓冲里）。"""
        own = out is None
        if own:
            out = []
        for dev in sorted(self._streams):
            st = self._streams[dev]
            while st.pending:
                seq = st.expected
                fr = st.pending.pop(seq, None)
                if fr is not None:
                    out.append(fr)
                else:
                    self.nack_giveup_frames += 1
                st.expected = (seq + 1) & _U32_MASK
            st.missing.clear()
        return out

    def feed(self, frames: list[dict]) -> list[dict]:
        now = time.monotonic()
        for fr in frames:
            # 交接 §3：不同 Device ID 分别维护序号。混用一套 expected 时，
            # 第二块板的第一帧会被判成"序号复位"，把第一块板压着的缓存清空。
            dev = int(fr.get("device_id") or 0)
            st = self._streams.get(dev)
            if st is None:
                st = self._streams[dev] = _ReplayStream()
            seq = int(fr.get("seq", 0)) & _U32_MASK
            if st.expected is None:
                st.expected = seq
                st.newest = seq
                st.pending[seq] = fr
                st.last_rx_t = now
                continue
            delta = self._delta(seq, st.expected)
            if delta >= _U32_HALF:
                back = self._delta(st.expected, seq)
                if back <= self._window:
                    # 窗口内迟到：已经放行过的时间轴不能回退，只计数。
                    if seq in st.missing:
                        self.nack_late += 1
                    else:
                        self.nack_dups += 1
                    continue
                # 真复位：旧缓存全部作废，不能把新设备序号当补包吞掉。
                self.nack_resets += 1
                st.pending.clear()
                st.missing.clear()
                st.expected = seq
                st.newest = seq
                st.pending[seq] = fr
                st.last_rx_t = now
                continue
            if seq in st.pending:
                self.nack_dups += 1
                continue
            st.pending[seq] = fr
            st.last_rx_t = now
            if self._delta(seq, st.newest) < _U32_HALF:
                st.newest = seq
            if delta > 0:
                # 有缺口：立刻发 NACK，并用固定延迟窗口等它插回来。
                self._note_gap(st, seq, now)
        out: list[dict] = []
        pending_total = sum(len(s.pending) for s in self._streams.values())
        if pending_total > NACK_MAX_PENDING:
            # 兜底：序号大幅乱跳时不能让缓冲无限长，宁可放弃按序也要先恢复流动。
            self.flush(out)
        else:
            # 每台设备各自按延迟出队；单设备时就是原来的一个循环。
            for dev in sorted(self._streams):
                self._release(self._streams[dev], now, out)
        return out

    def stats(self) -> dict:
        return {
            "nack_recovered": self.nack_recovered,
            "nack_late": self.nack_late,
            "nack_dups": self.nack_dups,
            "nack_resets": self.nack_resets,
            "nack_timeout": self.nack_timeout,
            "nack_giveup_frames": self.nack_giveup_frames,
            "nack_pending": sum(len(s.pending) for s in self._streams.values()),
            "nack_missing": sum(len(s.missing) for s in self._streams.values()),
            # 正常应 <= latency；远大于它说明按序缓冲又在扣帧，波形会看出停顿。
            "nack_depth_max": self.nack_depth_max,
            #: 当前有几台设备在各自维护序号（单板时恒为 1，>1 说明多板同时在发）。
            "nack_devices": len(self._streams),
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
                 udp_replay: bool = True, protocol: str = "fw100"):
        from receivers import make_receiver

        self.proto = proto
        self.protocol = str(protocol or "fw100").lower()
        self.com = com
        self.baud = int(baud)
        self.target_ip = target_ip
        self._rx = make_receiver(proto, port=port, host=host, com=com, baud=baud,
                                 target_ip=target_ip, protocol=self.protocol)
        self.v04 = bool(getattr(self._rx, "v04", False))
        #: v04 分组率：组帧约 400/s（四组各约 100/s），每槽约 100/s。
        #: 不把 bit0 总计叫"fNIRS 采样率"——那是组发布率，不是单槽率。
        self.v04_group_rates: dict[int, float] = {}
        self.v04_slot_rates: list[float] = [0.0] * 10
        self._v04_group_n: dict[int, int] = {}
        self._v04_slot_n: list[int] = [0] * 10
        self._v04_slot_last: list[float] = [0.0] * 10
        self._v04_rate_t0 = 0.0
        self._buf = bytearray()
        self._dump = RawDumper(raw_dump) if raw_dump else None
        self.n_frames = 0
        self.n_crc_bad = 0
        self.n_hdr_bad = 0        # 帧头自报的通道数与配置不符: 说明切帧边界本身就是错的
        self.fnirs_version_seen = 0
        self.fnirs_new_frames = 0
        #: 光学看门狗：只收到暗场帧(版本 01)的起始时刻 / 正常版本的起始时刻。
        #: 用帧里的版本字节判定，只看真实帧，不看界面状态文字。
        self._dark_since = 0.0
        self._ok_since = 0.0
        self.fnirs_phase_unlocked = False
        self.fnirs_phase_unlocked_frames = 0
        #: 容差内放行：多大同步偏移算可接受（µs），0=关闭容差
        self.sync_tolerance_us = sync_tolerance_us()
        self._t_first = None
        self._t_last = None
        self._first_dev_seq = self._first_dev_tick = None
        self._last_dev_seq = self._last_dev_tick = None
        # NACK/按序补包只对当前 ESP raw-fw100 链路启用；TCP/串口/回放不碰。
        self._replay = (UdpReplayBuffer(self._rx.request_replay)
                        if udp_replay and self.proto == "udp" and target_ip
                        and hasattr(self._rx, "request_replay") else None)

    def start(self) -> None:
        self._rx.start()

    def stop(self) -> None:
        try:
            self._rx.stop()
        finally:
            if self._dump:
                self._dump.close()
                self._dump = None

    def _poll_v04(self) -> list[dict]:
        """v04 UDP：接收器已按单数据报逐帧验过 CRC，这里只做契约转换。

        不把 v04 字节塞进 parse_stream —— 那是定长 fw100 的切帧器，
        变长帧交给它必然错位。原始报文仍由 RawDumper 原样留痕。
        """
        out: list[dict] = []
        while True:
            pkt = self._rx.pop()
            if pkt is None:
                break
            if self._dump:
                self._dump.write(pkt.raw)
            for df in pkt.frames:
                if not df.crc_ok:
                    self.n_crc_bad += 1
                    continue
                if not getattr(df, "header_ok", True):
                    self.n_hdr_bad += 1
                    continue
                fr = contract.from_protocol(df, t_host_s=time.time())
                out.append(contract.frame_to_ui_dict(fr))
        return out

    def _note_v04_rates(self, frames: list[dict]) -> None:
        """每槽更新率与组发布率分别统计，绝不混称"fNIRS 采样率"。"""
        now = time.monotonic()
        if not self._v04_rate_t0:
            self._v04_rate_t0 = now
        for fr in frames:
            g = int(fr.get("group_id") or 0)
            self._v04_group_n[g] = self._v04_group_n.get(g, 0) + 1
            for s in (fr.get("slot_mask") or ()):
                s = int(s)
                if 0 <= s < len(self._v04_slot_n):
                    self._v04_slot_n[s] += 1
                    self._v04_slot_last[s] = now
        span = now - self._v04_rate_t0
        if span < 1.0:
            return
        self.v04_group_rates = {g: round(n / span, 1)
                                for g, n in self._v04_group_n.items()}
        self.v04_slot_rates = [round(n / span, 1) for n in self._v04_slot_n]
        self._v04_group_n.clear()
        self._v04_slot_n = [0] * 10
        self._v04_rate_t0 = now

    def poll_frames(self) -> list[dict]:
        if self.v04:
            frames = self._poll_v04()
            if frames:
                self._note_v04_rates(frames)
        else:
            while True:
                chunk = self._rx.pop()
                if chunk is None:
                    break
                if self._dump:
                    self._dump.write(chunk)
                self._buf += chunk
            frames = []
            for df in parse_stream(self._buf):
                if not df.crc_ok:
                    self.n_crc_bad += 1
                    continue
                if not getattr(df, "header_ok", True):
                    self.n_hdr_bad += 1
                    continue
                self.fnirs_phase_unlocked = bool(
                    int(getattr(df, "proto_ver", 0)) == 3 and
                    int(getattr(df, "flags", 0)) & device_frame.FLAG_FNIRS_EEG_UNLOCKED)
                if self.fnirs_phase_unlocked:
                    self.fnirs_phase_unlocked_frames += 1
                fr = contract.from_protocol(df, t_host_s=time.time())
                frames.append(contract.frame_to_ui_dict(fr))
        # 先按 seq 排序/去重，再把补回的帧交给界面；否则固件穿插的重传帧
        # 会被 Monitor14 当成"序号复位"，丢包窗口和波形都被打乱。
        if self._replay is not None:
            frames = self._replay.feed(frames)
        # 所有真机链路都用帧内设备时钟统计帧率：fw100 帧自带 1ms 设备单调时钟，
        # 比挂钟 (n_frames-1)/(t_last-t_first) 更接近真实采样率。挂钟 span 会被
        # UI 逐帧处理抖动/成批出队拉长，真机 1000SPS 板卡被显示成 993.9Hz。
        # 只认真正出队且带有效设备时间的帧；补包迟到/重复不能改首末序号。
        # t_dev_ms<=0 视为老协议未填设备时间，本帧不进设备时钟口径，回退挂钟。
        for fr in frames:
            if fr.get("fnirs_version"):
                self.fnirs_version_seen = int(fr["fnirs_version"])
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
            self._optical_watch(frames)
        return frames

    def _optical_watch(self, frames: list[dict]) -> None:
        """光学掉了就拉回来：连续 OPTICAL_DARK_WATCHDOG_S 只有暗场帧(版本 01)时
        请求重发光学启动。次数上限与间隔由接收器把关，这里只负责"看出问题"。

        依据是帧里的版本字节，不是界面文案；没有请求光学模式(留空)时完全不动，
        免得在只做 EEG 的会话里乱发 FNIRS 命令。
        """
        rx = self._rx
        # v04 帧版本恒为 04（分组帧格式），而定长帧的期望版本是光学模式 02/03。
        # 拿它比大小会把正常 v04 误判成"暗场"并不断重发光学启动 —— 必须退出。
        # v04 的组停更告警由 group_id / 每槽最后样本时间负责，见 stats()。
        if getattr(rx, "v04", False):
            return
        expected = int(getattr(rx, "expected_version", 0) or 0)
        if not expected or not hasattr(rx, "request_optical_restart"):
            return
        vers = [int(f.get("fnirs_version") or 0) for f in frames
                if f.get("fnirs_version")]
        if not vers:
            return
        ver = vers[-1]
        now = time.time()
        if hasattr(rx, "note_optical_alert"):
            rx.note_optical_alert(ver != expected)
        if ver == expected:
            if not self._ok_since:
                self._ok_since = now
            elif now - self._ok_since >= OPTICAL_OK_RESET_S:
                rx.note_optical_ok()
            self._dark_since = 0.0
            return
        self._ok_since = 0.0
        if ver != 1:            # 既非期望版本也非暗场：交给界面报"未按模式运行"
            self._dark_since = 0.0
            return
        if not self._dark_since:
            self._dark_since = now
            return
        if now - self._dark_since >= OPTICAL_DARK_WATCHDOG_S:
            rx.request_optical_restart(
                f"连续 {now - self._dark_since:.0f}s 只收到暗场帧（版本 01）")

    def measured_fps(self) -> float:
        """实测帧率：优先用帧内设备时钟, 没有才回退挂钟。

        设备时钟口径 = 帧序号跨度 / 帧内单调毫秒跨度, 反映设备真实出帧率,
        与 PC 侧 UI 调度/成批出队无关。旧实现只对 UDP+target_ip 用它,
        串口链路退回挂钟, 真机 1000SPS 板卡被显示成 993.9Hz —— 现场误判
        为下位机丢帧, 但同段记录 seq 零缺口、设备时钟算出 998Hz。

        注意这里不把值凑到 1000：设备真发多少就显示多少。要改变真实采样率
        是下位机固件的事, 上位机只能准确测量, 不能伪造帧或抹平抖动。
        """
        if self._first_dev_seq is not None:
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
        # 同步偏移容差判据：只在"固件报了偏移"时说话，报不出偏移不算合格。
        off_us = parse_sync_offset_us(d.get("optical_status_raw") or "")
        # 交接 §5：invalid/overrun/i2c_errors/phase_faults/group_overwritten
        # 拆成字段，不只在链路日志里贴原文。抽不到的键不出现（不是 0）。
        fnirs_counters = parse_fnirs_counters(d.get("optical_status_raw") or "")
        tol = int(getattr(self, "sync_tolerance_us", 0) or 0)
        sync_ok = off_us is not None and (tol <= 0 or off_us <= tol)
        d.update({
            "frames": self.n_frames,
            "crc_bad": self.n_crc_bad,
            "hdr_bad": self.n_hdr_bad,
            "fnirs_version": self.fnirs_version_seen,
            "fnirs_new_frames": self.fnirs_new_frames,
            "fnirs_phase_unlocked": self.fnirs_phase_unlocked,
            "fnirs_phase_unlocked_frames": self.fnirs_phase_unlocked_frames,
            "fnirs_sync_offset_us": off_us,
            "fnirs_sync_tolerance_us": tol,
            "fnirs_sync_ok": sync_ok,
            "fnirs_counters": fnirs_counters,
            "fps": round(self.measured_fps(), 1),
            "buffered_bytes": len(self._buf),
            "dump": str(self._dump.path) if self._dump else None,
        })
        if self._replay is not None:
            d.update(self._replay.stats())
        if self.v04:
            now = time.monotonic()
            d.update({
                "v04": True,
                "v04_protocol": self.protocol,
                "v04_group_rates": dict(self.v04_group_rates),
                "v04_slot_rates": list(self.v04_slot_rates),
                # None = 从未收到该槽的新样本；否则是距上次新样本的秒数。
                "v04_slot_idle_s": [None if not t else round(now - t, 1)
                                    for t in self._v04_slot_last],
            })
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
        frames = [contract.frame_to_ui_dict(contract.from_protocol(df))
                  for df in parse_stream(self._buf) if df.crc_ok and df.header_ok]
        self.frames_read += len(frames)
        return frames


# --------------------------------------------------------------------------
# 工厂 + CLI
# --------------------------------------------------------------------------
def make_source(kind: str = "real", **kw) -> Source:
    # 帧布局与增益折算在这里统一设定: 三种来源(sim/real/dry)都必须同源,
    # 否则仿真按 4 通道组帧、真机按 6 通道切帧, 现场会对不上还找不到原因。
    layout = kw.get("protocol") or None
    if str(layout).lower() == device_frame.V04_PROTOCOL_NAME:
        # v04 是变长分组帧，由 decode_v04_datagram 逐帧定界；
        # 定长布局只适用于 fw100/v1 等旧协议，不能按名字硬塞给 set_layout。
        layout = None
    device_frame.configure(
        layout=layout,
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
                         "target_ip", "udp_replay", "protocol")}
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
    # 默认 real/serial/fw100: 对应当前固件 USART1 的 100 字节二进制帧。
    # 合成数据必须显式 --source=sim,
    # 避免现场"看到波形在动就以为板子通了"。(2026-11-12)
    out = {"source": "real", "port": DEFAULT_PORT, "proto": "serial", "replay": None,
           "extra_cols": False, "headless": False,
           # 启动不自动连接(2026-12-11 用户要求)：打开上位机只预填参数，
           # 等"连接并采集"按钮；要旧行为需显式 --auto-connect。
           "auto_connect": False,
           "host": DEFAULT_HOST, "target_ip": "", "com": DEFAULT_COM, "baud": DEFAULT_BAUD,
           "raw_dump": None,
           # 帧布局与 ADS1299 增益: 合同 F2 要求折算系数随增益联动, 所以增益必须是配置项
           "protocol": "fw100", "eeg_gain": 24.0, "eeg_vref": 4.5,
           # 合同 A3 前置 INA333 G=1000±5%（硬件固定值）。显示值要折算到电极端,
           # 必须除以它; 漏除就是所有 EEG 数值大 1000 倍。
           "eeg_preamp_gain": 1000.0}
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

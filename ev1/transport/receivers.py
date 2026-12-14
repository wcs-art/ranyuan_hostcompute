"""链路接收：WiFi（UDP/TCP 服务端/客户端）+ 串口，只出字节不解析帧。"""
from __future__ import annotations
from typing import Optional, Union

import json
import os
import socket
import struct
import sys
import threading
import time
import ipaddress
import re
from collections import deque
from pathlib import Path

import contract
import device_frame

#: 2026-12-03 新采集板 USART1 3,000,000 baud（EEG 1000 SPS / 100B 帧）。
#: 缺省值从 config/run.json 取，exe 旁配置改了立即生效；找不到配置才退回 3M。
_RUN_CFG = contract.load_run_config()
DEFAULT_BAUD = int(_RUN_CFG.get("baud") or 3_000_000)
DEFAULT_SERIAL_PORT = str(_RUN_CFG.get("com") or "COM3")

# Persist UID-to-slot assignments across reconnects and app restarts. The
# assigned byte is a transport slot, not the STM32's permanent identity.
DEVICE_ID_MAP_PATH = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "RanYuan" / "EV1" / "device_ids.json"
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parents[2] / "config" / "device_ids.json"
)
_device_id_lock = threading.Lock()


#: UDP 单包上限。原值 8192 会在模组攒包时截断(100帧/秒×90B≈9KB), 导致整包 CRC 全错。
MAX_DGRAM = 65535

#: 内核 UDP 接收缓冲(字节)。与 esp_communication_test.py 同口径。
#: 为什么必须有: Windows 默认 UDP 接收缓冲只有几十 KB, 100Hz 批帧(一包最多 10 帧
#: ×100B)在 UI 卡顿/GC/导出文件时会把后续整包丢在**内核层**, 应用连"收到过"都
#: 不知道, 表现成丢包率忽然升高却查不到原因。设 1MB 给约 10 秒的突发余量。
#: 只定义这一处, 两个 UDP 接收器共用, 避免改一处漏一处。
UDP_RCVBUF = 1024 * 1024

#: 接收队列上限(包数)。1000 包≈10 秒的数据, 界面卡顿时不至于无限堆积。
#: 满了会丢最老的一包 —— 这个丢弃必须计数, 不能让 deque(maxlen) 静默吞掉。
QUEUE_MAX = 1000

#: 下位机状态查询间隔(秒)。命令复用同一个串口句柄，不能另开一个口(Windows 串口独占)。
#: 权威命令表：README_UART_COMMANDS.md（下位机提供）。
#:   BAT READ  -> 回包 `IP5356M CHARGE <状态> ...`（含 request/applied/vbus/chg）
#:   EEG STATUS -> 回包 `EEG acquisition=... dropped=<n> ...`（dropped=链路丢样数）
#: 注意 BAT READ 回包前缀是 `IP5356M CHARGE`，不是命令名 `BAT` —— 之前认错前缀
#: 导致"命令发了但一直等待应答"。
STATUS_QUERY_INTERVAL_S = 30.0
POLL_COMMANDS = (b"BAT READ\r\n", b"EEG STATUS\r\n")

#: 光学状态查询间隔(秒)。原来只在开流后 0.5s 问一次，之后永不重发 ——
#: 跑几十分钟后光学掉了，界面只能一直显示"正在等待 FNIRS STATUS 诊断回包"
#: (2026-12-11 19:34 现场就是这句)，诊断信息永远等不到。改成周期问。
OPTICAL_STATUS_INTERVAL_S = 8.0
EEG_STATUS_INTERVAL_S = 20.0

#: 光学看门狗：连续多久（秒）只收到暗场帧（帧版本 01）就判定"光学已停"。
#: 4s = 1000 帧，足够排除个别错帧，又不会让现场干等。
OPTICAL_DARK_WATCHDOG_S = 4.0
#: 自动重发光学启动的次数上限与最小间隔。到上限就停手并明说，不无限重试 ——
#: 一直重试会把"固件真的坏了"伪装成"上位机还在努力"。
OPTICAL_RESTART_MAX_ATTEMPTS = 3
OPTICAL_RESTART_MIN_INTERVAL_S = 20.0
#: 光学恢复正常多久后清零重试计数（避免抖动时每抖一次就多给 3 次机会）
OPTICAL_OK_RESET_S = 30.0
#: 2026-12-07 E3 真机（COM4@3M，EEG 流式与 EEG UART OFF 两种状态各测）：
#: 固件对 BAT READ 一律回 `IP5356M CACHED unavailable while EEG streaming`，
#: 前缀是 IP5356M 而不是 IP5356M CHARGE。只认 CHARGE 会连原文都收不到，界面
#: 恒显"等待 BAT READ 应答"，现场分不清是固件不给还是上位机没发命令。
#: 放宽到 IP5356M；电量数值仍只认带 % 的字段，不会把别的回包当百分比。
BAT_REPLY_PREFIX = b"IP5356M"
#: EEG STATUS 命令的回包以 `EEG acquisition=` 开头（不是命令名 EEG STATUS）。
EEG_REPLY_PREFIX = b"EEG acquisition="


def parse_battery_reply(line: bytes) -> tuple[float, str]:
    """从 `BAT READ` 回包取电量百分比。

    权威回包格式（README_UART_COMMANDS.md:27）是 `IP5356M CHARGE <状态> ...`，
    但文档未给出百分比字段名。2026-11-30 现场更正：`read_result=8` **不是**
    电量信息，不能当 8%。这里只认明确带 `%` 的数值（如 soc=76% / 76%）；
    `read_result`、mV、裸数字一律返回 -1 并保留原文，绝不猜数值。

    字段优先级固定为 `soc=` → `pct=` → 行内第一个带 % 的数。2026-12-01 现场
    出现 `soc=0%`：0 是合法取值，不能当解析失败吞掉，但也不能盲信 —— 是否
    可信由 `contract.battery_conflict_text()` 用 vbat 交叉校验后交给现场判断。
    """
    text = line.decode("ascii", "replace").strip()
    m = (re.search(r"\bsoc\s*=\s*(\d+(?:\.\d+)?)\s*%", text, re.I)
         or re.search(r"\bpct\s*=\s*(\d+(?:\.\d+)?)\s*%", text, re.I)
         or re.search(r"(\d+(?:\.\d+)?)\s*%", text))
    if not m:
        return -1.0, text
    v = float(m.group(1))
    return (v, text) if 0.0 <= v <= 100.0 else (-1.0, text)


def parse_status_reply(line: bytes) -> tuple[Optional[int], str]:
    """从 `EEG STATUS` 回包取下位机丢样数。

    README_UART_COMMANDS.md:49/73: `dropped=<n>` 是 EEG 链路累计丢弃的采样数。
    """
    text = line.decode("ascii", "replace").strip()
    m = re.search(r"\bdropped\s*=\s*(\d+)", text, re.I)
    return (int(m.group(1)), text) if m else (None, text)


class LinkError(RuntimeError):
    """链路打开失败。message 是给现场看的中文原因。"""


class CommandTimeoutError(LinkError):
    """命令已发送，但固件未在限定时间内确认。"""


class ChargeLockError(LinkError):
    """固件明确拒绝 EEG 传输，因为充电禁传正在生效。"""


def _write_serial_command(ser, command: str) -> None:
    """Give the firmware's one-byte UART RX interrupt time to rearm at 3 Mbaud."""
    data = command.encode("ascii") + b"\r\n"
    if int(getattr(ser, "baudrate", 0) or 0) < 3_000_000:
        ser.write(data)
        ser.flush()
        return
    # A separator completes any partial line left by an interrupted session.
    # Flush each byte so the USB-UART driver cannot merge the paced writes.
    for byte in b"\r\n" + data:
        ser.write(bytes((byte,)))
        ser.flush()
        time.sleep(0.001)


def _stop_optical_until_idle(ser, capture: Optional[bytearray] = None,
                             timeout_s: float = 3.0) -> None:
    """HAL_BUSY (hal=2) means cleanup is pending, even though firmware says OK."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        reply = _send_eeg_command(
            ser, "FNIRS OPTICAL STOP",
            re.compile(rb"OK FNIRS OPTICAL STOP hal=[0-9]+\r?\n"),
            max(0.1, min(1.0, deadline - time.monotonic())),
            capture=capture)
        matches = re.findall(rb"OK FNIRS OPTICAL STOP hal=(\d+)\r?\n", reply)
        if matches and int(matches[-1]) == 0:
            return
        if not matches or int(matches[-1]) != 2:
            raise LinkError(f"FNIRS OPTICAL STOP 未完成: {reply[-160:]!r}")
        time.sleep(0.02)
    raise LinkError("FNIRS OPTICAL STOP 一直返回 hal=2，光学清理未完成")


#: 光学启动命令序（交接文档 §5：MODE → 逐源 LED 码 → START）。
#: 开流与"光学掉了以后重发"必须走同一份定义，否则改一处漏一处：
#: 曾经的现场问题就是重连路径少发 LED 码，固件停在 0=暗场。
def _optical_start_sequence(mode: str,
                            led: list[tuple[int, int]]) -> list[tuple[str, Union[bytes, re.Pattern]]]:
    """返回 [(命令, 期望回包)]。LED 回包格式按固件实际格式精确校验。"""
    cmds: list[tuple[str, Union[bytes, re.Pattern]]] = [
        (f"FNIRS MODE {mode}", f"OK FNIRS MODE {mode}".encode("ascii"))]
    for source, pair in enumerate(led, 1):
        cmds.append((f"FNIRS LED {source} {pair[0]} {pair[1]}",
                     re.compile(rb"OK FNIRS LED source=\d+ wave1=\d+ wave2=\d+ preset=1[^\r\n]*\r?\n")))
    cmds.append(("FNIRS OPTICAL START", b"OK FNIRS OPTICAL START"))
    return cmds


#: 充电控制命令与回包格式来自下位机 README_UART_COMMANDS.md:43-44：
#:   CHARGE ON  -> OK/ERR CHARGE ON  result=<u>\r\n
#:   CHARGE OFF -> OK/ERR CHARGE OFF result=<u>\r\n
#: result=0 才是应用成功；result=8 也回 OK，但只是请求已记入 RAM，PMIC 尚未应用。
#: 充电请求只保存在 RAM，重启后回到上电默认 ON。
CHARGE_COMMANDS = {True: "CHARGE ON", False: "CHARGE OFF"}


def parse_charge_reply(received: bytes, on: bool) -> tuple[bool, str]:
    """解析 CHARGE ON/OFF 回包。返回 (是否应用成功, 给现场看的原因)。"""
    name = "ON" if on else "OFF"
    text = received.decode("ascii", "replace")
    m = re.search(r"\b(OK|ERR)\s+CHARGE\s+" + name + r"\s+result\s*=\s*(\d+)",
                  text, re.I)
    if not m:
        return False, f"未收到 CHARGE {name} 的明确回包（原文: {text[:160]!r}）"
    status, result = m.group(1).upper(), int(m.group(2))
    if status == "ERR" or result != 0:
        if result == 8:
            return (False, f"CHARGE {name} result=8：请求已记录，但 PMIC 未处于可操作状态"
                           f"或未发现预期地址，操作未应用")
        return False, f"CHARGE {name} 失败：{status} result={result}"
    return True, f"CHARGE {name} result=0 已应用"


def _send_charge_text(ser, on: bool, timeout_s: float = 3.0) -> tuple[bool, str]:
    """在指定串口上发一条 CHARGE 命令，等带完整 result 的回包。"""
    command = CHARGE_COMMANDS[bool(on)]
    ser.reset_input_buffer()
    _write_serial_command(ser, command)
    deadline = time.monotonic() + timeout_s
    received = bytearray()
    while time.monotonic() < deadline:
        chunk = ser.read(min(max(ser.in_waiting, 1), 512))
        if chunk:
            received.extend(chunk)
            # result 字段可能分块到达；没收全就继续等，不要拿半行判失败。
            if re.search(rb"result\s*=\s*\d+", received):
                return parse_charge_reply(bytes(received), bool(on))
        else:
            time.sleep(0.01)
        del received[:-4096]
    return False, (f"CHARGE {'ON' if on else 'OFF'} 已发送，但 {timeout_s:g}s 内没有收到"
                   f"明确回包（原文: {bytes(received)[:160]!r}）")


def request_charge(com: str, baud: int, on: bool) -> tuple[bool, str]:
    """临时占用控制串口发 CHARGE 命令（UDP/TCP 链路走这条）。

    串口链路不能用这个：Windows 串口独占，另开会 PermissionError，
    必须用 SerialReceiver.send_charge() 复用已打开的句柄。
    """
    try:
        import serial
    except ImportError as exc:
        raise LinkError("发送充电命令需要 pyserial，请安装 pyserial") from exc
    try:
        with serial.Serial(com, int(baud), timeout=0.2, write_timeout=2) as ser:
            return _send_charge_text(ser, bool(on))
    except LinkError:
        raise
    except Exception as exc:  # noqa: BLE001 - 串口异常类型不固定
        raise LinkError(f"控制串口 {com} 打开失败，充电命令未发送: {exc}") from exc


def _send_eeg_command(ser, command: str, expected: Union[bytes, re.Pattern], timeout_s: float,
                      capture: Optional[bytearray] = None, reset: bool = True) -> bytes:
    """在 USART1 上发文本命令并确认固件回复，跳过可能混入的二进制帧。

    capture 不为 None 时把等待 ACK 期间读到的字节原样保存，交给接收器入队；
    reset=False 用于"板子已在连续发帧"的场景，避免为了等 ACK 丢掉帧。
    """
    if reset:
        ser.reset_input_buffer()
    _write_serial_command(ser, command)
    deadline = time.monotonic() + timeout_s
    received = bytearray()
    total_bytes = 0
    while time.monotonic() < deadline:
        chunk = ser.read(min(max(ser.in_waiting, 1), 512))
        if not chunk:
            continue
        received.extend(chunk)
        if capture is not None:
            capture.extend(chunk)
        total_bytes += len(chunk)
        if (expected in received if isinstance(expected, bytes)
                else expected.search(received) is not None):
            return bytes(received)
        if b"ERR DEVICE" in received:
            raise LinkError(f"固件拒绝 {command}: {bytes(received[-160:])!r}")
        if command.startswith("FNIRS ") and b"ERR FNIRS" in received:
            raise LinkError(f"固件拒绝 {command}: {bytes(received[-160:])!r}")
        if b"ERR EEG UART blocked by charge lock" in received or \
                b"ERR EEG OUTPUT UDP result=6" in received:
            raise ChargeLockError("充电禁传正在生效")
        if b"ERR EEG OUTPUT" in received:
            tail = received.split(b"ERR EEG OUTPUT", 1)[1].split(b"\n", 1)[0]
            raise LinkError(f"固件拒绝 {command}: ERR EEG OUTPUT{tail.decode('ascii', 'replace')}")
        if b"ERR CHARGE OFF result=" in received or b"OK CHARGE OFF result=8" in received:
            line = received.split(b"CHARGE OFF result=", 1)[1].split(b"\n", 1)[0].strip()
            raise LinkError(f"CHARGE OFF 未实际生效 (result={line.decode('ascii', 'replace')})；请检查电源管理芯片")
        del received[:-4096]
    reason = ("固件把控制命令判成 UNKNOWN；其 UART RX 可能漏字节或保留了残缺命令"
              if b"ERR UNKNOWN COMMAND" in received else
              "固件没有返回确认；请检查其 UART RX 接收状态")
    raise CommandTimeoutError(f"{command} 已发送，但 {timeout_s:g}s 内没有收到固件确认"
                              f"（期间收到 {total_bytes} 字节，尾部原文: {bytes(received[-160:])!r}）；"
                              + reason)


def _device_id_for_uid(uid: str) -> tuple[int, dict[str, int]]:
    """Find an existing slot or reserve the lowest free slot for one MCU UID."""
    path = DEVICE_ID_MAP_PATH
    try:
        mapping = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError) as exc:
        raise LinkError(f"设备 ID 映射文件无法读取: {path}: {exc}") from exc
    if not isinstance(mapping, dict) or any(
        not isinstance(key, str) or not re.fullmatch(r"[0-9A-F]{24}", key)
        or type(slot) is not int or slot not in range(1, 9)
        for key, slot in mapping.items()
    ) or len(set(mapping.values())) != len(mapping):
        raise LinkError(f"设备 ID 映射文件有重复或非法编号: {path}")
    if uid in mapping:
        return mapping[uid], mapping
    free = next((slot for slot in range(1, 9) if slot not in mapping.values()), None)
    if free is None:
        raise LinkError("已有 8 个设备 UID 占用全部槽号；请检查 config/device_ids.json")
    mapping[uid] = free
    return free, mapping


def _save_device_ids(mapping: dict[str, int]) -> None:
    path = DEVICE_ID_MAP_PATH
    temporary = path.with_suffix(".json.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(mapping, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
        os.replace(temporary, path)
    except OSError as exc:
        raise LinkError(f"无法保存设备 ID 映射: {path}: {exc}") from exc


def _assign_device_id(ser, capture: Optional[bytearray] = None,
                      reset: bool = True) -> tuple[str, int]:
    """Identify a board, assign its stable 1..8 slot, and require firmware ACK."""
    pattern = re.compile(rb"DEVICE UID ([0-9A-Fa-f]{24}) id=[0-8]\r?\n")
    raw = _send_eeg_command(ser, "DEVICE UID", pattern, 3.0,
                            capture=capture, reset=reset)
    found = pattern.search(raw)
    if found is None:
        raise LinkError(f"固件 DEVICE UID 回包格式无效: {raw[-160:]!r}")
    uid = found.group(1).decode("ascii").upper()
    with _device_id_lock:
        slot, mapping = _device_id_for_uid(uid)
        _send_eeg_command(ser, f"DEVICE ID SET {slot}",
                          f"OK DEVICE ID id={slot}\r\n".encode("ascii"), 3.0,
                          capture=capture, reset=reset)
        _save_device_ids(mapping)
    return uid, slot


def _start_eeg_with_charge_unlock(ser, command: str, expected: bytes,
                                  timeout_s: float,
                                  capture: Optional[bytearray] = None,
                                  reset: bool = True) -> None:
    """只在固件明确报告充电禁传时关闭充电，并确认应用后重试。"""
    try:
        _send_eeg_command(ser, command, expected, timeout_s, capture, reset)
    except ChargeLockError:
        _send_eeg_command(ser, "CHARGE OFF", b"OK CHARGE OFF result=0", 3.0,
                          capture, reset)
        try:
            _send_eeg_command(ser, command, expected, timeout_s, capture, reset)
        except ChargeLockError as exc:
            raise LinkError("已发送 CHARGE OFF，但固件仍禁止 EEG 传输；请检查 BAT READ 和电源状态") from exc


def _boot_log_offset(raw: bytes) -> int:
    """定位最近一次启动自检日志，避免把旧的 CMD READY 当成这次启动完成。"""
    return max(raw.rfind(marker) for marker in
               (b"BOOT reset=", b"AFE4404 BOOT RESET", b"LED_VISUAL"))


def _wait_for_command_ready(ser, observed: bytes, capture: bytearray,
                            timeout_s: float = 45.0) -> None:
    """固件点灯自检期间不能处理命令；等待 AppUartCommand_Init 的就绪行。"""
    trace = bytearray(observed)
    marker = _boot_log_offset(trace)
    if marker >= 0 and b"CMD READY;" in trace[marker:]:
        return
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        chunk = ser.read(min(max(ser.in_waiting, 1), 512))
        if not chunk:
            continue
        capture.extend(chunk)
        trace.extend(chunk)
        marker = _boot_log_offset(trace)
        if marker >= 0 and b"CMD READY;" in trace[marker:]:
            return
        del trace[:-4096]
    raise LinkError("固件正在启动光学板自检，但未等到 CMD READY；"
                    f"请检查固件是否完成启动（日志尾部: {bytes(trace[-160:])!r}）")


def request_eeg_udp_mode(com: str, baud: int) -> None:
    """临时占用控制串口，确认切到 UDP 后立即释放，供无线接收器使用。"""
    try:
        import serial
    except ImportError as exc:
        raise LinkError("切换 UDP 模式需要 pyserial，请安装 pyserial") from exc
    try:
        with serial.Serial(com, baud, timeout=0.2, write_timeout=2) as ser:
            _start_eeg_with_charge_unlock(ser, "EEG OUTPUT UART",
                                          b"OK EEG OUTPUT UART result=0", 8.0)
            _send_eeg_command(ser, "EEG UART OFF", b"OK EEG UART OFF", 3.0)
            _assign_device_id(ser)
            _start_eeg_with_charge_unlock(
                ser, "EEG OUTPUT UDP", b"OK EEG OUTPUT UDP result=0", 8.0)
    except LinkError:
        raise
    except Exception as exc:
        raise LinkError(f"控制串口 {com} 无法发送 EEG OUTPUT UDP: {exc}") from exc


class _ByteReceiver:
    """所有接收器的公共骨架: 队列 + 统计 + 停止。"""

    kind = "base"

    def __init__(self, bufsize: int = MAX_DGRAM):
        self.bufsize = int(bufsize)
        self.q: deque[bytes] = deque(maxlen=QUEUE_MAX)
        self.running = False
        self.error: Optional[str] = None
        self.n_packets = 0
        self.n_bytes = 0
        #: 队列满被丢掉的包数与字节数。deque(maxlen) 原本静默丢最老的包,
        #: 现场只看到"波形断了一段"却查不到原因; 现在每丢一包都记账。
        self.n_queue_dropped = 0
        self.n_queue_dropped_bytes = 0
        self.last_rx_t: float = 0.0
        self._sk = None

    # --- 供子类调用 ---
    def _push(self, data: bytes) -> None:
        if not data:
            return
        if len(self.q) >= self.q.maxlen:
            victim = self.q[0]
            self.n_queue_dropped += 1
            self.n_queue_dropped_bytes += len(victim)
        self.q.append(data)
        self.n_packets += 1
        self.n_bytes += len(data)
        self.last_rx_t = time.time()

    # --- 对外接口(与旧版兼容) ---
    def pop(self) -> Optional[bytes]:
        return self.q.popleft() if self.q else None

    def stats(self) -> dict:
        idle = None if not self.last_rx_t else round(time.time() - self.last_rx_t, 1)
        return {
            "link": self.kind,
            "running": self.running,
            "packets": self.n_packets,
            "bytes": self.n_bytes,
            "idle_s": idle,
            "queued": len(self.q),
            "queue_dropped": self.n_queue_dropped,
            "queue_dropped_bytes": self.n_queue_dropped_bytes,
            "error": self.error,
        }

    def stop(self) -> None:
        self.running = False
        sk, self._sk = self._sk, None
        if sk is not None:
            try:
                sk.close()
            except OSError:
                pass


class UdpReceiver(_ByteReceiver):
    """UDP 监听。模组主动往本机端口发字节。"""

    kind = "udp"

    def __init__(self, port: int = 5000, host: str = "0.0.0.0", bufsize: int = MAX_DGRAM):
        super().__init__(bufsize)
        self.port = int(port)
        self.host = host
        #: 内核实际给的接收缓冲字节数; start() 后回读, 0 表示尚未设置。
        self.rcvbuf = 0

    def stats(self) -> dict:
        d = super().stats()
        d["rcvbuf"] = self.rcvbuf
        return d

    def start(self) -> None:
        if self.running:  # 幂等: 入口与界面可能各调一次
            return
        sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # 必须在 bind 之前设: 缓冲满了内核直接丢包, 应用层完全不知情。
            # getsockopt 回读实际值(Windows 可能按实现放大/缩小), 让现场核对是否生效。
            sk.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, UDP_RCVBUF)
            self.rcvbuf = int(sk.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF))
            sk.bind((self.host, self.port))
        except OSError as e:
            sk.close()
            raise LinkError(
                f"UDP {self.port} 端口无法监听: {e}。"
                f"常见原因: 端口已被别的程序占用, 或该端口被系统保留。"
                f"换一个端口(--port=5001)再试。"
            ) from e
        sk.settimeout(0.5)
        self._sk = sk
        self.running = True
        self.error = None

        def _loop() -> None:
            while self.running:
                try:
                    data, _ = sk.recvfrom(self.bufsize)
                except socket.timeout:
                    continue
                except OSError as e:
                    if self.running:
                        self.error = f"UDP 接收中断: {e}"
                    break
                self._push(data)

        threading.Thread(target=_loop, daemon=True, name="udp-rx").start()


class EspUdpReceiver(_ByteReceiver):
    """当前 ESP8285 固件：从同一本机 UDP 端口发 HELLO/START 并接收 100B 批帧。"""

    kind = "udp-eeg"

    def __init__(self, target_ip: str, port: int = 5000, bufsize: int = MAX_DGRAM,
                 status_com: Optional[str] = None, status_baud: int = DEFAULT_BAUD,
                 protocol: str = "fw100"):
        super().__init__(bufsize)
        # fw_v04_udp 是显式选择：不因为"数据是 AA55"就自动切，避免旧 100B
        # 链路被 v04 解析器误读、或 v04 被定长解析器切成垃圾帧。
        self.protocol = str(protocol or "fw100").lower()
        self.v04 = self.protocol == device_frame.V04_PROTOCOL_NAME
        self.v04_bad_packets = 0
        self.v04_error_counts: dict[str, int] = {}
        try:
            self.target_ip = str(ipaddress.IPv4Address(target_ip))
        except ipaddress.AddressValueError as exc:
            raise LinkError(f"ESP IP 不是有效的 IPv4 地址: {target_ip!r}") from exc
        self.port = int(port)
        if self.target_ip == "0.0.0.0" or not 1 <= self.port <= 65535:
            raise LinkError("请填写 ESP 的实际 IPv4 地址和 1～65535 的 UDP 端口")
        self.target = (self.target_ip, self.port)
        self.local_ip = ""
        self.local_port = 0
        self.phase = "未连接"
        self.test_sequences: set[int] = set()
        self.test_packets = 0
        self.invalid_packets = 0
        self.foreign_packets = 0
        self.port_unreachable = 0
        self.reconnects = 0
        #: UDP 定点续传：发/收统计均由这里唯一计数，界面只读。
        self.nack_sent = 0
        self.nack_send_fail = 0
        self.last_send_fail = None
        self.last_dropped = None
        self._last_hello = 0.0
        self._last_test_rx = 0.0
        self._last_start = 0.0
        self._last_eeg = 0.0
        self._streaming = False
        #: 内核实际给的接收缓冲字节数; start() 后回读。
        self.rcvbuf = 0
        #: UDP 只传 EEG；电量/下位机丢包仍走 USART1，这里挂一个只读状态串口。
        self.status_probe = (StatusSerialProbe(status_com, status_baud)
                             if status_com else None)

    @property
    def battery_pct(self) -> float:
        return self.status_probe.battery_pct if self.status_probe else -1.0

    @property
    def battery_raw(self) -> str:
        return self.status_probe.battery_raw if self.status_probe else ""

    @property
    def query_error(self) -> str:
        return self.status_probe.query_error if self.status_probe else ""

    def request_replay(self, start_seq: int, end_seq: int) -> bool:
        """发 `NACK,start,end` 请求固件按帧序号补传，返回是否真的发出。

        格式依据《燃元PCB上下位机通信20261123》V00R01:279-281 与
        esp_communication_test.py:360：ASCII、无行结束符、发到 HELLO 同一目标。
        失败必须计数，不静默吞掉。
        """
        if not self.running or self._sk is None:
            self.nack_send_fail += 1
            return False
        payload = f"NACK,{int(start_seq) & 0xFFFFFFFF},{int(end_seq) & 0xFFFFFFFF}".encode("ascii")
        before = self.error
        self._send(payload)
        if self.error is not None and self.error != before:
            self.nack_send_fail += 1
            return False
        self.nack_sent += 1
        return True

    def request_battery(self) -> str:
        """右下角链路行与串口口径一致：通过控制串口发 BAT READ。"""
        if self.status_probe is None:
            return "电量 --%（UDP 模式未指定控制串口，无法查下位机）"
        self.status_probe.request_battery()
        return "已发 BAT READ，等待新回包（旧诊断已清除）"

    def _wireless_ip(self) -> str:
        """只选与 ESP 同网段、已连接的无线 IPv4，避免双网卡时走有线。"""
        try:
            import psutil
        except ImportError as exc:
            raise LinkError("EEG UDP 需要 psutil 来识别无线网卡，请安装 psutil") from exc

        names = ("wlan", "wi-fi", "wifi", "wireless", "无线")
        target = ipaddress.IPv4Address(self.target_ip)
        addresses = psutil.net_if_addrs()
        for name, state in psutil.net_if_stats().items():
            if not state.isup or not any(part in name.lower() for part in names):
                continue
            for addr in addresses.get(name, ()):
                if addr.family != socket.AF_INET or not addr.netmask:
                    continue
                try:
                    local = ipaddress.IPv4Address(addr.address)
                    network = ipaddress.IPv4Network(
                        f"{addr.address}/{addr.netmask}", strict=False)
                except ipaddress.AddressValueError:
                    continue
                if not local.is_link_local and target in network:
                    return str(local)
        raise LinkError(
            f"没有找到与 ESP {self.target_ip} 同网段且已连接的无线网卡；"
            "请连接 WLAN 后重试，EEG UDP 不会改走以太网")

    def _send(self, payload: bytes) -> None:
        sk = self._sk
        if sk is None:
            return
        try:
            sk.sendto(payload, self.target)
        except OSError as exc:
            if self.running:
                self.error = f"发送 {payload.decode('ascii')} 失败: {exc}"

    def _hello(self, reset_tests: bool = False) -> None:
        # 重发 HELLO 时保留已收到的序号，避免少量 UDP 丢包让握手永远达不到 10/10。
        # 仅首次连接和流中断后的新一轮握手清空旧序号。
        if reset_tests:
            self.test_sequences.clear()
            self._last_test_rx = 0.0
            self._last_start = 0.0
        self._streaming = False
        self.phase = "等待测试包"
        self._send(b"HELLO")
        self._last_hello = time.monotonic()

    def _start_stream(self) -> None:
        self._send(b"START")
        self._last_start = time.monotonic()
        self.phase = "等待 EEG"

    def start(self) -> None:
        if self.running:
            return
        self.local_ip = self._wireless_ip()
        sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # 与 esp_communication_test.py 同口径: 先放大内核缓冲再 bind。
            # 批帧突发时缓冲不足会整包丢在内核层, 只能靠 seq 缺口事后反推。
            sk.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, UDP_RCVBUF)
            self.rcvbuf = int(sk.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF))
            # ESP 把测试包和 EEG 都回送到 HELLO 的来源端口，不能绑定 ESP 的 5000 端口。
            sk.bind((self.local_ip, 0))
            sk.settimeout(0.2)
        except OSError as exc:
            sk.close()
            raise LinkError(f"本机 UDP 接收端口无法打开: {exc}") from exc
        self._sk = sk
        self.local_port = sk.getsockname()[1]
        self.running = True
        self.error = None
        self._hello(reset_tests=True)
        threading.Thread(target=self._loop, daemon=True, name="esp-udp-rx").start()
        if self.status_probe is not None:
            self.status_probe.start()

    def _loop(self) -> None:
        sk = self._sk
        while self.running:
            now = time.monotonic()
            # 固件逐个发送测试包，发送过程可能超过 5 秒；有新序号到达就等待。
            if (len(self.test_sequences) < 10 and
                    now - max(self._last_hello, self._last_test_rx) >= 5.0):
                self._hello()
            elif len(self.test_sequences) == 10 and not self._streaming and now - self._last_start >= 1.0:
                self._start_stream()
            elif self._streaming and now - self._last_eeg >= 3.0:
                self.reconnects += 1
                self._hello(reset_tests=True)
            try:
                data, addr = sk.recvfrom(self.bufsize)
            except socket.timeout:
                continue
            except OSError as exc:
                if getattr(exc, "winerror", None) == 10054 or exc.errno == 10054:
                    # Windows 会把对端端口不可达报告给下一次 recvfrom；继续重试 HELLO。
                    self.port_unreachable += 1
                    continue
                if self.running:
                    self.error = f"UDP 接收中断: {exc}"
                break
            self._handle_datagram(data, addr)
        self.running = False

    def _handle_datagram(self, data: bytes, addr: tuple[str, int]) -> None:
        # ESP 的回包源端口由模组 socket 决定；与联调脚本一致，只核对来源 IP。
        if addr[0] != self.target_ip:
            self.foreign_packets += 1
            return
        if len(data) in (16, 32, 48) and data[:4] == b"RY\x01\x01":
            seq, _, marker = struct.unpack_from("<III", data, 4)
            if marker != 0xA55A3CC3 or seq >= 10:
                self.invalid_packets += 1
                return
            self.test_packets += 1
            if seq not in self.test_sequences:
                self._last_test_rx = time.monotonic()
            self.test_sequences.add(seq)
            if len(data) >= 32:
                self.last_send_fail, _, _, self.last_dropped = struct.unpack_from("<IIII", data, 16)
            if len(self.test_sequences) == 10 and not self._last_start:
                self._start_stream()
            return
        if len(self.test_sequences) < 10:
            self.invalid_packets += 1
            return
        if self.v04:
            # 交接 §3：一个数据报 = 数条变长 v04 帧拼接，不能用 %100 判错。
            # 在这里就逐条验边界/设备/版本/CRC，坏帧不过关；不把坏报文尾部
            # 留给下一包拼接（拼出来的"合法帧"无法证明真存在）。
            res = device_frame.decode_v04_datagram(data)
            res.raw = data
            if res.error_counts:
                self.v04_bad_packets += 1
                for kind, n in res.error_counts.items():
                    self.v04_error_counts[kind] = self.v04_error_counts.get(kind, 0) + n
            if not res.frames:
                self.invalid_packets += 1
                return
            self._streaming = True
            self.phase = "接收 v04"
            self._last_eeg = time.monotonic()
            self.error = None
            self._push(res)
            return
        if len(data) < 100 or len(data) % 100 or data[:2] != b"\xAA\x55":
            self.invalid_packets += 1
            return
        self._streaming = True
        self.phase = "接收 EEG"
        self._last_eeg = time.monotonic()
        self.error = None
        self._push(data)  # 一包可包含 1～10 个完整帧；后续统一走 fw100 CRC 解包。

    def stats(self) -> dict:
        info = super().stats()
        info.update({"peer": f"{self.target_ip}:{self.port}",
                     "local_ip": self.local_ip,
                     "local_port": self.local_port, "phase": self.phase,
                     "tests": len(self.test_sequences), "test_packets": self.test_packets,
                     "protocol": self.protocol,
                     "v04_bad_packets": self.v04_bad_packets,
                     "v04_errors": dict(self.v04_error_counts),
                     "invalid_packets": self.invalid_packets,
                     "foreign_packets": self.foreign_packets,
                     "port_unreachable": self.port_unreachable,
                     "reconnects": self.reconnects,
                     "nack_sent": self.nack_sent,
                     "nack_send_fail": self.nack_send_fail,
                     "rcvbuf": self.rcvbuf,
                     "mcu_send_fail": self.last_send_fail,
                     "mcu_dropped": self.last_dropped})
        if self.status_probe is not None:
            # 状态串口的字段覆盖 UDP 测试包里的顺带值；与串口模式同一口径。
            probe = self.status_probe.stats()
            probe_dropped = probe.pop("mcu_dropped", None)
            info.update(probe)
            if probe_dropped is not None:
                info["mcu_dropped"] = probe_dropped
        return info

    def stop(self) -> None:
        if self.running and self._sk is not None and self.test_sequences:
            self._send(b"STOP")
        super().stop()
        if self.status_probe is not None:
            self.status_probe.stop()
        self.phase = "已断开"


class TcpReceiver(_ByteReceiver):
    """TCP 服务端。模组配成 TCP Client 主动连过来时用这个。"""

    kind = "tcp"

    def __init__(self, port: int = 5000, host: str = "0.0.0.0", bufsize: int = MAX_DGRAM):
        super().__init__(bufsize)
        self.port = int(port)
        self.host = host
        self.n_clients = 0

    def start(self) -> None:
        if self.running:
            return
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind((self.host, self.port))
            srv.listen(8)
        except OSError as e:
            srv.close()
            raise LinkError(
                f"TCP {self.port} 端口无法监听: {e}。"
                f"常见原因: 端口已被占用。换 --port=5001 再试; "
                f"若模组是 TCP Server 模式, 应改用 --proto=tcp-client。"
            ) from e
        srv.settimeout(0.5)
        self._sk = srv
        self.running = True
        self.error = None

        def _client(c: socket.socket) -> None:
            c.settimeout(0.5)
            self.n_clients += 1
            try:
                while self.running:
                    try:
                        d = c.recv(self.bufsize)
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    if not d:
                        break
                    self._push(d)
            finally:
                self.n_clients -= 1
                try:
                    c.close()
                except OSError:
                    pass

        def _loop() -> None:
            while self.running:
                try:
                    c, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError as e:
                    if self.running:
                        self.error = f"TCP 监听中断: {e}"
                    break
                threading.Thread(target=_client, args=(c,), daemon=True, name="tcp-cli").start()

        threading.Thread(target=_loop, daemon=True, name="tcp-srv").start()


class TcpClientReceiver(_ByteReceiver):
    """TCP 客户端。模组配成 TCP Server 时, 由本机主动连模组 IP。

    断线自动重连(每 1 秒一次), 所以模组重启不需要重启上位机。
    """

    kind = "tcp-client"

    def __init__(self, host: str = "192.168.4.1", port: int = 8080,
                 bufsize: int = MAX_DGRAM, retry_s: float = 1.0):
        super().__init__(bufsize)
        self.host = host or "192.168.4.1"
        self.port = int(port)
        self.retry_s = float(retry_s)
        self.connected = False

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.error = None

        def _loop() -> None:
            while self.running:
                try:
                    c = socket.create_connection((self.host, self.port), timeout=2.0)
                except OSError as e:
                    self.connected = False
                    self.error = (
                        f"连不上模组 {self.host}:{self.port} ({e})。"
                        f"请确认: PC 与模组在同一网段、模组是 TCP Server 模式、端口正确。"
                    )
                    time.sleep(self.retry_s)
                    continue
                c.settimeout(0.5)
                self.connected = True
                self.error = None
                self._sk = c
                try:
                    while self.running:
                        try:
                            d = c.recv(self.bufsize)
                        except socket.timeout:
                            continue
                        except OSError:
                            break
                        if not d:
                            break
                        self._push(d)
                finally:
                    self.connected = False
                    try:
                        c.close()
                    except OSError:
                        pass
                    self._sk = None
                if self.running:
                    self.error = f"与模组 {self.host}:{self.port} 的连接已断开, 正在重连…"
                    time.sleep(self.retry_s)

        threading.Thread(target=_loop, daemon=True, name="tcp-cli-conn").start()

    def stats(self) -> dict:
        d = super().stats()
        d["connected"] = self.connected
        d["peer"] = f"{self.host}:{self.port}"
        return d


#: 2026-12-07 用户确认：电量显示字段就是 `soc=<n>%`（soc = state of charge）。
#: 所以识别电量回包**不能只靠 IP5356M 前缀** —— 固件换回包头（例如 `BAT soc=87%`）
#: 时旧实现会把整条回包丢掉，界面恒显 `--%`。下面 _extract_status_fields 除前缀外
#: 还按 soc=/pct= 字段识别，字段名才是唯一事实源。
BAT_FIELD_RE = re.compile(rb"\b(?:soc|pct)\s*=\s*\d+(?:\.\d+)?\s*%", re.I)


def _ascii_segments(line: bytes) -> list[bytes]:
    """把混着二进制帧的一行切成纯可打印 ASCII 段。

    回包常紧贴在上一帧二进制尾巴后，整行做 ASCII 校验会把回包一起判死。
    """
    segs, cur = [], bytearray()
    for c in line:
        if 0x20 <= c <= 0x7E:
            cur.append(c)
        elif cur:
            segs.append(bytes(cur))
            cur = bytearray()
    if cur:
        segs.append(bytes(cur))
    return segs


def _extract_status_fields(data: bytes, tail: bytes):
    """从混有二进制帧的字节流里摘 ASCII 状态回包。

    串口链路和 UDP 模式的“只读状态串口”共用这里，避免两处复制前缀/校验规则。
    返回 ``(新tail, bat_raw, pct, status_raw, dropped)``；后四项为 None 表示本块
    没有对应回包，调用方不要覆盖上一次状态。

    电量识别两条路（任一命中即认）：`IP5356M` 前缀，或 ASCII 段里出现
    `soc=<n>%` / `pct=<n>%` 字段。字段名是用户 2026-12-07 确认的唯一事实源，
    前缀只是历史回包头，不该决定能不能显示电量。
    """
    buf = tail + data
    # 固件只承诺 BAT READ 命令用 \r\n，回包结尾并没有文档约定。现场实测出现过
    # 只带裸 \r 的回包：旧实现只按 \n 分行，整条回包会永远卡在 tail 里，界面
    # 一直显示"等待 BAT READ 应答"、电量恒为 --%。\r\n 与裸 \r 都当行尾处理；
    # 二进制帧里的 \r 也会被切开，但那些段含非 ASCII，下面会照常过滤掉。
    buf = buf.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    lines = buf.split(b"\n")
    new_tail = lines[-1][-256:]
    bat_raw = None
    pct = None
    status_raw = None
    dropped = None
    for line in lines[:-1]:
        line = line.strip(b"\r")
        # 回包常紧贴在上一帧二进制尾巴后，不能在行首死等命令前缀。
        for prefix in (BAT_REPLY_PREFIX, EEG_REPLY_PREFIX):
            i = line.find(prefix)
            if i < 0:
                continue
            chunk = line[i:]
            if any(c < 0x20 or c > 0x7E for c in chunk):
                continue
            text = chunk.decode("ascii", "replace").strip()
            if prefix == BAT_REPLY_PREFIX:
                pct, _ = parse_battery_reply(chunk)
                bat_raw = text
            else:
                dropped, _ = parse_status_reply(chunk)
                status_raw = text
        # 前缀没命中也要按 soc=/pct= 字段兜底：固件回包头变了也能显示电量。
        if bat_raw is None:
            for seg in _ascii_segments(line):
                if BAT_FIELD_RE.search(seg):
                    pct, _ = parse_battery_reply(seg)
                    bat_raw = seg.decode("ascii", "replace").strip()
                    break
    return new_tail, bat_raw, pct, status_raw, dropped


def _open_serial_handle(com: str, baud: int):
    """只打开串口句柄，不改下位机输出模式。失败抛中文 LinkError。"""
    try:
        import serial  # 延迟导入: 没装 pyserial 也不影响 WiFi 链路
    except ImportError as e:
        raise LinkError("缺少 pyserial, 无法使用 Type-C 串口链路: pip install pyserial") from e
    try:
        return serial.Serial(com, baud, timeout=0.2, write_timeout=2)
    except Exception as e:  # noqa: BLE001 - pyserial 抛的异常类型很杂
        raw = str(e)
        # Windows 串口是独占的: 别的程序正开着这个口时报的是 PermissionError,
        # 现场最常见的元凶就是 VOFA+ / 串口助手 / 另一个上位机实例。
        if "PermissionError" in raw or "拒绝访问" in raw:
            why = (f"串口 {com} 被占用（拒绝访问）。"
                   f"同一个口只能被一个程序打开：请关掉 VOFA+/串口助手/"
                   f"或另一个上位机实例后重试。")
        elif "FileNotFoundError" in raw or "找不到" in raw:
            why = (f"串口 {com} 不存在。线没插好，或口名不是这个"
                   f"（在设备管理器 → 端口(COM 和 LPT) 里看实际编号）。")
        else:
            why = f"串口 {com} 打不开。"
        raise LinkError(f"{why} 原始错误: {raw}") from e


def _led_codes(raw) -> list[tuple[int, int]]:
    """把 config 的 fnirs_led_code 归一成 [(W1码, W2码)] × 4 源。

    接受三种写法（2026-12-10 交接文档 §4.3：正式光学取值必须来自可见配置，
    不能把某次试验用的 25/25 静默写成所有设备的永久默认）：
      - 整数 N        → S1..S4 全部 [N, N]
      - [N, M]        → S1..S4 全部 [N, M]
      - [[a,b],[c,d],[e,f],[g,h]] → 逐源
    留空/0 视为不下发；非法值报错而不是猜。
    """
    if raw is None or raw == "" or raw == 0:
        return []
    vals = raw
    if isinstance(vals, (int, float)):
        vals = [[int(vals), int(vals)]] * 4
    elif isinstance(vals, (list, tuple)) and len(vals) == 2 and \
            all(isinstance(v, (int, float)) for v in vals):
        vals = [[int(vals[0]), int(vals[1])]] * 4
    if not isinstance(vals, (list, tuple)) or len(vals) != 4:
        raise LinkError(
            "config/run.json 的 fnirs_led_code 只能是整数、[W1,W2] 或 4 组 [W1,W2]")
    out: list[tuple[int, int]] = []
    for pair in vals:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise LinkError("fnirs_led_code 每源必须是 [W1码, W2码]")
        w1, w2 = int(pair[0]), int(pair[1])
        if not (0 <= w1 <= 255 and 0 <= w2 <= 255):
            raise LinkError(f"fnirs_led_code 电流码必须在 0..255，收到 {w1}/{w2}")
        out.append((w1, w2))
    return [] if all(p == (0, 0) for p in out) else out


class SerialReceiver(_ByteReceiver):
    """Type-C(USB转串口) 有线链路。需 pyserial。"""

    kind = "serial"

    def __init__(self, com: str = "COM3", baud: int = DEFAULT_BAUD, bufsize: int = MAX_DGRAM,
                 retry_s: float = 2.0):
        super().__init__(bufsize)
        run_config = contract.load_run_config()
        optical_mode = str(run_config.get("optical_mode") or "").strip().upper()
        if optical_mode not in ("", "SEQ", "PAR", "SEQ3", "PAR3"):
            raise LinkError(
                "config/run.json 的 optical_mode 只能留空、SEQ/PAR（四板十槽）"
                "或 SEQ3/PAR3（三板七槽）")
        self.optical_mode = optical_mode
        #: 该模式应看到的帧版本：SEQ/PAR=02（四板十槽），SEQ3/PAR3=03（三板七槽），留空=不判定。
        #: 界面按它判"光学是否真的跑起来了"，不能再拿 version != 3 一把尺子量两种模式。
        self.expected_version = {"SEQ": 2, "PAR": 2, "SEQ3": 3, "PAR3": 3}.get(optical_mode, 0)
        #: EEG 推送速率：必须与固件一致，否则解帧与时间轴全错。
        self.eeg_rate_hz = int(run_config.get("eeg_rate_hz") or 1000)
        if self.eeg_rate_hz not in (250, 500, 1000):
            raise LinkError("eeg_rate_hz 只能为 250、500 或 1000")
        #: 本次要下发的 LED 电流码：[(W1, W2)] × 4 源；空=不下发（固件上电默认 0=暗场）。
        #: 两个配置键都认：optical_led_codes（逐板数组，优先）> fnirs_led_code（统一码）。
        led_array = run_config.get("optical_led_codes") or []
        if (not isinstance(led_array, list) or len(led_array) not in (0, 4)
                or any(not isinstance(pair, list) or len(pair) != 2
                       or any(type(code) is not int or code not in range(64)
                              for code in pair) for pair in led_array)):
            raise LinkError("optical_led_codes 必须为空或四组 [W1码,W2码]，每码 0..63")
        self.optical_led_codes = [tuple(p) for p in led_array]
        self.fnirs_led = (self.optical_led_codes
                          or _led_codes(run_config.get("fnirs_led_code")))
        self.com = com
        self.baud = int(baud)
        self._ser = None
        self._status_tail = b""
        #: 断线后自动重连的间隔(秒)
        self.retry_s = float(retry_s)
        #: 下位机状态查询回包。固件字段格式未定义，解析失败也保留原文，
        #: 现场在链路行就能看到固件到底回了什么，不用另开串口工具。
        self.battery_pct = -1.0
        self.battery_raw = ""
        self.mcu_dropped = None
        self.mcu_missed_drdy = None
        self.status_raw = ""
        self.optical_status_raw = ""
        self.optical_anchor_raw = ""
        self.optical_time_raw = ""
        self._optical_status_tail = b""
        self._optical_status_queried = False
        self._eeg_status_queried = False
        self._opened_at = 0.0
        self.query_error = ""
        self.last_query = ""         # 最近发出的查询命令，现场核对固件是否支持
        self._force_battery = False  # UI 点"读电量"后下一轮强制问 BAT READ
        self._ascii_tail = b""
        self._last_query_t = 0.0
        self._query_idx = 0          # 探测阶段轮换 POLL_COMMANDS，避免连发同一条
        #: 光学看门狗状态。命中"只收到暗场帧"时由 source 调 request_optical_restart()，
        #: 真正重发命令在读线程里做（串口只有一个读者，另起线程读会抢字节）。
        self._restart_pending = ""
        self.optical_restart_attempts = 0
        self.optical_restart_msg = ""
        self.optical_restart_last_t = 0.0
        self._optical_status_t = 0.0
        self._eeg_status_t = 0.0
        #: 光学疑似异常时把 FNIRS STATUS 的问询加密到 8s；正常时按 30s，别拿命令刷固件。
        self._optical_alert = False
        # 下行命令要写**同一个**句柄：串口模式端口被本类的读线程独占，
        # 另开一个句柄会 PermissionError（现场表现：点"工程测试"没反应）。
        self._w_lock = threading.Lock()
        #: 文本命令事务：读线程把这段回包转给发命令的线程，避免被状态解析吃掉。
        self._text_waiter = None
        #: 连接前探测窗口读到的字节：必须原样入队，不能为了"等 ACK"丢帧。
        self._pre_bytes = b""
        #: 本次连接的模式判定说明（真机帧流/命令确认），写进启动日志。
        self.mode_note = ""
        self.device_uid = ""
        self.device_id = 0

    def write_frame(self, data: bytes) -> int:
        """把一条已编码的下行命令帧写进本类持有的串口句柄（F4/F5 工程测试用）。

        与读线程并发：Windows 上 pyserial 的 read/write 可并行，但两条写不能
        交叉，所以用锁；写失败抛 LinkError，不许静默——按钮点了没反应最难查。
        """
        data = bytes(data)
        with self._w_lock:
            ser = self._ser
            if ser is None or not self.running:
                raise LinkError(f"串口 {self.com} 未打开或已断开，命令未发送")
            try:
                n = ser.write(data)
                ser.flush()
            except Exception as exc:  # noqa: BLE001 - 串口异常类型不固定
                raise LinkError(f"串口 {self.com} 写命令失败: {exc}") from exc
        if n != len(data):
            raise LinkError(f"串口短写 {n}/{len(data)} 字节，命令可能没发全")
        return int(n)

    def send_charge(self, on: bool, timeout_s: float = 3.0) -> tuple[bool, str]:
        """在本类持有的串口句柄上发 CHARGE ON/OFF，等明确回包。

        串口模式端口被本类读线程独占，另开句柄必被拒；所以这里读写同一句柄。
        回包由读线程通过 `_text_waiter` 转交，不能被 BAT/EEG 状态解析吞掉。
        """
        if not self.running or self._ser is None:
            raise LinkError(f"串口 {self.com} 未打开或已断开，充电命令未发送")
        waiter = {"buf": bytearray(), "lock": threading.Lock()}
        command = CHARGE_COMMANDS[bool(on)]
        # 写命令时持锁；等待回包时必须放锁，否则读线程被锁在轮询上，
        # 没人把回包交给 waiter，CHARGE 命令必然超时。
        with self._w_lock:
            ser = self._ser
            if ser is None:
                raise LinkError(f"串口 {self.com} 已断开，充电命令未发送")
            self._text_waiter = waiter
            try:
                ser.reset_input_buffer()
                _write_serial_command(ser, command)
            except Exception as exc:  # noqa: BLE001 - 串口异常类型不固定
                self._text_waiter = None
                raise LinkError(f"串口 {self.com} 发 {command} 失败: {exc}") from exc
        try:
            deadline = time.monotonic() + timeout_s
            received = bytearray()
            while time.monotonic() < deadline:
                with waiter["lock"]:
                    chunk = bytes(waiter["buf"])
                    waiter["buf"].clear()
                received.extend(chunk)
                if re.search(rb"result\s*=\s*\d+", received):
                    return parse_charge_reply(bytes(received), bool(on))
                time.sleep(0.01)
            return False, (f"{command} 已发送，但 {timeout_s:g}s 内没有收到明确回包"
                           f"（原文: {bytes(received)[:160]!r}）")
        finally:
            self._text_waiter = None

    def _text_transaction(self, command: str, expected: Union[bytes, re.Pattern],
                          timeout_s: float) -> tuple[bool, str, bytes]:
        """在已打开的串口句柄上发一条文本命令并等回包，返回 (成功, 说明, 原文)。

        与 send_charge 用同一套 `_text_waiter` 事务：端口被本类读线程独占，
        不能另开句柄；回包交给发命令的线程，不被 BAT/状态解析吞掉。
        写命令时持锁，等回包时放锁，否则读线程进不来必然超时。
        """
        if not self.running or self._ser is None:
            raise LinkError(f"串口 {self.com} 未打开或已断开，{command} 未发送")
        waiter = {"buf": bytearray(), "lock": threading.Lock()}
        with self._w_lock:
            ser = self._ser
            if ser is None:
                raise LinkError(f"串口 {self.com} 已断开，{command} 未发送")
            self._text_waiter = waiter
            try:
                ser.reset_input_buffer()
                _write_serial_command(ser, command)
            except Exception as exc:  # noqa: BLE001 - 串口异常类型不固定
                self._text_waiter = None
                raise LinkError(f"串口 {self.com} 发 {command} 失败: {exc}") from exc
        try:
            deadline = time.monotonic() + timeout_s
            received = bytearray()
            while time.monotonic() < deadline:
                with waiter["lock"]:
                    chunk = bytes(waiter["buf"])
                    waiter["buf"].clear()
                received.extend(chunk)
                if (expected in received if isinstance(expected, bytes)
                        else expected.search(received) is not None):
                    return True, f"{command} 已确认", bytes(received)
                if (b"blocked by charge lock" in received
                        or b"ERR EEG UART" in received):
                    return False, f"{command} 被固件拒绝（充电禁传未解除）", bytes(received)
                time.sleep(0.01)
            return (False,
                    f"{command} 已发送，但 {timeout_s:g}s 内未收到确认"
                    f"（原文: {bytes(received)[:160]!r}）", bytes(received))
        finally:
            self._text_waiter = None

    def resume_eeg_uart(self, timeout_s: float = 4.0) -> tuple[bool, str]:
        """停充后补发 EEG UART ON，恢复固件 EEG 发送。

        固件在 CHARGE LOCK 解除后不会主动恢复 EEG UART 输出（README_UART_COMMANDS），
        必须再发一条命令。若回包仍报充电禁传，先确认 CHARGE OFF 应用成功再重试一次，
        不让波形卡在"已停充却没数据"。
        """
        ok, msg, raw = self._text_transaction(
            "EEG UART ON", b"OK EEG UART ON", timeout_s)
        if ok:
            if self.error and "充电禁传" in self.error:
                self.error = None
            return True, msg + "，固件恢复 EEG 发送"
        if b"blocked by charge lock" in raw:
            ok_off, msg_off = self.send_charge(False)
            if not ok_off:
                return False, f"EEG 恢复失败：充电禁传仍在，CHARGE OFF 未应用（{msg_off}）"
            ok, msg, raw = self._text_transaction(
                "EEG UART ON", b"OK EEG UART ON", timeout_s)
            if not ok:
                return False, f"CHARGE OFF 已应用，但 EEG UART ON 未确认（{msg}）"
            if self.error and "充电禁传" in self.error:
                self.error = None
            return True, "CHARGE OFF 解禁 + " + msg + "，固件恢复 EEG 发送"
        return False, f"EEG 恢复失败：{msg}"

    @staticmethod
    def _probe_stream(ser, seconds: float = 0.25) -> tuple:
        """打开串口后观察一小段字节；连续无数据时提前结束，别让测试白等。"""
        from device_frame import FRAME_HEAD
        buf = bytearray()
        deadline = time.monotonic() + seconds
        idle_deadline = time.monotonic() + 0.12
        while time.monotonic() < deadline:
            n = ser.in_waiting
            if n:
                buf.extend(ser.read(min(n, 4096)))
                idle_deadline = time.monotonic() + 0.12
                # 真机 1000 帧/s，两个帧头就足以判定"已有帧流"；
                # 早停避免为探测白等 0.25s，也避免假串口在探测期被读空。
                if buf.count(FRAME_HEAD) >= 2:
                    break
            elif time.monotonic() >= idle_deadline:
                break
            else:
                time.sleep(0.005)
        return bytes(buf), FRAME_HEAD

    def _open(self):
        """打开串口并按交接文档完成 EEG 输出/校时/开流。失败抛 LinkError。

        2026-12-03 真机 COM3 @3M：上电后可能已在连续输出 100B AA55 帧。
        先探测旧帧流并停流；旧 ID 的帧不能进入新会话。分配 ID 后等待 ACK
        期间读到的字节暂存，start() 时再入队。
        """
        ser = _open_serial_handle(self.com, self.baud)
        try:
            pre, frame_head = self._probe_stream(ser)
            self._pre_bytes = pre
            probe_size = len(pre)
            streaming = pre.count(frame_head) >= 2
            cmd_bytes = bytearray()
            try:
                # Stop the old 100 B stream before any mode/identity command.
                _send_eeg_command(ser, "EEG UART OFF", b"OK EEG UART OFF",
                                  3.0, capture=cmd_bytes, reset=not streaming)
            except CommandTimeoutError:
                boot_trace = pre + bytes(cmd_bytes)
                if _boot_log_offset(boot_trace) >= 0:
                    _wait_for_command_ready(ser, boot_trace, cmd_bytes)
                # Boot self-test or a damaged partial command may have consumed
                # the first request. A fresh line separator precedes the retry.
                _send_eeg_command(ser, "EEG UART OFF", b"OK EEG UART OFF",
                                  3.0, capture=cmd_bytes)
            _start_eeg_with_charge_unlock(
                ser, "EEG OUTPUT UART", b"OK EEG OUTPUT UART result=0",
                3.0, capture=cmd_bytes)
            # Discard frames produced before this session's ID assignment.
            pre = b""
            cmd_bytes.clear()
            self.device_uid, self.device_id = _assign_device_id(
                ser, capture=cmd_bytes)
            sync_cmd = "TIME SYNC %d" % (time.time_ns() // 1_000_000)
            _send_eeg_command(ser, sync_cmd, b"OK TIME SYNC", 3.0,
                              capture=cmd_bytes)
            if self.optical_mode:
                # The optical starter requires an active EEG stream. A charge lock
                # stops acquisition, so clear it before asking firmware to start
                # optical timing. Keep UART frames off during optical I2C setup.
                _start_eeg_with_charge_unlock(
                    ser, "EEG UART ON", b"OK EEG UART ON", 3.0,
                    capture=cmd_bytes)
                _send_eeg_command(ser, "EEG UART OFF", b"OK EEG UART OFF",
                                  3.0, capture=cmd_bytes)
                # 交接文档 §5 的命令顺序：STOP（hal=2 暂忙要重试到 hal=0）
                # → EEG RATE → MODE → 逐源 LED 码 → START。LED 码不设就只读到暗场，不能省。
                _stop_optical_until_idle(ser, capture=cmd_bytes)
                _send_eeg_command(ser, f"EEG RATE {self.eeg_rate_hz}",
                                  re.compile(
                                      rf"OK EEG RATE selected={self.eeg_rate_hz} active={self.eeg_rate_hz}[^\r\n]*\r?\n".encode("ascii")),
                                  3.0, capture=cmd_bytes)
                # 只配置采集时序；LED 电流码需由本次测试配置明确给出。
                for command, expected in _optical_start_sequence(self.optical_mode,
                                                                 self.fnirs_led):
                    # LED 回包按固件实际格式精确校验；格式不符抛 LinkError（可见失败）。
                    _send_eeg_command(ser, command,
                                      expected, 3.0,
                                      capture=cmd_bytes)
            _start_eeg_with_charge_unlock(ser, "EEG UART ON", b"OK EEG UART ON",
                                          3.0, capture=cmd_bytes)
            self._pre_bytes = bytes(pre) + bytes(cmd_bytes)
            self.mode_note = (f"检测到 {self.com} @{self.baud} 已有 AA55 帧流"
                              f"（探测 {probe_size} B）；设备 ID={self.device_id}，已重新校时并开流"
                              if streaming else
                              f"{self.com} @{self.baud} 设备 ID={self.device_id}，模式/校时/开流已确认")
            if self.optical_mode:
                boards = "四板十槽" if self.optical_mode in ("SEQ", "PAR") else "三板七槽"
                led_txt = ("；LED 码=" + "/".join(f"S{i}{p}" for i, p in
                                                  enumerate(self.fnirs_led, 1))
                           if self.fnirs_led else "；未设 LED 码（固件默认 0=暗场）")
                self.mode_note += (f"；{boards}光学 {self.optical_mode} 启动命令已确认"
                                   f"（期望帧版本 {self.expected_version:02d}）" + led_txt)
            else:
                self.mode_note += "；未请求光学模式"
        except Exception as exc:
            ser.close()
            if isinstance(exc, LinkError):
                raise
            raise LinkError(f"串口 {self.com} 模式命令发送失败: {exc}") from exc
        return ser

    def start(self) -> None:
        if self.running:  # 幂等: 入口与界面可能各调一次
            return
        self._ser = self._open()      # 启动即失败要同步抛出, 现场才能弹窗看见原因
        self._status_tail = b""
        self._opened_at = time.monotonic()
        self._optical_status_queried = False
        self._eeg_status_queried = False
        self._optical_status_t = 0.0
        self._eeg_status_t = 0.0
        self.optical_status_raw = ""
        self.optical_anchor_raw = ""
        self.optical_time_raw = ""
        self._optical_status_tail = b""
        self.running = True
        self.error = None
        pre, self._pre_bytes = self._pre_bytes, b""
        if pre:
            self._consume_bytes(pre)  # 探测窗口里夹进来的状态回包照常解析
            self._push(pre)           # 探测读走的帧原样入队, 一帧不丢
        threading.Thread(target=self._supervise, args=(self._ser,),
                         daemon=True, name="serial-rx").start()

    def _consume_bytes(self, d: bytes) -> None:
        """从混有 AA55 帧的字节流里摘出 ASCII 状态回包。"""
        if self.optical_mode:
            optical_text = self._optical_status_tail + d
            matches = re.findall(rb"FNIRS OPTICAL active=[ -~]*\r?\n", optical_text)
            if matches:
                self.optical_status_raw = matches[-1].decode("ascii").strip()
            anchors = re.findall(rb"FNIRS EEG_ANCHOR pending=[ -~]*\r?\n", optical_text)
            if anchors:
                self.optical_anchor_raw = anchors[-1].decode("ascii").strip()
            times = re.findall(rb"FNIRS TIME rounds=[ -~]*\r?\n", optical_text)
            if times:
                self.optical_time_raw = times[-1].decode("ascii").strip()
            self._optical_status_tail = optical_text[-512:]
        tail, bat_raw, pct, status_raw, dropped = _extract_status_fields(
            d, self._ascii_tail)
        self._ascii_tail = tail
        if bat_raw is not None:
            self.battery_raw = bat_raw
            self.battery_pct = pct
        if status_raw is not None:
            self.status_raw = status_raw
            if dropped is not None:
                self.mcu_dropped = dropped
            missed = re.search(r"\bmissed_drdy=(\d+)", status_raw)
            if missed:
                self.mcu_missed_drdy = int(missed.group(1))

    def _query_commands(self, ser, force_battery: bool = False) -> None:
        """在同一句柄上轮换发 BAT READ / EEG STATUS；回包由 _consume_bytes 解析。

        命令名与回包格式取自下位机 README_UART_COMMANDS.md。两条错开发，避免
        连问把固件问忙。写失败必须可见：静默吞掉的话，界面永远"等待应答"却
        查不到原因。
        """
        if force_battery:
            cmd = b"BAT READ\r\n"
        else:
            cmd = POLL_COMMANDS[self._query_idx % len(POLL_COMMANDS)]
            self._query_idx += 1
        try:
            # 和 write_frame/充电命令共用写锁，防止两条文本命令交叉写进串口。
            with self._w_lock:
                ser.write(cmd)
                ser.flush()
            self.query_error = ""
            self.last_query = cmd.decode("ascii", "replace").strip()
        except Exception as e:  # noqa: BLE001 - 串口异常类型不固定
            self.query_error = f"{cmd.decode().strip()} 发送失败: {e}"

    def _poll_if_due(self, ser, now: float) -> None:
        """按时间轮询状态，不再依赖“先收到字节”。

        旧实现把查询放在 `if d:` 里面：充电禁传停发 EEG 后没有新字节，
        BAT READ 就永远发不出去，界面只剩 `--%`。状态查询是主动命令，
        必须按时钟发；回包有没有来由 `_extract_status_fields` 负责。
        """
        if self._text_waiter is not None:
            return                      # CHARGE 命令事务期间不插别的文本命令
        if (self.optical_mode and not self._force_battery and
                self._opened_at > 0.0 and
                now - max(self._opened_at, getattr(self, "_optical_status_t", 0.0))
                >= (0.5 if not self._optical_status_queried else
                    (OPTICAL_STATUS_INTERVAL_S if self._optical_alert
                     else STATUS_QUERY_INTERVAL_S))):
            self._optical_status_queried = True
            self._optical_status_t = now
            try:
                with self._w_lock:
                    ser.write(b"FNIRS STATUS\r\n")
                    ser.flush()
                self.last_query = "FNIRS STATUS"
            except Exception as exc:  # noqa: BLE001 - 串口异常类型不固定
                self.query_error = f"FNIRS STATUS 发送失败: {exc}"
            return
        if (self.optical_mode and not self._force_battery and
                self._opened_at > 0.0 and
                now - max(self._opened_at, getattr(self, "_eeg_status_t", 0.0))
                >= (1.0 if not self._eeg_status_queried else EEG_STATUS_INTERVAL_S)):
            self._eeg_status_queried = True
            self._eeg_status_t = now
            try:
                with self._w_lock:
                    ser.write(b"EEG STATUS\r\n")
                    ser.flush()
                self.last_query = "EEG STATUS"
            except Exception as exc:  # noqa: BLE001 - 串口异常类型不固定
                self.query_error = f"EEG STATUS 发送失败: {exc}"
            return
        if not (self._force_battery or
                now - self._last_query_t >= STATUS_QUERY_INTERVAL_S):
            return
        self._last_query_t = now
        force = self._force_battery
        self._force_battery = False
        self._query_commands(ser, force_battery=force)

    def request_optical_restart(self, reason: str) -> bool:
        """请求重发光学启动。只置标志，真正执行在读线程里（串口只能有一个读者）。

        为什么要自动重发：2026-12-11 19:34 现场跑了约 6.5 分钟后帧版本从 02 变成 01
        （暗场），固件的十槽光学自己停了。旧上位机遇到这个只会把曲线清空并显示
        "正在等待 FNIRS STATUS 诊断回包"，既不再问状态，也不会把光学拉回来 ——
        现场唯一出路是关掉程序重连。这里补上"有界重试"，重试次数写进状态行。
        """
        if not self.optical_mode:
            return False
        if self._restart_pending:
            return False
        if self.optical_restart_attempts >= OPTICAL_RESTART_MAX_ATTEMPTS:
            return False
        now = time.monotonic()
        if now - self.optical_restart_last_t < OPTICAL_RESTART_MIN_INTERVAL_S:
            return False
        self._restart_pending = reason
        return True

    def note_optical_ok(self) -> None:
        """光学连续恢复正常一段时间后清零重试计数（抖动时不额外给机会）。"""
        self._optical_alert = False
        if self.optical_restart_attempts or self.optical_restart_msg:
            self.optical_restart_attempts = 0
            self.optical_restart_msg = ""

    def note_optical_alert(self, on: bool) -> None:
        """光学帧版本不对时把状态问询加密，恢复正常后再降回来。"""
        self._optical_alert = bool(on)

    def _do_optical_restart(self) -> None:
        """在读线程里重发 STOP → RATE → MODE → LED → START。

        等待回包期间读到的二进制帧全部 capture 下来再入队，不静默丢弃；
        唯一会丢的是每条命令 `reset_input_buffer()` 那一瞬间的在途字节，量级 1~2ms。
        """
        reason, self._restart_pending = self._restart_pending, ""
        self.optical_restart_attempts += 1
        self.optical_restart_last_t = time.monotonic()
        n = self.optical_restart_attempts
        cap = bytearray()
        try:
            ser = self._ser
            if ser is None or not self.running:
                raise LinkError(f"串口 {self.com} 未打开，光学启动命令未发送")
            if self._text_waiter is not None:
                # 充电/文本命令事务正在进行：两套应答会互相吃字节，这一轮让开。
                raise LinkError("文本命令事务进行中，本轮跳过")
            with self._w_lock:          # 与 write_frame/send_charge 互斥，避免命令交叉
                _stop_optical_until_idle(ser, capture=cap)
                _send_eeg_command(ser, f"EEG RATE {self.eeg_rate_hz}",
                                  re.compile(
                                      rf"OK EEG RATE selected={self.eeg_rate_hz} active={self.eeg_rate_hz}[^\r\n]*\r?\n".encode("ascii")),
                                  3.0, capture=cap)
                for command, expected in _optical_start_sequence(self.optical_mode,
                                                                 self.fnirs_led):
                    _send_eeg_command(ser, command, expected, 3.0, capture=cap)
            self.optical_restart_msg = (f"第 {n}/{OPTICAL_RESTART_MAX_ATTEMPTS} 次重发光学启动"
                                        f"已确认（{reason}）")
        except Exception as exc:  # noqa: BLE001 - 串口/固件异常类型不固定
            self.optical_restart_msg = (f"第 {n}/{OPTICAL_RESTART_MAX_ATTEMPTS} 次重发光学启动"
                                        f"失败: {exc}")
        finally:
            if cap:
                self._push(bytes(cap))

    def _read_loop(self, ser) -> None:
        pending = bytearray()
        last_push = time.monotonic()
        while self.running:
            if self._restart_pending:
                if pending:
                    self._push(bytes(pending))
                    pending.clear()
                self._do_optical_restart()
                last_push = time.monotonic()
                continue
            self._poll_if_due(ser, time.monotonic())
            n = ser.in_waiting or 1
            d = ser.read(min(n, self.bufsize))
            if d:
                # 充电命令事务期间，把原始字节转给发命令的线程：
                # CHARGE ON/OFF 的回包也是 ASCII，不能被状态解析吃掉。
                waiter = self._text_waiter
                if waiter is not None:
                    with waiter["lock"]:
                        waiter["buf"].extend(d)
                self._consume_bytes(d)
                status = self._status_tail + d
                if b"CHARGE LOCK: EEG TX disabled" in status:
                    self.error = ("固件触发充电禁传停发 EEG（已由 VBUS/PMIC 充电，"
                                  "非上位机下发）。上位机已停用自动充电命令，"
                                  "恢复 EEG 需下位机解除 CHARGE LOCK 并发 EEG UART ON")
                self._status_tail = status[-64:]
                pending.extend(d)
            now = time.monotonic()
            # A 3M serial driver can return tiny reads. Queueing each read
            # overflows the 1000-item queue during a short UI repaint.
            if pending and (len(pending) >= 4096 or now - last_push >= 0.01
                            or not d):
                self._push(bytes(pending))
                pending.clear()
                last_push = now
        if pending:
            self._push(bytes(pending))

    def _supervise(self, ser) -> None:
        """读循环 + 断线自动重连。

        为什么必须有: 板子复位或 Type-C 松动会让 USB 转串口重新枚举, read() 抛
        SerialException。若只是 break 退出线程, self.running 仍是 True, 于是
        start() 的幂等判断永远拦住重开 —— 现场只能关掉整个程序重来, 表现成
        "链路不通"。这里改成按 retry_s 自动重开, 重连期间原因写在 error 里。
        """
        while True:
            try:
                self._read_loop(ser)
            except Exception as e:  # noqa: BLE001
                if self.running:
                    self.error = f"串口读取中断: {e}"
            finally:
                try:
                    ser.close()
                except Exception:  # noqa: BLE001
                    pass
                if self._ser is ser:
                    self._ser = None
            if not self.running:      # 主动 stop(): 不再重连
                return
            # 非主动停止 => 线松了 / 板子复位, 每隔 retry_s 重开一次
            while self.running:
                self.error = f"串口 {self.com} 已断开, 每 {self.retry_s:g}s 自动重连…"
                deadline = time.time() + self.retry_s
                while self.running and time.time() < deadline:   # 分片 sleep, stop() 能立刻响应
                    time.sleep(0.1)
                if not self.running:
                    return
                try:
                    ser = self._open()
                except LinkError:
                    continue          # 具体原因(被占用/找不到口)仍留在 self.error
                self._ser = ser
                self.error = None
                self._opened_at = time.monotonic()
                self._optical_status_queried = False
                self._eeg_status_queried = False
                self._optical_status_t = 0.0
                self._eeg_status_t = 0.0
                self.optical_status_raw = ""
                self.optical_anchor_raw = ""
                self.optical_time_raw = ""
                self._optical_status_tail = b""
                break

    def request_battery(self) -> None:
        """UI 点“读电量”：下一轮轮询立刻发 BAT READ，并清掉旧回包。"""
        self._last_query_t = 0.0
        self._force_battery = True
        self.battery_raw = ""
        self.battery_pct = -1.0

    def stats(self) -> dict:
        d = super().stats()
        d.update({
            "battery_pct": self.battery_pct,
            "battery_raw": self.battery_raw,
            "mcu_dropped": self.mcu_dropped,
            "mcu_missed_drdy": self.mcu_missed_drdy,
            "status_raw": self.status_raw,
            "optical_status_raw": self.optical_status_raw,
            "optical_anchor_raw": self.optical_anchor_raw,
            "optical_time_raw": self.optical_time_raw,
            "query_error": self.query_error,
            "last_query": self.last_query,
            "optical_restart_attempts": self.optical_restart_attempts,
            "optical_restart_msg": self.optical_restart_msg,
        })
        return d

    def stop(self) -> None:
        stop_error = ""
        if self.running and self._ser is not None:
            try:
                ok, msg, _ = self._text_transaction(
                    "EEG UART OFF", b"OK EEG UART OFF", 2.0)
                if not ok:
                    stop_error = msg
                elif self.optical_mode:
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        ok, msg, reply = self._text_transaction(
                            "FNIRS OPTICAL STOP",
                            re.compile(rb"OK FNIRS OPTICAL STOP hal=\d+\r?\n"),
                            min(1.0, max(0.1, deadline - time.monotonic())))
                        if not ok:
                            stop_error = msg
                            break
                        matches = re.findall(rb"OK FNIRS OPTICAL STOP hal=(\d+)", reply)
                        if matches and int(matches[-1]) == 0:
                            break
                        if not matches or int(matches[-1]) != 2:
                            stop_error = f"光学停止回包异常: {reply[-160:]!r}"
                            break
                        time.sleep(0.02)
                    else:
                        stop_error = "FNIRS OPTICAL STOP 一直返回 hal=2"
            except Exception as exc:  # noqa: BLE001 - removed ports still need closing
                stop_error = str(exc)
        super().stop()
        with self._w_lock:
            ser, self._ser = self._ser, None
            if ser is not None:
                try:
                    ser.close()
                except Exception:  # noqa: BLE001
                    pass
        if stop_error:
            raise LinkError(f"串口已释放，但固件停流未确认：{stop_error}")


class StatusSerialProbe(_ByteReceiver):
    """UDP/WiFi 模式下的只读状态串口。

    `BAT READ` / `EEG STATUS` 是 USART1 命令；ESP8285 的 UDP 端口只传 EEG 数据，
    不接这些命令。这里额外打开“控制串口”，但**绝不发** `EEG OUTPUT UART/ON`，
    所以不会把已经切到 UDP 的输出模式抢回串口。
    """

    kind = "serial-status"

    def __init__(self, com: str, baud: int = DEFAULT_BAUD, bufsize: int = MAX_DGRAM,
                 retry_s: float = 2.0):
        super().__init__(bufsize)
        self.com = str(com or "").strip()
        self.baud = int(baud)
        self.retry_s = float(retry_s)
        self._ascii_tail = b""
        self.battery_pct = -1.0
        self.battery_raw = ""
        self.mcu_dropped = None
        self.status_raw = ""
        self.query_error = ""
        self.last_query = ""
        self._force_battery = False
        self._last_query_t = 0.0
        self._query_idx = 0

    def start(self) -> None:
        if self.running or not self.com:
            return
        self.running = True
        self.error = None
        threading.Thread(target=self._supervise, daemon=True,
                         name="serial-status").start()

    def _supervise(self) -> None:
        while self.running:
            try:
                ser = _open_serial_handle(self.com, self.baud)
            except LinkError as exc:
                # 没有这个串口也不许影响 UDP EEG：错误写进状态，界面可见。
                self.query_error = str(exc)
                deadline = time.monotonic() + self.retry_s
                while self.running and time.monotonic() < deadline:
                    time.sleep(0.1)
                continue
            self.query_error = ""
            try:
                self._read_loop(ser)
            except Exception as exc:  # noqa: BLE001 - 串口异常类型不固定
                if self.running:
                    self.query_error = f"状态串口读取中断: {exc}"
            finally:
                try:
                    ser.close()
                except Exception:  # noqa: BLE001
                    pass
            if not self.running:
                return
            deadline = time.monotonic() + self.retry_s
            while self.running and time.monotonic() < deadline:
                time.sleep(0.1)

    def _read_loop(self, ser) -> None:
        self._last_query_t = 0.0
        while self.running:
            now = time.monotonic()
            if (now - self._last_query_t >= STATUS_QUERY_INTERVAL_S or
                    self._force_battery):
                self._last_query_t = now
                force = self._force_battery
                self._force_battery = False
                self._query_commands(ser, force_battery=force)
            n = ser.in_waiting or 1
            d = ser.read(min(n, self.bufsize))
            if not d:
                continue
            tail, bat_raw, pct, status_raw, dropped = _extract_status_fields(
                d, self._ascii_tail)
            self._ascii_tail = tail
            if bat_raw is not None:
                self.battery_raw = bat_raw
                self.battery_pct = pct
            if status_raw is not None:
                self.status_raw = status_raw
                if dropped is not None:
                    self.mcu_dropped = dropped

    def _query_commands(self, ser, force_battery: bool = False) -> None:
        cmd = (b"BAT READ\r\n" if force_battery else
               POLL_COMMANDS[self._query_idx % len(POLL_COMMANDS)])
        if not force_battery:
            self._query_idx += 1
        try:
            ser.write(cmd)
            ser.flush()
            self.query_error = ""
            self.last_query = cmd.decode("ascii", "replace").strip()
        except Exception as exc:  # noqa: BLE001 - 串口异常类型不固定
            self.query_error = f"{cmd.decode().strip()} 发送失败: {exc}"

    def request_battery(self) -> None:
        self._last_query_t = 0.0
        self._force_battery = True
        self.battery_raw = ""
        self.battery_pct = -1.0

    def stats(self) -> dict:
        return {
            "battery_pct": self.battery_pct,
            "battery_raw": self.battery_raw,
            "mcu_dropped": self.mcu_dropped,
            "status_raw": self.status_raw,
            "query_error": self.query_error,
            "last_query": self.last_query,
        }

    def stop(self) -> None:
        super().stop()


def make_receiver(proto: str = "udp", port: int = 5000, host: str = "0.0.0.0",
                  com: str = "COM3", baud: int = DEFAULT_BAUD,
                  target_ip: Optional[str] = None,
                  protocol: str = "fw100") -> _ByteReceiver:
    """按链路类型造接收器。proto 是链路类型，protocol 是帧格式（两套选择）。"""
    p = (proto or "udp").lower()
    if p == "udp":
        if target_ip:
            # com/baud 只用于状态查询(BAT READ/EEG STATUS)，不会切走 UDP 输出。
            return EspUdpReceiver(target_ip=target_ip, port=port,
                                  status_com=com, status_baud=baud, protocol=protocol)
        if str(protocol or "").lower() == device_frame.V04_PROTOCOL_NAME:
            raise LinkError("fw_v04_udp 需要 --target-ip（ESP 的 IPv4）；"
                            "纯监听 UDP 无法完成 HELLO 握手")
        return UdpReceiver(port=port, host=host)
    if p == "tcp":
        return TcpReceiver(port=port, host=host)
    if p in ("tcp-client", "tcpclient", "client"):
        return TcpClientReceiver(host=host if host != "0.0.0.0" else "192.168.4.1", port=port)
    if p in ("serial", "uart", "com"):
        return SerialReceiver(com=com, baud=baud)
    raise LinkError(f"未知链路 --proto={proto}, 可选 udp / tcp / tcp-client / serial")


def open_uart_fallback(port: str = DEFAULT_SERIAL_PORT, baud: int = DEFAULT_BAUD):
    """UART 有线透传降级(单句柄直开, 供 tx.py 下行发送用)。需 pyserial。"""
    import serial
    return serial.Serial(port, baud, timeout=0.1)


# 下行命令帧的字节格式与命令码**只有一处定义**：commands.py（对应 docs/数据协议_v1.md §6）。
# 这里仅做转发，不再自己拼帧。
#
# 为什么去掉旧实现：旧版 build_cmd 用的是上行数据帧头 AA55、没有 dev/len 字段，
# 且命令码与协议文档互换（0x02 当软标记、0x03 当 SYNC OUT）。固件若按文档实现，
# 按"软标记"实际会把 SYNC OUT 配成 0.5 Hz；而 AA55 开头的下行帧还可能被设备
# 当成一帧上行数据。两条都会让"按下按钮没反应"变得无法定位。
from commands import Cmd as _Cmd, encode as _encode_command

CMD_SYNC_TIME = int(_Cmd.SET_TIME)        # 0x01 对时
CMD_SYNC_OUT_CFG = int(_Cmd.SYNC_OUT)     # 0x02 周期同步脉冲
CMD_SOFT_MARK = int(_Cmd.SOFT_MARKER)     # 0x03 软标记（注意不是 0x02）


def build_cmd(cmd: int, payload: bytes = b"", dev: int = 1) -> bytes:
    """组一帧下行命令 = AA56|dev|cmd|len|payload|CRC16（协议文档 §6.1）。

    dev 默认 1，与界面单机场景一致；多机时显式传设备号。
    """
    return _encode_command(int(dev), cmd, payload)

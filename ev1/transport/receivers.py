"""链路接收：WiFi（UDP/TCP 服务端/客户端）+ 串口，只出字节不解析帧。"""
from __future__ import annotations
from typing import Optional, Union

import socket
import struct
import threading
import time
import ipaddress
import re
from collections import deque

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
BAT_REPLY_PREFIX = b"IP5356M CHARGE"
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


class ChargeLockError(LinkError):
    """固件明确拒绝 EEG 传输，因为充电禁传正在生效。"""


def _send_eeg_command(ser, command: str, expected: bytes, timeout_s: float) -> None:
    """在 USART1 上发文本命令并确认固件回复，跳过可能混入的二进制帧。"""
    ser.reset_input_buffer()
    ser.write(command.encode("ascii") + b"\r\n")
    ser.flush()
    deadline = time.monotonic() + timeout_s
    received = bytearray()
    while time.monotonic() < deadline:
        chunk = ser.read(min(max(ser.in_waiting, 1), 512))
        if not chunk:
            continue
        received.extend(chunk)
        if expected in received:
            return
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
    raise LinkError(f"{command} 已发送，但 {timeout_s:g}s 内没有收到固件确认；请检查控制串口和波特率")


def _start_eeg_with_charge_unlock(ser, command: str, expected: bytes,
                                  timeout_s: float) -> None:
    """只在固件明确报告充电禁传时关闭充电，并确认应用后重试。"""
    try:
        _send_eeg_command(ser, command, expected, timeout_s)
    except ChargeLockError:
        _send_eeg_command(ser, "CHARGE OFF", b"OK CHARGE OFF result=0", 3.0)
        try:
            _send_eeg_command(ser, command, expected, timeout_s)
        except ChargeLockError as exc:
            raise LinkError("已发送 CHARGE OFF，但固件仍禁止 EEG 传输；请检查 BAT READ 和电源状态") from exc


def request_eeg_udp_mode(com: str, baud: int) -> None:
    """临时占用控制串口，确认切到 UDP 后立即释放，供无线接收器使用。"""
    try:
        import serial
    except ImportError as exc:
        raise LinkError("切换 UDP 模式需要 pyserial，请安装 pyserial") from exc
    try:
        with serial.Serial(com, baud, timeout=0.2, write_timeout=2) as ser:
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
                 status_com: Optional[str] = None, status_baud: int = 921600):
        super().__init__(bufsize)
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


def _extract_status_fields(data: bytes, tail: bytes):
    """从混有二进制帧的字节流里摘 ASCII 状态回包。

    串口链路和 UDP 模式的“只读状态串口”共用这里，避免两处复制前缀/校验规则。
    返回 ``(新tail, bat_raw, pct, status_raw, dropped)``；后四项为 None 表示本块
    没有对应回包，调用方不要覆盖上一次状态。
    """
    buf = tail + data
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


class SerialReceiver(_ByteReceiver):
    """Type-C(USB转串口) 有线链路。需 pyserial。"""

    kind = "serial"

    def __init__(self, com: str = "COM3", baud: int = 921600, bufsize: int = MAX_DGRAM,
                 retry_s: float = 2.0):
        super().__init__(bufsize)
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
        self.status_raw = ""
        self.query_error = ""
        self.last_query = ""         # 最近发出的查询命令，现场核对固件是否支持
        self._force_battery = False  # UI 点"读电量"后下一轮强制问 BAT READ
        self._ascii_tail = b""
        self._last_query_t = 0.0
        self._query_idx = 0          # 探测阶段轮换 POLL_COMMANDS，避免连发同一条

    def _open(self):
        """打开串口并切到 EEG UART 输出。失败抛 LinkError(中文原因)。"""
        ser = _open_serial_handle(self.com, self.baud)
        try:
            _send_eeg_command(ser, "EEG OUTPUT UART", b"OK EEG OUTPUT UART result=0", 3.0)
            _start_eeg_with_charge_unlock(ser, "EEG UART ON", b"OK EEG UART ON", 3.0)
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
        self.running = True
        self.error = None
        threading.Thread(target=self._supervise, args=(self._ser,),
                         daemon=True, name="serial-rx").start()

    def _consume_bytes(self, d: bytes) -> None:
        """从混有 AA55 帧的字节流里摘出 ASCII 状态回包。"""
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
            ser.write(cmd)
            ser.flush()
            self.query_error = ""
            self.last_query = cmd.decode("ascii", "replace").strip()
        except Exception as e:  # noqa: BLE001 - 串口异常类型不固定
            self.query_error = f"{cmd.decode().strip()} 发送失败: {e}"

    def _read_loop(self, ser) -> None:
        while self.running:
            n = ser.in_waiting or 1
            d = ser.read(min(n, self.bufsize))
            if d:
                self._consume_bytes(d)
                now = time.monotonic()
                if now - self._last_query_t >= STATUS_QUERY_INTERVAL_S:
                    self._last_query_t = now
                    force = self._force_battery
                    self._force_battery = False
                    self._query_commands(ser, force_battery=force)
                status = self._status_tail + d
                if b"CHARGE LOCK: EEG TX disabled" in status:
                    self.error = "固件已触发充电禁传并停发 EEG；断开后重新连接以关闭充电并恢复采集"
                self._status_tail = status[-64:]
                self._push(d)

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
            "status_raw": self.status_raw,
            "query_error": self.query_error,
            "last_query": self.last_query,
        })
        return d

    def stop(self) -> None:
        super().stop()
        ser, self._ser = self._ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:  # noqa: BLE001
                pass


class StatusSerialProbe(_ByteReceiver):
    """UDP/WiFi 模式下的只读状态串口。

    `BAT READ` / `EEG STATUS` 是 USART1 命令；ESP8285 的 UDP 端口只传 EEG 数据，
    不接这些命令。这里额外打开“控制串口”，但**绝不发** `EEG OUTPUT UART/ON`，
    所以不会把已经切到 UDP 的输出模式抢回串口。
    """

    kind = "serial-status"

    def __init__(self, com: str, baud: int = 921600, bufsize: int = MAX_DGRAM,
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
                  com: str = "COM3", baud: int = 921600,
                  target_ip: Optional[str] = None) -> _ByteReceiver:
    """按链路类型造接收器。proto 取值见模块头注释。"""
    p = (proto or "udp").lower()
    if p == "udp":
        if target_ip:
            # com/baud 只用于状态查询(BAT READ/EEG STATUS)，不会切走 UDP 输出。
            return EspUdpReceiver(target_ip=target_ip, port=port,
                                  status_com=com, status_baud=baud)
        return UdpReceiver(port=port, host=host)
    if p == "tcp":
        return TcpReceiver(port=port, host=host)
    if p in ("tcp-client", "tcpclient", "client"):
        return TcpClientReceiver(host=host if host != "0.0.0.0" else "192.168.4.1", port=port)
    if p in ("serial", "uart", "com"):
        return SerialReceiver(com=com, baud=baud)
    raise LinkError(f"未知链路 --proto={proto}, 可选 udp / tcp / tcp-client / serial")


def open_uart_fallback(port: str = "COM6", baud: int = 921600):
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

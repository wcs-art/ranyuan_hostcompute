"""EV1 上位机对外接口（合同 4.2「二级：封装并开放必要接口」）。

甲方要接入自己的采集/分析程序时，只 import 这一个模块，不碰 UI：

    from api import Ev1Session

    with Ev1Session.serial("COM4") as s:          # 或 Ev1Session.udp("192.168.4.1", 5000)
        s.set_config(eeg_hz=1000)                # F5：采样率/通道使能（掩码从配置派生）
        s.soft_marker(3)                          # F8：软标记
        for fr in s.frames(timeout=2.0):
            print(fr["seq"], fr["t_dev_ms"], fr["eeg_uv"], fr["raw"])

接口边界（对应合同 4.2 二级清单，逐条对得上）：

| 合同要求 | 本模块 |
|---|---|
| 设备连接及采集启停 | `Ev1Session.serial/udp/tcp`、`start()/stop()/close()` |
| 设置并回读采样率/增益/通道使能/LED 电流 | `set_config()`、`read_params()`（生效值回读） |
| 获取结构化原始样本与时间戳 | `frames()` 逐帧给 dict，键与界面 `push_frame` 一致 |
| 调用工程测试及事件标记 | `soft_marker()`、`sync_out()`、`test_signal()`、`led_force()` |
| EEG/fNIRS 数据帧解析与校验 | 帧由 `device_frame` 解析，`crc_ok` 原样带出；坏帧计数见 `stats()` |

三条硬规矩：
1. **异常一律抛 `Ev1Error`**，带人能读的原因；不返回 None、不 `except: pass`。
   现场最怕"接上了但一帧没有"，静默失败比报错难查十倍。
2. **参数不猜**：`set_config()` 的采样率由调用方给；通道位图不传时从
   `config/run.json` 的 `eeg_channels` 派生，非法值直接抛，不静默改成合法值。
3. **回读只回读得到的东西**：`read_params()` 返回上位机当前生效配置（来自
   `config/run.json` + 协议布局），设备侧寄存器回读走 `reg_read()`，应答用
   `commands.decode_response()` 解析 —— 上位机本身不在数据流里解析应答，
   这里不假装能回读。

只依赖 Python 标准库与本工程模块，不含 PyQt，可直接被第三方程序 import。
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator, Optional

import commands
import contract
import tx


class Ev1Error(RuntimeError):
    """接口层统一异常：消息必须是现场能看懂的一句话。"""


class CommandSender:
    """只负责把一行命令字节发出去，不持有链路生命周期。

    界面（工程测试面板）与第三方接口共用这一份实现：路由规则只有一处，
    两边不会一个能发一个不能发。串口复用采集线程手里的句柄，UDP/TCP 走
    `tx` 的单包发送。
    """

    def __init__(self, src):
        self._route, self._tx = Ev1Session._route_of(src)

    @property
    def route(self) -> str:
        return self._route

    def send(self, frame: bytes, what: str = "命令") -> int:
        frame = bytes(frame)
        if self._route == "serial":
            try:
                return int(self._tx.write_frame(frame))
            except Exception as e:  # noqa: BLE001
                raise Ev1Error(f"{what} 发送失败: {e}") from e
        if self._tx is None:
            raise Ev1Error(f"{what} 未发送：当前链路没有可用的下行通路")
        try:
            n = int(self._tx.write(frame))
        except Exception as e:  # noqa: BLE001
            raise Ev1Error(f"{what} 发送失败: {e}") from e
        if n != len(frame):
            raise Ev1Error(f"{what} 发送不完整: {n}/{len(frame)} 字节")
        return n


class Ev1Session:
    """一次采集会话：打开链路 → 启停 → 取帧 → 下发命令 → 关闭。

    不要直接 `Ev1Session(...)`，用 `serial()/udp()/tcp_client()` 三个类方法，
    它们负责把"链路类型"翻译成 `make_source()` 的参数。
    """

    def __init__(self, src, device_id: int = 1):
        self._src = src
        self.device_id = int(device_id)
        self._started = False
        self._t0 = 0.0
        # 下行命令走哪条腿：串口复用采集线程手里的同一个句柄（另开一个必被拒），
        # UDP/TCP 走 tx 的单包发送。这里只决定一次，发送时不再猜。
        self._cmd = CommandSender(src)

    # ---------------- 构造 ----------------
    @classmethod
    def serial(cls, com: Optional[str] = None, baud: Optional[int] = None,
               protocol: Optional[str] = None,
               device_id: int = 1, raw_dump: Optional[str] = None) -> "Ev1Session":
        cfg = contract.load_run_config()
        return cls(cls._make("serial", com=com or cfg.get("com"),
                             baud=baud or cfg.get("baud"), protocol=protocol,
                             raw_dump=raw_dump), device_id)

    @classmethod
    def udp(cls, target_ip: Optional[str] = None, port: Optional[int] = None,
            protocol: Optional[str] = None,
            device_id: int = 1, raw_dump: Optional[str] = None) -> "Ev1Session":
        cfg = contract.load_run_config()
        return cls(cls._make("udp", target_ip=target_ip or cfg.get("target_ip"),
                             port=port or cfg.get("port"),
                             protocol=protocol, raw_dump=raw_dump), device_id)

    @classmethod
    def tcp_client(cls, host: Optional[str] = None, port: Optional[int] = None,
                   protocol: Optional[str] = None,
                   device_id: int = 1, raw_dump: Optional[str] = None) -> "Ev1Session":
        cfg = contract.load_run_config()
        return cls(cls._make("tcp-client", host=host or cfg.get("host"),
                             port=port or cfg.get("port"),
                             protocol=protocol, raw_dump=raw_dump), device_id)

    @staticmethod
    def _make(kind: str, **kw):
        from source import make_source

        cfg = contract.load_run_config()
        protocol = kw.pop("protocol", None) or cfg.get("protocol") or "fw100"
        # 合同 F2/F3: 帧布局与 ADS1299 增益必须和 config/run.json 同源，
        # API 路径不能只用 parse_argv([]) 的进程内默认值。
        for key in ("eeg_gain", "eeg_vref", "eeg_preamp_gain"):
            if kw.get(key) is None and cfg.get(key) is not None:
                kw[key] = cfg[key]
        try:
            return make_source(kind, protocol=protocol,
                               proto="serial" if kind == "serial" else "udp", **kw)
        except Exception as e:  # noqa: BLE001 - 统一成一句人话
            raise Ev1Error(f"创建 {kind} 链路失败: {e}") from e

    @staticmethod
    def _route_of(src) -> tuple[str, object]:
        """决定下行命令的发送通路。返回 (route, transport)。"""
        rx = getattr(src, "_rx", None)
        if hasattr(rx, "write_frame"):          # 串口：复用采集线程的句柄
            return "serial", rx
        if getattr(src, "proto", None) == "udp" and hasattr(rx, "write"):
            return "udp", rx
        target_ip = getattr(src, "target_ip", None)
        port = getattr(rx, "port", None) or getattr(src, "port", None)
        if target_ip and port:
            return "udp", tx.UdpTransport(str(target_ip), int(port))
        host = getattr(rx, "host", None)
        if host and port:
            return "tcp", tx.TcpTransport(str(host), int(port))
        return "none", None

    # ---------------- 生命周期 ----------------
    def start(self) -> "Ev1Session":
        if self._started:
            return self
        try:
            self._src.start()
        except Exception as e:  # noqa: BLE001
            raise Ev1Error(f"链路打不开: {e}") from e
        self._started = True
        self._t0 = time.monotonic()
        return self

    def stop(self) -> None:
        if not self._started:
            return
        try:
            self._src.stop()
        except Exception as e:  # noqa: BLE001 - 关闭失败要说出来, 不能吞
            raise Ev1Error(f"链路关闭失败: {e}") from e
        finally:
            self._started = False

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "Ev1Session":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------- 取数据 ----------------
    def frames(self, timeout: Optional[float] = None, idle_sleep: float = 0.002
               ) -> Iterator[dict]:
        """逐帧产出结构化样本。键与界面 `Monitor14.push_frame` 的形参一致：

        seq, eeg_uv(N 路 µV, N=config 的 eeg_channels), hbo/hbr(N_FNIRS 路),
        raw(20 路原始码值, 可能为 None), battery, acc_xyz/gyro_xyz, ts_abs_ms,
        event_type, event_ts, device_id, t_dev_ms, fnirs_version, fnirs_new。

        timeout: 多少秒没有新帧就结束迭代并抛 `Ev1Error`（None=永不超时）。
        这一点故意不静默：调用方在等数据，拿不到必须知道是"没数据"，不是循环卡住。
        """
        if not self._started:
            self.start()
        last = time.monotonic()
        while True:
            try:
                batch = self._src.poll_frames() or []
            except Exception as e:  # noqa: BLE001
                raise Ev1Error(f"取帧失败: {e}") from e
            if batch:
                last = time.monotonic()
                for fr in batch:
                    yield fr
            else:
                if timeout is not None and time.monotonic() - last > float(timeout):
                    raise Ev1Error(f"{float(timeout):g}s 内没有新帧：检查链路/固件是否在发数据")
                time.sleep(idle_sleep)

    def read(self, n: int = 1, timeout: Optional[float] = 2.0) -> list[dict]:
        """读固定条数（一次性取数场景）。拿不够就抛，不返回短列表。"""
        out: list[dict] = []
        for fr in self.frames(timeout=timeout):
            out.append(fr)
            if len(out) >= int(n):
                return out
        return out

    def stats(self) -> dict:
        """链路统计：packets/bytes/frames/fps/crc_bad/hdr_bad/queue_dropped…"""
        try:
            return dict(self._src.stats())
        except Exception as e:  # noqa: BLE001
            raise Ev1Error(f"取统计失败: {e}") from e

    # ---------------- 参数 ----------------
    def read_params(self) -> dict:
        """上位机当前生效的参数（不是设备寄存器回读）。

        设备侧寄存器值请用 `reg_read()` 下发命令、再解析 `AA57` 应答，
        命令明细见 `docs/数据协议_v1.md` §6、`commands.py`。
        """
        return {
            "protocol": getattr(self._src, "proto", None) or getattr(self._src, "kind", ""),
            "eeg_channels": int(contract.N_EEG),
            "fnirs_channels": int(contract.N_FNIRS),
            "fnirs_wavelengths_nm": list(contract.FNIRS_WLS),
            "eeg_channel_source": contract.EEG_CHANNELS_SOURCE,
            "csv_columns": contract.csv_header(),
        }

    # ---------------- 下发命令 ----------------
    def _send(self, frame: bytes, what: str) -> int:
        """发一条已编码的命令帧，返回实际写出的字节数。

        发送通路在会话建立时就定了（见 `CommandSender`）：串口复用采集线程的
        句柄，UDP/TCP 走 tx 的单包发送。任何失败都抛 `Ev1Error` 并带上原因。
        """
        if not self._started:
            raise Ev1Error(f"{what} 未发送：会话还没 start()")
        return self._cmd.send(frame, what)

    def set_config(self, eeg_hz: int, led_code: int = 0, ch_mask: Optional[int] = None):
        """F5：采样率 / LED 电流码 / 通道使能位图。

        ch_mask 不传时从 `contract.N_EEG` 派生，不再默认 4 路。
        """
        return self._send(commands.set_config(self.device_id, eeg_hz, led_code, ch_mask),
                          "SET_CONFIG")

    def start_acq(self):
        """F5/F1：命令设备开始采集。"""
        return self._send(commands.start_stop(self.device_id, True), "START")

    def stop_acq(self):
        return self._send(commands.start_stop(self.device_id, False), "STOP")

    def soft_marker(self, event_type: int = 3):
        """F8：软标记（3=上位机软件标记，1=SYNC IN，2=外部触发）。"""
        return self._send(commands.soft_marker(self.device_id, event_type), "SOFT_MARKER")

    def sync_out(self, hz: Optional[float] = None):
        """F8：周期同步脉冲；传 None 关闭。只支持 0.5/1/2 Hz。"""
        frame = commands.sync_off(self.device_id) if hz is None else \
            commands.sync_out(self.device_id, hz)
        return self._send(frame, "SYNC_OUT")

    def sync_time(self, unix_ms: Optional[int] = None):
        """F2：对时。不传则用本机当前时间，设备据此填 ts_abs_ms。"""
        ms = int(unix_ms if unix_ms is not None else time.time() * 1000)
        return self._send(commands.set_time(self.device_id, ms), "SET_TIME")

    def test_signal(self, on: bool = True):
        """F4：ADS1299 内部方波测试信号。"""
        return self._send(commands.test_signal(self.device_id, on), "TEST_SIGNAL")

    def led_force(self, channel: int, on: bool = True):
        """F4：单 LED 强制点亮（验收时逐个点光源核位置）。"""
        return self._send(commands.led_force(self.device_id, channel, on), "LED_FORCE")

    def reg_write(self, chip: int, reg: int, value: int):
        """F4：寄存器写（chip: 0=ADS1299，1..8=AFE4404）。"""
        return self._send(commands.reg_write(self.device_id, chip, reg, value), "REG_WRITE")

    def reg_read(self, chip: int, reg: int):
        """F4：寄存器读——只负责发命令；应答用 `commands.decode_response()` 解析。"""
        return self._send(commands.reg_read(self.device_id, chip, reg), "REG_READ")


@contextmanager
def open_session(kind: str = "serial", **kw):
    """函数式入口：`with open_session("serial", com="COM4") as s:` """
    maker = {"serial": Ev1Session.serial, "udp": Ev1Session.udp,
             "tcp-client": Ev1Session.tcp_client}.get(kind)
    if maker is None:
        raise Ev1Error(f"不支持的链路类型 {kind!r}，可选 serial / udp / tcp-client")
    s = maker(**kw)
    try:
        yield s.start()
    finally:
        s.close()

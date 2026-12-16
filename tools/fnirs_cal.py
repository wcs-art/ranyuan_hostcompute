"""fNIRS 定标诊断：直接对真板发 CAL 命令，原文照存。

用法（都在项目根目录下执行）：
    .venv/Scripts/python.exe tools/fnirs_cal.py --list
    .venv/Scripts/python.exe tools/fnirs_cal.py config          # CAL CONFIG 1..4
    .venv/Scripts/python.exe tools/fnirs_cal.py raw             # CAL RAW
    .venv/Scripts/python.exe tools/fnirs_cal.py source 1 1 25   # 只开 S1/TX1 码 25
    .venv/Scripts/python.exe tools/fnirs_cal.py dark 1000       # 遮光累计 1000 轮
    .venv/Scripts/python.exe tools/fnirs_cal.py status          # CAL DARK STATUS
    .venv/Scripts/python.exe tools/fnirs_cal.py result          # CAL DARK RESULT
    .venv/Scripts/python.exe tools/fnirs_cal.py status_query    # FNIRS STATUS

纪律（这个文件是给现场用的，不是自测）：
 1. 只发 README_FNIRS_CALIBRATION.md 里写明的命令。命令回包的**格式没有公布**，
    所以按"读到整行 + 静默 300ms"收，原文照打、照存进 capture/fnirs_cal_<ts>_<子命令>.txt，
    不做任何猜测性解析（不把没见过的行当成功）。
 2. 没收到 OK/ERR 就明说超时，并把已收到的原文打出来；不编造"已完成"。
 3. 串口必须先真的存在。0 个串口直接报错退出，不降级到模拟数据。
 4. 上位机界面不能同时占着同一个 COM 口（Windows 串口独占）。跑之前先把上位机断开。

单位：CAL RAW / CAL DARK 的数值都是 ADC 差分码（LED−ambient），不是 PD 电流，
也不是功率密度。要变成 mW/cm² 还得用已校准仪器拟合出的 k，本工具只取原始码。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import re
import sys
import time
from typing import Optional
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ev1_paths import install as _ev1_install; _ev1_install()

import serial  # noqa: E402
from serial.tools import list_ports  # noqa: E402

import contract  # noqa: E402
import receivers  # noqa: E402
from receivers import LinkError, _stop_optical_until_idle, _send_eeg_command  # noqa: E402

RUN_CFG = contract.load_run_config()
BAUD = int(RUN_CFG.get("baud") or 3_000_000)
CAPTURE_DIR = ROOT / "capture"
QUIET_S = 0.30          # 一行之后静默多久算这条命令的输出结束
RESULT_SLOTS = 10       # 十槽
RESULT_WAVES = 2


def _ts() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def list_ports_text() -> str:
    ps = sorted(list_ports.comports(), key=lambda p: p.device)
    if not ps:
        return "未检测到任何串口（设备未插、未上电，或 USB-UART 驱动没起来）"
    return "\n".join(f"  {p.device:<8} {p.description}  [{p.hwid}]" for p in ps)


def pick_port(explicit: str) -> str:
    if explicit:
        return explicit
    cfg_port = str(RUN_CFG.get("com") or "").strip()
    if cfg_port:
        return cfg_port
    ps = sorted(list_ports.comports(), key=lambda p: p.device)
    if not ps:
        raise SystemExit("没有可用串口：\n" + list_ports_text() +
                         "\n请插上设备后重跑，或用 --com COMx 指定。")
    if len(ps) > 1:
        raise SystemExit("检测到多个串口，请用 --com 指定控制口：\n" + list_ports_text())
    return ps[0].device


class Journal:
    """把本次所有收发原文写进 capture/，作为现场证据文件。"""

    def __init__(self, tag: str) -> None:
        CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = CAPTURE_DIR / f"fnirs_cal_{stamp}_{tag}.txt"
        self._fh = self.path.open("w", encoding="utf-8")
        self.line(f"# fNIRS CAL 诊断  {_ts()}")

    def line(self, text: str) -> None:
        self._fh.write(text + "\n")
        self._fh.flush()
        print(text)

    def close(self) -> None:
        self._fh.close()


def _printable_lines(raw: bytes) -> list[str]:
    """从可能混着二进制帧的字节流里挑出固件文本行。

    只保留 >=85% 是可打印 ASCII 的行：既能滤掉 100B 帧，又不会把
    带制表/空格的寄存器表头误杀。原文同时整份存进 evidence 文件。
    """
    out = []
    for chunk in raw.split(b"\r\n"):
        if not chunk:
            continue
        text = chunk.decode("ascii", "replace")
        good = sum(1 for ch in text if 32 <= ord(ch) < 127 or ch in "\t ")
        if good >= 0.85 * max(1, len(text)):
            out.append(text)
    return out


def _drain(ser, deadline_s: float, quiet_s: float = QUIET_S) -> bytes:
    """读到静默 quiet_s 或总超时；返回原始字节。"""
    end = time.monotonic() + deadline_s
    last = time.monotonic()
    buf = bytearray()
    while time.monotonic() < end:
        chunk = ser.read(min(max(ser.in_waiting, 1), 4096))
        if chunk:
            buf.extend(chunk)
            last = time.monotonic()
        elif buf and time.monotonic() - last >= quiet_s:
            break
    return bytes(buf)


def send_text(ser, journal: Journal, command: str, timeout_s: float = 5.0,
              echo: bool = True) -> tuple[str, Optional[bool]]:
    """发一条文本命令，收回包原文。返回 (原文, 是否见到 OK/ERR)。"""
    if echo:
        journal.line(f">>> {command}")
    ser.reset_input_buffer()
    receivers._write_serial_command(ser, command)
    raw = _drain(ser, timeout_s)
    lines = _printable_lines(raw)
    for ln in lines:
        journal.line(f"    {ln}")
    if not lines:
        journal.line(f"    (无文本回包，收到 {len(raw)} 字节；可能是帧数据或固件没回)")
    has_ok = any(re.match(r"\s*OK\b", ln) for ln in lines)
    has_err = any(re.match(r"\s*ERR\b", ln) for ln in lines)
    return "\n".join(lines), (True if has_ok else (False if has_err else None))


def _status_fields(text: str) -> dict[str, str]:
    return {k.lower(): v for k, v in re.findall(r"(\w+)\s*=\s*(-?\d+)", text)}


# --------------------------------------------------------------------------
# 子命令
# --------------------------------------------------------------------------


def cmd_config(ser, journal: Journal) -> int:
    """README 第 1 步：停光学 → 停 EEG 输出 → 逐源回读 AFE 寄存器。

    EEG UART OFF 是必须的：3M 波特下连续发帧会把文本回包冲散。
    """
    journal.line("## 前置：停光学")
    try:
        _stop_optical_until_idle(ser)
        journal.line("    FNIRS OPTICAL STOP hal=0 已确认")
    except LinkError as exc:
        journal.line(f"    [失败] {exc}")
        return 2

    journal.line("## 前置：停 EEG 输出（让文本通道干净）")
    send_text(ser, journal, "EEG UART OFF")

    journal.line("## CAL CONFIG 1..4")
    fails = 0
    for src in (1, 2, 3, 4):
        text, ok = send_text(ser, journal, f"FNIRS CAL CONFIG {src}", timeout_s=6.0)
        if ok is not True:
            fails += 1
            journal.line(f"    [未确认] source={src}")
        rf = re.findall(r"(?:rf1|rf2)_ohm\s*=\s*(\d+)", text)
        if rf:
            journal.line(f"    → 名义 Rf 回读: {rf}")
    journal.line(f"## 结论：4 条里未确认 {fails} 条")
    return 0 if fails == 0 else 3


def cmd_raw(ser, journal: Journal) -> int:
    journal.line("## CAL RAW（要求四板光学已运行并完成至少一轮）")
    _text, ok = send_text(ser, journal, "FNIRS CAL RAW", timeout_s=6.0)
    if ok is not True:
        journal.line("    [未确认] 上面若报状态不满足(错误码 3)，先 MODE/START 再重试")
        return 3
    return 0


def cmd_source(ser, journal: Journal, src: str, tx: str, code: str) -> int:
    journal.line("## 前置：停光学（CAL SOURCE 要求光学停止）")
    try:
        _stop_optical_until_idle(ser)
        journal.line("    FNIRS OPTICAL STOP hal=0 已确认")
    except LinkError as exc:
        journal.line(f"    [失败] {exc}")
        return 2
    cmd = f"FNIRS CAL SOURCE {src} {tx} {code}"
    _text, ok = send_text(ser, journal, cmd, timeout_s=6.0)
    if ok is None:
        journal.line("    [未确认]")
        return 3
    if ok is True:
        journal.line("    预设已写入 RAM；要生效还需 MODE + OPTICAL START。")
        mode = str(RUN_CFG.get("optical_mode") or "SEQ")
        send_text(ser, journal, f"FNIRS MODE {mode}")
        send_text(ser, journal, "FNIRS OPTICAL START")
    return 0


def _wait_optical_ready(ser, journal: Journal, limit_s: float = 30.0) -> bool:
    """轮询 FNIRS STATUS 直到 active=1 且 sync=1。"""
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        text, _ok = send_text(ser, journal, "FNIRS STATUS", timeout_s=3.0)
        f = _status_fields(text)
        if f.get("active") == "1" and f.get("sync") == "1":
            journal.line("    光学已就绪 active=1 sync=1")
            return True
        time.sleep(0.5)
    journal.line(f"    [失败] {limit_s:.0f}s 内没等到 active=1 sync=1")
    return False


def cmd_dark(ser, journal: Journal, rounds: int) -> int:
    """README 第 2 步：清空 LED 预设 → 四板模式 → 启动 → 等就绪 → 累计 N 轮 → 读结果。

    遮光由操作者保证：本工具无法知道探头有没有盖严，所以只如实记录
    "本次结果在什么条件下取得"，不去判断它合不合格。
    """
    journal.line("## 前置：清空四路 LED 预设 + 四板模式")
    try:
        _stop_optical_until_idle(ser)
    except LinkError as exc:
        journal.line(f"    [失败] {exc}")
        return 2
    send_text(ser, journal, "FNIRS CAL SOURCE 0 0 0")
    mode = str(RUN_CFG.get("optical_mode") or "SEQ")
    send_text(ser, journal, f"FNIRS MODE {mode}")
    _t, ok = send_text(ser, journal, "FNIRS OPTICAL START")
    if ok is not True:
        journal.line("    [失败] 光学启动未确认")
        return 3

    journal.line("## 等待光学就绪")
    if not _wait_optical_ready(ser, journal):
        return 3

    journal.line(f"## 开始累计 {rounds} 轮（请确认探头已完全遮光）")
    _t, ok = send_text(ser, journal, f"FNIRS CAL DARK START {rounds}", timeout_s=6.0)
    if ok is not True:
        journal.line("    [失败] DARK START 未确认")
        return 3

    end = time.monotonic() + max(60.0, rounds * 0.5)
    while time.monotonic() < end:
        time.sleep(1.0)
        text, _ok = send_text(ser, journal, "FNIRS CAL DARK STATUS", timeout_s=3.0)
        f = _status_fields(text)
        if f.get("interrupted") == "1":
            journal.line("    [失败] 固件报告暗场采集中断")
            return 3
        completion_flags = ("complete", "done", "finished")
        if any(f.get(key) == "1" for key in completion_flags):
            return cmd_result(ser, journal)
        # 旧回包可能只提供已采轮数。显式 complete=0 时继续等固件确认。
        if "collected" in f and not any(key in f for key in completion_flags):
            target = int(f.get("requested", f.get("target", str(rounds))))
            if target > 0 and int(f["collected"]) >= target:
                return cmd_result(ser, journal)
    journal.line("    [超时] 暗场采集未确认完成")
    return 3


def cmd_status(ser, journal: Journal) -> int:
    _t, ok = send_text(ser, journal, "FNIRS CAL DARK STATUS", timeout_s=5.0)
    return 0 if ok is not None else 3


def cmd_result(ser, journal: Journal) -> int:
    journal.line("## CAL DARK RESULT（十槽双波长的码均值/最小/最大）")
    text, ok = send_text(ser, journal, "FNIRS CAL DARK RESULT", timeout_s=8.0)
    if ok is not True:
        journal.line("    [未确认] 若是「采集未完成/提前停止」，固件按设计拒绝返回部分数据")
        return 3
    nums = re.findall(r"-?\d+", text)
    journal.line(f"    → 本次回包共 {len(nums)} 个数值"
                 f"（十槽×两波长×均值/最小/最大，理论 {RESULT_SLOTS * RESULT_WAVES * 3} 个）")
    if len(nums) < RESULT_SLOTS * RESULT_WAVES * 3:
        journal.line("    注意：数量不足，说明回包不是完整三列格式，按原文人工核对，别按位置硬套")
    return 0


def cmd_status_query(ser, journal: Journal) -> int:
    send_text(ser, journal, "FNIRS STATUS", timeout_s=5.0)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="fNIRS CAL 真板诊断（原文照存）")
    ap.add_argument("sub", nargs="?", default="config",
                    choices=["config", "raw", "source", "dark", "status", "result",
                             "status_query"])
    ap.add_argument("args", nargs="*", help="source: <src> <tx> <code>；dark: <rounds>")
    ap.add_argument("--com", default="", help="控制串口，如 COM5；留空=配置文件或唯一串口")
    ap.add_argument("--list", action="store_true", help="只列串口，不打开")
    ns = ap.parse_args(argv)

    if ns.list:
        print(list_ports_text())
        return 0

    port = pick_port(ns.com)
    journal = Journal(ns.sub)
    journal.line(f"# 串口 {port} @ {BAUD} baud   配置 optical_mode={RUN_CFG.get('optical_mode')}")
    try:
        ser = serial.Serial(port, BAUD, timeout=0.05, write_timeout=2.0)
    except Exception as exc:  # noqa: BLE001 - 串口异常类型不固定，原文上报
        journal.line(f"[打不开串口] {type(exc).__name__}: {exc}")
        journal.line("原因通常是：上位机还连着这个口（Windows 串口独占）/ 口被别的工具占用。")
        journal.close()
        return 4

    try:
        if ns.sub == "config":
            rc = cmd_config(ser, journal)
        elif ns.sub == "raw":
            rc = cmd_raw(ser, journal)
        elif ns.sub == "source":
            if len(ns.args) != 3:
                journal.line("source 需要三个参数：<source> <tx> <code>，例如 source 1 1 25")
                rc = 1
            else:
                rc = cmd_source(ser, journal, ns.args[0], ns.args[1], ns.args[2])
        elif ns.sub == "dark":
            rounds = int(ns.args[0]) if ns.args else 1000
            if not 1 <= rounds <= 1000:
                journal.line("rounds 必须在 1..1000")
                rc = 1
            else:
                rc = cmd_dark(ser, journal, rounds)
        elif ns.sub == "status":
            rc = cmd_status(ser, journal)
        elif ns.sub == "result":
            rc = cmd_result(ser, journal)
        else:
            rc = cmd_status_query(ser, journal)
    finally:
        try:
            ser.close()
        except Exception:  # noqa: BLE001
            pass
        journal.line(f"# 结束 {_ts()}  rc={rc}")
        journal.line(f"# 原文证据: {journal.path}")
        journal.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

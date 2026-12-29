"""EV1 连续采集诊断。每次启动一个目录，日志不依赖窗口存活。"""
import datetime
import faulthandler
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
import traceback
import zipfile

import numpy as np
try:
    import psutil
except ImportError:
    psutil = None


def root_dir():
    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
    return base / "logs" / "longtest"


def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


def hms(seconds):
    h, r = divmod(int(seconds), 3600)
    return f"{h:02}:{r // 60:02}:{r % 60:02}"


class RunLog:
    def __init__(self, root, build, *, diagnostics=True):
        self.path = root / (datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{os.getpid()}")
        self.path.mkdir(parents=True)
        self.file = (self.path / "events.jsonl").open("a", encoding="utf-8", buffering=1)
        self.trace = (self.path / "threads.log").open("a", encoding="utf-8", buffering=1)
        self.lock = threading.RLock()
        self.started = self.ui = self.last_beat = time.monotonic()
        self.done = threading.Event()
        self.error = ""
        self.process = psutil.Process() if psutil else None
        self.active = self.stalled = self.hung = False
        self.longest = self.segment = self.total = 0.
        self.gaps = self.sessions = 0
        self.last = None
        self.link_error = ""
        self.hooks = diagnostics
        self.write("程序启动", 版本=build, 系统=platform.platform(), Python=sys.version, PID=os.getpid())
        if diagnostics:
            self.old_sys, self.old_thread = sys.excepthook, threading.excepthook
            sys.excepthook = self.exception
            threading.excepthook = self.thread_exception
            self.owns_fault = not faulthandler.is_enabled()
            if self.owns_fault:
                try:
                    faulthandler.enable(self.trace, all_threads=True)
                except (OSError, RuntimeError) as exc:
                    self.owns_fault = False
                    self.write("崩溃栈捕获不可用", 原因=str(exc))
            self.worker = threading.Thread(target=self.watch, daemon=True, name="EV1-watchdog")
            self.worker.start()

    def write(self, event, **fields):
        with self.lock:
            if self.file.closed:
                return
            try:
                row = dict(时间=stamp(), 事件=event, 进程运行秒=round(time.monotonic()-self.started, 3),
                           采集次数=self.sessions, 中断次数=self.gaps,
                           累计收帧=hms(self.total), 最长连续=hms(self.longest), **fields)
                self.file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            except (OSError, ValueError, TypeError) as exc:
                self.error = str(exc)

    def exception(self, typ, exc, tb):
        self.write("未捕获异常", 栈="".join(traceback.format_exception(typ, exc, tb)))
        self.old_sys(typ, exc, tb)

    def thread_exception(self, args):
        self.write("线程异常", 线程=getattr(args.thread, "name", "?"),
                   栈="".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)))
        self.old_thread(args)

    def watch(self):
        while not self.done.wait(1):
            delay = time.monotonic() - self.ui
            if delay > 10 and not self.hung:
                self.hung = True
                self.write("界面心跳超时", 秒=round(delay, 2))
                try:
                    print(stamp(), "UI timeout", file=self.trace, flush=True)
                    faulthandler.dump_traceback(self.trace, all_threads=True)
                except (OSError, ValueError, RuntimeError) as exc:
                    self.write("线程栈采集失败", 原因=str(exc))
            elif delay <= 10 and self.hung:
                self.hung = False
                self.write("界面心跳恢复")

    def begin(self, **config):
        self.sessions += 1
        self.active = True
        self.stalled = False
        self.last = None
        self.segment = 0.
        self.link_error = ""
        self.waiting = time.monotonic()
        self.write("采集连接", **config)

    def interrupt(self, now):
        if self.stalled:
            return
        self.stalled = True
        if self.last is None:
            self.write("等待首帧超时", 等待秒=round(now-self.waiting, 3))
        else:
            self.gaps += 1
            self.write("收帧中断", 最后收帧时间=self.last_wall, 本段连续=hms(self.segment))

    def batch(self, now):
        if not self.active:
            return
        if self.last is None:
            self.write("首批收帧", 等待秒=round(now-self.waiting, 3))
        elif now-self.last > 2:
            self.interrupt(now)
            self.write("收帧恢复", 间隔秒=round(now-self.last, 3), 最后收帧时间=self.last_wall)
            self.segment = 0.
        else:
            self.segment += now-self.last
            self.total += now-self.last
            self.longest = max(self.longest, self.segment)
        self.last = now
        self.last_wall = stamp()
        self.stalled = False

    def tick(self, monitor):
        now = self.ui = time.monotonic()
        if self.active and now - (self.waiting if self.last is None else self.last) > 2:
            self.interrupt(now)
        if now - self.last_beat >= 10:
            self.last_beat = now
            self.snapshot("心跳", monitor)

    def snapshot(self, event, m):
        stats = {}
        if self.process:
            try:
                stats["内存MB"] = round(self.process.memory_info().rss / 1048576, 1)
                stats["CPU百分比"] = self.process.cpu_percent()
            except (psutil.Error, OSError):
                pass
        # 记录最近约 3 秒 CH1 的范围，不写入原始波形样本。
        count = min(m._n_fn, m.buf_hbo.shape[1], max(1, int(m.fs_fnirs * 3)))
        for name, buf in zip(("波长1", "波长2") if m.wave_view else ("ΔHbO₂", "ΔHbR"),
                             (m.buf_hbo, m.buf_hbr)):
            data = np.take(buf[0], np.arange(m._n_fn-count, m._n_fn), mode="wrap")
            valid = data[np.isfinite(data)]
            stats["CH1_" + name] = [float(valid.min()), float(valid.max())] if valid.size else None
        # 最近 50 个光学采样中的实际 ADC 值。未上报的槽不计入分母。
        if m.raw_tail and m.fnirs_version:
            tail = np.asarray(m.raw_tail, dtype=float).reshape(-1, 10, 2)
            channels = {}
            for i, pair in enumerate(tail.transpose(1, 0, 2), 1):
                pair = pair[np.isfinite(pair).all(axis=1)]
                if len(pair):
                    channels[str(i)] = dict(样本数=len(pair), 最小值=pair.min(axis=0).tolist(),
                                            最大值=pair.max(axis=0).tolist(),
                                            非正数=(pair <= 0).sum(axis=0).tolist())
            stats["双波长原始码"] = channels
        self.write(event, **stats, 状态=("未采集" if not self.active else "等待数据" if self.stalled or
                   self.last is None else "收帧中"), 本段连续=hms(self.segment),
                   设备=m._device_id, 收帧=m._recv, 丢帧=m._lost, 重复=m._dups,
                   序号=m._seq_last, 帧处理异常=getattr(m, "_tick_errors", 0),
                   速率=round(float(m.fs_measured or 0), 2), 录制=m._writer is not None,
                   暂停显示=m.paused, 页=m._page+1, 指标=m.cmb_fnirs.currentText(),
                   解算异常=getattr(m, "n_derive_error", 0), 线程数=threading.active_count())

    def end(self, monitor):
        if self.active:
            self.snapshot("采集停止", monitor)
            self.active = False

    def close(self):
        if self.done.is_set():
            return
        self.done.set()
        if self.hooks:
            sys.excepthook, threading.excepthook = self.old_sys, self.old_thread
            self.worker.join(timeout=1)
            if self.owns_fault:
                faulthandler.disable()
        with self.lock:
            self.write("正常退出")
            self.file.close()
            self.trace.close()


def export_session(path, dest, live=False):
    """取固定长度快照，导出时不阻塞后台继续写日志。"""
    first = last = None
    timeline = []
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        with (path / "events.jsonl").open("rb") as src, z.open("events.jsonl", "w") as out:
            limit = os.fstat(src.fileno()).st_size
            while src.tell() < limit:
                line = src.readline()
                if not line:
                    break
                out.write(line)
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if row["事件"] not in ("日志", "心跳", "EEG配置") and len(timeline) < 1000:
                    detail = " ".join(f"{k}={row[k]}" for k in
                                      ("最后收帧时间", "本段连续", "间隔秒", "原因", "内容", "来源", "端口")
                                      if k in row)
                    timeline.append(f"{row['时间']}  {row['事件']}  {detail[:240]}")
                first = first or row
                last = row
        if not last:
            raise ValueError("没有完整的日志记录")
        trace = path / "threads.log"
        if trace.exists():
            z.write(trace, "threads.log")
        state = ("正常退出" if last["事件"] == "正常退出" else
                 "运行中快照" if live else "未见正常退出记录，需核对进程状态")
        z.writestr("summary.txt", f"""EV1 长测记录 · {state}
启动时间 {first['时间']}
最后记录 {last['时间']}  {last['事件']}
程序运行至最后记录 {hms(last['进程运行秒'])}
采集次数 {last['采集次数']}    超过 2 秒的收帧中断次数 {last['中断次数']}
累计收帧时长 {last['累计收帧']}    最长连续收帧 {last['最长连续']}
按主机处理数据批次计时，间隔超过 2 秒分段。未将多段相加作为连续时间。
每 10 秒记录心跳。最后记录不等于崩溃时刻。请核对数据源、异常、断线和线程栈。
events.jsonl 为逐行事件，threads.log 为可捕获的卡顿或崩溃栈。
\n关键事件（前 1000 条）\n""".encode("utf-8-sig") + "\n".join(timeline).encode("utf-8"))

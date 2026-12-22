"""模拟实机数据流：按 fw04 协议向本机 UDP 端口持续发送 4 路 EEG + 10 路 fNIRS 帧。

用于没有硬件时观察上位机“像接了真机一样”的完整运行情况：
  - 终端 1（上位机）：
      .venv\\Scripts\\python.exe main.py --source=udp --port=5000 --auto-connect
  - 终端 2（模拟设备，默认 60 秒、1000 帧/秒）：
      .venv\\Scripts\\python.exe tools\\send_demo_frames.py
  - 浏览器/抓包可用 --host=127.0.0.1 --port=5000 --fps=1000 --seconds=60 调整

数据内容：
  EEG 4 路：10 Hz α 波、5 Hz θ 混合、1 Hz δ 慢波、12 Hz 纺锤样波；
  fNIRS 10 路 × 2 波长：约 100 Hz 更新，叠加 0.1 Hz 慢振荡与 1 Hz 心跳样波动。
只发上行数据，不模拟设备下行应答（不显示电量/固件信息）。
"""
from __future__ import annotations

import argparse
import math
import random
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ev1_paths import install as _ev1_install  # noqa: E402
_ev1_install()

import contract  # noqa: E402
import device_frame as df  # noqa: E402


def build_frame(i: int, fps: float, cfg: dict, rng: random.Random) -> bytes:
    """按当前帧布局组一帧：eeg 为电极端 µV 折算后的 LSB 码值。"""
    t = i / fps
    gain = df.EEG_GAIN_UV_PER_LSB
    n_eeg = contract.N_EEG
    # 4 路典型节律，幅度按传感器端 µV 设定，码值按与固件一致的增益系数折算。
    bursts = 0.55 + 0.45 * math.sin(2 * math.pi * 0.12 * t)
    waves = [
        18.0 * math.sin(2 * math.pi * 10.0 * t) + 5.0 * math.sin(2 * math.pi * 0.2 * t),
        9.0 * math.sin(2 * math.pi * 10.0 * t) + 6.0 * math.sin(2 * math.pi * 5.0 * t),
        14.0 * math.sin(2 * math.pi * 1.2 * t) + 3.0 * math.sin(2 * math.pi * 0.1 * t),
        12.0 * bursts * math.sin(2 * math.pi * 12.0 * t),
    ]
    eeg = []
    for ch in range(n_eeg):
        uv = waves[ch % len(waves)] + rng.gauss(0.0, 1.2)
        eeg.append(int(round(uv / gain)))

    n_ch = contract.N_FNIRS
    n_wl = len(contract.FNIRS_WLS)
    # fNIRS 约 100 Hz 更新一次，其余帧沿用上次值（与真机的光学更新节奏一致）。
    fnirs = []
    for c in range(n_ch):
        row = []
        for w in range(n_wl):
            base = 14000.0 - c * 180.0 - w * 260.0
            slow = 380.0 * math.sin(2 * math.pi * (0.08 + 0.004 * c) * t + 0.5 * c)
            heart = 55.0 * math.sin(2 * math.pi * 1.05 * t + 0.3 * w)
            row.append(int(round(base + slow + heart + rng.gauss(0.0, 4.0))))
        fnirs.append(row)

    dev = int(cfg.get("device_id", 1))
    ts = int(round(i * 1000.0 / fps))
    flags = df.FLAG_FNIRS_NEW if i % 10 == 0 else 0
    return df.pack_frame(
        dev=dev, seq=i & 0xFFFFFFFF, ts=ts, eeg=eeg, fnirs=fnirs,
        flags=flags, ts_abs=int(time.time() * 1000),
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="按 fw04 协议发送本机 UDP 模拟实机数据")
    ap.add_argument("--host", default="127.0.0.1", help="目标 IP（默认本机）")
    ap.add_argument("--port", type=int, default=5000, help="目标端口（默认 5000）")
    ap.add_argument("--fps", type=float, default=1000.0, help="发送帧率（默认 1000）")
    ap.add_argument("--seconds", type=float, default=60.0, help="持续秒数（默认 60）")
    args = ap.parse_args(argv)

    cfg = contract.load_run_config()
    df.configure(
        layout="fw04",
        gain=float(cfg.get("eeg_gain", 24.0)),
        vref=float(cfg.get("eeg_vref", 4.5)),
        preamp_gain=float(cfg.get("eeg_preamp_gain", 1000.0)),
    )
    rng = random.Random(20261222)
    total = max(1, int(round(args.fps * args.seconds)))
    frame_len = df.get_layout().frame_len
    print(f"目标 {args.host}:{args.port}  fw04 {frame_len}B/帧  "
          f"{total} 帧 @ {args.fps:.0f} fps（{args.seconds:.0f}s）")
    sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target = (args.host, args.port)
    t0 = time.perf_counter()
    sent = 0
    try:
        for i in range(total):
            pkt = build_frame(i, args.fps, cfg, rng)
            sk.sendto(pkt, target)
            sent += 1
            # 按发送序号对齐节拍；落后时不追赶、不积压突发包。
            delay = t0 + (i + 1) / args.fps - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif sent % 200 == 0 and time.perf_counter() - t0 > (i + 1) / args.fps + 2.0:
                print("[WARN] 本机发送节拍落后，可降低 --fps（如 500）")
    except KeyboardInterrupt:
        pass
    finally:
        sk.close()
    dt = time.perf_counter() - t0
    print(f"完成: 已发 {sent} 帧 / {dt:.1f}s ≈ {sent / max(dt, 1e-9):.1f} fps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

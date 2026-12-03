"""合同 4.2「二级：封装并开放必要接口」回归。

甲方要在自己的程序里接这套链路，接口必须满足三条：拿得到结构化样本+时间戳、
命令真能发出去、失败要报错不装成功。这里用假链路验证这三条，不碰硬件。
"""
from __future__ import annotations

import time

import pytest

import api
import contract


class _FakeSerialRx:
    """模拟串口接收器的句柄写入（与 SerialReceiver.write_frame 同签名）。"""

    def __init__(self, short: bool = False, boom: bool = False):
        self.written = b""
        self.short = short
        self.boom = boom

    def write_frame(self, data: bytes) -> int:
        if self.boom:
            raise OSError("拒绝访问。")
        self.written += bytes(data)
        return len(data) - 1 if self.short else len(data)


class _FakeSrc:
    """只实现接口层用到的部分：poll_frames / stats / _rx。"""

    def __init__(self, frames=None, rx=None):
        self._frames = list(frames or [])
        self._rx = rx if rx is not None else _FakeSerialRx()
        self.kind = "serial"
        self.proto = "fw100"
        self.started = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def poll_frames(self):
        out = self._frames
        self._frames = []
        return out

    def stats(self):
        return {"packets": 3, "frames": 3, "crc_bad": 0}


def test_importing_the_interface_does_not_drag_in_the_gui():
    """[规格] 二级接口要能单独被第三方程序 import，不能一导入就拉 PyQt。"""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent.parent
    code = ("from ev1_paths import install; install();"
            "import sys; import api;"
            "print('PYQT', any(m.startswith('PyQt5') for m in sys.modules))")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(root),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "PYQT False" in r.stdout, "接口层不该依赖界面库"


def test_params_expose_the_configured_channel_count():
    """[规格] 参数回读要给得出当前生效通道数（E5 改了配置，调用方要能确认）。"""
    s = api.Ev1Session(_FakeSrc())
    p = s.read_params()
    assert p["eeg_channels"] == contract.N_EEG
    assert p["fnirs_channels"] == 10
    assert p["fnirs_wavelengths_nm"] == [760, 850]
    assert "eeg1_uv" in p["csv_columns"]


def test_frames_yield_structured_samples():
    """[规格] 取出来的每帧要同时带样本与时间戳，键与界面 push_frame 一致。"""
    fr = {"seq": 7, "t_dev_ms": 14, "eeg_uv": [1.0] * 4, "hbo": [0.0] * 10,
          "hbr": [0.0] * 10, "raw": None, "battery": 88.0, "ts_abs_ms": 0,
          "device_id": 1}
    s = api.Ev1Session(_FakeSrc([fr]))
    got = s.read(1, timeout=1.0)
    assert got[0]["seq"] == 7 and got[0]["t_dev_ms"] == 14
    assert len(got[0]["eeg_uv"]) == 4


def test_no_data_raises_instead_of_spinning_forever():
    """[规格] 等不到数据必须报错：静默空转的现场表现是"程序卡住不知道为啥"。"""
    s = api.Ev1Session(_FakeSrc([]))
    t0 = time.monotonic()
    with pytest.raises(api.Ev1Error) as e:
        s.read(1, timeout=0.3)
    assert "没有新帧" in str(e.value)
    assert time.monotonic() - t0 < 3.0


def test_commands_go_through_the_session_serial_handle():
    """[规格] 串口命令要写进采集线程那一个句柄；另开句柄会被系统拒绝。"""
    rx = _FakeSerialRx()
    s = api.Ev1Session(_FakeSrc([], rx))
    s.start()
    n = s.soft_marker(3)
    assert n == len(rx.written) and n > 0
    assert rx.written[:2] == b"\xAA\x56", "下行帧头必须是 AA56"
    assert rx.written[3] == 0x03, "cmd 字节必须是 SOFT_MARKER(0x03)"


def test_command_failure_is_raised_not_swallowed():
    """[规格] 写失败要抛；返回 None/False 会让上层以为发成功了。"""
    rx = _FakeSerialRx(boom=True)
    s = api.Ev1Session(_FakeSrc([], rx))
    s.start()
    with pytest.raises(api.Ev1Error) as e:
        s.sync_out(1.0)
    assert "发送失败" in str(e.value)


def test_command_before_start_is_refused():
    """[规格] 没启动就发命令必须直接拒绝，不能假装发了。"""
    s = api.Ev1Session(_FakeSrc())
    with pytest.raises(api.Ev1Error) as e:
        s.soft_marker(3)
    assert "还没 start" in str(e.value)


def test_sync_out_only_accepts_contract_rates():
    """[规格] 合同 F8 只要求 0.5/1/2 Hz；别的频率要报错而不是静默就近取档。"""
    s = api.Ev1Session(_FakeSrc())
    s.start()
    with pytest.raises(ValueError):
        s.sync_out(3.0)

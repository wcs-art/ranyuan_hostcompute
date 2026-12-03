"""E5「通道数可配置，改为 64 通道后界面正常」回归。

合同原文（验收标准 V00R05 §2.4.4 E5）：
  「上位机：通道数可配置，显示分组可扩展至 64 EEG 通道」
  验收方式：「通过上位机安装包及配置文件验证，改为 64 通道后界面正常」。

所以这条判据只有三个可测点：
  1. 配置文件里改成 64，界面、CSV 列、帧长**同时**跟着变（不是只有一处变）；
  2. 档位写错要报错，不能静默当成 4；
  3. 默认（不写）仍是首版 4 通道，14 通道界面不受影响。

通道数在进程启动时定一次（contract 模块级），所以改配置的用例必须开子进程。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
PY = sys.executable


def _run(code: str, channels: Optional[str]) -> subprocess.CompletedProcess:
    """在干净子进程里跑一段代码，用环境变量指定档位。"""
    env = dict(os.environ)
    env.pop("EV1_EEG_CHANNELS", None)
    if channels is not None:
        env["EV1_EEG_CHANNELS"] = channels
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    return subprocess.run([PY, "-c", code], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=180)


#: 自检脚本：打印可比较的"事实三元组"
_PROBE = r"""
from ev1_paths import install
install()
import contract, device_frame
h = contract.csv_header()
print("N_EEG", contract.N_EEG)
print("COLS", len(h))
print("EEGCOLS", len([c for c in h if c.endswith("_uv")]))
print("FRAMELEN", device_frame.LAYOUT_FW100.frame_len)
print("VN1", device_frame.LAYOUT_V1.frame_len)
"""


def test_default_config_keeps_first_release_4_channels():
    """[规格] 不配 eeg_channels 时按首版 4 通道：CSV 51 列、fw100 100 B。"""
    r = _run(_PROBE, None)
    assert r.returncode == 0, r.stderr
    out = dict(line.split(" ", 1) for line in r.stdout.strip().splitlines())
    assert out["N_EEG"] == "4"
    assert out["EEGCOLS"] == "4"
    assert out["FRAMELEN"] == "100", "首版固件帧长必须还是 100 B"
    assert out["VN1"] == "104"


def test_e5_64_channels_from_env_switch_3_things_together():
    """[规格] 改成 64 通道后：列数/帧长/界面图数同时变，缺一个就是半截实现。"""
    r = _run(_PROBE, "64")
    assert r.returncode == 0, r.stderr
    out = dict(line.split(" ", 1) for line in r.stdout.strip().splitlines())
    assert out["N_EEG"] == "64"
    assert out["EEGCOLS"] == "64"
    assert out["FRAMELEN"] == "280", "64 通道短帧头：100 + (64-4)×3 = 280 B"
    assert out["VN1"] == "284", "v1 长帧头 104 B + (64-4)×3 = 284 B"


def test_e5_invalid_channel_count_is_an_error_not_a_fallback():
    """[规格] 非合同档位必须报错。静默回退成 4 会让"改了配置"看起来生效。"""
    r = _run(_PROBE, "8")
    assert r.returncode != 0, r.stdout
    assert "eeg_channels" in (r.stderr + r.stdout)
    assert "EEG_CHANNEL_CHOICES" in (r.stderr + r.stdout) or "不在合同档位" in (r.stderr + r.stdout)


def test_e5_gui_builds_74_plots_and_says_which_channel_count(tmp_path):
    """[规格] 64 通道时界面正常：74 个图（64 EEG + 10 fNIRS），标题写明生效档位。"""
    code = r"""
from ev1_paths import install
install()
from PyQt5 import QtWidgets
app = QtWidgets.QApplication([])
from main_window import ClassicMainWindow
w = ClassicMainWindow(protocol="fw100")
print("NPLOTS", len(w.mon.plots))
print("NTOTAL", w.mon.n_total)
print("TITLE_HAS_E5", "E5" in w.windowTitle())
print("CHK", len(w._chks))
print("HEADER", len(__import__("contract").csv_header()))
"""
    r = _run(code, "64")
    assert r.returncode == 0, r.stderr
    out = dict(line.split(" ", 1) for line in r.stdout.strip().splitlines())
    assert out["NTOTAL"] == "74"
    assert out["NPLOTS"] == "74"
    assert out["TITLE_HAS_E5"] == "True"
    assert out["CHK"] == "74", "通道开关条要跟着通道数走"
    assert out["HEADER"] == "111", "CSV 表头必须同步到 64 路"


def test_channel_count_has_one_definition():
    """[规格] 通道数不许在界面里再抄一份（P9 的根因就是 monitor 里写了 N_EEG=4）。"""
    text = (ROOT / "ev1" / "ui" / "monitor_14ch.py").read_text(encoding="utf-8")
    # 只看代码行，注释里提到这行字不算（那条注释正是在警告不要这么写）
    code = [ln.split("#", 1)[0].strip() for ln in text.splitlines()]
    code = [ln for ln in code if ln]
    assert "N_EEG = contract.N_EEG" in code
    assert not any(ln == "N_EEG = 4" for ln in code), "界面里又出现写死的 4，改配置会只生效一半"

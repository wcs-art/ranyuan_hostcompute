"""fNIRS 幅度档位控件守卫测试。

用户 2026-12-05 要求：EEG 有幅度下拉框，fNIRS 也要加一个。
纪律：只改显示纵轴量程，不改原始码 / ΔOD / MBLL 浓度 / CSV。

证据等级：E1（Qt offscreen 自造数据单测，不是真机验收）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ev1_paths import ev1_dirs  # noqa: E402

for directory in ev1_dirs():
    sys.path.insert(0, str(directory))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt5 import QtWidgets  # noqa: E402

from monitor_14ch import Monitor14  # noqa: E402

@pytest.fixture
def mon():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    m = Monitor14()
    m.timer.stop()
    yield m
    m.close()


def test_combo_exists_with_default_auto(mon):
    """[规格] 工具栏有 fNIRS 幅度下拉框，默认自动（不改变加按钮前的显示行为）。"""
    # EEG 与 fNIRS 两个自动档命名对称，现场一眼能分清调的是哪一路。
    assert mon.cmb_scale.itemText(0) == "幅度: EEG 自动(按实测峰值)"
    cmb = mon.cmb_fnirs_scale
    assert cmb.count() == 6
    assert cmb.itemText(0) == "幅度: fNIRS 自动"
    assert cmb.currentIndex() == 0
    assert mon.fnirs_scale_auto is True


def test_each_step_sets_fixed_scale(mon):
    """[规格] 五档固定量程逐档生效，切回自动恢复自动标志。"""
    expected = (50.0, 100.0, 500.0, 1000.0, 2000.0)
    for i, want in enumerate(expected, start=1):
        mon.cmb_fnirs_scale.setCurrentIndex(i)   # 走真实 currentIndexChanged 信号
        assert mon.fnirs_scale_auto is False
        assert mon.fnirs_scale == pytest.approx(want)
    mon.cmb_fnirs_scale.setCurrentIndex(0)
    assert mon.fnirs_scale_auto is True
    assert mon.fnirs_scale == pytest.approx(2000.0)  # 保留最后档值，回自动不偷偷改常量


def test_fixed_scale_forces_y_range(mon):
    """[规格] 固定档是绝对 ±量程，曲线画在框外也不自动扩张。"""
    plot = mon.plots[mon.n_eeg]
    y = np.array([1000.0, 1200.0, 900.0])
    mon.fnirs_version = 2
    mon.cmb_fnirs_scale.setCurrentIndex(1)       # ±50
    mon._fit_y(plot, mon.n_eeg, y)
    lo, hi = plot.getViewBox().viewRange()[1]
    assert (lo, hi) == pytest.approx((-50.0, 50.0), abs=1e-6)


def test_auto_scale_still_follows_peak(mon):
    """[规格] 自动档沿用原鲁棒分位逻辑，不因为加了按钮而被固定档锁死。"""
    plot = mon.plots[mon.n_eeg]
    y = np.linspace(-1000.0, 1000.0, 200)
    mon.fnirs_version = 2
    mon.cmb_fnirs_scale.setCurrentIndex(4)       # 先切 ±1000
    mon._fit_y(plot, mon.n_eeg, y)
    lo, hi = plot.getViewBox().viewRange()[1]
    assert (lo, hi) == pytest.approx((-1000.0, 1000.0), abs=1e-6)

    mon.cmb_fnirs_scale.setCurrentIndex(0)       # 回自动
    mon._fit_y(plot, mon.n_eeg, y)
    lo2, hi2 = plot.getViewBox().viewRange()[1]
    assert hi2 >= 900.0 and lo2 <= -900.0, "自动档必须贴合真实峰值"


def test_switching_scale_does_not_change_data(mon):
    """[规格] 幅度档位只改显示，不改解算结果。"""
    mon.n_baseline = 2
    mon.fnirs_quality = None
    base = [100000.0] * 20
    drop = [90000.0] * 20
    for seq, raw in ((1, base), (2, base), (3, drop)):
        mon.push_frame(seq=seq, eeg_uv=[0.0] * 4, hbo=[float("nan")] * 10,
                       hbr=[float("nan")] * 10, raw=raw,
                       fnirs_version=2, fnirs_new=True)
    last = mon._n_fn - 1
    before = mon.buf_hbo[:, last].copy()
    od_before = None if mon._last_od is None else np.asarray(mon._last_od).copy()

    mon.cmb_fnirs_scale.setCurrentIndex(1)       # ±50

    np.testing.assert_allclose(mon.buf_hbo[:, last], before)
    if od_before is not None:
        np.testing.assert_allclose(np.asarray(mon._last_od), od_before)


def test_eeg_scale_steps_follow_table(mon):
    """[规格] EEG 固定档逐档生效，下拉框文本与 EEG_SCALE_CHOICES 同源。

    2026-12-10 用户要求加 EEG 幅度档位（3 档 -> 8 档）。这里锁死
    "文本 = 表"、"选中 N 档 = 表里第 N 个值"，防止以后只在 addItems 里加
    却忘了 _set_eeg_scale，出现选了 ±1000 却按 ±200 画。
    """
    from monitor_14ch import EEG_SCALE_CHOICES

    assert mon.cmb_scale.count() == len(EEG_SCALE_CHOICES) + 1
    assert mon.cmb_scale.currentIndex() == 0
    assert mon.eeg_scale_auto is True
    for i, want in enumerate(EEG_SCALE_CHOICES, start=1):
        assert mon.cmb_scale.itemText(i) == f"幅度: EEG±{want:g}μV"
        mon.cmb_scale.setCurrentIndex(i)          # 走真实 currentIndexChanged 信号
        assert mon.eeg_scale_auto is False
        assert mon.eeg_scale == pytest.approx(want)
    mon.cmb_scale.setCurrentIndex(0)
    assert mon.eeg_scale_auto is True


def test_adc_and_concentration_have_different_scale_floors(mon):
    mon.fnirs_version = 4
    plot = mon.plots[mon.n_eeg]
    y = np.linspace(-0.012, 0.014, 300)
    mon._fit_y(plot, mon.n_eeg, y)
    lo, hi = plot.getViewBox().viewRange()[1]
    assert lo <= y.min() and hi >= y.max() and hi - lo < 0.04
    mon.btn_wave_view.setChecked(True)
    mon._fit_y(plot, mon.n_eeg, np.full(300, 244500.0))
    assert plot.getViewBox().viewRange()[1] == pytest.approx([244490., 244510.])

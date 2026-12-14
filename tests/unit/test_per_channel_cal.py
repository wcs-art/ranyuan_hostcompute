# -*- coding: utf-8 -*-
"""逐通道定标表（十槽 × 两波长）：结构、回退、按位生效、坏表拦截。

为什么需要这组测试：`FNIRS CAL DARK RESULT` 给的是 20 个各不相同的暗值，
CAL 拟合的 k 也是逐通道的。此前的配置只能用「每波长一个标量」去减/去乘，
把 20 个不同的值压成 2 个 —— 这是一种不会报错、只会让数悄悄变错的缺陷。

期望值全部是手算 [规格]，不从被测实现反推。
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

import config_loader
import derive


def _tbl(fn):
    return tuple(tuple(float(fn(i, j)) for j in range(2)) for i in range(10))


DARK20 = _tbl(lambda i, j: 100.0 + 10 * i if j == 0 else -50.0 - 5 * i)
K20 = _tbl(lambda i, j: 0.5 + 0.1 * i if j == 0 else 0.2 + 0.1 * i)


def test_default_config_has_no_per_channel_table():
    """当前真机还没测过：必须如实是 None，不许用占位表顶上。"""
    pc = config_loader.load_per_channel()
    assert pc["dark"] is None and pc["k"] is None
    assert pc["status"] == "not_measured"


def test_default_path_is_bit_identical_to_scalar():
    """没有逐通道表时，减暗/乘系数必须与旧的标量实现逐位一致。

    这条是本次改结构的底线：升级配置结构不允许改变任何一个既有数值。
    """
    raw = np.array([[-1200.0, 800.0], [3500.0, -900.0], [0.0, 0.0]])
    p = derive.default_params()
    assert p.dark_per_slot is None and p.k_per_slot is None

    old = raw.copy()
    old[..., 0::2] -= p.dark_760
    old[..., 1::2] -= p.dark_850
    assert np.array_equal(derive.dark_correct(raw), old)
    assert np.array_equal(derive.raw_to_lux(raw), old * p.lux_per_lsb)


def test_dark_applied_per_slot_not_per_wavelength():
    """20 路数据要按槽各减各的暗值：第 4 槽减 130/-65，不是全槽减同一个数。"""
    p = derive.replace(derive.default_params(), dark_per_slot=DARK20)
    out = derive.dark_correct(np.zeros((1, 20)), p)
    assert out[0, 6] == -130.0 and out[0, 7] == 65.0
    assert out[0, 0] == -100.0 and out[0, 1] == 50.0


def test_k_applied_per_slot_after_dark():
    """光强 = (raw − dark_slot) × k_slot；槽 10 手算 (1000−190)×1.4 / (1000+95)×1.1。"""
    p = derive.replace(derive.default_params(),
                       dark_per_slot=DARK20, k_per_slot=K20,
                       optical_calibrated=True)
    lux = derive.raw_to_lux(np.full((1, 20), 1000.0), p)
    assert np.allclose(lux[0, 18:], [1134.0, 1204.5])


def test_single_slot_calls_use_leading_slots():
    """只算 1 槽（2 路）时按前 N 槽取，不报错也不乱取。"""
    p = derive.replace(derive.default_params(), dark_per_slot=DARK20)
    out = derive.dark_correct(np.array([[0.0, 0.0]]), p)
    assert out.tolist() == [[-100.0, 50.0]]


def test_table_narrower_than_frame_is_rejected():
    """定标表比帧布局窄必须报错，不能补 0 蒙混过去。"""
    short = ((1.0, 2.0),) * 3
    p = derive.replace(derive.default_params(), dark_per_slot=short)
    with pytest.raises(ValueError, match="20 路"):
        derive.dark_correct(np.zeros((1, 20)), p)


def test_uncalibrated_k_is_not_injected():
    """未定标时配置里的 k 不许进计算链，否则会输出看起来已定标的光强。"""
    cfg = config_loader.load_fnirs_calibration()
    cfg["optical"]["per_channel"] = {
        "status": "recorded",
        "dark": [list(r) for r in DARK20],
        "k": [list(r) for r in K20],
    }
    cfg["optical"]["calibrated"] = False
    assert derive._build_params(cfg).k_per_slot is None
    cfg["optical"]["calibrated"] = True
    cfg["optical"]["lux_per_lsb"] = 2.5
    assert derive._build_params(cfg).k_per_slot == K20


def test_partial_table_rejected_and_nothing_written(tmp_path, monkeypatch):
    """半张表（有一格 None）必须被拒，且不得留下半份配置。"""
    tmp = tmp_path / "fnirs_calibration.json"
    shutil.copy(config_loader.CALIBRATION_FILE, tmp)
    monkeypatch.setattr(config_loader, "CALIBRATION_FILE", tmp)

    half = [list(r) for r in DARK20]
    half[-1][1] = None
    with pytest.raises(ValueError, match="为空"):
        config_loader.save_per_channel(dark=half)

    after = json.loads(tmp.read_text(encoding="utf-8"))["optical"]["per_channel"]
    assert after["dark"] is None and after["status"] == "not_measured"


def test_k_must_be_positive(tmp_path, monkeypatch):
    tmp = tmp_path / "fnirs_calibration.json"
    shutil.copy(config_loader.CALIBRATION_FILE, tmp)
    monkeypatch.setattr(config_loader, "CALIBRATION_FILE", tmp)
    bad = [list(r) for r in K20]
    bad[0][0] = 0.0
    with pytest.raises(ValueError, match="正数"):
        config_loader.save_per_channel(k=bad)


def test_recorded_status_requires_a_table(tmp_path, monkeypatch):
    """status=recorded 但两张表都是 null 属于自欺，必须报错。"""
    tmp = tmp_path / "fnirs_calibration.json"
    shutil.copy(config_loader.CALIBRATION_FILE, tmp)
    monkeypatch.setattr(config_loader, "CALIBRATION_FILE", tmp)
    cfg = json.loads(tmp.read_text(encoding="utf-8"))
    cfg["optical"]["per_channel"]["status"] = "recorded"
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="没有实测值"):
        config_loader.load_per_channel()


def test_save_does_not_flip_calibrated(tmp_path, monkeypatch):
    """写表 ≠ 定标通过：calibrated 仍由甲方确认勾选决定。"""
    tmp = tmp_path / "fnirs_calibration.json"
    shutil.copy(config_loader.CALIBRATION_FILE, tmp)
    monkeypatch.setattr(config_loader, "CALIBRATION_FILE", tmp)

    config_loader.save_per_channel(dark=[list(r) for r in DARK20],
                                   measured_at="2026-12-11T21:00",
                                   instrument="TEST", operator="wcs")
    cfg = json.loads(tmp.read_text(encoding="utf-8"))
    assert cfg["optical"]["calibrated"] is False
    assert cfg["optical"]["per_channel"]["status"] == "recorded"
    assert len(cfg["optical"]["per_channel"]["dark"]) == 10
    assert config_loader.load_per_channel()["dark"] == DARK20


def test_export_coefficients_declares_which_dark_was_used():
    """甲方复算必须知道用的是逐通道表还是标量，否则一定对不上。"""
    scalar = derive.export_coefficients(derive.default_params())["optical"]
    assert scalar["dark_source"] == "scalar" and scalar["k_source"] == "scalar"
    assert scalar["per_channel"]["dark"] is None
    # 标量路径下不许附带逐通道实测元数据，避免自相矛盾的交付。
    assert scalar["per_channel"]["measured_at"] is None

    p = derive.replace(derive.default_params(),
                       dark_per_slot=DARK20, k_per_slot=K20,
                       optical_calibrated=True)
    opt = derive.export_coefficients(p)["optical"]
    assert opt["dark_source"] == "per_channel" and opt["k_source"] == "per_channel"
    assert len(opt["per_channel"]["dark"]) == 10
    assert len(opt["per_channel"]["k"]) == 10

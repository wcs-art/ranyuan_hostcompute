"""EEG 显示、数据隔离和导出。合成正弦、常数与阶跃用作独立参照。"""
import csv
from dataclasses import replace
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtWidgets import QApplication
from eeg_filter import EEGFilter, FilterSettings, LiveWave
from eeg_filter_panel import FilterDialog
from eeg_filtered_csv import export_offline
from monitor_14ch import Monitor14


@pytest.fixture
def mon():
    app = QApplication.instance() or QApplication([])
    w = Monitor14()
    w.timer.stop()
    yield w
    w.close()
    app.processEvents()


@pytest.mark.parametrize("fs", [250, 500, 1000])
@pytest.mark.parametrize("hz", [50, 60])
def test_transfer_and_batch_invariance(fs, hz):
    t = np.arange(10 * fs) / fs
    x = np.array([np.sin(2*np.pi*f*t) for f in (10, hz, 100)] + [np.full(len(t), 80.)])
    before = x.copy()
    cfg = FilterSettings(notch=hz)
    processor = EEGFilter(cfg, fs, [True]*4)
    y = np.hstack([processor.apply(x[:, k:k+33]) for k in range(0, x.shape[1], 33)])
    np.testing.assert_equal(x, before)
    np.testing.assert_allclose(y, EEGFilter(cfg, fs, [True]*4).apply(x), atol=1e-9)
    amplitudes = np.std(y[:, -3*fs:], axis=1)*np.sqrt(2)
    assert 0.99 < amplitudes[0] < 1.01
    assert amplitudes[1] < .001 and amplitudes[2] < .03 and amplitudes[3] < .001


def test_reference_and_disabled():
    x = np.array([[3., 4.], [5., 6.], [0., 0.]])
    cfg = FilterSettings(highpass=0, lowpass=0, notch=0, reference=-1)
    def apply(c):
        return EEGFilter(c, 1000, [1, 1, 0]).apply(x)
    np.testing.assert_equal(apply(cfg), [[-1., -1.], [1., 1.], [np.nan, np.nan]])
    np.testing.assert_equal(apply(replace(cfg, reference=1))[:2], [[0., 0.], [2., 2.]])
    np.testing.assert_equal(apply(replace(cfg, enabled=False)), x)
    with pytest.raises(ValueError):
        EEGFilter(cfg, 1000, [1, 0, 0])
    with pytest.raises(ValueError):
        apply(replace(cfg, reference=3))
    with pytest.raises(ValueError):
        EEGFilter(FilterSettings(), 100, [1])


def test_separate_history_and_stream_state():
    x = np.sin(np.arange(900)[None, :]/11)
    x[:, 345:355] = np.nan
    x[:, 450:] = 40
    cfg = FilterSettings()
    wave = LiveWave(EEGFilter(cfg, 500, [1]), 500, 128)
    def read(a, b):
        return wave.read(a, b, lambda i,j: x[:, i:j], [450]).copy()
    parts = [read(i, i+100) for i in range(0, 600, 100)]
    hist = read(11, 290)
    parts.append(read(600, 720))
    y = np.hstack(parts)
    np.testing.assert_allclose(hist, y[:, 11:290])
    assert np.isnan(y[:, 345:355]).all()
    assert abs(y[0, 355]) < 1.e-7
    np.testing.assert_allclose(y[:, 450:], 0., atol=1e-7)


def push(w, seq, v):
    w.push_frame(seq, [v]*4, [0.]*10, [0.]*10, t_dev_ms=seq)


def test_dialog_modes_and_reconnect(mon):
    dialog = FilterDialog(mon, mon.filter_cfg, 1000, [True]*4, False, False)
    assert dialog.settings() == FilterSettings()
    assert dialog.hp.count() == 6 and dialog.lp.count() == 6
    dialog.master.setChecked(False)
    assert not dialog.settings().enabled and not dialog.save.isEnabled()
    dialog.close()
    for i in range(200):
        push(mon, i, 15.)
    mon._tick(repaint_only=True)
    np.testing.assert_allclose(mon.curves[0].getData()[1], 0., atol=1e-7)
    mon._filter_view.setCurrentIndex(2)
    item = mon._raw_compare[mon.plots[0]]
    assert item.isVisible()
    np.testing.assert_equal(item.getData()[1], 15.)
    mon._solo_plot(0)
    mon._tick(repaint_only=True)
    assert mon._raw_compare[mon._big].isVisible()
    mon._restore_grid()
    mon.view_tabs.setCurrentIndex(1)
    mon._tick(repaint_only=True)
    assert mon._overlay_raw[0].isVisible()
    mon._filter_view.setCurrentIndex(0)
    assert not mon._overlay_raw[0].isVisible()
    np.testing.assert_equal(mon._overlay_curves[0].getData()[1], 15.)
    mon._configure_filter(FilterSettings(enabled=False))
    assert not mon._filter_view.isEnabled()
    mon._configure_filter(FilterSettings())
    mon.attach_receiver(SimpleNamespace(kind="real", eeg_channel_mask=1, eeg_rate_hz=500))
    assert mon.filter_fs == 500 and mon.filter_active == [True, False, False, False]
    push(mon, 0, 99.)
    assert abs(mon._read_filtered(0,1)[0,0]) < 1.e-7
    assert np.isnan(mon._read_filtered(0,1)[1:]).all()


def test_record_and_zero_phase(mon, tmp_path, monkeypatch):
    monkeypatch.setenv("EV1_RECORDS_DIR", str(tmp_path))
    mon.save_filtered = True
    mon._toggle_record(True)
    for i in range(400):
        push(mon, i, 27.)
    mon._voltage_view.setCurrentIndex(1)  # 录制中切换只影响显示
    for i in range(410, 810):
        push(mon, i, -28.)
    push(mon, 900, 21.)
    mon._toggle_record(False)
    raw = mon._csv_path
    def rows(path):
        with path.open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    measured = [row for row in rows(raw) if row["seq"] != "-1"]
    derived = rows(raw.with_suffix(".filtered.csv"))
    assert len(derived) == len(measured) == 801
    assert [row["timestamp_s"] for row in derived] == [row["timestamp_s"] for row in measured]
    assert [row["seq"] for row in derived] == [row["seq"] for row in measured]
    assert float(measured[400]["eeg1_uv"]) == -28.
    assert all(abs(float(row["eeg1_filtered_uv"])) < 1.e-6 for row in derived)
    snapshot = raw.read_bytes()
    dest = tmp_path / "offline.csv"
    assert export_offline(raw, dest, FilterSettings(), 1000, [True]*4) == 800
    assert rows(dest)[800]["eeg1_filtered_uv"] == ""
    assert all(abs(float(row["eeg1_filtered_uv"])) < 1.e-6 for row in rows(dest)[:800])
    assert json.loads(dest.with_suffix(".json").read_text())["zero_phase"]
    with pytest.raises(FileExistsError):
        export_offline(raw, raw, FilterSettings(), 1000, [True]*4)
    assert raw.read_bytes() == snapshot

def test_voltage_switch_uses_session_gain_and_preserves_buffers(mon, monkeypatch):
    import device_frame
    monkeypatch.setattr(device_frame, "current_gain", lambda: (24., 4.5, 500.))
    log = []
    mon.eegDisplayChanged.connect(log.append)
    rx = SimpleNamespace(eeg_channel_mask=3, eeg_rate_hz=1000, eeg_input=(True, True))
    mon.attach_receiver(SimpleNamespace(kind="real", _rx=rx))
    assert "MASK=03 REF=1 RLD=1" in log[-1]
    for i in range(400):
        push(mon, i, 1 + np.sin(i / 10))
    mon.paused = True
    mon._filter_view.setCurrentIndex(2)
    raw = mon.buf_eeg[:, :400].copy()
    filtered = mon._read_filtered(0, 400).copy()
    curve = mon.curves[1].getData()[1].copy()
    compare = mon._raw_compare[mon.plots[1]].getData()[1].copy()
    mon._voltage_view.setCurrentText("ADS 输入端电压")
    assert "ADS 输入端电压" in log[-1]
    np.testing.assert_allclose(mon.curves[1].getData()[1], curve * 500)
    np.testing.assert_allclose(mon._raw_compare[mon.plots[1]].getData()[1], compare * 500)
    np.testing.assert_equal(mon.buf_eeg[:, :400], raw)
    np.testing.assert_equal(mon._read_filtered(0, 400), filtered)
    mon._solo_plot(1)
    assert "ADS" in mon._lbl_solo.text()
    np.testing.assert_allclose(mon._big_curve.getData()[1], curve * 500)
    mon._restore_grid()
    mon.view_tabs.setCurrentIndex(1)
    fn_range = mon._overlay_fnirs_range
    mon._filter_view.setCurrentIndex(0)
    np.testing.assert_allclose(mon._overlay_curves[1].getData()[1], compare * 500)
    mon._voltage_view.setCurrentIndex(0)
    np.testing.assert_allclose(mon._overlay_curves[1].getData()[1], compare)
    assert mon._overlay_fnirs_range == fn_range
    assert mon._overlay_eeg_range == pytest.approx((-100., 100.))


def test_small_signal_auto_scale_and_text_isolation(mon):
    mon._filter_view.setCurrentIndex(0)
    for i in range(400):
        mon.push_frame(i, [100 * (-1)**i, 15 + .003 * (-1)**i, 0., 0.],
                       [0.]*10, [0.]*10, t_dev_ms=i)
    mon._tick(repaint_only=True)
    lo, hi = mon.plots[1].getViewBox().viewRange()[1]
    assert hi - lo == pytest.approx(.02)
    assert mon._ylbl_hi[1].text() != mon._ylbl_lo[1].text()
    mon._voltage_view.setCurrentIndex(1)
    mon.attach_receiver(SimpleNamespace(kind="text"))
    assert not mon._voltage_view.isEnabled()
    for i in range(40):
        push(mon, i, 42.)
    mon._tick(repaint_only=True)
    np.testing.assert_equal(mon.curves[0].getData()[1], 42.)

"""初版界面：只交付 14 通道，64 通道按钮先隐藏。

[规格] 用户 2026-12-03：初版只需要 14 通道，64 通道按钮先隐藏。
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
pytest.importorskip("pyqtgraph")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_64_button_hidden_but_code_retained(app):
    import main_window
    w = main_window.ClassicMainWindow()
    try:
        # 窗口未 show 时 isVisible() 恒为 False，会假通过；isHidden() 才反映
        # 我们是否真的 hide 了这个按钮。
        assert w.btn_64.isHidden(), "64 通道按钮仍显示；初版只交付 14 通道"
        assert hasattr(w, "open_64"), "只隐藏入口，不删底层 E5 支持"
        assert w.mon.n_eeg == 4 and w.mon.n_total == 14, (
            f"默认通道数 {w.mon.n_eeg}EEG+{w.mon.n_total - w.mon.n_eeg}fNIRS，应为 4+10")
    finally:
        w.close()


def test_wave_buttons_and_runtime(app):
    import main_window
    w = main_window.ClassicMainWindow()
    try:
        m = w.mon
        w._metric_btns[2].click()
        assert m.wave_view and m._page == 1 and m.fnirs_unit == "ADC码"
        m.push_frame(1, [0.] * 4, [0.] * 10, [0.] * 10,
                     raw=[101., 202.] * 10, fnirs_version=2, fnirs_new=True)
        assert m.buf_fn[0, 0] == 101.
        w._metric_btns[3].click()
        assert m.buf_fn[0, 0] == 202.
        w._metric_btns[1].click()
        assert not m.wave_view and not m.show_hbo
        for now in (10, 11, 12, 20, 21):
            m._count_runtime(now)
        w._refresh_header()
        assert w.lbl_hdr_run.text().endswith("00:00:03")
        assert w.lbl_hdr_dur.text().endswith("00:00:00")
        m.reset_buffers()
        assert m.run_seconds == 0
    finally:
        w.close()

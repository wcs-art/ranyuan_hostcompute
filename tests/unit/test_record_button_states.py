"""记录按钮三态：开始记录 → 记录中 → 已结束记录 → 开始记录。

[规格] 用户 2026-12-03 要求：记录时按钮要变换、显示不同状态。
两处按钮（主窗口外层 / Monitor14 内层）必须同步，且状态只能由一个函数改。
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


@pytest.fixture
def win(app):
    import main_window
    w = main_window.ClassicMainWindow()
    yield w
    if w.mon.btn_record.isChecked():
        w.mon.btn_record.setChecked(False)
    path = getattr(w.mon, "_csv_path", None)
    if path is not None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    w.close()


def _push_a_frame(win):
    """空记录会被丢弃并显示另一条文案，三态测试需要先写一行真数据。"""
    win.mon.push_frame(1, [10.0] * win.mon.n_eeg, [0.0] * 10, [0.0] * 10,
                       raw=[1000.0 + c for c in range(20)])


def test_idle_shows_start_on_both_buttons(win):
    assert win.btn_record.text() == "● 开始记录"
    assert win.mon.btn_record.text() == "● 开始记录"
    assert not win.btn_record.isChecked()


def test_recording_shows_running_on_both_buttons(win):
    win.btn_record.setChecked(True)
    assert win.btn_record.text() == "● 记录中"
    assert win.mon.btn_record.text() == "● 记录中"
    assert win.btn_record.isChecked()
    assert win.mon.btn_record.isChecked()
    assert "c62828" in win.btn_record.styleSheet()
    assert "记录中" in win.mon.lbl_store.text()
    assert "记录中" in win.lbl_store.text()
    assert not win.mon.chk_optional_cols.isEnabled()


def test_stop_shows_done_then_returns_to_start(win):
    win.btn_record.setChecked(True)
    _push_a_frame(win)
    win.btn_record.setChecked(False)

    assert win.btn_record.text() == "✓ 已结束记录"
    assert win.mon.btn_record.text() == "✓ 已结束记录"
    assert not win.btn_record.isChecked()
    assert "2e7d32" in win.btn_record.styleSheet()
    assert "已结束记录" in win.mon.lbl_store.text()
    assert win.mon.chk_optional_cols.isEnabled()

    # 不真等 1.8s：直接触发延时回调，验证它确实回到待机态。
    win.mon._rec_done_to_idle()
    assert win.btn_record.text() == "● 开始记录"
    assert win.mon.btn_record.text() == "● 开始记录"


def test_restart_during_done_is_not_reverted(win):
    """点完停止立刻又点开始：旧的延时回调不能把新记录踢回待机。"""
    win.btn_record.setChecked(True)
    win.btn_record.setChecked(False)
    win.btn_record.setChecked(True)
    assert win.mon.btn_record.text() == "● 记录中"

    win.mon._rec_done_to_idle()
    assert win.mon.btn_record.text() == "● 记录中"
    assert win.btn_record.text() == "● 记录中"

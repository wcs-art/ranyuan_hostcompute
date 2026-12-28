"""底部日志框：完整原文、可选中复制、可拖动放大。"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtCore = pytest.importorskip("PyQt5.QtCore")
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
    w.close()


def test_log_is_readonly_selectable_and_wraps_long_raw_line(win):
    raw = "[BAT] IP5356M CHARGE DISABLED vbus=5000mV int=0 soc=99% " * 12
    win._say(raw, True)

    assert win.log.isReadOnly()
    flags = win.log.textInteractionFlags()
    assert flags & QtCore.Qt.TextSelectableByMouse
    assert flags & QtCore.Qt.TextSelectableByKeyboard
    assert win.log.lineWrapMode() == QtWidgets.QPlainTextEdit.WidgetWidth
    # 长原文不能被截断，旧调用 item(i).text() 仍拿到整行。
    # 构造函数可能已写入扫描/状态日志，所以只看最后一行。
    assert win.log.item(win.log.count() - 1).text() == raw


def test_copy_all_puts_full_log_on_clipboard(win, app):
    win._say("[BAT] 原始回包 A", True)
    win._say("[FAIL] 原始回包 B", False)

    win._copy_all_log()

    clip = app.clipboard().text()
    assert clip == win.log.toPlainText()
    assert clip.endswith("[BAT] 原始回包 A\n[FAIL] 原始回包 B")


def test_bottom_area_can_be_dragged_taller(win):
    root = win.centralWidget().layout().itemAt(1).widget()  # item 0 is the status header
    assert isinstance(root, QtWidgets.QSplitter)
    assert root.orientation() == QtCore.Qt.Vertical
    assert root.count() == 2
    assert not root.childrenCollapsible()
    assert win.btn_log_detail.text() == "详细日志"

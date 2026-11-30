"""链路打开失败时的界面行为回归。

为什么需要这一层: 原 main() 在 src.start() 抛错后直接 SystemExit(2), 现场表现是
"不插线就弹个框、然后程序没了", 连改端口的机会都没有。修完之后还有第二个坑:
链路行被 500ms 的定时刷新覆盖成"未连接", 报错一闪而过。这两条都只有跑界面才能暴露。
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PyQt5.QtWidgets")
pytest.importorskip("pyqtgraph")

ERR = ("串口 COM99 打不开: could not open port 'COM99': "
       "PermissionError(13, '拒绝访问。', None, 5)")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def win(app):
    import main_window
    w = main_window.ClassicMainWindow()
    yield w
    w.close()


def test_error_survives_periodic_refresh(win):
    """打开失败的提示不能被定时刷新冲掉 —— 否则现场只看到一闪而过的红字。"""
    win.show_link_error(ERR)
    assert "打开失败" in win.lbl_link.text()

    for _ in range(5):
        win._refresh_link()          # 模拟 500ms 定时器连跑 5 次

    text = win.lbl_link.text()
    assert "打开失败" in text
    assert "COM99" in text
    assert win._link_error                 # 错误状态还在
    assert win.btn_conn.text().startswith("▶")   # 还能再点一次


def test_error_cleared_after_successful_install(win):
    """连上之后错误状态必须清掉，否则断开又显示上次的旧报错。"""

    class _Fake:
        kind = "sim"

        def start(self):
            pass

        def stop(self):
            pass

        def poll_frames(self):
            return []

        def stats(self):
            return {}

        def measured_fps(self):
            return 0.0

    win.show_link_error(ERR)
    win._install_source(_Fake())
    assert win._link_error is None
    win._disconnect(silent=True)
    assert win._link_error is None
    assert "未连接" in win.lbl_link.text()
    win._refresh_link()
    assert "打开失败" not in win.lbl_link.text()


def test_esc_leaves_solo_on_the_real_main_window(win, app):
    """[规格] 放大页标题写着"按 Esc 返回" —— 在主窗口按 Esc 必须回 14 图。

    旧实现把 QShortcut 挂在 Monitor14 上(WidgetWithChildrenShortcut), 但主窗口
    只嵌 mon.centralWidget(), Monitor14 从不 show, 快捷键不在活动窗口链,
    用户按 Esc 毫无反应 —— 界面文案与行为不符。这个用例用真实按键事件
    (不是直接调 _restore_grid) 才测得到接线, 直接调方法等于没测。
    """
    from PyQt5 import QtCore, QtTest

    win.show(); app.processEvents(); win.activateWindow(); app.processEvents()
    win.mon._solo_plot(0)
    assert win.mon._stack.currentWidget() is win.mon._solo_page

    QtTest.QTest.keyClick(win, QtCore.Qt.Key_Escape)
    app.processEvents()
    assert win.mon._solo is None, "主窗口按 Esc 没有退出放大"
    assert win.mon._stack.currentWidget() is win.mon._grid_page

    # 非放大态按 Esc 不应有任何副作用（守卫存在）
    QtTest.QTest.keyClick(win, QtCore.Qt.Key_Escape)
    app.processEvents()
    assert win.mon._stack.currentWidget() is win.mon._grid_page


def test_port_list_has_no_fake_entry(win):
    """没插线时不能凭空塞一个 COM3，否则界面说"有口"、一点就报错。"""
    from serial.tools import list_ports
    real = [p.device for p in list_ports.comports()]
    win._rescan_ports()
    shown = [win.cmb_com.itemText(i) for i in range(win.cmb_com.count())]
    if not real:
        assert shown == []                 # 一个口都没有就老老实实空着


def test_link_line_names_packets_and_frames(win):
    """[规格] 链路包与解出帧是两层，文案不能都叫“收包”。"""

    class _Fake:
        def stats(self):
            return {"link": "serial", "packets": 1408, "bytes": 195328,
                    "frames": 18750, "fps": 49.1, "idle_s": None, "error": None}

    win.source = _Fake()
    win._refresh_link()
    text = win.lbl_link.text()
    assert "链路包 1408 个" in text, text
    assert "解出帧 18750" in text, text


def test_ui_reconnect_keeps_fw100_layout(win, monkeypatch):
    """界面点「连接并采集」必须沿用 config 的 fw100，不能退回默认 v1(104B)。

    现场证据：capture/field_main_test.bin 的 AA55 帧间距是 100 字节，
    按 v1 的 104 字节切帧时 CRC 全错、解出帧为 0。
    """
    import source
    import main_window

    seen = {}

    class _FakeSrc:
        kind = "serial"

        def start(self):
            pass

        def stop(self):
            pass

    def fake_make_source(kind, **kw):
        seen.update(kind=kind, **kw)
        return _FakeSrc()

    monkeypatch.setattr(source, "make_source", fake_make_source)

    # 1) 没传 protocol 时，默认值必须来自 source.py 的唯一定义，而不是界面里复制的常量
    main_window._ConnectionWorker("serial", "COM4", 921600, 5000, None).run()
    assert seen["protocol"] == source.parse_argv([])["protocol"] == "fw100"

    # 2) main() 把 config/run.json 的 protocol 传进窗口后，_connect() 必须原样转给 worker
    seen.clear()

    class _DummySignal:
        def connect(self, _slot):
            pass

    class _RecorderWorker:
        def __init__(self, kind, com, baud, port, target_ip, parent, protocol=None):
            seen["protocol"] = protocol
            self.ready = self.failed = self.finished = _DummySignal()

        def start(self):
            pass

    monkeypatch.setattr(main_window, "_ConnectionWorker", _RecorderWorker)
    win.protocol = "fw100"
    win.cmb_src.setCurrentIndex(win.cmb_src.findData("serial"))
    win.cmb_com.addItem("COM4")
    win.cmb_com.setCurrentText("COM4")
    win._connect()
    assert seen["protocol"] == "fw100"

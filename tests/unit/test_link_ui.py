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


def test_export_buttons_do_not_stretch_after_long_status(win, app):
    """导出后长路径/跳过原因不能把记录/导出按钮横向撑大。"""
    win.show()
    app.processEvents()
    before_record = win.btn_record.width()
    before_export = win.btn_export.width()

    win.lbl_store.setText(
        "CSV 已保存: D:\\very\\long\\path\\sleep_record_20261201_084536.csv；"
        "EDF OK；BDF OK；XDF OK；SNIRF 跳过(源探坐标未冻结)；"
        "请查看 ev1/config/probe_coordinates.json")
    app.processEvents()

    assert win.btn_record.width() == before_record
    assert win.btn_export.width() == before_export
    assert win.lbl_store.width() <= 380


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
    """[规格] 链路包与解出帧是两层，文案不能都叫“收包”。

    2026-12-01 起串口右下角和 UDP 同一个口径，只留「瞬时丢包 | 电量」两字段；
    这两层计数移到悬停提示，断言跟着改到 tooltip —— 不许因为精简把计数丢掉。
    """

    class _Fake:
        def stats(self):
            return {"link": "serial", "packets": 1408, "bytes": 195328,
                    "frames": 18750, "fps": 49.1, "idle_s": None, "error": None}

    win.source = _Fake()
    win._refresh_link()
    text = win.lbl_link.text()
    tip = win.lbl_link.toolTip()
    assert "链路包 1408 个" in tip, tip
    assert "解出帧 18750" in tip, tip
    assert "链路包" not in text and "解出帧" not in text, text


def test_serial_link_line_is_loss_and_battery(win):
    """[规格] 串口(有线)与 UDP 一样，右下角只显示丢包率 + 电量。

    原实现把「链路包/解出帧/Hz/丢包率/电量/下位机丢包」横着排一行，现场得
    一行行找才看得到丢包率，和无线不一致（2026-12-01 用户要求统一）。
    2026-12-07 用户反馈"丢包率太高"：右下角改为瞬时值，累计移到悬停。
    """
    win.mon._loss_window.clear()
    win.mon._loss_window_lost = 0
    for _ in range(101):
        win.mon._loss_window.append((1, 0))
    win.mon._loss_window.append((2, 1))
    win.mon._loss_window_lost = 1          # 瞬时 1/(1+102) ≈ 1.0%
    win.mon._recv, win.mon._lost = 800, 200   # 累计 200/1000 = 20%

    class _Fake:
        def stats(self):
            return {"link": "serial", "packets": 50576, "bytes": 2014378,
                    "frames": 9737, "fps": 490.0, "idle_s": None, "error": None,
                    "battery_pct": 3.0,
                    "battery_raw": ("IP5356M CHARGE DISABLED vbus=5015mV "
                                    "vbat=3781mV soc=3%"),
                    "last_query": "BAT READ", "query_error": "",
                    "mcu_dropped": 0, "crc_bad": 0, "hdr_bad": 0}

    win.source = _Fake()
    win._refresh_link()
    text = win.lbl_link.text()
    assert text == "丢包率 1.0% | 电量 3%", text
    for extra in ("链路", "链路包", "解出帧", "Hz", "下位机", "CRC", "帧头"):
        assert extra not in text, (extra, text)
    tip = win.lbl_link.toolTip()
    # 累计值与回包原文都在提示里，现场能自证这两个数从哪来
    assert "瞬时丢包 1.0%" in tip, tip
    assert "累计丢包 20.0%" in tip, tip
    assert "BAT原文: IP5356M CHARGE DISABLED" in tip, tip
    assert "最近状态查询: BAT READ" in tip, tip
    # 有线也要留诊断日志（10 秒一条），只是不占右下角
    log = [win.log.item(i).text() for i in range(win.log.count())]
    diag = [t for t in log if t.startswith("[LINK]")]
    assert diag and "瞬时丢包 1.0%" in diag[0], log
    assert "CRC错" not in diag[0]        # 0 值计数不刷屏


def test_serial_warning_survives_compact_line(win):
    """[规格] 精简不能把告警吞掉：两字段在第一行，告警另起一行。

    "收到字节但解不出帧"现场见得多，如果因为只显示两个数就看不到，等于把
    故障藏起来。
    """

    class _Fake:
        def stats(self):
            return {"link": "serial", "packets": 1408, "bytes": 195328,
                    "frames": 0, "fps": 0.0, "idle_s": None, "error": None,
                    "battery_pct": 88.0, "battery_raw": "IP5356M soc=88%"}

    win.source = _Fake()
    win._refresh_link()
    lines = win.lbl_link.text().split("\n")
    assert lines[0] == "丢包率 -- | 电量 88%", lines
    assert "解不出帧" in lines[1], lines


def test_udp_link_line_only_loss_and_battery(win):
    """[规格] UDP 右下角只给真机两项：丢包率(2026-12-07 起为瞬时) + BAT READ 电量。"""
    win.mon._recv = 998
    win.mon._lost = 2                       # 累计 2/(2+998)=0.2%
    win.mon._loss_window.clear()
    win.mon._loss_window_lost = 0
    for _ in range(500):                    # 最近 500 帧没丢 = 瞬时 0.0%
        win.mon._loss_window.append((1, 0))

    class _Fake:
        def stats(self):
            return {"link": "udp-eeg", "packets": 6748, "bytes": 54777,
                    "frames": 5496, "fps": 48.2, "idle_s": None, "error": None,
                    "battery_pct": 95.0,
                    "battery_raw": "IP5356M CHARGE STANDBY soc=95%",
                    "queue_dropped": 12, "rcvbuf": 1048576,
                    "invalid_packets": 5, "crc_bad": 3, "hdr_bad": 1,
                    "mcu_dropped": 4, "reconnects": 2,
                    "tests": 10, "phase": "接收 EEG", "mcu_send_fail": 1}

    win.source = _Fake()
    win._refresh_link()
    lines = win.lbl_link.text().split("\n")
    text = lines[0]
    assert text == "丢包率 0.0% | 电量 95%", lines
    # hdr_bad=1 的告警另起一行保留，不因为精简两字段而消失
    assert "帧头" in lines[1], lines
    for extra in ("链路", "链路包", "解出帧", "下位机", "UDP缓冲", "测试包",
                  "MCU", "本机队列", "回包", "瞬时"):
        assert extra not in text, (extra, text)
    # 诊断不许丢：完整信息移到悬停提示，颜色仍按异常状态着色。
    assert "下位机丢包" not in text
    assert "UDP缓冲 1024KB" in win.lbl_link.toolTip()
    assert "MCU 发送失败 1" in win.lbl_link.toolTip()
    # 累计值只作诊断，不进右下角
    assert "瞬时丢包 0.0%" in win.lbl_link.toolTip()
    assert "累计丢包 0.2%" in win.lbl_link.toolTip()
    # 电量必须能追到真实 BAT READ 回包；原文只进悬停提示，不进右下角。
    assert "BAT原文: IP5356M CHARGE STANDBY soc=95%" in win.lbl_link.toolTip()

    # 丢包分层写进左侧日志（每 10 秒最多一条），右下角不增加任何文字。
    log = [win.log.item(i).text() for i in range(win.log.count())]
    bat_rows = [t for t in log if t.startswith("[BAT]")]
    assert bat_rows == ["[BAT] IP5356M CHARGE STANDBY soc=95%"], log
    diag = [t for t in log if t.startswith("[LINK]")]
    assert len(diag) == 1, log
    for part in ("丢包率 0.0%", "瞬时丢包", "内核缓冲 1024KB", "本机队列溢出 12",
                 "UDP无效包 5", "CRC错 3", "帧头不符 1", "下位机丢包 4",
                 "重连 2"):
        assert part in diag[0], (part, diag[0])
    win._refresh_link()
    assert sum(1 for i in range(win.log.count())
               if win.log.item(i).text().startswith("[LINK]")) == 1
    assert sum(1 for i in range(win.log.count())
               if win.log.item(i).text().startswith("[BAT]")) == 1


def test_udp_battery_zero_is_flagged_but_not_hidden(win):
    """[规格] soc=0% 是合法取值，必须显示；但 vbat 正常的 0% 要留矛盾痕迹。

    2026-12-01 现场：右下角从 96% 变 0%。上位机没有任何把电量置 0 的代码，
    0 只能来自固件回包。锂电池 3.6V 以上不可能真 0%，所以矛盾要可见而不是改数。
    """
    class _Fake:
        def stats(self):
            return {"link": "udp-eeg", "packets": 1, "bytes": 100,
                    "frames": 1, "fps": 500.0, "idle_s": None, "error": None,
                    "battery_pct": 0.0,
                    "battery_raw": ("IP5356M CHARGE STANDBY vbat=4170mV "
                                    "soc=0% read_result=0"),
                    "tests": 10, "phase": "接收 EEG"}

    win.source = _Fake()
    win._refresh_link()
    assert win.lbl_link.text().endswith("电量 0%"), win.lbl_link.text()
    assert "矛盾" in win.lbl_link.toolTip()
    log = [win.log.item(i).text() for i in range(win.log.count())]
    assert any(t.startswith("[BAT!]") and "vbat=4170mV" in t for t in log), log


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

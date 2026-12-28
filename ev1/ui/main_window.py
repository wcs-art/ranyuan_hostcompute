"""主界面：左侧波形区、右侧功能控制区、底部采集与保存条。"""
from __future__ import annotations
import datetime, re, sys, time, threading
import numpy as np
from PyQt5 import QtWidgets, QtCore, QtGui

from longtest_log import RunLog, export_session, root_dir, hms
import contract  # 电量回包诊断文案唯一出处
from monitor_14ch import REC_IDLE, REC_RUNNING, REC_DONE  # 记录三态唯一出处

#: 右下角只显示「瞬时丢包率 | 电量」两字段的链路类型。串口(有线)与 UDP(无线)
#: 同一个口径：这两个数是现场判断"现在还能不能采"的唯一凭据。
#: 完整诊断在悬停提示与 [LINK] 日志里，不进这一行。
COMPACT_LINK_LINKS = ("udp", "udp-eeg", "serial")

#: 初版只交付 14 通道（4 EEG + 10 fNIRS），64 通道入口先隐藏。
#: 只隐藏按钮、不删 open_64() 与底层 E5 支持：后续要开放时把这里改成 True，
#: 界面/CSV/帧长仍由 config/run.json 的 eeg_channels 单一决定。
SHOW_64_BUTTON = False

# EV1 只允许用户在待机时恢复充电。旧版按电量自动充电默认关闭。
AUTO_CHARGE_ON_CONNECT = False
AUTO_CHARGE_OFF_PCT = 95.0

# 深色工作站主题（参照睡眠监测工作站视觉稿）：仅调整 Qt 控件外观，
# 采集、按钮回调与数据处理不变。
APP_STYLESHEET = """
QWidget {
    color: #c9dcee;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 9pt;
}
QMainWindow, QWidget#centralWidget, QDialog, QMessageBox {
    background: #07111f;
}
QFrame#topHeader {
    background: #0a1728;
    border: 1px solid #182f48;
    border-radius: 14px;
}
QLabel#headerTitle {
    color: #f2f8ff;
    font-size: 13pt;
    font-weight: 700;
    background: transparent;
}
QLabel#headerSubtitle {
    color: #8fa9c2;
    font-size: 8.5pt;
    background: transparent;
    padding-bottom: 2px;
}
QLabel#headerClock {
    color: #8fa9c2;
    font-size: 8.5pt;
    background: transparent;
    padding-left: 8px;
}
QLabel#headerPill {
    border-radius: 13px;
    padding: 5px 12px;
    font-size: 8.5pt;
    font-weight: 600;
}
QLabel#headerPill[tone="green"] { color: #5eead4; background: #0c2a2b; border: 1px solid #1c5c52; }
QLabel#headerPill[tone="cyan"] { color: #67e8f9; background: #0a2836; border: 1px solid #1b5871; }
QLabel#headerPill[tone="amber"] { color: #fbbf24; background: #2b2211; border: 1px solid #6b4e16; }
QLabel#headerPill[tone="gold"] { color: #facc15; background: #2a2410; border: 1px solid #665515; }
QLabel#headerPill[tone="slate"] { color: #93aec7; background: #101f30; border: 1px solid #24425e; }
QGroupBox {
    background: #0a192b;
    border: 1px solid #193451;
    border-radius: 14px;
    margin-top: 0px;
    padding: 38px 12px 12px 12px;
    font-weight: 700;
    color: #ecf5ff;
}
QGroupBox::title {
    subcontrol-origin: padding;
    subcontrol-position: top left;
    left: 14px;
    top: 9px;
    padding: 0px;
    color: #f2f8ff;
    font-size: 12.5pt;
    font-weight: 700;
    background: transparent;
}
QGroupBox QGroupBox {
    background: #0c1d31;
    border: 1px solid #1c3854;
    border-radius: 12px;
    margin-top: 0px;
    padding: 31px 10px 10px 10px;
    font-size: 10pt;
    font-weight: 700;
    color: #e6f1ff;
}
QGroupBox QGroupBox::title {
    left: 12px;
    top: 8px;
    font-size: 10pt;
    color: #e6f1ff;
}
QLabel { color: #c3d7ea; background: transparent; }
QLabel:disabled { color: #566d84; }
QPushButton {
    background: #102338;
    border: 1px solid #23415d;
    border-radius: 9px;
    padding: 6px 12px;
    color: #d6e6f5;
}
QPushButton:hover {
    background: #16324d;
    border-color: #2dd4bf;
    color: #f2fdff;
}
QPushButton:pressed {
    background: #0e3b47;
    border-color: #1db5ad;
}
QPushButton:checked {
    background: #0e3a46;
    border-color: #2dd4bf;
    color: #dffefb;
}
QPushButton:disabled {
    background: #0a1624;
    color: #4d657c;
    border-color: #16283a;
}
QGroupBox#controlPanel QPushButton {
    padding: 9px 10px;
    background: #0e2237;
    border: 1px solid #1e3d59;
    border-radius: 9px;
    color: #d3e4f5;
}
QGroupBox#controlPanel QPushButton:hover {
    background: #143250;
    border-color: #2dd4bf;
    color: #f4fdff;
}
QGroupBox#controlPanel QPushButton:pressed { background: #0e3b47; }
QGroupBox#controlPanel QPushButton:checked {
    background: #0e3a46;
    border-color: #2dd4bf;
    color: #dffefb;
}
QGroupBox#controlPanel QPushButton:disabled {
    background: #0b1726;
    color: #4d657c;
    border-color: #172b3e;
}
QPushButton#connectButton {
    background: #0e8f8f;
    border: 1px solid #2de0d4;
    border-radius: 12px;
    color: #f2ffff;
    font-size: 10pt;
    font-weight: 700;
    padding: 10px 12px;
}
QPushButton#connectButton:hover { background: #12a6a4; }
QPushButton#connectButton:pressed { background: #0a6d72; }
QPushButton#connectButton:disabled {
    background: #12333d;
    border-color: #1c4b55;
    color: #6f93a1;
}
QPushButton#recordButton {
    background: #f59e0b;
    border: 1px solid #fbbf24;
    border-radius: 10px;
    color: #fff8e7;
    font-size: 10pt;
    font-weight: 700;
    padding: 10px 16px;
}
QPushButton#recordButton:hover { background: #fbb332; }
QPushButton#recordButton:pressed { background: #d97706; }
QPushButton#recordButton:checked {
    background: #dc2626;
    border-color: #ff9a9a;
    color: #ffffff;
}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QListWidget, QTreeWidget {
    background: #091828;
    border: 1px solid #22405c;
    border-radius: 8px;
    color: #dbe9f8;
    selection-background-color: #0e6f7c;
    selection-color: #ffffff;
    padding: 5px 9px;
}
QComboBox { padding-right: 24px; }
QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {
    border-color: #2f6580;
}
QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #2dd4bf;
}
QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    color: #566d84;
    background: #0a1624;
    border-color: #192c3f;
}
QComboBox::drop-down {
    border: 0;
    width: 22px;
}
QComboBox::down-arrow {
    image: none;
    width: 0;
    height: 0;
    border-left: 4px solid #091828;
    border-right: 4px solid #091828;
    border-top: 5px solid #8fb0cc;
    margin-right: 8px;
}
QComboBox QAbstractItemView {
    background: #0c1d2f;
    border: 1px solid #2a4864;
    border-radius: 8px;
    color: #dce9f8;
    selection-background-color: #0e6f7c;
    selection-color: #ffffff;
    outline: 0;
    padding: 4px;
}
QPlainTextEdit, QTextEdit {
    background: #06111d;
    border: 1px solid #1a3550;
    border-radius: 9px;
    color: #b9d1e6;
    selection-background-color: #0e6f7c;
    selection-color: #ffffff;
    padding: 6px;
    font-family: "Consolas", "Cascadia Mono", "Microsoft YaHei UI", monospace;
    font-size: 8.5pt;
}
QCheckBox { spacing: 7px; color: #c3d7ea; background: transparent; }
QCheckBox:disabled { color: #566d84; }
QCheckBox::indicator {
    width: 15px; height: 15px;
    border: 1px solid #47657f;
    border-radius: 4px;
    background: #091725;
}
QCheckBox::indicator:hover { border-color: #2dd4bf; }
QCheckBox::indicator:checked {
    background: #14c1b8;
    border-color: #57f0e4;
}
QTabBar { qproperty-drawBase: 0; background: transparent; }
QTabBar::tab {
    background: #0c1d31;
    color: #8fa9c2;
    border: 1px solid #1f3850;
    border-radius: 9px;
    padding: 6px 16px;
    margin-right: 6px;
    font-weight: 600;
}
QTabBar::tab:hover { color: #d5e8f8; border-color: #2f6580; }
QTabBar::tab:selected {
    background: #0f3d48;
    color: #c8fffa;
    border-color: #2dd4bf;
}
QScrollArea { border: 0; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QAbstractScrollArea::corner { background: #07111f; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 2px; border-radius: 4px; }
QScrollBar::handle:vertical { background: #24425d; border-radius: 4px; min-height: 28px; }
QScrollBar::handle:vertical:hover { background: #2dd4bf; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: transparent; height: 9px; margin: 2px; border-radius: 4px; }
QScrollBar::handle:horizontal { background: #24425d; border-radius: 4px; min-width: 28px; }
QScrollBar::handle:horizontal:hover { background: #2dd4bf; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QSplitter::handle { background: #0c1d31; }
QSplitter::handle:horizontal { width: 8px; }
QSplitter::handle:vertical { height: 8px; }
QSplitter::handle:hover { background: #1f7f86; }
QStatusBar {
    background: #06111d;
    border-top: 1px solid #1a3147;
    color: #8aa4bd;
}
QStatusBar::item { border: 0; }
QMenu {
    background: #0c1d2f;
    border: 1px solid #2a4864;
    border-radius: 8px;
    color: #dce9f8;
    padding: 4px;
}
QMenu::item { padding: 6px 18px; border-radius: 5px; }
QMenu::item:selected { background: #0e6f7c; }
QTableWidget, QTableView {
    background: #091828;
    alternate-background-color: #0b1d31;
    gridline-color: #16304a;
    border: 1px solid #1b3854;
    border-radius: 10px;
    color: #dbe9f8;
    selection-background-color: #0e5560;
    selection-color: #ffffff;
}
QTableWidget::item, QTableView::item { padding: 2px 6px; border: 0; }
QHeaderView { background: transparent; }
QHeaderView::section {
    background: #0d2137;
    color: #9fb8d0;
    border: 0;
    border-bottom: 1px solid #1e3c58;
    padding: 6px 8px;
    font-weight: 600;
}
QTableCornerButton::section { background: #0d2137; border: 0; }
QToolTip {
    background: #102338;
    color: #e5f0fa;
    border: 1px solid #36516a;
    padding: 5px;
}
QGroupBox#bottomPanel {
    padding: 28px 10px 8px 10px;
}
QGroupBox#bottomPanel::title {
    top: 6px;
}
/* ---- 底部三个分区卡片（连接 / 记录 / 设备状态） ---- */
QFrame#bottomCard {
    background: #0c1d31;
    border: 1px solid #1c3854;
    border-radius: 12px;
}
QFrame#bottomCard QFrame#deviceStrip {
    background: transparent;
    border: 0;
}
QLabel#fieldLabel {
    color: #8fa9c2;
    font-size: 8.5pt;
    background: transparent;
}
QLabel#storeState {
    color: #9fb7cd;
    font-size: 8.3pt;
    background: transparent;
}
/* ---- 右侧控制面板分页与多种控件形态 ---- */
QTabWidget#controlTabs::pane {
    border: 0;
    background: transparent;
    top: -1px;
}
QTabWidget#controlTabs QTabBar::tab {
    padding: 5px 9px;
    margin-right: 4px;
    font-size: 8.5pt;
    border-radius: 8px;
}
QGroupBox#tabCard {
    background: #0c1d31;
    border: 1px solid #1c3854;
    border-radius: 12px;
    margin-top: 0px;
    padding: 30px 10px 10px 10px;
    font-size: 9.5pt;
    color: #e6f1ff;
}
QGroupBox#tabCard::title {
    left: 12px;
    top: 8px;
    font-size: 9.5pt;
    color: #e6f1ff;
}
QPushButton#segButton {
    background: #0c1e31;
    border: 1px solid #22405c;
    border-radius: 9px;
    padding: 6px 8px;
    color: #a9c2d8;
    font-weight: 600;
}
QPushButton#segButton:hover { border-color: #2dd4bf; color: #e6fffd; }
QPushButton#segButton:checked {
    background: #0f4a4f;
    border-color: #2dd4bf;
    color: #d9fffb;
}
QPushButton#chChip {
    background: #0b1a2b;
    border: 1px solid #1e3a55;
    border-radius: 7px;
    padding: 4px 4px;
    color: #8fa9c2;
    font-size: 7.8pt;
    font-weight: 600;
}
QPushButton#chChip:hover { border-color: #2f6580; color: #d6e8f7; }
QPushButton#chChip:checked {
    background: #0e3b44;
    border-color: #2dd4bf;
    color: #b9fff5;
}
/* 工具页统一动作按钮：代码徽标 + 左对齐标题 + 右箭头 */
QPushButton#toolButton {
    background: #0d2136;
    border: 1px solid #1d3b57;
    border-radius: 9px;
    padding: 0;
    color: transparent;
}
QPushButton#toolButton:hover {
    background: #12304a;
    border-color: #2dd4bf;
}
QPushButton#toolButton:pressed {
    background: #0c3540;
    border-color: #1db5ad;
}
QPushButton#toolButton:focus { border-color: #2dd4bf; }
QPushButton#toolButton:disabled {
    background: #0a1624;
    border-color: #16283a;
}
QLabel#toolCode {
    color: #7df3e7;
    background: rgba(45, 212, 191, 0.12);
    border: 1px solid rgba(45, 212, 191, 0.32);
    border-radius: 6px;
    font-size: 7.8pt;
    font-weight: 700;
    padding: 0 6px;
}
QLabel#toolLabel {
    color: #d7e8f8;
    font-size: 9pt;
    font-weight: 600;
    background: transparent;
}
QLabel#toolArrow {
    color: #5f82a1;
    font-size: 12pt;
    font-weight: 700;
    background: transparent;
}
/* 独立弹窗（F4 工程测试 / F5 参数等）：深色窗口底 + 与主界面一致的卡片与动作按钮 */
QWidget#dialogWindow { background: #07111f; }
QLabel#dialogHint {
    color: #8fa9c2;
    font-size: 8.5pt;
    font-weight: 400;
    background: transparent;
}
QLabel#dialogField {
    color: #9fb8d0;
    font-size: 8.5pt;
    font-weight: 400;
    background: transparent;
}
QLineEdit#regInput {
    min-height: 30px;
    padding: 2px 8px;
    border-radius: 8px;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-weight: 600;
}
QPushButton#engAction {
    min-height: 40px;
    padding: 0 16px;
    background: #0d2136;
    border: 1px solid #1d3b57;
    border-radius: 9px;
    color: #d7e8f8;
    font-weight: 600;
}
QPushButton#engAction:hover {
    background: #12304a;
    border-color: #2dd4bf;
    color: #f2fdff;
}
QPushButton#engAction:pressed {
    background: #0c3540;
    border-color: #1db5ad;
}
QPushButton#engAction:disabled {
    background: #0a1624;
    border-color: #16283a;
    color: #4d657c;
}
QSlider#winSlider::groove:horizontal {
    height: 4px;
    background: #22384f;
    border-radius: 2px;
}
QSlider#winSlider::sub-page:horizontal {
    background: #22d3ee;
    border-radius: 2px;
}
QSlider#winSlider::add-page:horizontal {
    background: #22384f;
    border-radius: 2px;
}
QSlider#winSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 7px;
    background: #2dd4bf;
    border: 2px solid #b5fbf5;
}
QSlider#winSlider::handle:horizontal:hover { background: #5eead4; }
QLabel#winValue {
    color: #d7ecff;
    font-weight: 700;
    font-size: 9.5pt;
}
/* ---- 底部右侧设备连接状态条 ---- */
QFrame#deviceStrip {
    background: #0b1b2e;
    border: 1px solid #1d3a56;
    border-radius: 10px;
}
QLabel#stripKey {
    color: #cfe0f2;
    font-weight: 600;
    font-size: 9pt;
}
QLabel#stripState { font-weight: 700; font-size: 9.5pt; }
QLabel#stripState[tone="ok"] { color: #2dd4bf; }
QLabel#stripState[tone="idle"] { color: #829ab1; }
QLabel#stripState[tone="err"] { color: #ffb3ad; }
QLabel#stripSub { color: #8fa9c2; font-size: 8pt; }
QLabel#stripHealth { font-weight: 600; font-size: 8.8pt; }
QLabel#stripHealth[tone="ok"] { color: #34d399; }
QLabel#stripHealth[tone="idle"] { color: #829ab1; }
QLabel#stripHealth[tone="warn"] { color: #fbbf24; }
QLabel#stripHealth[tone="err"] { color: #ffb3ad; }
QFrame#stripSep { background: #223c55; border: 0; }
/* 链路状态 / 报错行：高对比 callout，报错时加浅红底+描边，避免深底红字发暗 */
QLabel#linkState {
    color: #c2d6e8;
    font-size: 9pt;
    font-weight: 600;
    padding: 3px 6px;
    border: 1px solid transparent;
    border-radius: 6px;
}
QLabel#linkState[tone="ok"] {
    color: #5ff0c4;
    background: rgba(45, 212, 191, 0.10);
    border-color: rgba(45, 212, 191, 0.30);
}
QLabel#linkState[tone="idle"] { color: #a9c1d8; }
QLabel#linkState[tone="info"] {
    color: #ffd98a;
    background: rgba(245, 158, 11, 0.10);
    border-color: rgba(245, 158, 11, 0.28);
}
QLabel#linkState[tone="warn"] {
    color: #ffd08a;
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(251, 191, 36, 0.38);
}
QLabel#linkState[tone="err"] {
    color: #ffc7c2;
    background: rgba(239, 68, 68, 0.20);
    border-color: rgba(255, 130, 120, 0.60);
}
QPushButton#smallAction {
    background: #0d2236;
    border: 1px solid #1e3d59;
    border-radius: 8px;
    padding: 6px 8px;
    color: #c8dcef;
    font-size: 8.5pt;
}
QPushButton#smallAction:hover { border-color: #2dd4bf; color: #effdff; }
QPushButton#smallAction:disabled {
    background: #0a1624;
    color: #4d657c;
    border-color: #16283a;
}
QPushButton#ghostAction {
    background: transparent;
    border: 1px solid #2b5b6b;
    border-radius: 9px;
    padding: 7px 10px;
    color: #7ee8df;
    font-weight: 600;
    font-size: 8.8pt;
}
QPushButton#ghostAction:hover { background: #0e2c38; border-color: #2dd4bf; }
QPushButton#ghostAction:checked {
    background: #12303a;
    border-color: #2dd4bf;
    color: #d9fffb;
}
"""


class _LogItem:
    """给旧测试/旧调用保留 QListWidgetItem.text() 接口。"""

    def __init__(self, text: str):
        self._text = text

    def text(self) -> str:
        return self._text


class _SelectableLog(QtWidgets.QPlainTextEdit):
    """只读但可选中复制的日志框；长行自动折行，不截字。

    旧界面用 QListWidget，文字不能选、长行要横向拖，现场没法直接复制回包原文。
    这里改成 QPlainTextEdit 并保留 count()/item(i).text() 兼容接口。
    """

    def __init__(self, on_double_click=None):
        super().__init__()
        self._on_double_click = on_double_click
        self.setReadOnly(True)
        self.setLineWrapMode(QtWidgets.QPlainTextEdit.WidgetWidth)
        self.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse | QtCore.Qt.TextSelectableByKeyboard)
        self.setToolTip("日志可选中复制；右键复制全部/详细日志；双击打开详细日志窗口")

    def count(self) -> int:
        return len(self.toPlainText().splitlines())

    def item(self, index: int):
        lines = self.toPlainText().splitlines()
        if 0 <= index < len(lines):
            return _LogItem(lines[index])
        return None

    def mouseDoubleClickEvent(self, event):
        if self._on_double_click:
            self._on_double_click()
        super().mouseDoubleClickEvent(event)


class _PowerWorker(QtCore.QThread):
    def __init__(self, target, before, parent):
        super().__init__(parent)
        self.target, self.before = target, before
        self.power, self.error = None, ""

    def run(self):
        try:
            from receivers import idle_power_control
            self.power = idle_power_control(*self.target, before=self.before)
        except Exception as exc:
            self.error = str(exc)


class _ConnectionWorker(QtCore.QThread):
    ready = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    pause_requested = QtCore.pyqtSignal()

    def __init__(self, kind, com, baud, port, target_ip, parent=None, protocol=None):
        super().__init__(parent)
        self.kind, self.com, self.baud = kind, com, baud
        self.port, self.target_ip = port, target_ip
        # 帧布局必须和启动时 main.py 用 config/run.json 选的保持一致。
        # 旧实现只给 udp 传 fw100，串口/tcp 传 None → 默认 v1(104B)，
        # 而真机是 fw100(100B)，现场表现就是"有字节、解出帧 0、CRC 全错"。
        self.protocol = protocol
        self.eeg_input = None
        self.pause_answer = threading.Event()
        self.pause_approved = False
        self.power_error = ""
        if parent is not None:
            self.pause_requested.connect(parent._confirm_pause)

    def _ask_pause(self):
        if self.isInterruptionRequested():
            return False
        self.pause_requested.emit()
        self.pause_answer.wait()
        return self.pause_approved and not self.isInterruptionRequested()

    def run(self):
        src = None
        from receivers import ChargeLockError
        try:
            from source import make_source, parse_argv
            protocol = self.protocol
            if protocol is None and self.kind in ("serial", "udp", "tcp-client"):
                # 没有外部传入时退回 parse_argv 的同一处默认定义，不在界面里复制常量。
                protocol = parse_argv([])["protocol"]
            src = make_source(self.kind, com=self.com, baud=self.baud,
                              port=self.port, host="0.0.0.0", target_ip=self.target_ip,
                              protocol=protocol, eeg_input=self.eeg_input,
                              proto="serial" if self.kind == "serial" else "udp")
            confirm_pause = self._ask_pause if self.parent() is not None else None
            if self.kind == "serial" and protocol == "fw04" and hasattr(src, "_rx"):
                src._rx.confirm_pause = confirm_pause
            if self.kind == "udp":
                from receivers import request_eeg_udp_mode
                if protocol == "fw04":
                    src.quick_udp = request_eeg_udp_mode(self.com, self.baud, prefer_run=True,
                                                         eeg_input=self.eeg_input,
                                                         profile=getattr(src, "udp_profile", None),
                                                         confirm_pause=confirm_pause)
                else:
                    request_eeg_udp_mode(self.com, self.baud)
            src.start()
            if getattr(src, "joint_mode", None):
                src.confirm_joint_stream()
            self.result_source = src
            self.ready.emit((src, self.kind, self.com, self.baud,
                             self.target_ip, self.port))
        except Exception as exc:  # noqa: BLE001 - 错误传回主线程显示
            if isinstance(exc, ChargeLockError):
                self.power_error = str(exc)
            if src is not None:
                try:
                    src.stop()
                except Exception as cleanup_error:
                    self.failed.emit(f"{exc}；停止采集也未确认，{cleanup_error}")
                    return
            self.failed.emit(str(exc))


def _export_program_args(spec_path, result_path):
    """构造独立导出进程命令行：源码运行用 main.py，打包后复用 exe 自身。"""
    from pathlib import Path

    if getattr(sys, "frozen", False):
        return sys.executable, [
            "--internal-export-worker", str(spec_path), str(result_path)]
    script = Path(__file__).resolve().parents[2] / "main.py"
    return sys.executable, [
        str(script), "--internal-export-worker", str(spec_path), str(result_path)]


class _PulseLogo(QtWidgets.QWidget):
    """顶栏心电/脉搏小图标（纯绘制，无功能）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(36, 32)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(1.5, 2.5, 30.0, 27.0)
        p.setPen(QtGui.QPen(QtGui.QColor("#1b6b70"), 1.2))
        p.setBrush(QtGui.QColor("#0c2c35"))
        p.drawRoundedRect(r, 8, 8)
        pen = QtGui.QPen(QtGui.QColor("#2ee6d6"), 2.0)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        p.setPen(pen)
        pts = [(4, 16), (9, 16), (12, 9), (15, 23), (18, 13), (21, 17), (25, 16), (28, 16)]
        path = QtGui.QPainterPath()
        path.moveTo(*pts[0])
        for x, y in pts[1:]:
            path.lineTo(x, y)
        p.drawPath(path)
        p.end()


class _PlugIcon(QtWidgets.QWidget):
    """底部设备连接状态条的插头图标（纯绘制，不参与功能）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(24, 24)
        self._on = False

    def set_on(self, on):
        on = bool(on)
        if on != self._on:
            self._on = on
            self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        col = QtGui.QColor("#2dd4bf" if self._on else "#6b8199")
        fill = QtGui.QColor("#0f3b44" if self._on else "#122131")
        pen = QtGui.QPen(col, 1.7)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        p.setPen(pen)
        p.setBrush(fill)
        p.drawRoundedRect(QtCore.QRectF(6.0, 8.0, 12.0, 9.0), 2.6, 2.6)
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawLine(QtCore.QPointF(9.0, 4.6), QtCore.QPointF(9.0, 8.0))
        p.drawLine(QtCore.QPointF(15.0, 4.6), QtCore.QPointF(15.0, 8.0))
        p.drawLine(QtCore.QPointF(12.0, 17.0), QtCore.QPointF(12.0, 20.5))
        p.end()


class _CapsuleIcon(QtWidgets.QWidget):
    """底部设备信息前的小电池/胶囊图标（纯绘制）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(16, 20)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pen = QtGui.QPen(QtGui.QColor("#7dd3fc"), 1.3)
        p.setPen(pen)
        p.setBrush(QtGui.QColor("#0c2238"))
        p.drawRoundedRect(QtCore.QRectF(4.0, 2.6, 8.0, 15.4), 2.6, 2.6)
        p.setBrush(QtGui.QColor("#7dd3fc"))
        p.setPen(QtCore.Qt.NoPen)
        p.drawRoundedRect(QtCore.QRectF(6.2, 1.0, 3.6, 1.7), 0.8, 0.8)
        p.drawEllipse(QtCore.QRectF(6.0, 12.2, 1.5, 1.5))
        p.drawEllipse(QtCore.QRectF(8.6, 12.2, 1.5, 1.5))
        p.end()


class _SignalDots(QtWidgets.QWidget):
    """底部连接状态的三个小圆点（纯装饰，连接后点亮）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(28, 16)
        self._on = False

    def set_active(self, on):
        on = bool(on)
        if on != self._on:
            self._on = on
            self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtCore.Qt.NoPen)
        cols = (("#2dd4bf", "#22d3ee", "#14b8a6") if self._on
                else ("#31465c", "#31465c", "#31465c"))
        for i, c in enumerate(cols):
            p.setBrush(QtGui.QColor(c))
            p.drawEllipse(QtCore.QRectF(2.0 + i * 8.0, 5.5, 5.0, 5.0))
        p.end()


def _apply_dark_window(win):
    """把弹窗的 Windows 原生标题栏切到深色（仅外观，失败时静默保持系统默认）。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        value = ctypes.c_int(1)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE（Win10 2004+ / 旧版）
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(
                    ctypes.c_void_p(int(win.winId())), ctypes.c_uint(attr),
                    ctypes.byref(value), ctypes.sizeof(value)) == 0:
                break
    except Exception:  # noqa: BLE001 - 纯视觉增强，任何异常都不影响窗口功能
        pass


class ClassicMainWindow(QtWidgets.QMainWindow):
    def __init__(self, protocol=None, baud=None, runlog=None):
        super().__init__()
        # 构建标记：重启后看标题栏即可确认跑的是不是新代码（改源码不会影响
        # 已启动的进程，也不会更新 dist 里旧 exe；看到这个标记才说明重载成功）。
        self._base_title = ("燃元科技数据采集显示上位机"
                            "  [build 2026-12-19-v04-POWER]")
        # E5「通道数可配置」：改 config/run.json 的 eeg_channels 后，标题栏必须能
        # 一眼看出生效的是几路，否则现场无法区分"改配置生效"和"改了但没读"。
        if int(contract.N_EEG) != int(contract.CONTRACT_N_EEG):
            self._base_title += (f"  [E5 {contract.N_EEG}EEG+{contract.N_FNIRS}fNIRS"
                                 f" 来自 {contract.EEG_CHANNELS_SOURCE}]")
        self.protocol = protocol or "fw04"  # 启动默认值；重连以帧格式下拉框为准
        # 波特率也走同一条链：config/run.json -> main() -> 这里。没传时退回
        # parse_argv 的缺省（receivers.DEFAULT_BAUD），界面不许自带第二份常量。
        if baud is None:
            from source import parse_argv
            baud = parse_argv([])["baud"]
        self.baud_default = int(baud)
        self.setWindowTitle(self._base_title)
        self.resize(1600, 950)
        # 现场截图出现过窄窗口把右侧"功能控制"挤到几乎全宽、波形只剩一条缝；
        # 限定最小宽度，避免底部状态文案变化/窗口缩放时右边界左右跳。
        self.setMinimumWidth(1000)
        self.source = None          # 由 main() 注入或界面"连接"按钮创建, 用于读链路统计
        self._connection_worker = None
        self._power_worker = None
        self._idle_power = None
        self._power_error = ""
        # 导出必须用独立进程：QThread 仍和 GUI 抢同一个 Python GIL，
        # CPU 密集的 CSV 解析/EDF 写出会让波形像暂停一样停住。
        self._export_process = None
        self._export_pending = False
        self._export_tmpdir = None
        self._export_result_path = None
        self._link_error = None     # 打开失败的原文: 定时刷新不许把它冲掉
        self._link_t0 = time.time()
        self._loss_log_t = 0.0      # UDP 丢包归因日志上次写入时刻(monotonic)
        # 充电按钮状态：BAT READ 每 30s 才查一次，命令成功后不能拿旧原文当
        # "没应用"，否则点完 CHARGE ON 按钮仍写"开启充电"，现场会重复点。
        self._charge_override = None       # None/True/False = 最近一次已确认的 CHARGE 状态
        self._charge_override_raw = None   # 下命令时的 BAT 原文；原文变了就以设备新状态为准
        # 自动充电：一次连接只自动开一次；满电自动关后本次连接不再自动开，
        # 防止电量掉下来又自动充，变成用户没要求的循环。
        self._auto_charge_enabled = AUTO_CHARGE_ON_CONNECT
        self._auto_charge_sent = False
        self._auto_charge_stopped = False
        self._auto_charge_conflict_logged = False
        cw = QtWidgets.QWidget(); self.setCentralWidget(cw)
        # ---- 左: 波形区 ----
        from monitor_14ch import Monitor14
        self.runlog = runlog
        self.mon = Monitor14()
        self.mon.runlog = runlog
        self.mon.setWindowFlags(QtCore.Qt.Widget)
        self.mon.btn_export.hide()  # S2: 上面内嵌条的导出隐藏, 统一用底部导出 (格式+目录自选)
        self.mon.btn_record.hide()  # S2: 上面内嵌条的记录隐藏, 统一用底部记录 (单窗调试时仍可用)
        self.mon.lbl_store.hide()  # S2: 记录状态统一看底部lbl_store
        if hasattr(self.mon, "ch_scroll"):
            self.mon.ch_scroll.hide()  # S1: 通道开关统一收到右侧控制面板
        # 工具栏统一收进右侧"控制面板": 左栏只留波形区；重复控件只留一个。
        self.mon.lbl.hide()        # 顶部长状态文字先隐藏（信息仍写日志/悬停）
        self.mon.btn_pause.hide()  # 与右侧"暂停/继续显示"重复, 只保留右侧
        self.mon.cmb_fnirs.hide()  # 与右侧指标切换重复, 只保留右侧
        self.mon.cmb_win.hide()    # 时间窗统一用右侧滑块
        left_box = QtWidgets.QGroupBox("实时脑电监测")
        left_box.setObjectName("plotPanel")
        left_box.setToolTip(
            f"{self.mon.n_total}通道同步显示 · {self.mon.n_eeg}EEG+{contract.N_FNIRS}fNIRS"
            f" · 每页 4 图滚轮翻页 (S1/E5)")
        left_lay = QtWidgets.QVBoxLayout(left_box)
        left_lay.setContentsMargins(8, 4, 8, 6)
        left_lay.setSpacing(2)
        left_lay.addWidget(self.mon.centralWidget())
        self._mons = []  # S1/E5: 已打开的64通道窗, 外部开关联动

        # ---- 右: 控制面板（分页：显示 / 信号 / 回放 / 工具） ----
        right_box = QtWidgets.QGroupBox("控制面板")
        right_box.setObjectName("controlPanel")
        right_lay = QtWidgets.QVBoxLayout(right_box)
        right_lay.setContentsMargins(10, 4, 10, 10)
        right_lay.setSpacing(6)
        self.ctrl_tabs = QtWidgets.QTabWidget()
        self.ctrl_tabs.setObjectName("controlTabs")
        self.ctrl_tabs.setDocumentMode(True)
        right_lay.addWidget(self.ctrl_tabs)

        def _new_tab(title):
            sc = QtWidgets.QScrollArea()
            sc.setWidgetResizable(True)
            sc.setFrameShape(QtWidgets.QFrame.NoFrame)
            sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            host = QtWidgets.QWidget()
            box = QtWidgets.QVBoxLayout(host)
            box.setContentsMargins(2, 8, 2, 6)
            box.setSpacing(10)
            sc.setWidget(host)
            self.ctrl_tabs.addTab(sc, title)
            return box

        def _card(box, title):
            g = QtWidgets.QGroupBox(title)
            g.setObjectName("tabCard")
            v = QtWidgets.QVBoxLayout(g)
            v.setContentsMargins(10, 6, 10, 10)
            v.setSpacing(8)
            box.addWidget(g)
            return v

        def _adopt(widget, target):
            """把内嵌 Monitor14 的既有控件搬到右侧卡片（控件对象与信号原样保留）。"""
            if widget is None:
                return
            widget.setParent(None)
            target.addWidget(widget)

        # ===================== 页1: 显示 =====================
        box = _new_tab("显示")

        # 视图切换（原左栏工具栏的视图页签/放大/跟随/时间轴）
        v = _card(box, "视图")
        v.addWidget(QtWidgets.QLabel("通道视图"))
        _adopt(self.mon.view_tabs, v)
        self.mon.view_tabs.setExpanding(False)
        self.mon.view_tabs.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                         QtWidgets.QSizePolicy.Fixed)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        _adopt(self.mon.btn_solo, row)
        _adopt(self.mon.btn_follow, row)
        v.addLayout(row)
        _adopt(self.mon.btn_clock, v)
        self.btn_pause = QtWidgets.QPushButton("暂停 / 继续显示")
        self.btn_pause.setObjectName("segButton")
        self.btn_pause.setCheckable(True)
        self.btn_pause.toggled.connect(self._set_paused)
        v.addWidget(self.btn_pause)
        row_zoom = QtWidgets.QHBoxLayout()
        _adopt(self.mon.btn_overlay_zoom, row_zoom)
        _adopt(self.mon.btn_overlay_reset, row_zoom)
        v.addLayout(row_zoom)

        # fNIRS 指标 / 时间窗滑块 / 图谱 / 量程
        v = _card(box, "fNIRS 显示")
        v.addWidget(QtWidgets.QLabel("显示指标"))
        self.cmb_fnirs = QtWidgets.QComboBox()
        self.cmb_fnirs.addItems(["ΔHbO2", "ΔHbR"])
        self.cmb_fnirs.currentIndexChanged.connect(self.mon._set_fnirs_metric)
        self.mon.cmb_fnirs.currentIndexChanged.connect(self.cmb_fnirs.setCurrentIndex)
        self.cmb_fnirs.hide()  # 旧下拉框仅保留兼容同步；界面改用分段按钮
        metric_row = QtWidgets.QGridLayout()
        metric_row.setSpacing(6)
        self._metric_group = QtWidgets.QButtonGroup(self)
        self._metric_group.setExclusive(True)
        self._metric_btns = []
        for i, label in enumerate(("ΔHbO2", "ΔHbR", "原始波长1", "原始波长2")):
            b = QtWidgets.QPushButton(label)
            if i >= 2:
                b.setToolTip("显示设备原始 ADC 码。切换浓度与原始码会清空光学曲线并重建基线。"
                             "原始码模式下 CSV 保留原始码，OD 和浓度列留空。")
            b.setObjectName("segButton")
            b.setCheckable(True)
            self._metric_group.addButton(b, i)
            b.clicked.connect(lambda _=False, k=i: self._on_metric_clicked(k))
            metric_row.addWidget(b, i // 2, i % 2)
            self._metric_btns.append(b)
        self._metric_btns[0].setChecked(True)
        self.mon.cmb_fnirs.currentIndexChanged.connect(self._sync_metric_buttons)
        v.addLayout(metric_row)

        self.sld_win = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sld_win.setObjectName("winSlider")
        self.sld_win.setRange(0, len(self.mon.WIN_CHOICES) - 1)
        self.sld_win.setSingleStep(1)
        self.sld_win.setPageStep(1)
        self.sld_win.setValue(self.mon.cmb_win.currentIndex())
        self.lbl_win_val = QtWidgets.QLabel("10s")
        self.lbl_win_val.setObjectName("winValue")
        self.lbl_win_val.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.lbl_win_val.setMinimumWidth(34)
        win_row = QtWidgets.QHBoxLayout()
        win_row.setContentsMargins(0, 8, 0, 0)
        win_row.setSpacing(8)
        self.sld_win.setMinimumHeight(24)
        win_row.addWidget(QtWidgets.QLabel("时间窗口"))
        win_row.addWidget(self.sld_win, 1)
        win_row.addWidget(self.lbl_win_val)
        v.addLayout(win_row)
        self.sld_win.valueChanged.connect(self._on_win_slider)
        self.mon.cmb_win.currentIndexChanged.connect(self._sync_window_choice)
        self._sync_window_choice(self.sld_win.value())

        self.mon.btn_wave_view.hide()  # 上方四个按钮共用原有图谱切换逻辑
        v.addWidget(QtWidgets.QLabel("EEG 量程"))
        _adopt(self.mon.cmb_scale, v)
        v.addWidget(QtWidgets.QLabel("fNIRS 量程"))
        _adopt(self.mon.cmb_fnirs_scale, v)

        # 通道显示（原底部通道开关条，改为右侧紧凑开关块）
        v = _card(box, "通道显示")
        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(5)
        grid.setVerticalSpacing(5)
        self._chks = []
        labels = self.mon.eeg_names + [f"fNIRS{i+1}" for i in range(contract.N_FNIRS)]
        for i, lab in enumerate(labels):
            c = QtWidgets.QPushButton(lab)
            c.setObjectName("chChip")
            c.setCheckable(True)
            c.setChecked(True)
            c.toggled.connect(lambda val, k=i: self._toggle_ch_all(k, val))
            self._chks.append(c)
            grid.addWidget(c, i // 3, i % 3)
        v.addLayout(grid)

        # 状态说明
        v = _card(box, "状态说明")
        self.mon.lbl_quality.setWordWrap(True)
        self.mon.lbl_quality.setSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                           QtWidgets.QSizePolicy.Preferred)
        _adopt(self.mon.lbl_quality, v)
        self.mon.lbl_fnirs_legend.setWordWrap(True)
        self.mon.lbl_fnirs_legend.setSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                                QtWidgets.QSizePolicy.Preferred)
        _adopt(self.mon.lbl_fnirs_legend, v)
        box.addStretch(1)

        # ===================== 页2: 信号 =====================
        box = _new_tab("信号")
        v = _card(box, "EEG 信号")
        v.addWidget(QtWidgets.QLabel("电压口径"))
        _adopt(self.mon._voltage_view, v)
        _adopt(self.mon.btn_filter, v)
        _adopt(self.mon._filter_view, v)
        self.mon.filter_status.setWordWrap(True)
        self.mon.filter_status.setSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                             QtWidgets.QSizePolicy.Preferred)
        _adopt(self.mon.filter_status, v)
        v = _card(box, "fNIRS 光学")
        _adopt(self.mon.chk_optional_cols, v)
        _adopt(self.mon.btn_optical_cfg, v)
        box.addStretch(1)

        # ===================== 页3: 回放·记录 =====================
        box = _new_tab("回放")
        v = _card(box, "回放 (S6)")
        self.btn_64 = QtWidgets.QPushButton("打开64通道 (E5)")
        self.btn_64.clicked.connect(self.open_64)
        self.btn_64.setVisible(SHOW_64_BUTTON)
        v.addWidget(self.btn_64)
        self.btn_replay = QtWidgets.QPushButton("打开回放…")
        self.btn_replay.clicked.connect(self.open_replay)
        v.addWidget(self.btn_replay)
        # 直接把 .txt 文本数据挂到主窗口波形区，用来测缩放/暂停/通道开关。
        # 与上面的 CSV 回放不同：这个是离线文件源，全程不碰串口。
        self.btn_text_replay = QtWidgets.QPushButton("导入文本回放(.txt)…")
        self.btn_text_replay.setToolTip(
            "选择文本数据文件，在主窗口波形区离线回放；不占串口、不连接真机。\n"
            "若当前真机链路正在采集，会先询问再断开。")
        self.btn_text_replay.clicked.connect(self.open_text_replay)
        v.addWidget(self.btn_text_replay)
        self.btn_old = QtWidgets.QPushButton("旧离线分析工具")
        self.btn_old.clicked.connect(self.open_old)
        v.addWidget(self.btn_old)
        box.addStretch(1)

        def _decorate_tool_button(btn, code, shown=""):
            """工具页按钮统一外观：左侧代码徽标 + 标题 + 右箭头（只改样式，不改点击逻辑）。"""
            orig = btn.text()
            btn.setText("")
            btn.setAccessibleName(orig)
            btn.setObjectName("toolButton")
            btn.setMinimumHeight(40)
            btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                              QtWidgets.QSizePolicy.Fixed)
            btn.setCursor(QtCore.Qt.PointingHandCursor)
            lay = QtWidgets.QHBoxLayout(btn)
            lay.setContentsMargins(10, 3, 10, 3)
            lay.setSpacing(10)
            chip = QtWidgets.QLabel(code)
            chip.setObjectName("toolCode")
            chip.setAlignment(QtCore.Qt.AlignCenter)
            chip.setFixedHeight(22)
            chip.setMinimumWidth(36)
            lay.addWidget(chip)
            name = QtWidgets.QLabel(shown or btn.text())
            name.setObjectName("toolLabel")
            lay.addWidget(name, 1)
            arrow = QtWidgets.QLabel("›")
            arrow.setObjectName("toolArrow")
            arrow.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            lay.addWidget(arrow)
            for lab in (chip, name, arrow):
                lab.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
            return btn

        # ===================== 页4: 工具 =====================
        box = _new_tab("工具")
        v = _card(box, "质量·映射·电量 (S3/S4/H6)")
        _adopt(self.mon.btn_verify, v)
        _decorate_tool_button(self.mon.btn_verify, "✓", "离线自检")
        for label, fn in [("S3 质量判定自检", self.check_quality),
                          ("S4 打开通道映射", self.open_map),
                          ("H6 读取电量", self.read_battery)]:
            b = QtWidgets.QPushButton(label)
            b.clicked.connect(lambda _=False, f=fn, l=label: self._run(l, f))
            _decorate_tool_button(b, label.split(" ", 1)[0], label.split(" ", 1)[1])
            v.addWidget(b)

        v = _card(box, "多设备·LSL (S7)")
        for label, fn in [("S7 设备表刷新", self.show_devices),
                          ("S7 时钟偏移判定", self.check_sync)]:
            b = QtWidgets.QPushButton(label)
            b.clicked.connect(lambda _=False, f=fn, l=label: self._run(l, f))
            _decorate_tool_button(b, label.split(" ", 1)[0], label.split(" ", 1)[1])
            v.addWidget(b)

        v = _card(box, "工程·同步·验收 (F4/F8/§十四)")
        for label, fn in [("F4 打开工程测试", self.open_test),
                          ("S7 Outlet自环测试", self.lsl_loop),
                          ("F5 采集参数设置与回读", self.open_acquisition_config),
                          ("F8 软件触发(软标记)", self.soft_mark),
                          ("F8 SYNC IN/OUT 状态（本版未引出）", self.sync_pulse),
                          ("§十四 全部验证", self.run_all)]:
            b = QtWidgets.QPushButton(label)
            if fn == self.soft_mark:
                b.clicked.connect(self._trigger_soft_mark)
            elif fn == self.sync_pulse:
                b.clicked.connect(self.sync_pulse)
            else:
                b.clicked.connect(lambda _=False, f=fn, l=label: self._run(l, f))
            code, _, shown = label.partition(" ")
            _decorate_tool_button(b, "§14" if code == "§十四" else code, shown)
            v.addWidget(b)
        box.addStretch(1)

        # S6 回放仅供开发排查，不属于甲方验收标准。后续改界面时继续隐藏，除非验收范围正式增加 S6。
        self.ctrl_tabs.tabBar().setTabVisible(2, False)

        # ---- 底: 采集保存串口条 ----
        bottom = QtWidgets.QGroupBox("采集、保存与串口")
        bottom.setObjectName("bottomPanel")
        bl = QtWidgets.QHBoxLayout(bottom)
        bl.setContentsMargins(2, 0, 2, 0)
        bl.setSpacing(10)
        # 日志：完整原文、自动折行、可选中复制；高度随底部区域拖动变化。
        self.log = _SelectableLog(self._open_log_dialog)
        if runlog:
            self.log.setMaximumBlockCount(5000)  # 全量写盘，限制界面内存
        self.log.setMinimumHeight(84)
        self.log.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)
        act_copy_sel = QtWidgets.QAction("复制选中", self.log)
        act_copy_sel.triggered.connect(self.log.copy)
        act_copy_all = QtWidgets.QAction("复制全部日志", self.log)
        act_copy_all.triggered.connect(self._copy_all_log)
        act_log_detail = QtWidgets.QAction("打开详细日志窗口", self.log)
        act_log_detail.triggered.connect(self._open_log_dialog)
        for act in (act_copy_sel, act_copy_all, act_log_detail):
            self.log.addAction(act)
        log_col = QtWidgets.QVBoxLayout()
        log_head = QtWidgets.QHBoxLayout()
        log_head.addWidget(QtWidgets.QLabel("日志（双击放大）"))
        self.btn_log_detail = QtWidgets.QPushButton("详细日志")
        self.btn_log_detail.clicked.connect(self._open_log_dialog)
        log_head.addWidget(self.btn_log_detail)
        self.btn_longtest = QtWidgets.QPushButton("导出长测日志")
        self.btn_longtest.clicked.connect(self._export_longtest)
        log_head.addWidget(self.btn_longtest)
        log_head.addStretch(1)
        log_col.addLayout(log_head)
        log_col.addWidget(self.log)
        self.log.setMinimumWidth(170)
        bl.addLayout(log_col, stretch=1)

        # ---- 链路连接：换线/换口不必重启程序, 也不必改 config/run.json ----
        conn_card = QtWidgets.QFrame()
        conn_card.setObjectName("bottomCard")
        conn_card.setMinimumHeight(126)
        conn_box = QtWidgets.QVBoxLayout(conn_card)
        conn_box.setContentsMargins(12, 8, 12, 8)
        conn_box.setSpacing(0)
        self.cmb_src = QtWidgets.QComboBox()
        for label, key in (("文本串口 (有线 FireWater)", "text"),
                           ("二进制串口 (AA55 帧)", "serial"),
                           ("EEG UDP (ESP8285)", "udp"),
                           ("TCP 服务端", "tcp-client"),
                           ("模拟数据 (仅自检)", "sim")):
            self.cmb_src.addItem(label, key)
        self.cmb_src.setCurrentIndex(self.cmb_src.findData("serial"))
        self.cmb_src.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.cmb_com = QtWidgets.QComboBox(); self.cmb_com.setEditable(True)
        self.cmb_com.setFixedWidth(148)
        self.cmb_baud = QtWidgets.QComboBox(); self.cmb_baud.setEditable(True)
        self.cmb_baud.setFixedWidth(112)
        self.cmb_baud.addItems([str(self.baud_default), "921600",
                                "460800", "230400", "115200"])
        self.cmb_frame = QtWidgets.QComboBox()
        self.cmb_frame.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.cmb_frame.addItem("04 分组变长（兼容 100B）", "fw04")
        self.cmb_frame.addItem("01/02/03 固定 100B", "fw100")
        frame_index = self.cmb_frame.findData(self.protocol)
        if frame_index < 0:
            self.cmb_frame.addItem(f"历史布局 {self.protocol}", self.protocol)
            frame_index = self.cmb_frame.count() - 1
        self.cmb_frame.setCurrentIndex(frame_index)
        self.cmb_frame.setToolTip("选择后点连接；已连接时再次点击可按新格式重连")
        self.lbl_frame = QtWidgets.QLabel("帧格式")
        self.lbl_frame.setObjectName("fieldLabel")
        self.lbl_com = QtWidgets.QLabel("控制串口")
        self.lbl_com.setObjectName("fieldLabel")
        self.lbl_com.setFixedWidth(54)
        self.lbl_udp_ip = QtWidgets.QLabel("ESP IP")
        self.lbl_udp_ip.setObjectName("fieldLabel")
        self.ed_udp_ip = QtWidgets.QLineEdit()
        self.ed_udp_ip.setPlaceholderText("192.168.3.140")
        self.ed_udp_ip.setToolTip("请填 WIFI STATUS 返回的 ESP IP")
        self.ed_udp_ip.setFixedWidth(108)
        self.lbl_udp_port = QtWidgets.QLabel("端口")
        self.lbl_udp_port.setObjectName("fieldLabel")
        self.ed_udp_port = QtWidgets.QLineEdit("5000")
        self.ed_udp_port.setFixedWidth(54)
        self.ed_udp_port.setToolTip("ESP 的 UDP 端口；本机接收端口自动分配")
        self.btn_scan = QtWidgets.QPushButton("刷新端口")
        self.btn_scan.setMinimumWidth(84)
        self.btn_scan.clicked.connect(self._rescan_ports)
        self.btn_conn = QtWidgets.QPushButton("▶ 连接并采集")
        self.btn_conn.setObjectName("connectButton")
        self.btn_conn.setFixedSize(136, 46)
        self.btn_conn.setSizePolicy(QtWidgets.QSizePolicy.Fixed,
                                    QtWidgets.QSizePolicy.Fixed)
        self.btn_conn.clicked.connect(self._toggle_link)
        r1 = QtWidgets.QHBoxLayout()
        r1.setSpacing(8)
        r1.addWidget(self.cmb_src)
        r1.addWidget(self.lbl_frame)
        r1.addWidget(self.cmb_frame)
        r1.addWidget(self.cmb_baud)
        r1.addStretch(1)
        r2 = QtWidgets.QHBoxLayout()
        r2.setSpacing(8)
        r2.addWidget(self.lbl_com)
        r2.addWidget(self.cmb_com)
        r2.addWidget(self.btn_scan)
        for widget in (self.lbl_udp_ip, self.ed_udp_ip,
                       self.lbl_udp_port, self.ed_udp_port):
            r2.addWidget(widget)
        r2.addStretch(1)
        # 左侧三行纵向均匀分布（卡片有富余高度时不再挤在顶部）
        conn_col = QtWidgets.QVBoxLayout()
        conn_col.setContentsMargins(0, 0, 0, 0)
        conn_col.setSpacing(0)
        conn_col.addStretch(1)
        conn_col.addLayout(r1)
        conn_col.addStretch(1)
        conn_col.addLayout(r2)
        conn_col.addStretch(1)
        import receivers
        self.chk_srb1 = QtWidgets.QCheckBox("开启共参考 SRB1")
        self.chk_rld = QtWidgets.QCheckBox("开启 RLD")
        self.btn_save_input = QtWidgets.QPushButton("保存参数")
        self.lbl_input = QtWidgets.QLabel()
        self.chk_srb1.setToolTip("勾选使用 SRB1 公共参考，取消使用各通道差分输入。连接时生效。")
        self.chk_rld.setToolTip("控制 ADS1299 偏置驱动。连接时生效。")
        self.btn_save_input.setToolTip("记住这两个选项，重启上位机后自动恢复")
        try:
            self._saved_input = receivers.load_eeg_input()
            self.lbl_input.setText("连接时生效")
        except (ValueError, OSError) as exc:
            self._saved_input = None
            self.lbl_input.setText("读取失败，请重存")
            self.lbl_input.setToolTip(str(exc))
        ref, rld = self._saved_input or receivers.DEFAULT_INPUT
        self.chk_srb1.setChecked(ref)
        self.chk_rld.setChecked(rld)
        self.chk_srb1.toggled.connect(self._input_changed)
        self.chk_rld.toggled.connect(self._input_changed)
        self.btn_save_input.clicked.connect(self._save_input)
        inputs = QtWidgets.QHBoxLayout()
        inputs.setSpacing(10)
        for widget in (self.chk_srb1, self.chk_rld, self.btn_save_input, self.lbl_input):
            inputs.addWidget(widget)
        inputs.addStretch(1)
        conn_col.addLayout(inputs)
        conn_col.addStretch(1)
        # 「连接并采集」放进串口卡片右侧，垂直居中；卡片不再单独占一列
        conn_inner = QtWidgets.QHBoxLayout()
        conn_inner.setContentsMargins(0, 0, 0, 0)
        conn_inner.setSpacing(18)
        conn_inner.addLayout(conn_col, 1)
        conn_inner.addWidget(self.btn_conn, 0, QtCore.Qt.AlignVCenter)
        conn_box.addLayout(conn_inner, 1)
        bl.addWidget(conn_card, stretch=0)
        self._rescan_ports()
        self.cmb_src.currentIndexChanged.connect(self._update_connection_fields)
        self.cmb_frame.currentIndexChanged.connect(self._update_connection_fields)
        self._update_connection_fields()

        rec_card = QtWidgets.QFrame()
        rec_card.setObjectName("bottomCard")
        rec_card.setFixedWidth(200)
        rec_card.setMinimumHeight(126)
        rec_box = QtWidgets.QVBoxLayout(rec_card)
        rec_box.setContentsMargins(10, 8, 10, 8)
        rec_box.setSpacing(6)
        self.btn_record = QtWidgets.QPushButton("● 开始记录 (S2)")
        self.btn_record.setObjectName("recordButton")
        self.btn_record.setCheckable(True)
        self.btn_record.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                      QtWidgets.QSizePolicy.Fixed)
        self.btn_record.setFixedHeight(38)
        self.btn_record.toggled.connect(self._on_record)
        self.lbl_store = QtWidgets.QLabel("未记录 (S2: CSV/EDF/SNIRF/XDF)")
        self.lbl_store.setObjectName("storeState")
        # 外层按钮与内层 Monitor14 按钮必须同步三态；状态源在 mon，
        # 这里只做镜像，避免两处各自 setText 出现"按钮说开始、标签说记录中"。
        self.mon.recordStateChanged.connect(self._apply_record_state)
        self.mon.recordStatusChanged.connect(self.lbl_store.setText)
        self.mon.eegDisplayChanged.connect(self._say)
        self.mon.deviceEventReceived.connect(self._on_device_event)
        self._pending_soft_mark = None
        self._soft_mark_timer = QtCore.QTimer(self)
        self._soft_mark_timer.setSingleShot(True)
        self._soft_mark_timer.timeout.connect(self._on_soft_mark_timeout)
        self._apply_record_state(REC_IDLE)
        # 导出后 lbl_store 会塞进长路径/跳过原因；不让它的 sizeHint 把同列按钮拉宽。
        self.lbl_store.setWordWrap(True)
        self.lbl_store.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.lbl_store.setSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                     QtWidgets.QSizePolicy.Expanding)
        self.btn_export = QtWidgets.QPushButton("导出EDF/SNIRF/XDF (S2)")
        self.btn_export.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                      QtWidgets.QSizePolicy.Fixed)
        self.btn_export.setFixedHeight(32)
        self.btn_export.setEnabled(False); self.btn_export.clicked.connect(self._on_export)
        rec_box.addWidget(self.btn_record)
        rec_box.addWidget(self.lbl_store, 1)
        rec_box.addWidget(self.btn_export)
        bl.addWidget(rec_card, stretch=0)
        self.lbl_link = QtWidgets.QLabel("链路: 未连接")
        self.lbl_link.setObjectName("linkState")
        self.lbl_link.setProperty("tone", "info")
        self.lbl_link.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.lbl_link.setToolTip(
            "UDP 模式右下角只显示丢包率与电量；悬停可看完整诊断。\n"
            "链路包 = 每次串口 read() 或每个 UDP 数据报，一次可含多帧；\n"
            "解出帧 = CRC/帧头校验后真正送进波形的帧数。\n"
            "两者不同层，不能直接相减当丢包。\n"
            "丢包率 = seq 缺口率，与波形区状态栏同源。")
        self.lbl_link.setWordWrap(True)
        self.lbl_link.setMinimumWidth(160)
        self.lbl_link.setMinimumHeight(64)
        self.lbl_link.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        status_card = QtWidgets.QFrame()
        status_card.setObjectName("bottomCard")
        status_card.setMinimumWidth(340)
        status_card.setMinimumHeight(132)
        display_col = QtWidgets.QVBoxLayout(status_card)
        display_col.setContentsMargins(10, 6, 10, 6)
        display_col.setSpacing(5)
        # 设备连接状态条（参照视觉稿：插头 + 设备连接 + 信号点 + 设备/固件 + 状态）
        self.device_strip = QtWidgets.QFrame()
        self.device_strip.setObjectName("deviceStrip")
        strip_box = QtWidgets.QVBoxLayout(self.device_strip)
        strip_box.setContentsMargins(10, 3, 10, 3)
        strip_box.setSpacing(1)
        strip_lay = QtWidgets.QHBoxLayout()
        strip_lay.setSpacing(6)
        self._plug_icon = _PlugIcon()
        strip_lay.addWidget(self._plug_icon)
        lbl_key = QtWidgets.QLabel("设备连接：")
        lbl_key.setObjectName("stripKey")
        strip_lay.addWidget(lbl_key)
        self.lbl_conn_state = QtWidgets.QLabel("未连接")
        self.lbl_conn_state.setObjectName("stripState")
        strip_lay.addWidget(self.lbl_conn_state)
        strip_lay.addStretch(1)
        sep = QtWidgets.QFrame()
        sep.setObjectName("stripSep")
        sep.setFixedWidth(1)
        sep.setFixedHeight(16)
        self._strip_sep = sep
        strip_lay.addWidget(sep)
        self.lbl_health = QtWidgets.QLabel("● 状态：未连接")
        self.lbl_health.setObjectName("stripHealth")
        strip_lay.addWidget(self.lbl_health)
        strip_box.addLayout(strip_lay)
        self.device_strip.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                        QtWidgets.QSizePolicy.Fixed)
        display_col.addWidget(self.device_strip)
        display_col.addWidget(self.lbl_link, stretch=1)
        act_row = QtWidgets.QHBoxLayout()
        act_row.setSpacing(8)
        self.btn_power = QtWidgets.QPushButton("查询电源")
        self.btn_power.setObjectName("smallAction")
        self.btn_power.setMinimumWidth(88)
        self.btn_power.setFixedHeight(34)
        self.btn_power.setToolTip("通过所选控制串口查询待机和供电状态，不启动采集")
        self.btn_power.clicked.connect(lambda: self._start_power())
        self.btn_charge = QtWidgets.QPushButton("未连接")
        self.btn_charge.setObjectName("smallAction")
        self.btn_charge.setMinimumWidth(self.btn_charge.fontMetrics().horizontalAdvance("采集中，充电已禁用") + 20)
        self.btn_charge.setFixedHeight(34)
        self.btn_charge.clicked.connect(self._on_charge)
        for field in (self.cmb_src, self.cmb_com, self.cmb_baud, self.cmb_frame):
            field.currentTextChanged.connect(self._reset_power)
        self._update_charge_button()
        # 三处暂停按钮共用一个入口，勾选 = 正在刷新波形
        self.btn_start = QtWidgets.QPushButton("正在显示 · 暂停显示")
        self.btn_start.setObjectName("ghostAction")
        self.btn_start.setMinimumSize(142, 34); self.btn_start.setFixedHeight(34)
        self.btn_start.setCheckable(True)
        self.btn_start.toggled.connect(lambda v: self._set_paused(not v))
        act_row.addWidget(self.btn_power)
        act_row.addWidget(self.btn_charge, 1)
        act_row.addWidget(self.btn_start, 1)
        display_col.addStretch(1)
        display_col.addLayout(act_row)
        bl.addWidget(status_card, stretch=0)
        # 隐藏重复按钮必须在控件挂进布局/父窗口之后设置，否则会被 show 冲掉。
        self._update_charge_button()
        if hasattr(self.mon, "btn_pause"):
            self.mon.btn_pause.toggled.connect(self._set_paused)
        self._set_paused(False)
        self.say = lambda t, ok=True: self._say(t, ok)

        # 总布局: 上(左+右) 下底条
        # S1 现场反馈: 红框"功能控制"边界会随窗口宽度/底部文案左右跑。
        # QHBoxLayout 的 stretch 只分配"最小尺寸之外"的余量，右侧按钮的最小宽度
        # 一大就会把波形区挤成缝；改成水平 QSplitter + 固定右栏宽度，边界稳定，
        # 同时保留现场手动拖动的能力。
        left_box.setMinimumWidth(560)
        right_box.setMinimumWidth(340)
        right_box.setMaximumWidth(380)
        top = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        top.addWidget(left_box); top.addWidget(right_box)
        top.setChildrenCollapsible(False)
        top.setStretchFactor(0, 3); top.setStretchFactor(1, 1)
        top.setSizes([1180, 360])
        # 上下用 QSplitter：现场可拖动分隔条，把底部日志区拉高看完整回包。
        top_w = QtWidgets.QWidget()
        top_lay = QtWidgets.QVBoxLayout(top_w)
        top_lay.setContentsMargins(0, 0, 0, 0)
        top_lay.addWidget(top)
        root = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        root.addWidget(top_w)
        # Preserve the control widths on narrow displays without clipping UDP fields.
        class ConnectionScroll(QtWidgets.QScrollArea):
            def resizeEvent(self, event):
                super().resizeEvent(event)
                if self.widget() is not None:
                    self.widget().resize(self.viewport().size())

        bottom_scroll = ConnectionScroll()
        bottom_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        bottom_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        bottom.setMinimumSize(1240, 204)
        bottom_scroll.setWidget(bottom)
        bottom_scroll.setMinimumHeight(bottom.minimumHeight() + 20)
        root.addWidget(bottom_scroll)
        root.setChildrenCollapsible(False)
        root.setStretchFactor(0, 5)
        root.setStretchFactor(1, 1)
        outer = QtWidgets.QVBoxLayout(cw)
        outer.setContentsMargins(12, 10, 12, 8)
        outer.setSpacing(8)
        outer.addWidget(self._build_header_bar())
        outer.addWidget(root)
        self.statusBar().showMessage("就绪 | S1统一轴 S2四格式 S3丢包/电量/质量")

        from device_manager import DeviceManager
        from core_events import EventBus
        from lsl_outlet import TripleOutlet
        self.devs = DeviceManager(); self.events = EventBus()
        self.outlet = TripleOutlet(device_id=1)
        self._wins = []
        # 波形定时刷新代理
        self._t = QtCore.QTimer(self)
        self._t.timeout.connect(self._tick_proxy)
        self._t.setTimerType(QtCore.Qt.PreciseTimer)
        self._t.start(32)
        self.mon.timer.stop()  # 用本窗统一节拍, 避免双定时器
        self._t_link = QtCore.QTimer(); self._t_link.timeout.connect(self._refresh_link)
        self._t_link.start(500)
        # 顶栏状态胶囊（连接/采样率/电量/记录时长/时钟）：仅展示现有状态，不参与控制。
        self._hdr_rec_last = 0.0
        self._hdr_rec_active = False
        self._t_hdr = QtCore.QTimer(self)
        self._t_hdr.timeout.connect(self._refresh_header)
        self._t_hdr.start(500)
        self._refresh_header()
        # Esc 退出单通道放大 —— 必须挂在本窗口(真正显示、有焦点), 不能挂 mon 自己。
        # 根因: 这里只把 mon.centralWidget() 嵌进来(见上文 line ~29), Monitor14
        # 这个窗口对象从不 show, 挂在它上面的 QShortcut 不在活动窗口链里,
        # 用户按 Esc 永远不触发(界面标题却写着"按 Esc 返回")。本窗口是真正
        # 接收键盘的顶层窗, WindowShortcut 在此 reliably 生效。
        # _restore_grid 自带 "非放大态直接 return" 守卫, 平时按 Esc 无副作用。
        self._esc = QtWidgets.QShortcut(QtGui.QKeySequence("Esc"), self)
        self._esc.setContext(QtCore.Qt.WindowShortcut)
        self._esc.activated.connect(self.mon._restore_grid)

    # ---- 顶栏状态区（仅显示，不参与采集/记录逻辑） ----
    def _build_header_bar(self):
        hdr = QtWidgets.QFrame(); hdr.setObjectName("topHeader")
        hdr.setFixedHeight(60)
        hl = QtWidgets.QHBoxLayout(hdr)
        hl.setContentsMargins(16, 8, 16, 8); hl.setSpacing(10)
        hl.addWidget(_PulseLogo(hdr))
        title = QtWidgets.QLabel("燃元科技EV1阶段上位机"); title.setObjectName("headerTitle")
        sub = QtWidgets.QLabel("EEG + fNIRS"); sub.setObjectName("headerSubtitle")
        hl.addWidget(title)
        hl.addWidget(sub, 0, QtCore.Qt.AlignBottom)
        hl.addStretch(1)
        self.lbl_hdr_link = self._make_pill("slate", 104)
        self.lbl_hdr_rate = self._make_pill("cyan", 138)
        self.lbl_hdr_bat = self._make_pill("amber", 108)
        self.lbl_hdr_run = self._make_pill("green", 168)
        self.lbl_hdr_run.setToolTip("从首批有效数据开始累计，超过 2 秒的收帧间隔不计。重新连接开始新会话。")
        self.lbl_hdr_dur = self._make_pill("gold", 168)
        for w in (self.lbl_hdr_link, self.lbl_hdr_rate,
                  self.lbl_hdr_bat, self.lbl_hdr_run, self.lbl_hdr_dur):
            hl.addWidget(w)
        self.lbl_hdr_clock = QtWidgets.QLabel("")
        self.lbl_hdr_clock.setObjectName("headerClock")
        hl.addWidget(self.lbl_hdr_clock)
        return hdr

    @staticmethod
    def _make_pill(tone, min_width=0):
        lab = QtWidgets.QLabel("")
        lab.setObjectName("headerPill")
        lab.setProperty("tone", tone)
        lab.setAlignment(QtCore.Qt.AlignCenter)
        if min_width:
            lab.setMinimumWidth(min_width)
        return lab

    def _set_link_tone(self, tone):
        """只切换链路状态行的配色档位（样式），文本仍由原逻辑写入。"""
        lab = self.lbl_link
        if lab.property("tone") != tone:
            lab.setProperty("tone", tone)
            lab.style().unpolish(lab)
            lab.style().polish(lab)
            lab.update()

    @staticmethod
    def _set_pill(lab, text, tone=None):
        if tone is not None and lab.property("tone") != tone:
            lab.setProperty("tone", tone)
            lab.style().unpolish(lab)
            lab.style().polish(lab)
        if lab.text() != text:
            lab.setText(text)

    @staticmethod
    def _fmt_hms(seconds):
        sec = int(max(0.0, seconds))
        h, rem = divmod(sec, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _refresh_header(self):
        if not hasattr(self, "lbl_hdr_link"):
            return
        mon = self.mon
        connected = self.source is not None
        self._set_pill(self.lbl_hdr_link,
                       "● 已连接" if connected else "○ 未连接",
                       "green" if connected else "slate")
        fs = float(getattr(mon, "fs_measured", 0.0) or 0.0)
        if fs <= 0:
            fs = float(getattr(mon, "fs_eeg", 0.0) or 0.0)
        self._set_pill(self.lbl_hdr_rate,
                       f"● 采样率 {fs:.0f} Hz" if fs > 0 else "● 采样率 -- Hz", "cyan")
        bat = getattr(mon, "battery_pct", -1.0)
        bat = -1.0 if bat is None else float(bat)
        self._set_pill(self.lbl_hdr_bat,
                       f"● 电量 {bat:.0f}%" if bat >= 0 else "● 电量 --%", "amber")
        state = getattr(mon, "_rec_state", REC_IDLE)
        if state == REC_RUNNING:
            t0 = float(getattr(mon, "_t0", time.time()))
            self._hdr_rec_last = max(0.0, time.time() - t0)
            self._hdr_rec_active = True
        else:
            self._hdr_rec_active = False
        if self.runlog:
            self.runlog.tick(mon)
            self.lbl_hdr_run.setToolTip(
                f"超过 2 秒未收帧即分段。最长连续 {hms(self.runlog.longest)}，"
                f"中断 {self.runlog.gaps} 次。日志 {self.runlog.path}")
            if self.runlog.error:
                self.btn_longtest.setText("日志写入异常")
                self.btn_longtest.setToolTip(self.runlog.error)
        self._set_pill(self.lbl_hdr_run,
                       f"● 正常运行 {self._fmt_hms(mon.run_seconds)}",
                       "green" if connected and mon.receiving_frames() else "slate")
        self._set_pill(self.lbl_hdr_dur,
                       f"● 记录时长 {self._fmt_hms(self._hdr_rec_last)}", "gold")
        self.lbl_hdr_clock.setText(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self._refresh_status_strip()

    @staticmethod
    def _set_tone(widget, tone):
        if widget.property("tone") != tone:
            widget.setProperty("tone", tone)
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    def _refresh_status_strip(self):
        """底部右侧设备连接状态条：只读现有链路/帧状态，不参与任何控制。"""
        if not hasattr(self, "lbl_conn_state"):
            return
        mon = self.mon
        connected = self.source is not None
        err = bool(getattr(self, "_link_error", None))
        self._plug_icon.set_on(connected and not err)
        if err:
            state, tone = "异常", "err"
        elif connected:
            state, tone = "已连接", "ok"
        else:
            state, tone = "未连接", "idle"
        self.lbl_conn_state.setText(state)
        self._set_tone(self.lbl_conn_state, tone)
        if err:
            health, htone = "异常", "err"
        elif connected and self.mon._recv > 0:
            health, htone = "正常", "ok"
        elif connected:
            health, htone = "等待数据", "warn"
        else:
            health, htone = "未连接", "idle"
        self.lbl_health.setText(f"● 状态：{health}")
        self._set_tone(self.lbl_health, htone)
        # 未连接时左侧「设备连接：未连接」已经表达同一件事，右侧状态不再重复显示；
        # 只有连上后（等待数据/正常/异常）才显示。
        show_health = connected or err
        if hasattr(self, "_strip_sep"):
            self._strip_sep.setVisible(show_health)
        self.lbl_health.setVisible(show_health)
        # 空闲未连接时「链路: 未连接（…）」与连接状态条重复，先隐藏；
        # 连接中/已连接/报错/待机供电状态时仍正常显示。
        show_link = (connected or err
                     or getattr(self, "_connection_worker", None) is not None
                     or getattr(self, "_power_worker", None) is not None
                     or getattr(self, "_idle_power", None) is not None
                     or bool(getattr(self, "_power_error", "")))
        self.lbl_link.setVisible(bool(show_link))

    def keyPressEvent(self, e):
        """Esc 退出单通道放大的兜底通道。

        QShortcut 依赖窗口管理器的快捷键分发，个别打包环境/无边框窗口下会被吞；
        这里再接一层真实按键事件，落在主窗口或其子控件上的 Esc 一律还原放大页。
        两层都调 _restore_grid（自带非放大态守卫），重复触发无副作用。
        """
        if e.key() == QtCore.Qt.Key_Escape:
            self.mon._restore_grid()
            e.accept()
            return
        if e.key() == QtCore.Qt.Key_Left:
            self.mon._turn_page(-1)
            e.accept()
            return
        if e.key() == QtCore.Qt.Key_Right:
            self.mon._turn_page(1)
            e.accept()
            return
        super().keyPressEvent(e)

    # ---------------- 链路连接 ----------------
    def _rescan_ports(self):
        """扫描本机串口。没装 pyserial 时保留手输口名，不当成错误。"""
        cur = self.cmb_com.currentText().strip()
        ports = []
        try:
            from serial.tools import list_ports
            ports = [p.device for p in list_ports.comports()]
        except Exception as e:  # noqa: BLE001 - 缺依赖不该让界面挂掉, 但要说出来
            self._say(f"[WARN] 串口列表不可用({type(e).__name__})，可手输口名如 COM3", False)
        self.cmb_com.clear()
        if ports:
            self.cmb_com.addItems(ports)
        # 保留上一个用过的口名, 但不再塞一个不存在的 COM3 占位 —— 那会让人以为端口在
        if cur:
            if cur not in ports:
                self.cmb_com.addItem(cur)
            self.cmb_com.setCurrentText(cur)
        try:
            self.cmb_com.lineEdit().setPlaceholderText(
                "可手输，如 COM3" if ports else "未发现串口 · 插好后点「刷新端口」")
        except Exception:  # noqa: BLE001 - 只影响提示文字, 不影响功能
            pass
        self._say(f"串口列表: {', '.join(ports) if ports else '未发现（可手输口名）'}")

    def _toggle_link(self):
        if getattr(self.source, "kind", "") == "text-file":
            # 离线文本回放没有 cmb_src 对应项；点「断开」就断开。
            # 这条分支只在 text-file 源存在时命中，真机链路行为完全不变。
            self._disconnect()
            return
        if self.source is None:
            self._connect()
        else:
            active = getattr(self.source, "proto", getattr(self.source, "kind", ""))
            frame_changed = (active in ("serial", "udp", "tcp-client") and
                             getattr(self.source, "protocol", None) !=
                             self.cmb_frame.currentData())
            if active == self.cmb_src.currentData() and not frame_changed:
                self._disconnect()
            else:
                self._connect()

    def _input_choices(self):
        return self.chk_srb1.isChecked(), self.chk_rld.isChecked()

    def _input_changed(self):
        self.lbl_input.setText("连接时生效" if self._input_choices() == self._saved_input else "未保存")

    def _save_input(self):
        import receivers
        modes = self._input_choices()
        try:
            receivers.save_eeg_input(modes)
        except OSError as exc:
            self.lbl_input.setText("保存失败")
            self._say(f"采集参数保存失败，{exc}", False)
            return
        self._saved_input = modes
        self.lbl_input.setText("已保存")
        self.lbl_input.setToolTip(str(receivers.EEG_INPUT_PATH))
        self._say("已保存共参考和 RLD 选择，下次连接时生效")

    def _input_supported(self):
        return (self.cmb_src.currentData() in ("udp", "serial")
                and self.cmb_frame.currentData() == "fw04")

    def _refresh_input(self):
        enabled = self._input_supported() and self.source is None and self._connection_worker is None
        for widget in (self.chk_srb1, self.chk_rld, self.btn_save_input):
            widget.setEnabled(enabled)
        self.lbl_input.setVisible(self._input_supported())

    def _update_connection_fields(self, _index=None):
        self._refresh_input()
        kind = self.cmb_src.currentData()
        udp = kind == "udp"
        control = kind in ("udp", "serial", "text")
        for widget in (self.lbl_com, self.cmb_com, self.cmb_baud, self.btn_scan):
            widget.setVisible(control)
        self.cmb_frame.setEnabled(kind in ("serial", "udp", "tcp-client") and
                                  self._connection_worker is None)
        self.lbl_com.setText("控制串口" if udp else "串口")
        for widget in (self.lbl_udp_ip, self.ed_udp_ip,
                       self.lbl_udp_port, self.ed_udp_port):
            widget.setVisible(udp)
        if self.source is None:
            self.btn_conn.setText("▶ 接收 EEG" if udp else "▶ 连接并采集")
        elif (getattr(self.source, "proto", getattr(self.source, "kind", "")) != kind or
              (kind in ("serial", "udp", "tcp-client") and
               getattr(self.source, "protocol", None) != self.cmb_frame.currentData())):
            self.btn_conn.setText("↪ 切换并连接")
        else:
            self.btn_conn.setText("■ 停止接收并断开")

    def _connect(self):
        """按界面选项建链路并开采集。失败原因直接显示在链路行，不让窗口空着。"""
        if self._power_worker is not None or self._connection_worker is not None:
            return
        kind = self.cmb_src.currentData()
        com = self.cmb_com.currentText().strip()
        baud = self.baud_default
        target_ip = None
        port = 5000
        if kind in ("udp", "serial", "text"):
            if not com:
                self.show_link_error("请先选择设备的控制串口 COM 口")
                return
            try:
                baud = int(self.cmb_baud.currentText().strip() or self.baud_default)
            except ValueError:
                self.show_link_error("波特率必须是整数")
                return
        if kind == "udp":
            import ipaddress
            target_ip = self.ed_udp_ip.text().strip()
            try:
                ipaddress.IPv4Address(target_ip)
                port = int(self.ed_udp_port.text().strip())
                if target_ip == "0.0.0.0" or not 1 <= port <= 65535:
                    raise ValueError("地址或端口超出范围")
            except ValueError:
                self.show_link_error("请输入 WIFI STATUS 中的 ESP IPv4 地址和 1～65535 的 UDP 端口")
                return
        self._disconnect(silent=True)
        self.mon.extra_cols = False
        self._connection_worker = _ConnectionWorker(
            kind, com, baud, port, target_ip, self,
            protocol=self.cmb_frame.currentData())
        if self._input_supported():
            self._connection_worker.eeg_input = self._input_choices()
        self._connection_worker.ready.connect(self._connection_ready)
        self._connection_worker.failed.connect(self._connection_failed)
        self._connection_worker.finished.connect(self._connection_finished)
        self._connection_controls(False)
        self.lbl_link.setText("链路: 正在切换设备模式并连接…")
        self._reset_power()
        self._refresh_input()
        self._connection_worker.start()

    def _connection_ready(self, result):
        src, kind, com, baud, target_ip, port = result
        self._install_source(src)
        if getattr(src, "joint_mode", None):
            self._say(f"[MODE] 已收到 v04 变长帧，{src.joint_mode} 各光学组持续更新")
        if getattr(src, "quick_udp", False) and getattr(src, "udp_profile", None):
            cfg = src.udp_profile
            mask = cfg.get("eeg_channel_mask") or 15
            enabled = "、".join(f"CH{i+1}" for i in range(4) if mask & (1 << i))
            self._say(f"[MODE] UDP 已启用 {enabled}，增益 {cfg.get('eeg_gain', 24)}，"
                      "完整停采需要控制串口，拔线测试后请先接回再断开采集")
        self._link_kind, self._link_com, self._link_baud = kind, com, baud
        self._update_charge_button()
        where = (f"{com} @{baud}" if kind in ("text", "serial") else
                 f"{target_ip}:{port}" if kind == "udp" else kind)
        self._say(f"[OK] 已连接: {self.cmb_src.currentText()} — {where}")
        if kind in ("text", "serial"):
            # 现场最容易犯的一条：VOFA/串口助手和上位机同时开同一个口。
            # 驱动允许两个句柄，但字节会被分流，出来的是跳变脏值, 不是传感器数据。
            self._say("[注意] 同一 COM 口若被 VOFA 等工具同时打开，数据会被分流成跳变脏值；"
                      "测完整波形前请先断开那些工具", False)

    def _connection_failed(self, error):
        if getattr(self._connection_worker, "power_error", ""):
            cancelled = error.startswith("已取消采集")
            self._power_error = "" if cancelled else error
            self._link_error = error
            self.lbl_link.setText(error)
            self._set_link_tone("idle" if cancelled else "err")
            self._say(f"[电源] {error}", cancelled)
            return
        self._say(f"[FAIL] 模式切换或连接失败: {error}", False)
        self.show_link_error(error)

    def _connection_finished(self):
        worker = self._connection_worker
        self._connection_worker = None
        if worker is not None:
            worker.deleteLater()
        self._connection_controls(True)

    def _connection_controls(self, enabled):
        self.btn_conn.setEnabled(enabled)
        for widget in (self.cmb_src, self.cmb_frame, self.cmb_com, self.cmb_baud, self.btn_scan,
                       self.ed_udp_ip, self.ed_udp_port):
            widget.setEnabled(enabled)
        if enabled:
            self._update_connection_fields()
        self._update_charge_button()

    def _disconnect(self, silent: bool = False):
        stop_error = ""
        target = (getattr(self, "_link_com", ""), getattr(self, "_link_baud", 0))
        check_idle = (not silent and self.source is not None
                      and getattr(self.source, "protocol", "") == "fw04"
                      and getattr(self, "_link_kind", "") in ("serial", "udp"))
        if self.source is not None:
            drain = (getattr(self.source, "_decoder", None) is not None
                     and self.mon._receiver is self.source)
            try:
                self.source.stop()
            except Exception as e:  # noqa: BLE001
                stop_error = str(e)
                self._say(f"[WARN] 关闭链路异常: {e}", False)
            if drain:
                self.mon._take_frames()
            self._drain_wifi_events()
            if self.runlog:
                self.runlog.end(self.mon)
            self._say(f"[运行] 本次正常运行 {self._fmt_hms(self.mon.run_seconds)}")
        self.source = None
        self._last_sync_event = None
        self._sync_serial_device({})
        self._refresh_input()
        self._link_kind = self._link_com = ""
        self._link_error = stop_error or None
        self._charge_override = None     # 换链路后旧命令状态不能带过去
        self._charge_override_raw = None
        self._auto_charge_sent = False
        self._auto_charge_stopped = False
        self._auto_charge_conflict_logged = False
        self._reset_power()
        self.mon.detach_receiver()
        self.setWindowTitle(self._base_title)
        for i, p in enumerate(self.mon.plots[:self.mon.n_eeg]):
            p.setTitle(self.mon.eeg_names[i])
        self.lbl_link.setText("链路: 未连接（选好类型和端口后点「连接并采集」）")
        self._set_link_tone("idle")
        if stop_error:
            self.lbl_link.setText(f"链路: 串口已释放，但固件停采未确认：{stop_error}")
            self._set_link_tone("err")
        if hasattr(self, "btn_conn"):
            self.btn_conn.setText("▶ 接收 EEG" if self.cmb_src.currentData() == "udp"
                                  else "▶ 连接并采集")
        if not silent:
            self._say("已断开数据源")
            if check_idle and not stop_error and target == self._power_target():
                self._start_power()

    def show_link_error(self, msg: str):
        """链路打不开：把原因和下一步写清楚，别让人只看到一句英文异常。

        注意 Windows 的坑：口名不存在时 pyserial 报的是 PermissionError(拒绝访问)，
        不是 FileNotFoundError，照字面翻译会把"没插线"说成"被占用"。所以先按
        实际端口列表判断这个口到底在不在，再决定提示。
        """
        import re
        text = str(msg)
        low = text.lower()
        if self.cmb_src.currentData() == "udp":
            self.lbl_link.setText(f"链路: 打开失败 — {text}\n⚠ 检查 ESP IP、UDP 端口、电脑网段和防火墙")
            self._set_link_tone("err")
            self.btn_conn.setText("▶ 接收 EEG")
            self._link_error = text
            return
        tip = "检查线缆、驱动与口名后重试；也可点「刷新端口」重新扫描"
        m = re.search(r"(COM\d+)", text, re.I)
        if m:
            port = m.group(1).upper()
            try:
                from serial.tools import list_ports
                ports = [p.device.upper() for p in list_ports.comports()]
            except Exception:  # noqa: BLE001 - 没装 pyserial 时无法判断, 退回按字面提示
                ports = None
            if ports is not None and port not in ports:
                have = "、".join(ports) if ports else "当前一个串口都没有"
                tip = (f"{port} 不存在：线没插 / 驱动没装 / 口名不对。"
                       f"可用端口：{have} —— 插好后点「刷新端口」再连接")
            elif "permission" in low or "access is denied" in low or "拒绝访问" in text:
                tip = f"{port} 被占用：先断开 VOFA、串口助手等工具，再点「连接并采集」"
        elif "filenotfound" in low or "找不到" in text or "could not open port" in low:
            tip = "端口不存在：线没插 / 驱动没装 / 口名不对 —— 点「刷新端口」重新扫描"
        elif "permission" in low or "access is denied" in low or "拒绝访问" in text:
            tip = "端口被占用：先断开 VOFA、串口助手等工具，再点「连接并采集」"
        self.lbl_link.setText(f"链路: 打开失败 — {text}\n⚠ {tip}")
        self._set_link_tone("err")
        self.btn_conn.setText("▶ 连接并采集")
        self._link_error = text

    def _install_source(self, src):
        """接管一个已启动的数据源：清旧缓冲、挂到波形区、按格式加标注。"""
        self.source = src
        self._last_sync_event = None
        self._reset_power()
        self._refresh_input()
        self._loss_log_t = 0.0
        self._link_error = None
        if hasattr(src, "enable_background_decode"):
            src.enable_background_decode()
        self.mon.attach_receiver(src)
        if self.runlog:
            self.runlog.begin(来源=getattr(src, "kind", ""), 类型=self.cmb_src.currentText(),
                              端口=self.cmb_com.currentText(), 波特率=self.cmb_baud.currentText(),
                              协议=self.cmb_frame.currentText(), 采样率=self.mon.fs_eeg)
        self._set_paused(False)  # 新会话不能继承上次的暂停状态
        kind = getattr(src, "kind", "")
        title = self._base_title
        for i, p in enumerate(self.mon.plots[:self.mon.n_eeg]):
            p.setTitle(self.mon.eeg_names[i])
        if kind == "sim":
            title += "  【模拟数据 · 非真机】"
        elif kind in ("text", "text-file"):
            # 文本格式不带 CRC/序号/时间戳, 单位也未换算: 必须写在标题栏,
            # 否则会被当成"14 通道全功能已跑通"
            title += "  【文本原始值 · 未换算 · 无 CRC/丢包校验】"
            for i, p in enumerate(self.mon.plots[:self.mon.n_eeg]):
                p.setTitle(f"CH{i+1}（原始值）")
        self.setWindowTitle(title)
        self.btn_conn.setText("■ 停止接收并断开")
        note = getattr(getattr(src, "_rx", None), "mode_note", "")
        if note:
            self._say("[MODE] " + note)

    def _sync_ui_to_source(self, src):
        """把界面下拉框对齐到实际在跑的链路，否则点了「断开」再「连接」会换错链路。"""
        kind = getattr(src, "kind", "")
        if kind == "real":
            proto = getattr(src, "proto", "udp")
            kind = "serial" if proto == "serial" else proto
        idx = self.cmb_src.findData(kind)
        if idx >= 0:
            self.cmb_src.setCurrentIndex(idx)
        frame_index = self.cmb_frame.findData(getattr(src, "protocol", self.protocol))
        if frame_index >= 0:
            self.cmb_frame.setCurrentIndex(frame_index)
        com = getattr(src, "com", None) or getattr(getattr(src, "_rx", None), "port", None)
        if com:
            self.cmb_com.setCurrentText(str(com))
        baud = getattr(src, "baud", None)
        if baud:
            self.cmb_baud.setCurrentText(str(int(baud)))
        target_ip = getattr(src, "target_ip", None)
        if target_ip:
            self.ed_udp_ip.setText(str(target_ip))
            self.ed_udp_port.setText(str(getattr(getattr(src, "_rx", None), "port", 5000)))

    def _drain_wifi_events(self):
        rx = getattr(self.source, "_rx", None)
        if hasattr(rx, "drain_events"):
            for line in rx.drain_events():
                self._say(line, not any(word in line for word in
                                        ("停流", "SEND FAIL", "WIFI FAIL", "RESET_PEER")))

    @staticmethod
    def _replay_details(st):
        fields = (("nack_sent", "NACK发送"), ("nack_send_fail", "NACK失败"),
                  ("nack_retries", "NACK重试"), ("nack_detected", "发现缺帧"),
                  ("nack_missing", "待补"), ("nack_recovered", "NACK补回"),
                  ("nack_giveup_frames", "NACK放弃帧"), ("nack_late", "NACK迟到"),
                  ("nack_dups", "重复帧"), ("nack_timeout", "无新帧时释放缓冲"))
        if not any(st.get(key) for key, _ in fields):
            return ""
        return " | ".join(f"{label} {st.get(key) or 0}" for key, label in fields)

    @staticmethod
    def _wifi_details(st):
        d = st.get("wifi_diag") or {}
        if "recover_reason" not in d:
            return ""
        text = (f"固件最近恢复原因 {d['recover_reason']}({d['recover_text']})"
                f" | 握手时发送失败 {d['send_fail']} | 最近发送结果 {d['send_result']}"
                f" | 握手时丢弃 {d['dropped']}")
        if "at_error" in d:
            text += (f" | AT错误 {d['at_error']} | 发送阶段 {d['send_phase']}"
                     f" | ESP接收溢出 {d['rx_overruns']} | UART错 {d['uart_errors']}"
                     f" | 解析错 {d['parse_errors']}")
        return text

    def _log_link_diag(self, st: dict, loss: str) -> None:
        """每 10 秒把链路计数按层拆开写到左侧日志，不占右下角两字段。

        有线(串口)和无线(UDP)同一个口径：右下角只给瞬时丢包率 + 电量。但
        「失败必须可见」，链路层、内核层、本机队列、CRC、下位机的计数必须在
        别处留痕，否则现场只看到 2.0% 却不知道该改 WiFi、固件还是上位机。

        只在非零时打印分层计数：每 10 秒一条已经够密，一串 0 会把真故障埋掉。
        """
        now = time.monotonic()
        if now - getattr(self, "_loss_log_t", 0.0) < 10.0:
            return
        self._loss_log_t = now

        def num(key: str) -> int:
            try:
                return int(st.get(key) or 0)
            except (TypeError, ValueError):
                return 0

        udp = str(st.get("link") or "").startswith("udp")
        parts = [
            loss,
            self.mon.cumulative_loss_text() if hasattr(self.mon, "cumulative_loss_text") else "累计丢包 --",
            self.mon.recent_loss_text() if hasattr(self.mon, "recent_loss_text") else "瞬时丢包 --",
            f"链路包 {num('packets')}",
            f"解出帧 {num('frames')}",
        ]
        if udp:
            # 这一层只有 UDP 有：内核接收缓冲 + 应用层队列。串口不刷这两个 0。
            parts += [f"内核缓冲 {num('rcvbuf') // 1024}KB",
                      f"本机队列溢出 {num('queue_dropped')}",
                      f"队列积压 {num('queued')}"]
        for key, fmt in (("queue_dropped", "本机队列溢出 {}"),
                         ("invalid_packets", "UDP无效包 {}"),
                         ("crc_bad", "CRC错 {}"),
                         ("hdr_bad", "帧头不符 {}"),
                         ("mcu_dropped", "下位机丢包 {}"),
                         ("fw_retry_ok", "固件重试成功 {}"),
                         ("fw_wait_start", "固件等待续传 {}"),
                         ("soft_resumes", "原端口恢复 {}"),
                         ("reconnects", "重连 {}")):
            if key == "queue_dropped" and udp:
                continue                     # 上面已打
            val = st.get(key)
            if val is None:
                continue
            try:
                val = int(val)
            except (TypeError, ValueError):
                continue
            # 下位机丢包 0 是有效读数（"固件没丢"），有字段就打印
            if key == "mcu_dropped" or val:
                parts.append(fmt.format(val))
        if udp:
            details = self._wifi_details(st)
            if details:
                parts.append(details)
            if num("replay_resyncs"):
                parts.append(f"重建补包窗口 {num('replay_resyncs')} 次"
                             f" | 跨窗口序号缺口 {num('replay_resync_gaps')} 帧")
            replay = self._replay_details(st)
            if replay:
                parts.append(replay)
            # 等待补包时深度可超过普通的 30 帧延迟。
            parts.append(f"扣帧最深 {num('nack_depth_max')}")
            parts.append(f"单拍最多 {int(getattr(self.mon, '_ui_max_batch', 0))} 帧")
        try:
            from device_frame import stream_stats
            ss = stream_stats(getattr(self.source, "_buf", None)) if getattr(
                self.source, "_buf", None) is not None else {}
            # 0 次重同步是正常状态，不打；发生漂移才写，避免每 10 秒一个 0
            resync = int(ss.get("resync_count", 0))
            if resync:
                parts.append(f"重同步 {resync}")
        except Exception:  # noqa: BLE001 - 诊断不许影响采集
            pass
        summary = " | ".join(parts)
        self._say("[LINK] " + summary, True)
        rx = getattr(self.source, "_rx", None)
        if hasattr(rx, "record_summary"):
            rx.record_summary(summary)

    def _refresh_link(self):
        """刷新链路行：区分「没有包」「有包但没帧」「有错误」三种情况。"""
        if self.source is None:
            if self._connection_worker or self._power_worker:
                return
            if self._power_error:
                self.lbl_link.setText(self._power_error)
                self._set_link_tone("err")
                return
            if self._idle_power:
                p = self._idle_power
                status = ("电池供电" if not p.usb else
                          "USB 已接入 · 允许充电" if p.enabled else "USB 已接入 · 充电已暂停")
                self.lbl_link.setText(f"{self.cmb_com.currentText().strip()} 待机\n{status}")
                self._set_link_tone("ok")
                return
            if self._link_error:
                return          # 打开失败的提示要留着, 不能被 500ms 定时刷新冲掉
            self.lbl_link.setText("链路: 未连接（选好类型和端口后点「连接并采集」）")
            self._set_link_tone("idle")
            return
        try:
            st = self.source.stats()
        except Exception as e:  # noqa: BLE001
            self.lbl_link.setText(f"链路: 统计不可用 ({e})")
            return

        self._sync_serial_device(st)
        self._drain_wifi_events()
        pkts = st.get("packets", 0)
        frames = st.get("frames", 0)
        fps = st.get("fps", 0.0)
        idle = st.get("idle_s")
        err = st.get("error")
        if self.runlog:
            issue = str(err or ("数据包停滞" if st.get("stall_s") else ""))
            if issue != self.runlog.link_error:
                self.runlog.link_error = issue
                self.runlog.write("链路异常" if issue else "链路告警解除", 原因=issue,
                                  阶段=st.get("phase"), 包数=pkts, 帧数=frames)
        link = st.get("link", "?")
        extra = ""
        if link == "tcp-client":
            extra = f" [{'已连接' if st.get('connected') else '未连接'} {st.get('peer','')}]"
        elif link == "udp-eeg":
            extra = (f" {st.get('peer', '')} ← 无线"
                     f" {st.get('local_ip', '?')}:{st.get('local_port', '?')}")
        elif link == "serial":
            extra = ""
        else:
            port = getattr(getattr(self.source, "_rx", None), "port", None)
            extra = f" @{port}" if port else ""

        base = (f"链路: {link}{extra} | 链路包 {pkts} 个 / {st.get('bytes', 0)} 字节 | "
                f"解出帧 {frames} | {fps:.1f} Hz")
        requested_optical = getattr(getattr(self.source, "_rx", None), "optical_mode", "")
        optical_status = str(st.get("optical_status_raw") or "").strip()
        if optical_status and optical_status != getattr(self, "_last_optical_status_log", ""):
            self._last_optical_status_log = optical_status
            self._say("[FNIRS STATUS] " + optical_status,
                      "active=0" not in optical_status)
        optical_anchor = str(st.get("optical_anchor_raw") or "").strip()
        if optical_anchor and optical_anchor != getattr(self, "_last_optical_anchor_log", ""):
            self._last_optical_anchor_log = optical_anchor
            self._say("[FNIRS SYNC] " + optical_anchor, True)
        optical_time = str(st.get("optical_time_raw") or "").strip()
        if optical_time and optical_time != getattr(self, "_last_optical_time_log", ""):
            self._last_optical_time_log = optical_time
            self._say("[FNIRS TIME] " + optical_time, True)
        optical_control = str(st.get("optical_control_raw") or "").strip()
        if optical_control and optical_control != getattr(self, "_last_optical_control_log", ""):
            self._last_optical_control_log = optical_control
            self._say("[FNIRS CONTROL] " + optical_control,
                      "fault_reason=0" in optical_control)
        for field, label in (("optical_rdy_raw", "FNIRS RDY"),
                             ("optical_bus_raw", "FNIRS BUS")):
            detail = str(st.get(field) or "").strip()
            cache = "_last_" + field + "_log"
            if detail and detail != getattr(self, cache, ""):
                setattr(self, cache, detail)
                self._say(f"[{label}] {detail}", True)
        if link == "serial" and frames:
            version = int(st.get("fnirs_version") or 0)
            base += (f" | 光学 {requested_optical or '未请求'} / 帧版本 {version:02d}"
                     f" / 新光学帧 {int(st.get('fnirs_new_frames') or 0)}")
            if st.get("fnirs_phase_unlocked"):
                base += " | ⚠ EEG/光学相位失锁"
        # 右下角链路行同步波形区状态栏的丢包口径，现场不用上下来回找。
        loss = self.mon.loss_text() if hasattr(self.mon, "loss_text") else "丢包率 --%"
        base += " | " + loss
        # S3 电量与下位机丢包。固件回包字段格式没有文档(清单 Q3 仍待确认)，
        # 解析不出时把原文打在链路行，现场不用另开串口工具就能确认格式。
        bat = st.get("battery_pct", -1.0)
        raw = str(st.get("battery_raw") or "").strip()
        if isinstance(bat, (int, float)) and 0 <= bat <= 100:
            bat_short = f"电量 {bat:.0f}%"
            base += " | " + bat_short
        else:
            bat_short = "电量 --%"
            base += f" | {bat_short} [{contract.battery_status_text(raw)}]"
        # 波形区状态栏同步同一份数据(含回包原文), 现场不必切到链路行也能诊断。
        if getattr(self.mon, "battery_pct", -1) != bat or \
                getattr(self.mon, "battery_raw", "") != raw:
            self.mon.set_battery(bat, raw)
        # 电量变化慢，现场会怀疑“写死 96%”。原始 BAT READ 回包变化时在左侧留痕，
        # 右下角仍然只显示两项；没有回包时不记，避免假日志。
        # soc=0%/1% 这类低值是合法取值，不能吞；但 4.0V 以上还报 0% 才是真矛盾，
        # 用 vbat 交叉校验后写 [BAT!]，现场一眼分清"电池真的空了"和"读数不对"。
        conflict = ""
        if raw and isinstance(bat, (int, float)):
            conflict = contract.battery_conflict_text(raw, bat)
        if raw and raw != getattr(self, "_last_bat_log_raw", ""):
            self._last_bat_log_raw = raw
            if "矛盾" in conflict:
                self._say(f"[BAT!] {raw[:180]} → {conflict}", False)
            else:
                self._say("[BAT] " + raw[:200], True)
        dropped = st.get("mcu_dropped")
        if dropped is not None:
            base += f" | 下位机丢包 {dropped}"
        missed_drdy = st.get("mcu_missed_drdy")
        if missed_drdy is not None:
            base += f" | EEG DRDY 漏读 {missed_drdy}"
        sraw = str(st.get("status_raw") or "").strip()
        if sraw:
            base += f" [状态回包: {sraw[:40]}]"
        qerr = st.get("query_error")
        if qerr:
            base += f" | ⚠{qerr}"
        # 丢包归因分两层: 本机队列溢出(可见、可修: 关导出/减 UI 卡顿) 与
        # seq 缺口(网络或下位机丢, 见波形区丢包率)。内核缓冲不足时应用层看不到丢包,
        # 所以把实际生效的 rcvbuf 也打出来, 现场能核对是否真的设上了。
        qdrop = int(st.get("queue_dropped") or 0)
        if qdrop:
            base += (f" | ⚠本机队列溢出 {qdrop} 包/"
                     f"{st.get('queue_dropped_bytes', 0)} 字节")
        rb = int(st.get("rcvbuf") or 0)
        if link in ("udp", "udp-eeg") and rb:
            base += f" | UDP缓冲 {rb // 1024}KB"
        if link == "udp-eeg":
            base += f" | 测试包 {st.get('tests', 0)}/10 | {st.get('phase', '')}"
            if st.get("invalid_packets"):
                base += f" | 无效 UDP 包 {st['invalid_packets']}"
            if st.get("port_unreachable"):
                base += f" | 端口不可达 {st['port_unreachable']}"
            if st.get("mcu_send_fail"):
                base += f" | MCU 发送失败 {st['mcu_send_fail']}"
        # 帧头通道数与配置不符 = 切帧边界本身就是错的, 这种帧即使偶过 CRC 也不能用;
        # 不显示出来的话, 现场只会看到"有波形但是在乱跳", 查不到根因。
        hdr_bad = int(st.get("hdr_bad") or 0)
        crc_bad = int(st.get("crc_bad") or 0)
        if hdr_bad:
            base += f" | ⚠帧头不符 {hdr_bad}"
        if crc_bad:
            base += f" | CRC错 {crc_bad}"
        if err:
            self.lbl_link.setText(base + f"\n⚠ {err}")
            self._set_link_tone("err")
        elif st.get("stall_s"):
            self.lbl_link.setText(base + f"\n⚠ 数据包中断 {st['stall_s']:.1f}s，{st.get('phase')}")
            self._set_link_tone("warn")
        elif (requested_optical and int(st.get("optical_fallbacks") or 0) and
              int(st.get("fnirs_version") or 0) == 1):
            seq = st.get("optical_fallback_seq")
            reason_match = re.search(r"\bfault_reason=(\d+)", optical_control)
            reason = (f"；EEG 同步故障码 {reason_match.group(1)}"
                      if reason_match else "")
            latest = (f"；{optical_status}{reason}" if optical_status else
                      "；正在读取停采后的 FNIRS STATUS")
            self.lbl_link.setText(
                base + f"\n⚠ 光学数据在 EEG 序号 {seq} 从 04 退到 01"
                f"，EEG 仍在发送{latest}")
            self._set_link_tone("warn")
        elif (requested_optical and frames >= 100 and
              int(st.get("fnirs_version") or 0) !=
              (4 if getattr(self.source, "protocol", "") == "fw04" and
               requested_optical in ("SEQ", "PAR") else
               2 if requested_optical in ("SEQ", "PAR") else 3)):
            self.lbl_link.setText(
                base + f"\n⚠ EEG 帧仍是版本 {int(st.get('fnirs_version') or 0):02d}；"
                f"请核对 {requested_optical} 光学状态与所选帧格式。" +
                (f"FNIRS STATUS: {optical_status}" if optical_status else
                 "正在等待 FNIRS STATUS 诊断回包"))
            self._set_link_tone("warn")
        elif (requested_optical and frames >= 1000 and
              int(st.get("fnirs_new_frames") or 0) == 0):
            self.lbl_link.setText(base + "\n⚠ 已收到 EEG，但没有新光学轮次；检查 FNIRS STATUS、LED 设置与光学板连接")
            self._set_link_tone("warn")
        elif requested_optical in ("SEQ3", "PAR3") and st.get("fnirs_phase_unlocked"):
            self.lbl_link.setText(
                base + "\n⚠ 三板七槽继续采集，但 EEG/光学相位超过 1 ms；"
                "此数据只供试验，尚不满足同步验收")
            self._set_link_tone("warn")
        elif hdr_bad:
            self.lbl_link.setText(base + "\n⚠ 帧头自报的通道数/版本/ratio 与上位机配置不一致 → "
                                        "固件布局和代码里的 FrameLayout 不是同一套, "
                                        "先跑 tools/hexdump_frames.py 确认真实帧长")
            self._set_link_tone("warn")
        elif link == "udp-eeg" and st.get("phase") != "接收 EEG":
            if st.get("tests", 0) < 10:
                tip = ("等待 ESP 的 10 个测试包：确认固件已切到 UDP、"
                       "串口出现 UDP READY，且电脑与 ESP 在同一网络")
            else:
                tip = "测试包已收齐，正在重发 START 等待 EEG；检查固件 EEG STATUS"
            if st.get("port_unreachable"):
                tip += "；目标端口不可达，请核对 ESP IP/端口"
            self.lbl_link.setText(base + "\n… " + tip)
            self._set_link_tone("info")
        elif idle is not None and idle > 3.0:
            # 串口一直开着、read 也不报错, 但板子已经不发了 —— 这时原实现显示绿字,
            # 现场看到的是"波形停在某个值不动", 会当成界面卡死或算法问题。
            tip = ("正在重新发送 HELLO 恢复 UDP 流" if link == "udp-eeg" else
                   "复位中 / 固件卡住 / 线只供电不传数据")
            self.lbl_link.setText(base + f"\n⚠ 已 {idle:.0f}s 没有新数据：{tip}")
            self._set_link_tone("warn")
        elif frames > 0:
            self.lbl_link.setText(base)
            self._set_link_tone("ok")
        elif pkts > 0:
            self.lbl_link.setText(base + "\n⚠ 收到字节但解不出帧 → 帧格式/CRC 与上位机不一致，"
                                        "请用 --raw-dump 抓包后跑 tools/hexdump_frames.py")
            self._set_link_tone("warn")
        else:
            if link == "serial":
                tip = ("… 等待数据：确认板子在发、COM 口选对、波特率与固件一致"
                       "（可跑 tools/preflight.py --all 自动试四个波特率）")
            elif link == "tcp-client":
                tip = "… 等待数据：模组未必在线（见上方连接状态），检查网段与模组 IP"
            else:
                tip = "… 等待数据：检查模组工作模式、PC 防火墙、端口号"
            self.lbl_link.setText(base + "\n" + tip)
            self._set_link_tone("info")

        # 有线和无线同一个口径：右下角只要两个真机数值——丢包率 + BAT READ 电量。
        # 串口那行原来把「链路包/解出帧/Hz/丢包率/电量/下位机丢包」十来项横着排，
        # 现场得一行行找才看得到丢包率，和无线不一致。
        # 2026-12-07 用户反馈"丢包率太高"：右下角已改为显示瞬时值（最近 500 帧），
        # 累计值保留在悬停信息中，无线有缺口时额外显示第二行。
        # 上面拼好的完整诊断不丢：移到悬停提示里，另有 [LINK] 日志每 10 秒留痕。
        if link in COMPACT_LINK_LINKS:
            instant = (self.mon.recent_loss_text()
                       if hasattr(self.mon, "recent_loss_text") else "瞬时丢包 --")
            cum = (self.mon.cumulative_loss_text()
                   if hasattr(self.mon, "cumulative_loss_text") else "累计丢包 --")
            # 第一行是完整诊断，后面可能跟着一行告警/等待提示；分开处理
            head, _, tail = (self.lbl_link.text() + "\n").partition("\n")
            tail = tail.strip()
            tip_text = (head
                        + f"\n{instant}（最近 500 帧的 seq 缺口率，反映当下链路）"
                        + f"\n{cum}（本次连接累计，含重连间的序号缺口）")
            replay = self._replay_details(st) if link == "udp-eeg" else ""
            if replay:
                tip_text += f"\n{replay}"
            if tail:
                tip_text += f"\n{tail}"
            if raw:
                tip_text += f"\nBAT原文: {raw[:200]}"
            qerr = str(st.get("query_error") or "").strip()
            last_q = str(st.get("last_query") or "").strip()
            if qerr:
                tip_text += f"\n⚠ 状态查询失败: {qerr}"
            elif last_q:
                tip_text += (f"\n最近状态查询: {last_q}"
                             "（自动在 BAT READ / EEG STATUS 间轮换，手动读电量强制 BAT READ）")
            if conflict:
                tip_text += f"\n⚠ 电量自洽性: {conflict}"
            tip_text += (f"\n波形刷新 {self.mon.display_rate():.1f} 次/秒"
                         f" | 待显示 {st.get('pending_batches', 0)} 批"
                         f" | 单次最多处理 {self.mon._ui_max_batch} 帧")
            if link == "udp-eeg":
                details = self._wifi_details(st)
                if details:
                    tip_text += "\n" + details
                if st.get("wifi_log_error"):
                    tail += f"\n⚠ 无线日志写入失败 {st['wifi_log_error']}"
            self.lbl_link.setToolTip(tip_text)
            # 告警/等待提示不能因为精简而消失：两字段放第一行，提示另起一行。
            # 正常采集时没有第二行，就只剩干净的两个数。
            # 短期窗口归零后仍能看到本次会话发生过的中断。
            if link == "udp-eeg" and getattr(self.mon, "_lost", 0):
                tail = (tail + "\n" + cum).strip()
            self.lbl_link.setText(f"{loss} | {bat_short}"
                                  + (f"\n{tail}" if tail else ""))
            if frames > 0 or link == "udp-eeg":
                self._log_link_diag(st, loss)

    def _tick_proxy(self):
        self.mon._tick()
        if self._auto_charge_enabled and getattr(self.source, "protocol", None) != "fw04":
            self._maybe_auto_charge_off()
        if self.cmb_fnirs.itemText(0) != self.mon.cmb_fnirs.itemText(0):
            for i in (0, 1):
                self.cmb_fnirs.setItemText(i, self.mon.cmb_fnirs.itemText(i))
        if hasattr(self, "_metric_btns"):
            self._sync_metric_buttons(self.mon.cmb_fnirs.currentIndex())
        # S2: 只要有CSV就保持导出可用 (修"导出按钮没反应": 内外两套记录按钮不同步)
        # 导出进行中不能被这段定时刷新重新启用，否则用户会连点第二个导出任务。
        try:
            if (getattr(self.mon, "_csv_path", None)
                    and not self.btn_export.isEnabled()
                    and not self._export_busy()):
                self.btn_export.setEnabled(True)
                self.btn_export.setText("导出EDF/SNIRF/XDF (S2)")
                self.lbl_store.setText(self.mon.lbl_store.text())
        except Exception:
            pass

    def _export_longtest(self):
        journal = self.runlog
        root = journal.path.parent if journal else root_dir()
        paths = sorted((p.parent for p in root.glob("*/events.jsonl")), reverse=True)
        if not paths:
            QtWidgets.QMessageBox.warning(self, "长测日志", "没有找到长测记录")
            return
        names = [p.name + ("（本次运行）" if journal and p == journal.path else "") for p in paths]
        choice, ok = QtWidgets.QInputDialog.getItem(self, "导出长测日志", "选择启动日期和时间", names, 0, False)
        if not ok:
            return
        path = paths[names.index(choice)]
        dest, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "保存长测日志", str(root / (path.name + ".zip")), "ZIP (*.zip)",
            options=QtWidgets.QFileDialog.DontUseNativeDialog)
        if not dest:
            return
        try:
            live = journal and path == journal.path
            if live:
                journal.snapshot("导出快照", self.mon)
            export_session(path, dest, live)
            self._say(f"[长测] 已导出 {dest}")
        except Exception as exc:
            self._say(f"[长测] 导出失败 {exc}", False)

    def _copy_all_log(self, target=None):
        """把完整日志放进剪贴板；不截断、不改写原文。"""
        widget = target if target is not None else self.log
        widget.selectAll()
        widget.copy()
        cur = widget.textCursor()
        cur.clearSelection()
        widget.setTextCursor(cur)
        self.statusBar().showMessage("日志已复制到剪贴板（完整原文）")

    def _open_log_dialog(self):
        """独立可缩放窗口：现场要逐字核对长回包时用。"""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("详细日志（可选中复制，可调整窗口大小）")
        dlg.resize(1000, 620)
        v = QtWidgets.QVBoxLayout(dlg)
        view = QtWidgets.QPlainTextEdit(dlg)
        view.setReadOnly(True)
        view.setLineWrapMode(QtWidgets.QPlainTextEdit.WidgetWidth)
        view.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse | QtCore.Qt.TextSelectableByKeyboard)
        view.setPlainText(self.log.toPlainText())
        v.addWidget(view)
        h = QtWidgets.QHBoxLayout()
        btn_copy = QtWidgets.QPushButton("复制全部")
        btn_copy.clicked.connect(lambda: self._copy_all_log(view))
        btn_close = QtWidgets.QPushButton("关闭")
        btn_close.clicked.connect(dlg.accept)
        h.addStretch(1); h.addWidget(btn_copy); h.addWidget(btn_close)
        v.addLayout(h)
        dlg.exec_()

    def _say(self, text, ok=True):
        """追加一行完整原文；保留原来的成功绿/失败红区分。"""
        text = str(text)
        if self.runlog:
            self.runlog.write("日志" if ok else "告警", 内容=text)
        cur = self.log.textCursor()
        cur.movePosition(QtGui.QTextCursor.End)
        fmt = QtGui.QTextCharFormat()
        fmt.setForeground(QtGui.QColor("#7ee787" if ok else "#ff8a8a"))
        cur.setCharFormat(fmt)
        if cur.position() > 0:
            cur.insertText("\n")
        cur.insertText(text)
        self.log.setTextCursor(cur)
        self.log.ensureCursorVisible()

    def _run(self, label, fn):
        try:
            ret = fn(); self._say(f"[PASS] {label}" + (f": {ret}" if ret else ""), True)
        except Exception as e:
            self._say(f"[FAIL] {label}: {e}", False)
        self.statusBar().showMessage(label)

    def _set_paused(self, on):
        """暂停开关的唯一入口，三处按钮一起同步。"""
        on = bool(on)
        self.mon.paused = on
        pairs = [(self.btn_pause, on), (self.btn_start, not on)]
        if hasattr(self.mon, "btn_pause"):
            pairs.append((self.mon.btn_pause, on))
        for b, want in pairs:
            b.blockSignals(True)
            b.setChecked(want)
            b.blockSignals(False)
        self.btn_start.setText("显示已暂停 · 继续" if on else "正在显示 · 暂停显示")

    def _on_win_slider(self, index):
        """右侧时间窗口滑块：档位与 Monitor14.WIN_CHOICES 同一份定义。"""
        if not (0 <= index < len(self.mon.WIN_CHOICES)):
            return
        self.lbl_win_val.setText(f"{self.mon.WIN_CHOICES[index]:g}s")
        self.mon._set_win(index)

    def _sync_window_choice(self, index):
        """内层时间窗变化时，右侧滑块与数值标签保持一致。"""
        if not (0 <= index < len(self.mon.WIN_CHOICES)):
            return
        self.lbl_win_val.setText(f"{self.mon.WIN_CHOICES[index]:g}s")
        if self.sld_win.value() != index:
            self.sld_win.blockSignals(True)
            self.sld_win.setValue(index)
            self.sld_win.blockSignals(False)

    def _on_metric_clicked(self, index):
        raw, metric = divmod(index, 2)
        mon = self.mon
        mon.btn_wave_view.setChecked(bool(raw))
        mon._set_fnirs_metric(metric)
        self._sync_metric_buttons(metric)
        if raw and mon._stack.currentWidget() is mon._grid_page and mon._page == 0:
            mon._show_page(1)
            mon._tick(repaint_only=True)

    def _sync_metric_buttons(self, index):
        """fNIRS 指标切换按钮与内层下拉框保持一致（含图谱切换后的文案）。"""
        if hasattr(self, "cmb_fnirs") and self.cmb_fnirs.currentIndex() != index:
            self.cmb_fnirs.blockSignals(True)
            self.cmb_fnirs.setCurrentIndex(index)
            self.cmb_fnirs.blockSignals(False)
        if not hasattr(self, "_metric_btns"):
            return
        index += 2 if self.mon.wave_view else 0
        for i, b in enumerate(self._metric_btns):
            if b.isChecked() != (i == index):
                b.blockSignals(True)
                b.setChecked(i == index)
                b.blockSignals(False)

    def _apply_record_state(self, state):
        """外层记录按钮镜像 mon 的三态，不自己判定状态。"""
        b = self.btn_record
        b.blockSignals(True)
        try:
            if state == REC_RUNNING:
                b.setText("● 记录中")
                b.setChecked(True)
                b.setToolTip("正在记录；再次点击 = 结束记录并保存 CSV")
                b.setStyleSheet(
                    "QPushButton{color:#ffffff;background:#c62828;"
                    "border:1px solid #ff9a9a;border-radius:10px;"
                    "padding:9px 14px;font-weight:700;}")
            elif state == REC_DONE:
                b.setText("✓ 已结束记录")
                b.setChecked(False)
                b.setToolTip("记录已结束并保存；可再次点击开始新记录")
                b.setStyleSheet(
                    "QPushButton{color:#ffffff;background:#2e7d32;"
                    "border:1px solid #4ade80;border-radius:10px;"
                    "padding:9px 14px;font-weight:700;}")
            else:
                b.setText("● 开始记录")
                b.setChecked(False)
                b.setToolTip("点击开始记录；开始到停止的整段时间都会写进文件")
                b.setStyleSheet("")
        finally:
            b.blockSignals(False)

    def _on_record(self, on):
        self.mon._toggle_record(on)
        self.lbl_store.setText(self.mon.lbl_store.text())
        # 记录状态变化不许把正在后台运行的导出按钮重新点亮。
        self._set_export_state(self._export_busy(), None)
        self._say(("开始记录" if on else "停止记录") + ": " + self.mon.lbl_store.text(), True)

    def _export_busy(self):
        return bool(self._export_pending or
                    (self._export_process is not None and
                     self._export_process.state() != QtCore.QProcess.NotRunning))

    def _set_export_state(self, busy, status=None):
        """导出按钮/状态栏只在这里改，避免定时刷新和记录按钮把它误点亮。"""
        self.btn_export.setEnabled((not busy) and bool(getattr(self.mon, "_csv_path", None)))
        text = "导出中…" if busy else "导出EDF/SNIRF/XDF (S2)"
        if self.btn_export.text() != text:
            self.btn_export.setText(text)
        tip = ("正在独立进程导出，完成后自动恢复" if busy
               else "从已记录CSV导出所选格式（独立进程，波形继续刷新）")
        if self.btn_export.toolTip() != tip:
            self.btn_export.setToolTip(tip)
        if status is not None:
            self.lbl_store.setText(status)

    def _start_export_worker(self, src, out_dir, only):
        import json
        import os
        import tempfile

        self._set_export_state(True, "导出中…")
        tmpdir = tempfile.mkdtemp(prefix="ev1_export_")
        spec_path = os.path.join(tmpdir, "spec.json")
        result_path = os.path.join(tmpdir, "result.json")
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump({
                "csv_path": str(src), "out_dir": str(out_dir),
                "only": list(only), "fs_eeg": float(self.mon.fs_eeg),
            }, f, ensure_ascii=False)
        program, args = _export_program_args(spec_path, result_path)

        proc = QtCore.QProcess(self)
        proc.finished.connect(
            lambda code, status, p=proc, r=result_path:
                self._on_export_finished(code, status, p, r))
        proc.errorOccurred.connect(self._on_export_process_error)
        self._export_process = proc
        self._export_pending = True
        self._export_tmpdir = tmpdir
        self._export_result_path = result_path
        proc.start(program, args)
        self._say("[INFO] S2 导出已在独立进程开始；波形继续刷新，完成后写入日志", True)

    def _on_export_process_error(self, error):
        # QThread 版本的 BUG：CPU/GIL 仍和 GUI 抢核。这里只要进程启动失败，
        # 立刻按失败收尾，不能让按钮永远停在"导出中…"。
        if error in (QtCore.QProcess.FailedToStart, QtCore.QProcess.Crashed):
            self._say(f"[WARN] S2 导出进程错误: {error}", False)
            self._on_export_finished(-1, error, self._export_process,
                                     self._export_result_path)

    @QtCore.pyqtSlot(str, bool)
    def _on_export_done(self, status, ok):
        # 这个槽在 GUI 线程更新 QWidget；子进程在另一个进程里写文件。
        self.mon.lbl_store.setText(status)
        self._set_export_state(False, status)
        self._say(("[PASS] " if ok else "[FAIL] ") + "S2 导出: " + status, ok)

    def _on_export_finished(self, exit_code, exit_status, proc=None, result_path=None):
        if not self._export_pending:
            return
        import json
        import os
        import shutil

        status = ""
        ok = False
        try:
            if result_path and os.path.exists(result_path):
                with open(result_path, "r", encoding="utf-8") as f:
                    payload = json.loads(f.read() or "{}")
                status = str(payload.get("status") or "")
                ok = bool(payload.get("ok")) and int(exit_code) == 0
            else:
                status = f"导出进程未返回结果(exit={exit_code}, status={exit_status})"
        except Exception as e:  # noqa: BLE001 - 结果坏掉也必须可见
            status = f"导出结果读取失败: {type(e).__name__}: {e}"
        if not status:
            status = "导出进程结束但无状态文本"

        self._on_export_done(status, ok)
        self._export_pending = False
        if proc is not None:
            proc.deleteLater()
        self._export_process = None
        tmpdir = self._export_tmpdir
        self._export_tmpdir = None
        self._export_result_path = None
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
        self._set_export_state(False, None)

    def _on_export(self):
        # S2: 导出格式+保存目录自选 (CSV为原始记录, EDF/SNIRF/XDF按需勾选)
        from pathlib import Path
        if self._export_busy():
            self._say("[FAIL] S2 导出: 上一次导出还在进行，请等它完成", False)
            return
        src = getattr(self.mon, "_csv_path", None)
        if src is None:
            # 允许直接选一个已存CSV来转格式
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择要导出的CSV", ".", "CSV (*.csv)")
            if not path:
                self._say("[FAIL] S2 导出: 请先记录, 或选一个已有CSV", False); return
            src = Path(path)
            self.mon._csv_path = src
            self.mon.btn_export.setEnabled(True)
        dlg = QtWidgets.QDialog(self); dlg.setWindowTitle("导出 (S2): 格式+保存目录")
        fl = QtWidgets.QVBoxLayout(dlg)
        fl.addWidget(QtWidgets.QLabel(f"源: {Path(src).name}"))
        cks = {}
        for fmt, tip in [("EDF", "EDFbrowser可读"), ("BDF", "24bit欧洲格式"),
                         ("SNIRF", "Homer3可读"), ("XDF", "pyxdf/MoBI可读")]:
            c = QtWidgets.QCheckBox(f"{fmt} ({tip})"); c.setChecked(True)
            cks[fmt] = c; fl.addWidget(c)
        row = QtWidgets.QHBoxLayout()
        le_dir = QtWidgets.QLineEdit(str(Path(src).resolve().parent))
        btn_dir = QtWidgets.QPushButton("选择保存目录…")
        btn_dir.clicked.connect(lambda: le_dir.setText(
            QtWidgets.QFileDialog.getExistingDirectory(self, "选择保存目录", le_dir.text()) or le_dir.text()))
        row.addWidget(le_dir); row.addWidget(btn_dir); fl.addLayout(row)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        fl.addWidget(bb)
        if dlg.exec_() != QtWidgets.QDialog.Accepted: return
        want = [k for k, c in cks.items() if c.isChecked()]
        if not want:
            self._say("[FAIL] S2 导出: 未勾选任何格式", False); return
        out_dir = Path(le_dir.text() or ".")
        # 不再在这里同步导出，也不在 GUI 线程 mkdir；两者都进独立子进程。
        try:
            self._start_export_worker(src, out_dir, want)
        except Exception as e:  # noqa: BLE001 - 启动进程失败也要可见
            self._set_export_state(False, f"导出启动失败: {e}")
            self._say(f"[FAIL] S2 导出启动失败: {type(e).__name__}: {e}", False)

    def _toggle_ch_all(self, k, v):
        """S1/E5: 外部开关同时控制主窗+所有已开64通道窗(同序号通道)."""
        self.mon._toggle_ch(k, v)
        for m in list(self._mons):
            try:
                if k < len(m.plots):
                    m._toggle_ch(k, v)
                    if k < len(getattr(m, "chk", [])):
                        cb = m.chk[k]
                        cb.blockSignals(True)
                        cb.setChecked(v)
                        cb.blockSignals(False)
            except Exception:
                pass
    def open_64(self):
        from monitor_14ch import Monitor14
        w = Monitor14(eeg_names=[f"EEG{i+1}" for i in range(64)])
        for k, cb in enumerate(self._chks):
            if k < len(w.plots):
                w._toggle_ch(k, cb.isChecked())
        w.resize(1400, 900); w.show(); self._wins.append(w); self._mons.append(w)
        try:
            w.destroyed.connect(lambda _=None, m=w: self._mons.remove(m) if m in self._mons else None)
        except Exception:
            pass
        return f"{len(w.plots)}图(外部开关联动)"
    def open_text_replay(self):
        """导入文本数据文件到主窗口波形区（离线，永不碰串口）。

        与 open_replay 的区别：那个只把 CSV 送进独立分析窗；这个直接替换
        当前数据源，于是主窗口的缩放/暂停/通道开关都能拿来测。真机链路若
        正在采集，先弹确认，避免误点把现场链路掐掉。
        """
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择文本回放文件", ".", "文本文件 (*.txt *.log *.dat);;所有文件 (*.*)")
        if not path:
            return "未选择文件"
        if self.source is not None and getattr(self.source, "kind", "") != "text-file":
            ans = QtWidgets.QMessageBox.question(
                self, "切换到离线回放",
                "导入文本回放会先断开当前链路（含真机串口/UDP）。确定继续？",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No)
            if ans != QtWidgets.QMessageBox.Yes:
                return "已取消"
        try:
            from source import make_source
            src = make_source("text-file", path=path)
            src.start()
        except (SystemExit, Exception) as e:  # noqa: BLE001 - 文件错误要给界面一句话
            self._say(f"[FAIL] 文本回放打开失败: {e}", False)
            return str(e)
        self._disconnect(silent=True)
        self.mon.extra_cols = False
        self._install_source(src)
        self._say(f"[OK] 已导入离线文本回放（不占串口）: {path}")
        return path

    def open_replay(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择已存CSV", ".", "*.csv")
        if not path: return "未选择文件"
        from replay_panel import open_replay_windows
        self._wins.append(open_replay_windows(path)); return path
    def open_old(self):
        import subprocess
        subprocess.Popen([sys.executable, "main.py", "--old"]); return "旧工具已另起进程"
    def check_quality(self):
        from quality import eeg_contact, fnirs_flags
        fs = float(contract.load_run_config().get("eeg_rate_hz") or 1000)
        a = eeg_contact(np.random.randn(contract.N_EEG, int(fs / 2)) * 20)
        b = fnirs_flags(np.full((contract.N_FNIRS, 50), 1000.0))
        assert set(a) == {"好"} and set(b) == {"正常"}, (a, b)
        # 判据函数自检：输入是程序造的波形，不是实测通道质量。
        return (f"判据函数自检通过 EEG好×{contract.N_EEG} "
                f"fNIRS正常×{contract.N_FNIRS}（输入为自造波形，非实测）")
    def open_map(self):
        """S4 通道映射图：位置取自甲方坐标表，质量列跟着当前采集走。"""
        from panels import FnirsMapPanel
        w = FnirsMapPanel(quality_fn=self.mon.fnirs_quality_grades)
        w.show(); self._wins.append(w)
        return "映射图已打开（坐标待甲方填写时只显示通道口径，不画假布局）"
    def read_battery(self):
        """请求一次 BAT READ。串口/WiFi 都通过接收源自带的状态查询入口。"""
        rx = getattr(self.source, "_rx", None)
        if rx is None:
            pct = getattr(self.mon, "battery_pct", -1.0)
            return (f"电量 {pct:.0f}%（离线源，未查下位机）" if pct >= 0
                    else "电量 --%（离线源，未查下位机）")
        if hasattr(rx, "request_battery"):
            ret = rx.request_battery()
        elif hasattr(rx, "_query_commands"):
            # 兼容旧 CustomReceiver：写串口只在接收线程做，UI 只改时间戳。
            rx._last_query_t = 0.0
            rx._force_battery = True
            rx.battery_raw = ""
            rx.battery_pct = -1.0
            ret = "已发 BAT READ，等待新回包（旧诊断已清除）"
        else:
            pct = getattr(self.mon, "battery_pct", -1.0)
            return (f"电量 {pct:.0f}%（离线源，未查下位机）" if pct >= 0
                    else "电量 --%（离线源，未查下位机）")
        # 只有在真正可查询时，接收器自己会清掉旧回包。这里不再无条件清：
        # UDP 没给控制串口时 request_battery 只返回“不能查”，
        # 旧读数被清掉会让现场误以为电量功能坏了。
        return ret

    def _sync_serial_device(self, stats):
        # Use the UART handshake ID, never the monitor's default ID.
        rx = getattr(self.source, "_rx", None)
        slot = getattr(rx, "device_id", None)
        idle = stats.get("idle_s")
        if not (stats.get("link") == "serial" and stats.get("running")
                and not stats.get("error") and idle is not None and idle < 3
                and type(slot) is int and 1 <= slot <= 8
                and self.mon._recv > 0 and self.mon._device_id == slot):
            slot = None
        previous = getattr(self, "_s7_serial_id", None)
        if previous != slot:
            if previous is not None:
                self.devs.disconnect(previous)
            if slot is not None:
                self.devs.connect(slot)
            self._s7_serial_id = slot
        if slot is not None:
            # Snapshot counters: feeding sparse UI samples would invent gaps.
            state = self.devs.discover(slot)
            state.last_seq = self.mon._seq_last
            state.recv = self.mon._recv
            state.lost = self.mon._lost

    def show_devices(self):
        self._sync_serial_device(self.source.stats() if self.source is not None else {})
        online = self.devs.online
        if not online:
            return "当前没有已接入设备；设备表未使用模拟 Device ID。"
        if getattr(self, "_s7_serial_id", None) is not None and len(online) == 1:
            d = online[0]
            return (f"Device ID={d.device_id} 串口在线 | 收帧 {d.recv} | "
                    f"丢包率 {d.loss_rate:.2%} | 包序号 {d.last_seq}")
        return self.devs.table()
    def lsl_loop(self):
        import threading
        from pylsl import resolve_streams, StreamInlet
        assert self.outlet.live, "本机无pylsl后端"
        flag = {"stop": False}
        def push():
            i = 0
            while not flag["stop"]:
                self.outlet.push_sleep_eeg([float(i)] * 4); i += 1; time.sleep(0.02)
        t = threading.Thread(target=push, daemon=True); t.start()
        try:
            time.sleep(0.5); got = None
            for s in resolve_streams(5.0):
                if "Aidsleep_SleepEEG_1" in s.name():
                    inlet = StreamInlet(s, max_buflen=5); inlet.open_stream(5.0)
                    time.sleep(1.0); got = inlet.pull_sample(timeout=8.0)
            assert got and got[0] is not None, "未收到采样"
            # 自环里推的是合成斜坡 0,1,2…，只是验证 LSL 通道能通，不是设备数据
            return f"收到{list(got[0])}（自环发送的是合成斜坡值，非设备数据）"
        finally: flag["stop"] = True
    def check_sync(self):
        from lsl_sync import check_device_alignment
        online = self.devs.online
        ok, gap = check_device_alignment(online)
        if not ok:
            raise RuntimeError(f"设备时钟偏移差 {gap:.2f} ms，超过 1 ms")
        return f"gap={gap:.2f}ms≤1ms（{len(online)}台在线设备的实测偏移）"
    def open_motion(self):
        from panels import MotionPanel
        w = MotionPanel(); w.show(); self._wins.append(w)
        self.mon.motion_panel = w; return "运动姿态已打开(统一时间轴联动)"
    def open_metrics(self):
        from panels import MetricsPanel
        w = MetricsPanel(); w.show(); self._wins.append(w)
        self.mon.metrics_panel = w; return "状态指标已打开(≥1Hz联动)"
    def check_metrics(self):
        from band_power import brain_relax_0_100, DEFAULT_SAMPLE_RATE
        v = float(brain_relax_0_100(
            np.sin(2 * np.pi * 10 * np.arange(1000) / DEFAULT_SAMPLE_RATE)))
        assert v > 90, v
        # 算法自检：10Hz 正弦是程序造的，不是被测者的脑电。
        return f"算法自检通过 脑放松={v:.1f}（输入为自造 10Hz 正弦，非实测）"

    def _charge_control_available(self) -> bool:
        """仅供旧版自动策略使用，04 帧采集期间始终禁用。"""
        if not getattr(self, "source", None) or getattr(self.source, "protocol", None) == "fw04":
            return False
        kind = getattr(self, "_link_kind", "")
        com = getattr(self, "_link_com", "")
        rx = getattr(self.source, "_rx", None)
        if kind == "serial" and hasattr(rx, "send_charge"):
            return True
        if kind in ("udp", "udp-eeg", "tcp-client") and com:
            return True
        return False

    def _confirm_pause(self):
        worker = self.sender()
        if worker is None:
            return
        try:
            if worker is not self._connection_worker or worker.isInterruptionRequested():
                return
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("设备充电互锁")
            box.setIcon(QtWidgets.QMessageBox.Question)
            box.setText(f"{worker.com} 已允许充电，采集前需要暂停充电。")
            box.setInformativeText("停止采集后可手动恢复充电。取消将保留当前设置。")
            yes = box.addButton("暂停充电并采集", QtWidgets.QMessageBox.AcceptRole)
            cancel = box.addButton("取消", QtWidgets.QMessageBox.RejectRole)
            box.setDefaultButton(cancel)
            box.exec_()
            worker.pause_approved = box.clickedButton() is yes
        finally:
            worker.pause_answer.set()

    def _power_target(self):
        if self.cmb_src.currentData() not in ("serial", "udp"):
            return None
        com = self.cmb_com.currentText().strip()
        try:
            baud = int(self.cmb_baud.currentText().strip() or self.baud_default)
        except ValueError:
            return None
        return (com, baud) if com and baud > 0 else None

    def _reset_power(self, *_):
        self._idle_power = None
        self._power_error = ""
        self._update_charge_button()

    def _update_charge_button(self):
        busy = self._power_worker is not None or self._connection_worker is not None
        idle = not busy and self.source is None and self._power_target() is not None
        self.btn_power.setEnabled(idle)
        p = self._idle_power
        self.btn_charge.setEnabled(bool(idle and p and p.usb and not self._power_error))
        if self.source is not None:
            active = getattr(self.source, "proto", getattr(self.source, "kind", ""))
            text = "采集中，充电已禁用" if active in ("serial", "udp") else "未连接"
            tip = "请先停止采集，暂停显示或停止记录不会解除互锁"
        elif busy:
            text, tip = "确认中…", "等待设备返回状态"
        elif self._power_error:
            text, tip = "电源状态异常", self._power_error
        elif not p or not idle:
            text, tip = "未连接", "选好控制串口后点击查询电源"
        elif not p.usb:
            text, tip = "未接入 USB", "电池供电时不更改充电设置"
        elif p.enabled:
            text, tip = "暂停充电", "USB 已接入，设备已允许充电"
        else:
            text, tip = "恢复充电", "USB 已接入，充电已暂停"
        self.btn_charge.setText(text)
        self.btn_charge.setToolTip(tip)
        # 未连接且没有待机电源信息时按钮只显示「未连接」，与设备状态条重复，
        # 此时隐藏；采集中/确认中/已读到电源状态/异常时才显示。

    def _start_power(self, before=None):
        target = self._power_target()
        if (not target or self.source is not None or self._connection_worker is not None
                or self._power_worker is not None):
            return
        self._power_worker = _PowerWorker(target, before, self)
        self._power_worker.finished.connect(self._power_finished)
        self.lbl_link.setText("正在确认设备待机和供电状态…")
        self._set_link_tone("idle")
        self._connection_controls(False)
        self._power_worker.start()

    def _power_finished(self):
        worker, self._power_worker = self._power_worker, None
        worker.deleteLater()
        if self.source is None and worker.target == self._power_target():
            self._link_error = None
            self._idle_power, self._power_error = worker.power, worker.error
            p = worker.power
            if worker.error:
                self._say(f"[电源] {worker.error}", False)
                self.statusBar().showMessage(worker.error, 12000)
            elif p:
                note = ("未接入 USB" if not p.usb else
                        "已允许充电" if p.enabled else "充电已暂停")
                self._say(f"[电源] {worker.target[0]} 已确认待机，{note}")
        self._connection_controls(True)
        self._refresh_link()

    def _on_charge(self):
        before = self._idle_power
        target = self._power_target()
        if not target or not before or not before.usb or not self.btn_charge.isEnabled():
            return
        action = "暂停充电" if before.enabled else "恢复充电"
        if QtWidgets.QMessageBox.question(
                self, action, f"确认对 {target[0]} 执行「{action}」？",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No) == QtWidgets.QMessageBox.Yes:
            if before is self._idle_power and target == self._power_target():
                self._start_power(before)

    def _send_charge_command(self, on: bool, tag: str = "CHARGE") -> bool:
        """旧版自动策略的命令出口。待机操作独立核对 STATUS 和 CONFIG POWER。"""
        if not self._charge_control_available():
            return False
        kind = getattr(self, "_link_kind", "")
        com = getattr(self, "_link_com", "")
        baud = getattr(self, "_link_baud", self.baud_default)
        try:
            if kind == "serial" and hasattr(getattr(self.source, "_rx", None), "send_charge"):
                ok, msg = self.source._rx.send_charge(on)
            elif kind in ("udp", "udp-eeg", "tcp-client") and com:
                from receivers import request_charge
                ok, msg = request_charge(com, baud, on)
            else:
                raise RuntimeError("当前链路没有可用的控制串口，充电命令未发送")
            self._say(f"[{tag}] " + msg, ok)
            if ok:
                # result=0 已应用：先按命令状态改按钮，不等 30s 后的 BAT READ。
                self._charge_override = on
                self._charge_override_raw = str(getattr(self.mon, "battery_raw", "") or "")
        except Exception as e:  # noqa: BLE001 - 串口异常类型不固定
            self._say(f"[{tag}!] {e}", False)
            ok = False
        self._update_charge_button()
        return bool(ok)


    def _maybe_auto_charge_on(self):
        """连接成功即默认充电。执行一次并留痕，失败也留痕，不静默。"""
        if not self._auto_charge_enabled or self._auto_charge_sent or self._auto_charge_stopped:
            return
        if not self._charge_control_available():
            return
        self._auto_charge_sent = True
        self._say("[CHARGE-AUTO] 连接成功，自动发 CHARGE ON；"
                  "按当前固件设计充电期间会触发 CHARGE LOCK、停止 EEG 发送。", True)
        ok = self._send_charge_command(True, tag="CHARGE-AUTO")
        if not ok:
            self._say("[CHARGE-AUTO!] 自动充电未应用；请检查控制串口后重新连接重试。", False)

    def _maybe_auto_charge_off(self):
        """电量达到阈值自动 CHARGE OFF；本次连接只停一次，不循环充。"""
        if (not self._auto_charge_enabled or self._auto_charge_stopped
                or not self._auto_charge_sent):
            return
        if not self._charge_control_available():
            return
        pct = getattr(self.mon, "battery_pct", -1.0)
        if not isinstance(pct, (int, float)) or pct < AUTO_CHARGE_OFF_PCT:
            return
        raw = str(getattr(self.mon, "battery_raw", "") or "")
        conflict = contract.battery_conflict_text(raw, pct)
        if "矛盾" in conflict:
            # 电量计自洽性存疑时不能贸然停充，留日志交给现场判断。
            if not getattr(self, "_auto_charge_conflict_logged", False):
                self._auto_charge_conflict_logged = True
                self._say(f"[CHARGE-AUTO!] soc={pct:.0f}% 但 {conflict}；未自动停止充电。", False)
            return
        self._auto_charge_stopped = True
        self._say(f"[CHARGE-AUTO] soc={pct:.0f}% ≥ {AUTO_CHARGE_OFF_PCT:.0f}%，"
                  "自动发 CHARGE OFF 解除充电禁传。", True)
        ok = self._send_charge_command(False, tag="CHARGE-AUTO")
        if not ok:
            self._say("[CHARGE-AUTO!] 自动停止充电未应用；请检查下位机或重新连接重试。", False)
            return
        # 停充后固件不会主动恢复 EEG UART 输出（README_UART_COMMANDS），必须补发。
        self._resume_eeg_uart(tag="EEG-RESUME")

    def _resume_eeg_uart(self, tag: str = "EEG-RESUME") -> bool:
        """解除充电禁传后补发 EEG 启动命令，恢复波形。失败必须可见。"""
        kind = getattr(self, "_link_kind", "")
        com = getattr(self, "_link_com", "")
        baud = getattr(self, "_link_baud", self.baud_default)
        try:
            rx = getattr(self.source, "_rx", None)
            if kind == "serial" and hasattr(rx, "resume_eeg_uart"):
                ok, msg = rx.resume_eeg_uart()
            elif kind in ("udp", "udp-eeg", "tcp-client") and com:
                from receivers import request_eeg_udp_mode
                quick = getattr(self.source, "quick_udp", False)
                request_eeg_udp_mode(com, baud, prefer_run=quick,
                                     eeg_input=self._input_choices() if quick else None,
                                     profile=getattr(self.source, "udp_profile", None))
                ok, msg = True, f"控制串口 {com} 已重启 UDP"
            else:
                raise RuntimeError("当前链路没有可用的控制串口，EEG 恢复命令未发送")
            self._say(f"[{tag if ok else tag + '!'}] " + msg, ok)
            return bool(ok)
        except Exception as e:  # noqa: BLE001 - 串口异常类型不固定
            self._say(f"[{tag}!] {e}", False)
            return False

    def send_command(self, frame: bytes, what: str = "下行命令") -> str:
        """下行命令的唯一出口：走**当前会话**这条链路。

        原实现有两处断链：`TestPanel()` 不传 send（按钮点了等于空转），
        `soft_mark()` 走 `tx.default_sender()`（固定 127.0.0.1:5000 → COM6），
        真机上要么没反应、要么发到不存在的目标。合同 F4/F5/F8 的工程测试、
        参数设置、软标记都得有一条能真正到达板子的通路。
        """
        if self.source is None:
            raise RuntimeError("未连接：没有可用的下行通路，命令未发送")
        from api import CommandSender, Ev1Error
        if getattr(self, "_cmd_src", None) is not self.source:
            self._cmd = CommandSender(self.source)
            self._cmd_src = self.source
        try:
            n = self._cmd.send(bytes(frame), what)
        except Ev1Error as e:
            self._say(f"[CMD!] {e}", False)
            raise
        self._say(f"[CMD] {what} {n}B → {self._cmd.route}", True)
        return f"{what} 已发送 {n}B（{self._cmd.route}）"

    def open_test(self):
        from test_panel import TestPanel

        if self.cmb_src.currentData() in ("serial", "text"):
            from test_panel import AdsEngineeringDialog

            if self.source is not None or self._connection_worker is not None or self._power_worker is not None:
                raise RuntimeError("请先结束记录并断开采集，再打开 F4 串口工程测试")
            com = self.cmb_com.currentText().strip()
            if not com:
                raise RuntimeError("请先选择设备的控制串口")
            baud = int(self.cmb_baud.currentText().strip() or self.baud_default)

            def report(message, ok):
                self._say(("[PASS]" if ok else "[FAIL]") + " F4 ADS1299\n" + message, ok)

            dialog = AdsEngineeringDialog(com, baud, report, self)
            dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            _apply_dark_window(dialog)
            dialog.open()
            return "已打开 ADS1299 串口工程测试"

        def _send(b):
            # 按钮回调里抛异常会被 Qt 吞掉（现场=点了没反应），所以这里自己兜住并留痕。
            try:
                self.send_command(b, "工程测试")
            except Exception as e:  # noqa: BLE001
                self._say(f"[FAIL] 工程测试命令: {e}", False)
                self.statusBar().showMessage(f"工程测试命令失败: {e}")

        w = QtWidgets.QWidget()
        w.setObjectName("dialogWindow")
        w.setWindowTitle("F4 工程测试 · 头带")
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(0)
        lay.addWidget(TestPanel(send=_send))
        w.setMinimumSize(520, 0)
        w.resize(560, 236)
        _apply_dark_window(w)
        w.show()
        self._wins.append(w); return "工程测试已打开（命令走当前链路）"
    def open_acquisition_config(self):
        import contract
        from parameter_panel import AcquisitionConfigDialog

        if self.source is not None or self._connection_worker is not None or self._power_worker is not None:
            raise RuntimeError("请先结束记录并断开采集")
        if self.cmb_src.currentData() != "serial" or contract.N_EEG != 4:
            raise RuntimeError("本窗口用于四路 EEG 样机的二进制串口模式")
        com = self.cmb_com.currentText().strip()
        if not com:
            raise RuntimeError("请先选择设备的控制串口")
        baud = int(self.cmb_baud.currentText().strip() or self.baud_default)

        def report(message, ok):
            self._say(("[PASS]" if ok else "[FAIL]") + " F5\n" + message, ok)

        dialog = AcquisitionConfigDialog(com, baud, report, self)
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        _apply_dark_window(dialog)
        dialog.open()
        return "已打开 F5 串口参数窗口"

    def soft_mark(self):
        from core_events import EV_SOFT
        from commands import soft_marker

        if self.source is None or self.mon._recv <= 0:
            raise RuntimeError("请先连接设备并收到采集帧")
        if self._pending_soft_mark and self._pending_soft_mark[0] is self.source:
            raise RuntimeError("上一条软标记仍在等待设备回传")
        device_id = int(self.mon._device_id)
        sent = self.send_command(soft_marker(device_id, EV_SOFT), f"软标记 Device ID={device_id}")
        self._pending_soft_mark = (self.source, device_id)
        self._soft_mark_timer.start(2000)
        return f"{sent}，等待设备回传"

    def _trigger_soft_mark(self):
        try:
            status = self.soft_mark()
        except Exception as e:
            status = f"F8 软标记: {e}"
            self._say(f"[WARN] {status}", False)
        else:
            self._say(f"[INFO] F8 {status}", True)
        self.statusBar().showMessage(status)

    def _on_soft_mark_timeout(self):
        pending = self._pending_soft_mark
        self._pending_soft_mark = None
        if pending and pending[0] is self.source:
            msg = f"F8 设备 {pending[1]} 在 2 秒内未回传软标记"
            self._say(f"[FAIL] {msg}", False)
            self.statusBar().showMessage(msg)

    def _on_device_event(self, device_id, event_type, event_ts):
        from core_events import EV_SOFT, EV_SYNC_IN, EV_EXT_TRIG, EV_SYNC_OUT, ev_label

        pending = self._pending_soft_mark
        if (event_type == EV_SOFT and pending and
                pending[0] is self.source and pending[1] == device_id):
            self._pending_soft_mark = None
            self._soft_mark_timer.stop()
            tag = "PASS"
        else:
            tag = "EVENT"
        self._say(f"[{tag}] 设备 {device_id} 回传 {ev_label(event_type)} "
                  f"event_type={event_type} event_ts={event_ts}", True)
        if event_type in (EV_SYNC_IN, EV_EXT_TRIG, EV_SYNC_OUT):
            self._last_sync_event = (self.source, device_id, ev_label(event_type), event_ts)
        if event_type in (EV_SOFT, EV_SYNC_IN, EV_EXT_TRIG, EV_SYNC_OUT):
            self.outlet.push_event(event_type)

    def sync_pulse(self):
        # EV1 2026-12-18: no external pins. Never manufacture a device event.
        last = getattr(self, "_last_sync_event", None)
        detail = "当前未连接" if self.source is None else "本会话暂无同步或外部触发事件"
        if self.source is not None and last and last[0] is self.source:
            detail = f"最近事件 Device ID={last[1]} {last[2]} event_ts={last[3]}"
        msg = f"F8 本版未引出 SYNC IN/OUT，未发送脉冲。{detail}"
        self._say("[INFO] " + msg, True)
        self.statusBar().showMessage(msg)

    def run_all(self):
        from verify_center import Worker
        self._worker = Worker(self)
        self._worker.line.connect(lambda t, ok: self._say(("PASS " if ok else "FAIL ") + t, ok))
        self._worker.start(); return "后台逐项验证中…"

    def closeEvent(self, event):
        if self._power_worker is not None and self._power_worker.isRunning():
            self._power_worker.wait()
        worker = self._connection_worker
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
            worker.pause_answer.set()
            worker.wait()
        if worker is not None:
            pending = getattr(worker, "result_source", None)
            if pending is not None and pending is not self.source:
                pending.stop()
        self._disconnect(silent=True)
        if self.mon._writer is not None:
            self.mon._toggle_record(False)
        super().closeEvent(event)


MainWindow = ClassicMainWindow


def main(source=None, extra_cols: bool = False, start_error=None, protocol=None,
         baud=None, auto_connect: bool = True, eeg_log=None):
    """source 为 None 时不产生任何数据；接上后按名字传参推给界面。

    start_error: 启动时链路打不开的原因。此时窗口照常打开、参数预填好，
                 让人在界面里改端口重试，而不是看到弹窗后程序消失。
    protocol: config/run.json 选的帧布局，界面"连接并采集"必须沿用，
              否则启动用 fw100、重连又变回 v1，现场 CRC 全错。
    auto_connect: True 表示启动时直接开始采集并接管已建好的 source；
                  False 表示只预填界面参数，等用户点「连接并采集」后再建链路。
                  main.py 传 False（--auto-connect/离线回放除外）；直接调用时
                  保留旧的自动连接行为。
    """
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLESHEET)
    try:
        journal = RunLog(root_dir(), "EV1-v04-POWER-longtest")
    except OSError as exc:
        journal = None
        QtWidgets.QMessageBox.warning(None, "长测日志不可用", f"日志创建失败，无法记录长测。{exc}")
    w = ClassicMainWindow(protocol=protocol, baud=baud, runlog=journal)
    if journal:
        w._say(f"[长测] 日志已开启 {journal.path}")
        w.mon.eegDisplayChanged.connect(lambda msg: journal.write("EEG配置", 内容=msg))
    w.mon.extra_cols = bool(extra_cols)
    if eeg_log is not None:
        w.mon.eegDisplayChanged.connect(eeg_log)
    if source is not None:
        w._sync_ui_to_source(source)     # 先把参数填进下拉框, 失败时也能一键重试
    if start_error:
        w._say(f"[FAIL] 链路启动失败: {start_error}", False)
        w.show_link_error(start_error)
    elif source is not None and auto_connect:
        try:
            source.start()          # 幂等: main() 里可能已经开过
        except Exception as e:      # noqa: BLE001 - 让窗口照开, 原因显示在链路栏
            w._say(f"[FAIL] 链路启动失败: {e}", False)
            w.show_link_error(str(e))
        else:
            w._install_source(source)
    elif source is not None:
        # 只预填参数、不启动也不接管 source；点击「连接并采集」后由界面
        # 自己的 _connect() 重新建链路，避免默认启动即连。
        w._say("已预填连接参数：点「连接并采集」后才开始采集与显示")
    else:
        w._say("未接入数据源：选好类型与端口后点「连接并采集」")
    w.showMaximized()
    code = app.exec_()
    if journal:
        journal.close()
    sys.exit(code)

if __name__ == "__main__":
    main()

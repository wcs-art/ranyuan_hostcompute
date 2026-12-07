"""S2 导出不冻结波形回归：必须用独立进程，不是 QThread。

证据等级：这里是 [E2 本机真跑] —— 真子进程、真文件写出；源数据自造。
不是 E3 真机验证；现场仍需在真机长记录上复核。
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _write_csv(path, n=30):
    """自造一段可导出的记录；仅用于验证导出进程和 UI 调度。"""
    sys.path.insert(0, str(REPO))
    from ev1_paths import install as _ev1_install
    _ev1_install()
    import contract
    from exporters import CsvWriter

    w = CsvWriter(path, header=contract.csv_header(optional=True))
    for i in range(n):
        t = i / 100.0
        fr = contract.Frame(
            device_id=1, seq=i, t_device_ms=int(t * 1000), t_host_s=t,
            t_abs_ms=1_763_000_000_000 + int(t * 1000),
            eeg_uv=[10.0 * math.sin(2 * math.pi * 10.0 * t + k)
                    for k in range(contract.N_EEG)],
            fnirs_raw=[[1000.0 + 10 * c + wl for wl in range(2)]
                       for c in range(contract.N_FNIRS)],
            fnirs_intensity=None,
            hbo=[0.1] * contract.N_FNIRS, hbr=[-0.05] * contract.N_FNIRS,
        )
        w.write_row(contract.frame_to_row(fr, optional=True))
    w.close()
    return path


def test_internal_export_process_writes_file(tmp_path):
    """[E2] main.py 的内部导出进程真写 EDF，并把结果 JSON 回传。"""
    csv_path = _write_csv(tmp_path / "async.csv")
    out_dir = tmp_path / "out"
    spec_path = tmp_path / "spec.json"
    result_path = tmp_path / "result.json"
    spec_path.write_text(json.dumps({
        "csv_path": str(csv_path), "out_dir": str(out_dir),
        "only": ["EDF"], "fs_eeg": 100.0,
    }, ensure_ascii=False), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(REPO / "main.py"),
         "--internal-export-worker", str(spec_path), str(result_path)],
        capture_output=True, text=True, timeout=60)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert "EDF[OK" in payload["status"]
    assert (out_dir / "async.edf").exists()


def test_export_button_delegates_to_process(monkeypatch, tmp_path):
    """[E1] 右下角导出按钮启动独立进程，不再同步调用 _export_all。"""
    from ev1_paths import install as _ev1_install
    _ev1_install()
    import main_window

    csv_path = _write_csv(tmp_path / "button.csv")

    class _Signal:
        def connect(self, _slot):
            pass

    class _Label:
        def __init__(self, text=""):
            self._text = text

        def text(self):
            return self._text

        def setText(self, text):
            self._text = text

    class _Button(_Label):
        def __init__(self, text=""):
            super().__init__(text)
            self._enabled = True
            self._tip = ""
            self.clicked = _Signal()

        def isEnabled(self):
            return self._enabled

        def setEnabled(self, enabled):
            self._enabled = bool(enabled)

        def toolTip(self):
            return self._tip

        def setToolTip(self, tip):
            self._tip = tip

    class _Check(_Button):
        def setChecked(self, checked):
            self._enabled = bool(checked)

        def isChecked(self):
            return self._enabled

    class _Layout:
        def __init__(self, *_args, **_kwargs):
            pass

        def addWidget(self, *_args, **_kwargs):
            pass

        def addLayout(self, *_args, **_kwargs):
            pass

    class _Dialog:
        Accepted = 1

        def __init__(self, _parent=None):
            pass

        def setWindowTitle(self, _text):
            pass

        def exec_(self):
            return self.Accepted

        def accept(self):
            pass

        def reject(self):
            pass

    class _ButtonBox:
        Ok = 1
        Cancel = 2

        def __init__(self, *_args, **_kwargs):
            self.accepted = _Signal()
            self.rejected = _Signal()

    class _Log:
        def __init__(self):
            self.lines = []

        def appendPlainText(self, text):
            self.lines.append(text)

        def toPlainText(self):
            return "\n".join(self.lines)

    class _MonStub:
        def __init__(self):
            self._csv_path = csv_path
            self.fs_eeg = 100.0
            self.lbl_store = _Label()

        def _export_all(self, *_args, **_kwargs):
            pytest.fail("导出按钮仍在 GUI 线程同步调用 _export_all")

    for name, fake in (
        ("QDialog", _Dialog), ("QLabel", _Label), ("QLineEdit", _Label),
        ("QPushButton", _Button), ("QCheckBox", _Check),
        ("QVBoxLayout", _Layout), ("QHBoxLayout", _Layout),
        ("QDialogButtonBox", _ButtonBox),
    ):
        monkeypatch.setattr(main_window.QtWidgets, name, fake)

    win = main_window.ClassicMainWindow.__new__(main_window.ClassicMainWindow)
    win.mon = _MonStub()
    win._export_process = None
    win._export_pending = False
    win._export_tmpdir = None
    win._export_result_path = None
    win.btn_export = _Button()
    win.lbl_store = _Label()
    win.log = _Log()

    calls = []

    def fake_start(src, out_dir, only):
        calls.append((src, out_dir, list(only)))
        main_window.ClassicMainWindow._set_export_state(win, True, "导出中…")

    win._start_export_worker = fake_start
    win._say = lambda text, ok=True: win.log.appendPlainText(text)

    main_window.ClassicMainWindow._on_export(win)

    assert len(calls) == 1
    assert calls[0][2] == ["EDF", "BDF", "SNIRF", "XDF"]
    assert win.btn_export.isEnabled() is False
    assert "导出中" in win.btn_export.text()
    assert "导出中" in win.lbl_store.text()

    # 子进程写回结果后，失败也必须让按钮恢复并写进日志。
    result_path = tmp_path / "result.json"
    result_path.write_text(
        json.dumps({"status": "EDF跳过(测试失败)", "ok": False}, ensure_ascii=False),
        encoding="utf-8")
    win._export_pending = True
    main_window.ClassicMainWindow._on_export_finished(
        win, 1, 0, None, str(result_path))
    assert win.btn_export.isEnabled() is True
    assert win.lbl_store.text() == "EDF跳过(测试失败)"
    assert "[FAIL] S2 导出" in win.log.toPlainText()

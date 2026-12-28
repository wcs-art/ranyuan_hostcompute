import json
import os
import sys
import time
import zipfile
import subprocess
from pathlib import Path
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from longtest_log import RunLog, export_session


def test_segments_and_recovery(tmp_path):
    j = RunLog(tmp_path, "test", diagnostics=False)
    j.begin()
    start = j.waiting
    for i in range(36001):
        j.batch(start+i)
    j.interrupt(start+36003)
    j.batch(start+36010)
    j.batch(start+36011)
    assert j.gaps == 1 and j.longest == 36000 and j.total == 36001
    j.close()
    export_session(j.path, tmp_path/"out.zip")
    with zipfile.ZipFile(tmp_path/"out.zip") as z:
        report = z.read("summary.txt").decode("utf-8-sig")
        assert "最长连续收帧 10:00:00" in report and "正常退出" in report
        assert "收帧恢复" in z.read("events.jsonl").decode()


def test_abrupt_exit(tmp_path):
    code = """
import os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from longtest_log import RunLog
j = RunLog(Path(sys.argv[2]), 'test')
j.begin()
j.batch(time.monotonic())
j.ui -= 12
time.sleep(1.4)
os._exit(7)
"""
    p = subprocess.run([sys.executable, "-B", "-c", code,
                        str(Path(__file__).resolve().parents[2]/"ev1"/"ui"), str(tmp_path)], timeout=15)
    assert p.returncode == 7
    path = next(tmp_path.glob("*/events.jsonl")).parent
    export_session(path, tmp_path/"out.zip")
    with zipfile.ZipFile(tmp_path/"out.zip") as z:
        assert "未见正常退出" in z.read("summary.txt").decode()
        assert "界面心跳超时" in z.read("events.jsonl").decode()
        assert b"UI timeout" in z.read("threads.log")


def test_ui_log_and_zip(tmp_path, monkeypatch):
    from main_window import ClassicMainWindow, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    j = RunLog(tmp_path, "test", diagnostics=False)
    w = ClassicMainWindow(runlog=j)
    try:
        j.begin()
        w.mon._count_runtime(time.monotonic())
        j.last_beat -= 11
        w._refresh_header()
        w._say("测试告警", False)
        monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", lambda *a: (a[3][0], True))
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path/"test.zip"), ""))
        w._export_longtest()
        with zipfile.ZipFile(tmp_path/"test.zip") as z:
            events = [json.loads(line)["事件"] for line in z.read("events.jsonl").splitlines()]
            assert {"心跳", "首批收帧", "告警", "导出快照"} <= set(events)
    finally:
        w.close()
        j.close()

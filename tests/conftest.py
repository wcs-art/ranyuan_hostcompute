"""B0 测试骨架 —— 路径与纪律.

纪律(见交接文档第五节铁律):
  AI 可以写测试代码, 但"期望值"那一栏必须由人填, 且来源不能是这份代码。
  本目录的期望值分两类, 注释里标清楚:
    [规格] = 来自需求文档 / 协议约定, 人填的
    [现状] = 记录当前实现的事实, 用于回归, 不代表"这样是对的"
  用实现算期望、再拿实现去比的同义反复测试, 一律删除。
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest

from ev1_paths import install as _ev1_install

_ev1_install()


@pytest.fixture(scope="session", autouse=True)
def _isolate_records_dir(tmp_path_factory):
    """把测试期间的录制输出钉到临时目录，绝不写进生产 records/。

    2026-12-11 事故：monitor_14ch 的录制目录是按 __file__ 算的绝对路径，
    测试里的 monkeypatch.chdir(tmp_path) 对它无效，于是单元测试推的假帧
    （eeg 恒 10.0、raw 恒 1000.0）落进了 ev1/records/，与真机录制同名混放。
    现在 monitor_14ch.records_dir() 支持 EV1_RECORDS_DIR 覆盖，这里统一设置。

    仍会真的落盘（不然"点录制能写出文件"这件事就没被测到），只是落在
    pytest 的临时目录里，会话结束由 pytest 自行清理。
    """
    d = tmp_path_factory.mktemp("ev1_records")
    old = os.environ.get("EV1_RECORDS_DIR")
    os.environ["EV1_RECORDS_DIR"] = str(d)
    yield d
    if old is None:
        os.environ.pop("EV1_RECORDS_DIR", None)
    else:
        os.environ["EV1_RECORDS_DIR"] = old

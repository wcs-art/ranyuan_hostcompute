# -*- coding: utf-8 -*-
"""R3 门禁：文档里的文件/行号/函数引用必须真实存在。

事故背书：现场调试手册曾让现场去查 device_frame._body_len()，该函数根本不存在。
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "tools" / "check_refs.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_refs", CHECKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_doc_refs_are_resolvable():
    r = subprocess.run(
        [sys.executable, str(CHECKER)],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    detail = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, "文档引用对不上（文件不存在 / 行号越界 / 函数不存在）:\n" + detail


def test_resolver_actually_rejects_bad_paths():
    """反向自检：解析器不能对什么都返回真。"""
    mod = _load()
    assert mod.resolve("ev1/device_frame.py") is not None
    assert mod.resolve("device_frame.py") is not None          # 只写文件名也能解析
    assert mod.resolve("no_such_module_xyz.py") is None
    assert mod.resolve("ev1/no_such_file.py") is None

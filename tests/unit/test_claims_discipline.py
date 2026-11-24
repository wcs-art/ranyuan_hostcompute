# -*- coding: utf-8 -*-
"""表述纪律门禁：文档里出现「已验证/全绿/链路通」这类断言，必须带 [E0]~[E3] 等级。

背景见 docs/表述纪律.md（P21/P22：一天内两次把自测当验证）。
这个用例的价值不在覆盖多少代码，而在**让越界当场变红**，不依赖人的自觉。
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "tools" / "check_claims.py"


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_claims", CHECKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_docs_have_no_unlabeled_claims():
    """全仓文档：有断言就必须有等级。违规即失败。"""
    assert CHECKER.is_file(), f"缺少检查器: {CHECKER}"
    r = subprocess.run(
        [sys.executable, str(CHECKER)],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    detail = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, "发现越界断言（缺证据等级或等级与用词不匹配）:\n" + detail


def test_checker_actually_catches_bad_sentences():
    """反向自检：检查器不能是残的（永远放行）。

    这很关键 —— 如果正则写坏了，上面那个用例会永远绿，等于没有门禁。
    """
    mod = _load_checker()
    judge = mod.judge_line

    # 必须报（都是真实踩过的写法）
    must_fail = [
        "上位机这一侧已经验证通。",                     # P22 原话
        "链路已经通了，没问题。",
        "串口→界面端到端实测：v1 89 帧。",
        "85 项测试全绿。",
        "已验证通过 [E1]",                               # 等级与用词不匹配
        "链路通了 [E2]",
    ]
    for s in must_fail:
        assert judge(s) is not None, f"检查器漏判: {s!r}"

    # 必须放行
    must_pass = [
        "本轮未验证，只有合同条款依据。",                 # 不是完成态断言
        "本机自测通过 [E1]，输入为自造字节。",
        "端到端自测 [E1]：v1 89 帧。",
        "验证中心（离线自检）",                          # 名词, 不是断言
        "第三方工具验证 EDF 可读（要求，未执行）",
        "[E3] 实测：capture/field.bin 头 32 B = AA 55 …，收到 3000 帧 CRC 全对。",
    ]
    for s in must_pass:
        assert judge(s) is None, f"检查器误判: {s!r} -> {judge(s)}"

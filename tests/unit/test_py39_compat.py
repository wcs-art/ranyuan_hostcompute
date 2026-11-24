# -*- coding: utf-8 -*-
"""Python 3.9.13 兼容性门禁：注解不得使用 PEP 604 联合写法（X | Y）。

背景（2026-11-20）：线上编译加密系统用 Python 3.9。仓库里曾有 66 处注解写成
``str | Path`` / ``int | None`` —— 这是 3.10 才支持的 PEP 604 语法，3.9 下靠
``from __future__ import annotations`` 把注解推迟成字符串才"擦边"能跑。
一旦加密系统剥离 future import 或对源码做 AST 变换，3.9 会当场 TypeError。

本用例的期望来自项目约定（适配 3.9.13），不是从实现反推：
  - 注解里不允许出现 BitOr 联合（用 typing.Optional / typing.Union 代替）
  - 位运算（如 Qt 的 Flag | Flag、numpy 数组的 a | b）不算违规 —— 只看注解位置
  - 字符串注解里的 |（如协议文档 AA56|dev|cmd）不算违规

这样"3.9 兼容"从一次性改造变成持续门禁，不靠人自觉。
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _annotation_nodes(tree):
    """收集所有类型注解节点：函数参数、返回值、变量注解。"""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if n.returns is not None:
                out.append(n.returns)
            a = n.args
            args = list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs)
            args += [x for x in (a.vararg, a.kwarg) if x]
            for arg in args:
                if arg.annotation is not None:
                    out.append(arg.annotation)
        elif isinstance(n, ast.AnnAssign) and n.annotation is not None:
            out.append(n.annotation)
    return out


def _toplevel_bitors(node, out):
    """只取最外层 BitOr，避免 str | Path | None 重复报三处。"""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        out.append(node)
        return
    for child in ast.iter_child_nodes(node):
        _toplevel_bitors(child, out)


def _source_files():
    files = [ROOT / "main.py", ROOT / "ev1_paths.py"]
    for sub in ("ev1", "tools", "tests"):
        files.extend(p for p in (ROOT / sub).rglob("*.py") if "__pycache__" not in p.parts)
    return [f for f in files if f.is_file()]


def test_no_pep604_union_in_annotations():
    """全部源码：类型注解里不得出现 X | Y 联合写法。"""
    violations = []
    for path in _source_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as e:
            # 3.9 解析不了就会在这里炸 —— 同样是兼容性失败
            violations.append(f"{path.relative_to(ROOT)}:{e.lineno} 3.9 无法解析: {e.msg}")
            continue
        for ann in _annotation_nodes(tree):
            hits = []
            _toplevel_bitors(ann, hits)
            for node in hits:
                violations.append(
                    f"{path.relative_to(ROOT)}:{node.lineno} "
                    f"注解用了 X | Y（PEP 604，3.10+），改用 Optional/Union"
                )
    assert not violations, "发现不兼容 Python 3.9 的注解写法:\n" + "\n".join(violations)

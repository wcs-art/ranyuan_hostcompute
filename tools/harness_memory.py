#!/usr/bin/env python3
"""EV1 上位机 · 版本绑定的 Harness 工作记忆（本地工作流）。

设计文件：docs/记忆工作流与版本绑定_20261215.md
记忆数据：.workbuddy/memory/（按现有 .gitignore 约定，不入 Git）

核心纪律：
  1. 工作区只服务一个版本/迭代线；manifest 显式绑定 Git SHA，发布时绑定 Release tag。
  2. context.md 由本工具生成；状态/进度通过 state/journal 命令写入。
  3. 发布工作区冻结只读；旧 journal 自动移入 archive/，不删除。
  4. 记忆是工作上下文，不是验收证据；证据等级仍按 docs/表述纪律.md。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
MEMORY_ROOT = ROOT / ".workbuddy" / "memory"
WORKSPACES_ROOT = MEMORY_ROOT / "workspaces"
ACTIVE_FILE = MEMORY_ROOT / "active.json"
REGISTRY_FILE = MEMORY_ROOT / "registry.json"
LINEAGE_FILE = MEMORY_ROOT / "LINEAGE.md"
PROJECT_MEMORY = MEMORY_ROOT / "PROJECT.md"

SCHEMA_MANIFEST = "ev1.harness.manifest.v1"
SCHEMA_STATE = "ev1.harness.state.v1"
SCHEMA_ACTIVE = "ev1.harness.active.v1"
SCHEMA_REGISTRY = "ev1.harness.registry.v1"
SCHEMA_JOURNAL = "ev1.harness.journal.v1"

CONTEXT_MAX_CHARS = 6000
JOURNAL_KEEP = 20
RECENT_JOURNALS_IN_CONTEXT = 5


class HarnessMemoryError(Exception):
    pass


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + str(os.getpid()))
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    tmp.replace(path)


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HarnessMemoryError(f"读取失败: {path} ({exc})") from None


def write_json(path: Path, data: Any) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HarnessMemoryError(f"文件不存在: {path}") from None
    except (OSError, json.JSONDecodeError) as exc:
        raise HarnessMemoryError(f"JSON 读取失败: {path} ({exc})") from None


def run_git(*args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(ROOT)] + list(args),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise HarnessMemoryError(
            "git " + " ".join(args) + " 失败" + (": " + detail if detail else "")
        )
    return proc.stdout.strip()


def git_is_ancestor(base: str, head: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", base, head],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode not in (0, 1):
        detail = (proc.stderr or proc.stdout or "").strip()
        raise HarnessMemoryError(f"git merge-base 失败: {detail}")
    return proc.returncode == 0


def git_info(include_untracked: bool = True) -> Dict[str, Any]:
    head = run_git("rev-parse", "HEAD")
    tree = run_git("rev-parse", "HEAD^{tree}")
    branch = run_git("rev-parse", "--abbrev-ref", "HEAD") or "HEAD"
    tags = [t for t in run_git("tag", "--points-at", "HEAD").splitlines() if t]
    status_args = ["status", "--porcelain"]
    if not include_untracked:
        status_args.append("--untracked-files=no")
    status_lines = [ln for ln in run_git(*status_args).splitlines() if ln.strip()]
    return {
        "head": head,
        "tree": tree,
        "branch": branch,
        "tags_at_head": tags,
        "dirty": bool(status_lines),
        "status_lines": status_lines,
    }


def sanitize_id(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-")
    return value or "unknown"


def github_slug() -> Optional[str]:
    for remote in ("github", "origin"):
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "remote", "get-url", remote],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            continue
        url = proc.stdout.strip()
        if "github.com" not in url:
            continue
        if url.startswith("git@github.com:"):
            tail = url.split("git@github.com:", 1)[1]
        elif "github.com/" in url:
            tail = url.split("github.com/", 1)[1]
        else:
            continue
        tail = tail.strip("/")
        if tail.endswith(".git"):
            tail = tail[:-4]
        if tail:
            return tail
    return None


def release_url(tag: str) -> Optional[str]:
    slug = github_slug()
    if not slug:
        return None
    from urllib.parse import quote

    return f"https://github.com/{slug}/releases/tag/{quote(tag, safe='')}"


def workspace_dir(workspace_id: str) -> Path:
    return WORKSPACES_ROOT / workspace_id


def load_manifest(ws: Path) -> Dict[str, Any]:
    manifest = read_json(ws / "manifest.json")
    if not isinstance(manifest, dict):
        raise HarnessMemoryError(f"manifest 格式非法: {ws / 'manifest.json'}")
    return manifest


def load_state(ws: Path) -> Dict[str, Any]:
    state = read_json(ws / "state.json")
    if not isinstance(state, dict):
        raise HarnessMemoryError(f"state 格式非法: {ws / 'state.json'}")
    return state


def current_state_template() -> Dict[str, Any]:
    return {
        "schema": SCHEMA_STATE,
        "goal": "",
        "phase": "",
        "active_item": "",
        "blockers": [],
        "open_questions": [],
        "next_steps": [],
        "evidence_refs": [],
        "last_journal": None,
        "last_head": None,
        "updated_at": None,
    }


STATE_COPY_KEYS = (
    "goal",
    "phase",
    "active_item",
    "blockers",
    "open_questions",
    "next_steps",
    "evidence_refs",
)


def write_active(workspace_id: str) -> None:
    write_json(
        ACTIVE_FILE,
        {
            "schema": SCHEMA_ACTIVE,
            "workspace_id": workspace_id,
            "updated_at": now_iso(),
        },
    )


def load_active() -> Tuple[Path, Dict[str, Any]]:
    if not ACTIVE_FILE.exists():
        raise HarnessMemoryError(
            "还没有活动记忆工作区。请先运行：python tools/harness_memory.py init"
        )
    active = read_json(ACTIVE_FILE)
    workspace_id = active.get("workspace_id")
    if not workspace_id:
        raise HarnessMemoryError(f"active.json 缺 workspace_id: {ACTIVE_FILE}")
    ws = workspace_dir(workspace_id)
    if not ws.is_dir():
        raise HarnessMemoryError(f"活动工作区目录不存在: {ws}")
    manifest = load_manifest(ws)
    if manifest.get("workspace_id") != workspace_id:
        raise HarnessMemoryError(
            f"active.json 指向 {workspace_id}，但 manifest 写的是 "
            f"{manifest.get('workspace_id')!r}"
        )
    return ws, manifest


def validate_binding(manifest: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """校验当前工作区是否仍绑定到当前 Git 版本。返回 (git info, warnings)。"""
    info = git_info(include_untracked=True)
    base = manifest.get("binding", {}).get("base_commit")
    if not base:
        raise HarnessMemoryError("manifest 缺 binding.base_commit")
    head = info["head"]
    if not git_is_ancestor(base, head):
        raise HarnessMemoryError(
            f"当前 HEAD {head[:10]} 不是工作区起点 {base[:10]} 的后代；"
            "版本已分叉，不能继续写这个工作区。"
        )
    warnings: List[str] = []
    if manifest.get("kind") == "release":
        release = manifest.get("release") or {}
        release_commit = release.get("commit")
        if not release_commit:
            raise HarnessMemoryError("release 工作区缺 release.commit")
        if head != release_commit:
            raise HarnessMemoryError(
                "当前 HEAD 不是该 Release 的提交；请切回发布 tag 或使用新的开发工作区。\n"
                f"  release workspace: {manifest.get('workspace_id')}\n"
                f"  release commit   : {release_commit}\n"
                f"  current HEAD     : {head}"
            )
        tag = release.get("tag")
        if tag:
            try:
                tag_commit = run_git("rev-parse", f"refs/tags/{tag}^{{commit}}")
            except HarnessMemoryError:
                raise HarnessMemoryError(
                    f"本地找不到 Release tag {tag!r}；请先 git fetch --tags，"
                    "或确认 tag 是否被删除。"
                ) from None
            if tag_commit != release_commit:
                raise HarnessMemoryError(
                    f"Release tag {tag!r} 已不再指向记录的提交：tag={tag_commit[:10]} "
                    f"manifest={release_commit[:10]}"
                )
    branch = manifest.get("binding", {}).get("branch")
    if branch and branch != info["branch"]:
        warnings.append(f"当前分支 {info['branch']} 与工作区起点分支 {branch} 不同")
    if info["dirty"]:
        warnings.append(
            "当前工作树有未提交改动（记忆文件按项目约定不入 Git）；"
            "发布前必须先提交代码并确认干净。"
        )
    return info, warnings


def ensure_writable(manifest: Dict[str, Any]) -> None:
    if manifest.get("status") != "active":
        raise HarnessMemoryError(
            f"工作区 {manifest.get('workspace_id')} 状态为 {manifest.get('status')}，"
            "已冻结，不能写入；请创建/切换到当前开发工作区。"
        )
    if manifest.get("kind") == "release":
        raise HarnessMemoryError("release 工作区只读，不能写入。")


def _clip(text: Any, limit: int) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + "…"


def _fmt_list(items: Any, limit: int = 220) -> str:
    if not items:
        return "（未设置）"
    if isinstance(items, str):
        items = [items]
    cleaned = [str(x).strip() for x in items if str(x).strip()]
    if not cleaned:
        return "（未设置）"
    return "；".join(_clip(x, limit) for x in cleaned)


def load_journals(ws: Path) -> List[Dict[str, Any]]:
    journal_dir = ws / "journal"
    if not journal_dir.is_dir():
        return []
    entries: List[Dict[str, Any]] = []
    for p in sorted(journal_dir.glob("*.json")):
        data = read_json(p)
        if not isinstance(data, dict):
            raise HarnessMemoryError(f"journal 格式非法: {p}")
        data["_path"] = str(p)
        entries.append(data)
    return entries


def render_context(ws: Path, manifest: Dict[str, Any], state: Dict[str, Any]) -> str:
    if not PROJECT_MEMORY.exists():
        raise HarnessMemoryError(
            f"缺少项目稳定记忆 {PROJECT_MEMORY}；请先创建它再生成上下文。"
        )
    stable = read_text(PROJECT_MEMORY).strip()
    max_chars = int(manifest.get("memory", {}).get("context_max_chars") or CONTEXT_MAX_CHARS)
    recent_limit = int(
        manifest.get("memory", {}).get("recent_journals_in_context")
        or RECENT_JOURNALS_IN_CONTEXT
    )

    release = manifest.get("release") or {}
    release_text = release.get("tag") or "无（未绑定 GitHub Release）"
    if release.get("url"):
        release_text += f" — {release['url']}"
    parent = manifest.get("parent_workspace") or "无"

    header = [
        "# EV1 Harness 工作区上下文",
        "",
        "> 由 `python tools/harness_memory.py` 生成，勿手改。"
        "这是工作上下文，不是验收证据；事实要回到原始文档/代码/实测。",
        "",
        "## 版本绑定",
        f"- 工作区: `{manifest.get('workspace_id')}`（{manifest.get('kind')} / {manifest.get('status')}）",
        f"- 分支: `{manifest.get('binding', {}).get('branch')}`；起点提交: "
        f"`{manifest.get('binding', {}).get('base_commit')}`",
        f"- 发布绑定: {release_text}",
        f"- 父工作区: `{parent}`",
        "",
        "## 项目稳定记忆",
        stable,
        "",
        "## 当前状态",
        f"- 目标: {state.get('goal') or '（未设置）'}",
        f"- 阶段: {state.get('phase') or '（未设置）'}",
        f"- 当前任务: {state.get('active_item') or '（未设置）'}",
        f"- 阻塞: {_fmt_list(state.get('blockers'))}",
        f"- 待确认: {_fmt_list(state.get('open_questions'))}",
        f"- 下一动作: {_fmt_list(state.get('next_steps'))}",
        f"- 证据引用: {_fmt_list(state.get('evidence_refs'))}",
        "",
    ]

    base = "\n".join(header)

    journals = load_journals(ws)
    pieces: List[str] = []
    for data in reversed(journals[-recent_limit:]):
        pieces.append(
            "- {created} [{status}] {task} — {summary}（证据: {evidence}）".format(
                created=_clip(data.get("created_at"), 19),
                status=data.get("status", "?"),
                task=_clip(data.get("task"), 80),
                summary=_clip(data.get("summary"), 240),
                evidence=_clip(_fmt_list(data.get("evidence"), 80), 160),
            )
        )

    footer = "\n---\n完整记录在 `journal/`，更早的记录在 `archive/journal/`；结论与证据仍以 `docs/结论台账.md` 等原始材料为准。\n"
    total_entries = len(journals)
    chosen: List[str] = []
    omitted = 0

    def assemble(items: List[str], n_omitted: int) -> str:
        lines = [base]
        lines.append("## 最近会话（新→旧）")
        if items:
            lines.extend(items)
        else:
            lines.append("（尚无会话记录）")
        if n_omitted:
            lines.append(f"（另有 {n_omitted} 条活跃 journal 未注入本摘要，直接检索 journal/）")
        lines.append(footer.rstrip("\n"))
        return "\n".join(lines)

    # 优先保留新记录；如果超过预算，宁可少注入旧摘要，不截断当前状态。
    test = assemble(pieces, 0)
    if len(test) <= max_chars:
        chosen = pieces
        omitted = total_entries - len(pieces)
        result = assemble(chosen, omitted)
    else:
        chosen = list(pieces)
        while chosen:
            chosen.pop()  # 丢弃最旧的已选摘要
            omitted = total_entries - len(chosen)
            result = assemble(chosen, omitted)
            if len(result) <= max_chars:
                break
        else:
            if len(assemble([], total_entries)) > max_chars:
                raise HarnessMemoryError(
                    f"context 核心内容已超过预算 {max_chars} 字符；"
                    "请压缩 PROJECT.md 或 state，再 refresh。"
                )
            result = assemble([], total_entries)
    if len(result) > max_chars:
        raise HarnessMemoryError(
            f"context 超过预算：{len(result)} > {max_chars} 字符；"
            "请压缩 PROJECT.md/state。"
        )
    return result


def write_context(ws: Path, manifest: Dict[str, Any], state: Dict[str, Any]) -> None:
    text = render_context(ws, manifest, state)
    write_text(ws / "context.md", text)


def _release_tag_of(manifest: Dict[str, Any]) -> Optional[str]:
    return (manifest.get("release") or {}).get("tag")


def _workspace_summary(manifest: Dict[str, Any]) -> Dict[str, Any]:
    binding = manifest.get("binding", {})
    release = manifest.get("release") or {}
    return {
        "workspace_id": manifest.get("workspace_id"),
        "kind": manifest.get("kind"),
        "status": manifest.get("status"),
        "branch": binding.get("branch"),
        "base_commit": binding.get("base_commit"),
        "base_commit_short": binding.get("base_commit_short"),
        "release_tag": release.get("tag"),
        "release_commit": release.get("commit"),
        "release_url": release.get("url"),
        "parent_workspace": manifest.get("parent_workspace"),
        "created_at": manifest.get("created_at"),
        "path": str(workspace_dir(str(manifest.get("workspace_id"))).relative_to(ROOT)).replace("\\", "/"),
    }


def scan_workspaces() -> List[Dict[str, Any]]:
    if not WORKSPACES_ROOT.is_dir():
        return []
    manifests: List[Dict[str, Any]] = []
    for child in sorted(WORKSPACES_ROOT.iterdir()):
        manifest_path = child / "manifest.json"
        if manifest_path.is_file():
            manifests.append(load_manifest(child))
    manifests.sort(
        key=lambda m: (str(m.get("created_at") or ""), str(m.get("workspace_id")))
    )
    return manifests


def rebuild_index() -> None:
    manifests = scan_workspaces()
    active_id = None
    if ACTIVE_FILE.exists():
        try:
            active_id = read_json(ACTIVE_FILE).get("workspace_id")
        except Exception:
            active_id = None
    summaries = [_workspace_summary(m) for m in manifests]
    write_json(
        REGISTRY_FILE,
        {
            "schema": SCHEMA_REGISTRY,
            "generated_at": now_iso(),
            "active_workspace": active_id,
            "workspaces": summaries,
        },
    )
    lines = [
        "# EV1 Harness 记忆版本谱系",
        "",
        "> 由 `python tools/harness_memory.py` 自动生成；记忆文件按项目约定不入 Git。",
        "",
        "| 工作区 | 类型 | 状态 | 分支 | 起点提交 | Release | 父工作区 | 创建时间 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        tag = s.get("release_tag") or ""
        if tag and s.get("release_url"):
            tag = f"[{tag}]({s['release_url']})"
        lines.append(
            "| `{id}` | {kind} | {status} | {branch} | `{base}` | {tag} | {parent} | {created} |".format(
                id=s.get("workspace_id"),
                kind=s.get("kind"),
                status=s.get("status"),
                branch=s.get("branch"),
                base=(s.get("base_commit") or "")[:10],
                tag=tag or "—",
                parent=s.get("parent_workspace") or "—",
                created=s.get("created_at") or "",
            )
        )
    write_text(LINEAGE_FILE, "\n".join(lines) + "\n")


def unique_workspace_id(base: str) -> str:
    base = sanitize_id(base)
    candidate = base
    n = 2
    while workspace_dir(candidate).exists():
        candidate = f"{base}-{n}"
        n += 1
    return candidate


def _create_workspace(
    *,
    workspace_id: str,
    kind: str,
    status: str,
    parent_id: Optional[str],
    info: Dict[str, Any],
    allow_dirty: bool,
    inherited_state: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Dict[str, Any]]:
    ws = workspace_dir(workspace_id)
    if ws.exists():
        raise HarnessMemoryError(f"工作区已存在: {workspace_id}")
    if info["dirty"] and not allow_dirty:
        raise HarnessMemoryError(
            "当前工作树不干净；先提交/清理，或显式传 --allow-dirty 记录 dirty_at_init。\n"
            + "\n".join("  " + ln for ln in info["status_lines"][:8])
        )
    if not PROJECT_MEMORY.exists():
        raise HarnessMemoryError(f"缺少项目稳定记忆: {PROJECT_MEMORY}")

    manifest = {
        "schema": SCHEMA_MANIFEST,
        "workspace_id": workspace_id,
        "project": ROOT.name,
        "kind": kind,
        "status": status,
        "binding": {
            "branch": info["branch"],
            "base_commit": info["head"],
            "base_commit_short": info["head"][:7],
            "tree": info["tree"],
            "tags_at_head": info["tags_at_head"],
            "dirty_at_init": info["dirty"],
            "github_repo": github_slug(),
        },
        "release": None,
        "parent_workspace": parent_id,
        "created_at": now_iso(),
        "created_by": os.environ.get("USERNAME") or os.environ.get("USER") or "",
        "memory": {
            "schema_version": 1,
            "context_max_chars": CONTEXT_MAX_CHARS,
            "journal_keep": JOURNAL_KEEP,
            "recent_journals_in_context": RECENT_JOURNALS_IN_CONTEXT,
        },
    }
    state = current_state_template()
    state["updated_at"] = now_iso()
    state["last_head"] = info["head"]
    if inherited_state:
        for key in STATE_COPY_KEYS:
            if key in inherited_state:
                state[key] = inherited_state[key]

    (ws / "journal").mkdir(parents=True, exist_ok=True)
    (ws / "archive" / "journal").mkdir(parents=True, exist_ok=True)
    write_json(ws / "manifest.json", manifest)
    write_json(ws / "state.json", state)
    write_context(ws, manifest, state)
    return ws, manifest


def compact_workspace(ws: Path, manifest: Dict[str, Any], keep: int) -> int:
    if keep < 1:
        raise HarnessMemoryError("journal_keep 必须 >= 1")
    journal_dir = ws / "journal"
    archive_dir = ws / "archive" / "journal"
    files = sorted(journal_dir.glob("*.json"))
    if len(files) <= keep:
        return 0
    archive_dir.mkdir(parents=True, exist_ok=True)
    moved = 0
    for p in files[: len(files) - keep]:
        target = archive_dir / p.name
        if target.exists():
            target = archive_dir / (p.stem + "-dup" + p.suffix)
        shutil.move(str(p), str(target))
        moved += 1
    return moved


def refresh_context(ws: Path, manifest: Dict[str, Any]) -> None:
    state = load_state(ws)
    write_context(ws, manifest, state)


def _write_release_context(ws: Path, manifest: Dict[str, Any]) -> None:
    state = load_state(ws)
    write_context(ws, manifest, state)


def _ensure_no_active_workspace() -> None:
    if ACTIVE_FILE.exists():
        active = read_json(ACTIVE_FILE).get("workspace_id")
        raise HarnessMemoryError(
            f"已有活动工作区 {active}。"
            "版本发布请用 `release TAG`；不要在已有工作区时重新 init。"
        )


def cmd_init(args: argparse.Namespace) -> int:
    info = git_info(include_untracked=True)
    _ensure_no_active_workspace()
    base_id = sanitize_id(info["branch"] + "-" + info["head"][:7])
    workspace_id = unique_workspace_id(base_id)
    ws, manifest = _create_workspace(
        workspace_id=workspace_id,
        kind="development",
        status="active",
        parent_id=None,
        info=info,
        allow_dirty=args.allow_dirty,
        inherited_state=None,
    )
    write_active(workspace_id)
    rebuild_index()
    print(f"已创建工作区: {workspace_id}")
    print(f"绑定起点: {info['branch']} @ {info['head'][:10]}"
          + ("（dirty_at_init）" if info["dirty"] else ""))
    print(f"上下文: {ws / 'context.md'}")
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    tag = str(args.tag).strip()
    if not tag:
        raise HarnessMemoryError("Release tag 不能为空")
    ws, manifest = load_active()
    ensure_writable(manifest)
    info = git_info(include_untracked=False)
    if manifest.get("kind") != "development":
        raise HarnessMemoryError("只有 development 工作区可以发布")
    if info["dirty"]:
        raise HarnessMemoryError(
            "发布前代码必须提交干净（仅忽略文件/未跟踪文件不计）。\n"
            + "\n".join("  " + ln for ln in info["status_lines"][:8])
        )
    # 活动工作区必须仍然覆盖当前 HEAD
    validate_binding(manifest)
    try:
        tag_commit = run_git("rev-parse", f"refs/tags/{tag}^{{commit}}")
    except HarnessMemoryError:
        raise HarnessMemoryError(
            f"本地不存在 tag {tag!r}。请先创建/抓取 tag，再执行 release。"
        ) from None
    if tag_commit != info["head"]:
        raise HarnessMemoryError(
            f"tag {tag!r} 指向 {tag_commit[:10]}，当前 HEAD 是 {info['head'][:10]}；"
            "Tag 必须在当前 HEAD。"
        )
    existing = [
        m for m in scan_workspaces()
        if (m.get("release") or {}).get("tag") == tag
    ]
    if existing:
        raise HarnessMemoryError(
            f"Release tag {tag!r} 已绑定工作区 {existing[0].get('workspace_id')}"
        )

    old_id = manifest["workspace_id"]
    release_id = "release-" + sanitize_id(tag)
    if workspace_dir(release_id).exists():
        raise HarnessMemoryError(f"发布工作区目录已存在: {release_id}")

    # 发布前前先把后续开发工作区要继承的 state 读出来
    old_state = load_state(ws)

    # 1) 把开发工作区提升成冻结的 release 工作区（重命名以获得显式路径）
    ws.rename(workspace_dir(release_id))
    ws = workspace_dir(release_id)
    manifest["workspace_id"] = release_id
    manifest["kind"] = "release"
    manifest["status"] = "frozen"
    manifest["release"] = {
        "tag": tag,
        "commit": info["head"],
        "url": release_url(tag),
        "bound_at": now_iso(),
    }
    manifest["renamed_from"] = old_id
    write_json(ws / "manifest.json", manifest)
    _write_release_context(ws, manifest)

    # 2) 从 release 提交开始建立下一开发工作区，继承未完成状态
    next_id = unique_workspace_id(sanitize_id(info["branch"] + "-" + info["head"][:7]))
    next_ws, next_manifest = _create_workspace(
        workspace_id=next_id,
        kind="development",
        status="active",
        parent_id=release_id,
        info=info,
        allow_dirty=True,
        inherited_state=old_state,
    )
    write_active(next_id)
    rebuild_index()
    print(f"Release 工作区: {release_id}（frozen；绑定 tag {tag}）")
    print(f"下一开发工作区: {next_id}（继承未完成状态；起点 {info['head'][:10]}）")
    return 0


def cmd_enter(args: argparse.Namespace) -> int:
    ws, manifest = load_active()
    info, warnings = validate_binding(manifest)
    for w in warnings:
        print("[memory 警告] " + w, file=sys.stderr)
    print(
        f"[memory] workspace={manifest.get('workspace_id')} "
        f"kind={manifest.get('kind')} status={manifest.get('status')} "
        f"HEAD={info['head'][:10]} branch={info['branch']}"
    )
    context_path = ws / "context.md"
    print(read_text(context_path))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    ws, manifest = load_active()
    info, warnings = validate_binding(manifest)
    for w in warnings:
        print("[memory 警告] " + w, file=sys.stderr)
    context_path = ws / "context.md"
    if not context_path.exists():
        raise HarnessMemoryError(f"缺少 context.md: {context_path}")
    max_chars = int(manifest.get("memory", {}).get("context_max_chars") or CONTEXT_MAX_CHARS)
    context_len = len(read_text(context_path))
    if context_len > max_chars:
        raise HarnessMemoryError(
            f"context.md {context_len} 字符超过预算 {max_chars}；请压缩并 refresh。"
        )
    if args.json:
        print(json.dumps({
            "ok": True,
            "workspace": manifest.get("workspace_id"),
            "kind": manifest.get("kind"),
            "status": manifest.get("status"),
            "head": info["head"],
            "branch": info["branch"],
            "warnings": warnings,
            "context_chars": context_len,
        }, ensure_ascii=False, indent=2))
    else:
        print(
            f"OK: workspace={manifest.get('workspace_id')} "
            f"kind={manifest.get('kind')} status={manifest.get('status')} "
            f"HEAD={info['head'][:10]} context={context_len}/{max_chars} chars"
        )
    return 0


def _list_arg(values: Optional[List[str]]) -> List[str]:
    if values is None:
        return []
    return [str(v).strip() for v in values if str(v).strip()]


def cmd_state(args: argparse.Namespace) -> int:
    ws, manifest = load_active()
    ensure_writable(manifest)
    state = load_state(ws)
    changed = False
    for key in ("goal", "phase", "active_item"):
        value = getattr(args, key)
        if value is not None:
            state[key] = value
            changed = True
    list_specs = (
        ("next_steps", "next_steps", "clear_next_steps", "next_steps"),
        ("blockers", "blockers", "clear_blockers", "blockers"),
        ("open_questions", "open_questions", "clear_open_questions", "open_questions"),
        ("evidence_refs", "evidence_refs", "clear_evidence_refs", "evidence_refs"),
    )
    for key, attr, clear_attr, label in list_specs:
        values = getattr(args, attr)
        clear = getattr(args, clear_attr)
        if clear and values:
            raise HarnessMemoryError(f"--{attr.replace('_', '-')} 不能和 --{clear_attr.replace('_', '-')} 同时使用")
        if clear:
            state[key] = []
            changed = True
        elif values is not None:
            state[key] = [v.strip() for v in values if v.strip()]
            changed = True
    if not changed:
        raise HarnessMemoryError("没有提供任何要修改的 state 字段")
    info = git_info(include_untracked=True)
    state["updated_at"] = now_iso()
    state["last_head"] = info["head"]
    write_json(ws / "state.json", state)
    refresh_context(ws, manifest)
    print(f"已更新 state: {ws / 'state.json'}")
    return 0


def cmd_journal(args: argparse.Namespace) -> int:
    ws, manifest = load_active()
    ensure_writable(manifest)
    evidence = _list_arg(args.evidence)
    if not evidence:
        raise HarnessMemoryError("journal 至少需要一条 --evidence（含 E0~E3 等级）")
    for item in evidence:
        if not re.search(r"\bE[0-3]\b", item):
            raise HarnessMemoryError(f"证据项缺少 E0~E3 等级: {item!r}")
    info = git_info(include_untracked=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    jid = f"J-{stamp}-{uuid.uuid4().hex[:6]}"
    data = {
        "schema": SCHEMA_JOURNAL,
        "id": jid,
        "created_at": now_iso(),
        "workspace": manifest.get("workspace_id"),
        "branch": info["branch"],
        "head": info["head"],
        "dirty": info["dirty"],
        "actor": args.actor or os.environ.get("DSH_AGENT_NAME") or "unspecified",
        "session_id": os.environ.get("DSH_SESSION_ID") or "",
        "task": args.task,
        "status": args.status,
        "summary": args.summary,
        "evidence": evidence,
        "next": _list_arg(args.next),
        "blockers": _list_arg(args.blocker),
        "files": _list_arg(args.file),
        "references": _list_arg(args.reference),
        "notes": args.notes or "",
    }
    journal_path = ws / "journal" / f"{jid}.json"
    write_json(journal_path, data)
    state = load_state(ws)
    state["last_journal"] = jid
    state["updated_at"] = now_iso()
    state["last_head"] = info["head"]
    write_json(ws / "state.json", state)
    keep = int(manifest.get("memory", {}).get("journal_keep") or JOURNAL_KEEP)
    moved = compact_workspace(ws, manifest, keep)
    refresh_context(ws, manifest)
    print(f"已写入 journal: {journal_path}")
    if moved:
        print(f"已归档 {moved} 条旧 journal 到 archive/journal/")
    return 0


def cmd_compact(args: argparse.Namespace) -> int:
    ws, manifest = load_active()
    ensure_writable(manifest)
    keep = args.keep or int(manifest.get("memory", {}).get("journal_keep") or JOURNAL_KEEP)
    moved = compact_workspace(ws, manifest, keep)
    refresh_context(ws, manifest)
    print(f"compact 完成: 保留最近 {keep} 条，归档 {moved} 条")
    return 0


def cmd_refresh(args: argparse.Namespace) -> int:
    ws, manifest = load_active()
    ensure_writable(manifest)
    validate_binding(manifest)
    refresh_context(ws, manifest)
    rebuild_index()
    print(f"已刷新: {ws / 'context.md'}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    manifests = scan_workspaces()
    if not manifests:
        print("尚无记忆工作区")
        return 0
    active_id = None
    if ACTIVE_FILE.exists():
        active_id = read_json(ACTIVE_FILE).get("workspace_id")
    print(f"active: {active_id or '（无）'}")
    print("workspace | kind | status | base | release | parent")
    for m in manifests:
        release = (m.get("release") or {}).get("tag") or "-"
        base = (m.get("binding") or {}).get("base_commit", "")[:10]
        print(
            f"{m.get('workspace_id')} | {m.get('kind')} | {m.get('status')} | "
            f"{base} | {release} | {m.get('parent_workspace') or '-'}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="EV1 上位机版本绑定记忆（本地 .workbuddy/memory）"
    )
    sub = p.add_subparsers(dest="command", required=True)

    init_p = sub.add_parser("init", help="为当前 Git 版本创建开发工作区")
    init_p.add_argument(
        "--allow-dirty",
        action="store_true",
        help="启动时工作树不干净也允许创建，并记录 dirty_at_init",
    )
    init_p.set_defaults(func=cmd_init)

    release_p = sub.add_parser("release", help="把当前开发工作区提升为 Release 并建立下一开发工作区")
    release_p.add_argument("tag", help="指向当前 HEAD 的 Git tag（GitHub Release 版本）")
    release_p.set_defaults(func=cmd_release)

    enter_p = sub.add_parser("enter", help="校验当前版本绑定并打印上下文")
    enter_p.set_defaults(func=cmd_enter)

    check_p = sub.add_parser("check", help="只校验绑定/上下文大小")
    check_p.add_argument("--json", action="store_true")
    check_p.set_defaults(func=cmd_check)

    state_p = sub.add_parser("state", help="更新当前工作区状态")
    state_p.add_argument("--goal")
    state_p.add_argument("--phase")
    state_p.add_argument("--active-item")
    state_p.add_argument("--next-step", dest="next_steps", action="append", default=None)
    state_p.add_argument("--blocker", dest="blockers", action="append", default=None)
    state_p.add_argument("--open-question", dest="open_questions", action="append", default=None)
    state_p.add_argument("--evidence-ref", dest="evidence_refs", action="append", default=None)
    state_p.add_argument("--clear-next-steps", action="store_true")
    state_p.add_argument("--clear-blockers", action="store_true")
    state_p.add_argument("--clear-open-questions", action="store_true")
    state_p.add_argument("--clear-evidence-refs", action="store_true")
    state_p.set_defaults(func=cmd_state)

    journal_p = sub.add_parser("journal", help="追加一条会话记忆")
    journal_p.add_argument("--task", required=True)
    journal_p.add_argument("--summary", required=True)
    journal_p.add_argument("--status", required=True, choices=("done", "partial", "blocked"))
    journal_p.add_argument("--evidence", required=True, action="append")
    journal_p.add_argument("--next", action="append", default=None)
    journal_p.add_argument("--blocker", action="append", default=None)
    journal_p.add_argument("--file", action="append", default=None)
    journal_p.add_argument("--reference", action="append", default=None)
    journal_p.add_argument("--notes", default="")
    journal_p.add_argument("--actor", default=None)
    journal_p.set_defaults(func=cmd_journal)

    compact_p = sub.add_parser("compact", help="把旧 journal 归档（不删除）")
    compact_p.add_argument("--keep", type=int, default=None)
    compact_p.set_defaults(func=cmd_compact)

    refresh_p = sub.add_parser("refresh", help="重新生成上下文和版本谱系")
    refresh_p.set_defaults(func=cmd_refresh)

    list_p = sub.add_parser("list", help="列出所有记忆工作区")
    list_p.set_defaults(func=cmd_list)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except HarnessMemoryError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("已取消", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""把 semantic-memory 的 8 个 Hook 幂等合并到项目 ``.codex/hooks.json``，并打印/写入 MCP 配置。

特性：
- 幂等：重复运行不会重复追加 Hook 条目；已有的其它 Hook 条目与顶层字段原样保留；
- 备份：真正修改已有 ``hooks.json`` 前生成 ``hooks.json.bak-<时间戳>`` 备份；
- 安全：默认只打印 MCP TOML 片段；只有显式传入 ``--write-config`` 才会写
  ``<codex-home>/config.toml``（同样先备份、已有同名 server 段默认不覆盖）；
- ``--dry-run``：只打印计划，不写任何文件；
- 跨平台：使用 pathlib 与当前 Python 解释器生成命令，命令路径加引号并做 JSON 转义。

用法：
    python scripts/install_hooks.py --dry-run
    python scripts/install_hooks.py --project /path/to/repo
    python scripts/install_hooks.py --project . --write-config

注意：``.codex/hooks.json`` 属于仓库内可受版本控制的配置，合并前请审阅 diff，
并在 Codex CLI 中通过 ``/hooks`` 审阅并信任新增/变更的本地 Hook。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_HOOKS_DIR = REPO_ROOT / "hooks"
SERVER_NAME = "semantic-memory"

# 与 examples/hooks.json 一致：8 个事件 → (脚本, 超时秒)
HOOK_EVENTS: tuple[tuple[str, str, int], ...] = (
    ("SessionStart", "session_start.py", 5),
    ("UserPromptSubmit", "retrieve.py", 5),
    ("PreToolUse", "pre_tool_use.py", 4),
    ("PostToolUse", "post_tool_use.py", 6),
    ("PreCompact", "pre_compact.py", 6),
    ("PostCompact", "post_compact.py", 6),
    ("Stop", "stop.py", 8),
    ("SessionEnd", "session_end.py", 10),
)


def _reconfigure_stdio() -> None:
    for name, kwargs in (
        ("stdout", {"encoding": "utf-8", "errors": "replace", "newline": "\n"}),
        ("stderr", {"encoding": "utf-8", "errors": "replace"}),
    ):
        stream = getattr(sys, name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(**kwargs)
            except Exception:
                pass


def _quote_command_part(part: str) -> str:
    text = str(part).replace('"', '\\"')
    if not text or any(ch.isspace() for ch in text):
        return f'"{text}"'
    return text


def build_hook_command(
    python_exe: str,
    hook_script: Path,
    *,
    scope: str | None = None,
    project: str | None = None,
) -> str:
    parts = [_quote_command_part(python_exe), _quote_command_part(str(hook_script))]
    if scope:
        parts.extend(["--scope", _quote_command_part(str(scope))])
    if project:
        parts.extend(["--project-name", _quote_command_part(str(project))])
    return " ".join(parts)


def _entry_commands(entry: Any) -> list[str]:
    """从一个 event 条目中提取已有命令（适配嵌套 hooks 列表结构）。"""
    out: list[str] = []
    if not isinstance(entry, dict):
        return out
    inner = entry.get("hooks")
    if isinstance(inner, list):
        for item in inner:
            if isinstance(item, dict) and isinstance(item.get("command"), str):
                out.append(item["command"])
    if isinstance(entry.get("command"), str):
        out.append(entry["command"])
    return out


def _same_hook_command(existing: str, generated: str) -> bool:
    return existing.strip() == generated.strip()


def _split_command_tokens(command: str) -> list[str]:
    """按空白拆分命令，尊重双引号与 _quote_command_part 产生的 \" 转义。"""
    tokens: list[str] = []
    current: list[str] = []
    in_quote = False
    i = 0
    text = str(command or "")
    while i < len(text):
        ch = text[i]
        if ch == '"':
            in_quote = not in_quote
            i += 1
            continue
        if ch == "\\" and in_quote and i + 1 < len(text) and text[i + 1] == '"':
            current.append('"')
            i += 2
            continue
        if ch.isspace() and not in_quote:
            if current:
                tokens.append("".join(current))
                current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    if current:
        tokens.append("".join(current))
    return tokens


def _command_matches_script(command: str, script_path: Path) -> bool:
    """判断已有 hook 命令是否指向同一脚本（忽略新增的 --scope/--project-name 等参数）。"""
    tokens = _split_command_tokens(command)
    if len(tokens) < 2:
        return False
    try:
        target_resolved = str(script_path.expanduser().resolve()).replace("\\", "/").rstrip("/").lower()
    except Exception:
        target_resolved = str(script_path).replace("\\", "/").rstrip("/").lower()
    target_norm = str(script_path).replace("\\", "/").rstrip("/").lower()
    target_name = script_path.name.lower()
    target_parent_name = script_path.parent.name.lower()
    for token in tokens[1:]:
        if not token or token.startswith("--"):
            continue
        tok = token.replace("\\", "/").rstrip("/")
        tok_lower = tok.lower()
        if tok_lower in (target_norm, target_resolved):
            return True
        try:
            if str(Path(token).expanduser().resolve()).replace("\\", "/").rstrip("/").lower() == target_resolved:
                return True
        except Exception:
            pass
        rel = tok_lower[2:] if tok_lower.startswith("./") else tok_lower
        if rel.split("/")[-1] == target_name and (
            target_norm.endswith("/" + rel)
            or target_resolved.endswith("/" + rel)
            or rel.endswith(f"/{target_parent_name}/{target_name}")
        ):
            return True
    return False


def _command_items(entry: Any) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not isinstance(entry, dict):
        return items
    inner = entry.get("hooks")
    if isinstance(inner, list):
        for item in inner:
            if isinstance(item, dict) and isinstance(item.get("command"), str):
                items.append(item)
    if isinstance(entry.get("command"), str):
        items.append(entry)
    return items


def plan_hooks_merge(
    existing: dict[str, Any],
    hooks_dir: Path,
    python_exe: str,
    *,
    scope: str | None = None,
    project: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """返回 (合并后的文档, 变化说明列表)，不修改入参。

    scope/project 会写入生成的 Hook 命令（--scope/--project-name），
    使 Hook 进程与安装器的 MCP 配置使用同一 scope/project 而非默认值。
    """
    merged: dict[str, Any] = json.loads(json.dumps(existing)) if existing else {}
    hooks = merged.get("hooks")
    if hooks is None:
        hooks = {}
        merged["hooks"] = hooks
    if not isinstance(hooks, dict):
        raise ValueError("现有 hooks.json 的 'hooks' 字段不是对象，拒绝覆盖")
    changes: list[str] = []
    for event, script_name, timeout in HOOK_EVENTS:
        script_path = hooks_dir / script_name
        command = build_hook_command(python_exe, script_path, scope=scope, project=project)
        entries = hooks.get(event)
        if entries is None:
            entries = []
            hooks[event] = entries
        if not isinstance(entries, list):
            raise ValueError(f"现有 hooks.json 的 hooks.{event} 不是数组，拒绝覆盖")
        scope_note = f", scope={scope}" if scope else ""
        project_note = f", project={project}" if project else ""
        kept_match = False
        changed = False
        new_entries: list[Any] = []
        for entry in entries:
            if not isinstance(entry, dict):
                new_entries.append(entry)
                continue
            inner = entry.get("hooks")
            if isinstance(inner, list):
                matched_inner = [
                    item
                    for item in inner
                    if isinstance(item, dict)
                    and isinstance(item.get("command"), str)
                    and _command_matches_script(item["command"], script_path)
                ]
                if matched_inner:
                    new_inner: list[Any] = []
                    for item in inner:
                        if isinstance(item, dict) and isinstance(item.get("command"), str) and _command_matches_script(item["command"], script_path):
                            if not kept_match:
                                kept_match = True
                                if not _same_hook_command(item["command"], command):
                                    item["command"] = command
                                    changed = True
                                new_inner.append(item)
                            else:
                                # 同一脚本的旧/重复条目：移除，避免 Codex 重复执行
                                changed = True
                        else:
                            new_inner.append(item)
                    if new_inner:
                        entry["hooks"] = new_inner
                        new_entries.append(entry)
                    elif not inner:
                        new_entries.append(entry)
                    else:
                        changed = True
                    # 兼容同时存在平铺 command 字段的条目：嵌套 hooks 已接管同一脚本时，
                    # 移除平铺 command，避免旧命令按默认 scope 再执行一次
                    if isinstance(entry.get("command"), str) and _command_matches_script(entry["command"], script_path):
                        entry.pop("command", None)
                        changed = True
                    continue
            if isinstance(entry.get("command"), str) and _command_matches_script(entry["command"], script_path):
                if not kept_match:
                    kept_match = True
                    if not _same_hook_command(entry["command"], command):
                        entry["command"] = command
                        changed = True
                    new_entries.append(entry)
                else:
                    changed = True
                continue
            new_entries.append(entry)
        if not kept_match:
            new_entries.append({"hooks": [{"type": "command", "command": command, "timeout": timeout}]})
            hooks[event] = new_entries
            changes.append(f"+ {event} → {script_name} (timeout={timeout}s{scope_note}{project_note})")
        elif changed:
            hooks[event] = new_entries
            changes.append(f"~ {event} → update existing {script_name} (timeout={timeout}s{scope_note}{project_note})")
        else:
            hooks[event] = new_entries
    return merged, changes


def _toml_str(value: str) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def build_mcp_toml(
    python_exe: str,
    scope: str,
    allowed_scopes: str,
    project: str,
    profile: str,
) -> str:
    args = json.dumps(["-m", "semantic_memory.mcp_server"], ensure_ascii=False)
    lines = [
        f"[mcp_servers.{SERVER_NAME}]",
        f"command = {_toml_str(python_exe)}",
        f"args = {args}",
        "",
        f"[mcp_servers.{SERVER_NAME}.env]",
        f"SEMANTIC_MEMORY_SCOPE = {_toml_str(scope)}",
        f"SEMANTIC_MEMORY_ALLOWED_SCOPES = {_toml_str(allowed_scopes)}",
        f"SEMANTIC_MEMORY_PROJECT = {_toml_str(project)}",
        f"SEMANTIC_MEMORY_MCP_PROFILE = {_toml_str(profile)}",
        "",
    ]
    return "\n".join(lines)


def _backup_path(path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = path.with_name(f"{path.name}.bak-{stamp}")
    counter = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.bak-{stamp}-{counter}")
        counter += 1
    return candidate


def _write_with_backup(path: Path, content: str) -> Path | None:
    backup: Path | None = None
    if path.exists():
        backup = _backup_path(path)
        shutil.copy2(path, backup)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return backup


def _section_bounds(text: str, header: str) -> tuple[int, int] | None:
    """寻找 ``[header]`` 段（含其后的子表段）在文本中的起止行号；不存在返回 None。"""
    lines = text.splitlines(keepends=True)
    start: int | None = None
    end = len(lines)

    def _is_header(line: str) -> bool:
        stripped = line.strip()
        return stripped.startswith("[") and stripped.endswith("]")

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if start is None:
            if stripped == header:
                start = idx
            continue
        if _is_header(stripped):
            # 允许本段的子表（例如 [mcp_servers.semantic-memory.env]）
            inner = stripped[1:-1].strip()
            if inner == header[1:-1] or inner.startswith(header[1:-1] + "."):
                continue
            end = idx
            break
    if start is None:
        return None
    return start, end


def plan_config_merge(existing_text: str, block: str, replace: bool) -> tuple[str, str]:
    """返回 (新文本, 状态)；状态 ∈ {appended, unchanged, replaced, would_replace}。"""
    header = f"[mcp_servers.{SERVER_NAME}]"
    bounds = _section_bounds(existing_text, header)
    if bounds is None:
        base = existing_text.rstrip("\n")
        new_text = (base + "\n\n" if base else "") + block.rstrip("\n") + "\n"
        return new_text, "appended"
    if not replace:
        return existing_text, "unchanged"
    lines = existing_text.splitlines(keepends=True)
    start, end = bounds
    new_text = "".join(lines[:start]) + block.rstrip("\n") + "\n" + "".join(lines[end:])
    return new_text, "replaced"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="幂等安装 semantic-memory 的 Codex Hooks 与 MCP 配置",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--project", default=".", help="目标项目根目录（写入 <project>/.codex/hooks.json；默认当前目录）")
    parser.add_argument("--codex-home", default=str(Path.home() / ".codex"), help="Codex 配置目录（默认 ~/.codex）")
    parser.add_argument("--python", default=sys.executable, help="Hook/MCP 使用的 Python 解释器（默认当前 sys.executable）")
    parser.add_argument("--hooks-dir", default=str(DEFAULT_HOOKS_DIR), help="hooks/*.py 所在目录（默认本仓库 hooks/）")
    parser.add_argument("--scope", default="default", help="写入 MCP 配置的 SEMANTIC_MEMORY_SCOPE（默认 default）")
    parser.add_argument("--allowed-scopes", default="", help="写入 MCP 配置的 SEMANTIC_MEMORY_ALLOWED_SCOPES（默认与 scope 相同）")
    parser.add_argument("--project-name", default="default", help="写入 MCP 配置的 SEMANTIC_MEMORY_PROJECT（默认 default）")
    parser.add_argument("--readwrite", action="store_true", help="MCP profile 使用 readwrite（默认 readonly）")
    parser.add_argument("--write-config", action="store_true", help="把 MCP 配置写入 <codex-home>/config.toml（默认仅打印）")
    parser.add_argument("--replace-config", action="store_true", help="与 --write-config 连用：覆盖已有的 [mcp_servers.semantic-memory] 段")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不写任何文件")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _reconfigure_stdio()
    args = parse_args(argv)
    project_dir = Path(args.project).expanduser().resolve()
    codex_home = Path(args.codex_home).expanduser().resolve()
    hooks_dir = Path(args.hooks_dir).expanduser().resolve()
    python_exe = str(Path(args.python).expanduser())
    hooks_json_path = project_dir / ".codex" / "hooks.json"
    profile = "readwrite" if args.readwrite else "readonly"
    allowed_scopes = args.allowed_scopes.strip() or args.scope

    missing = [name for _, name, _ in HOOK_EVENTS if not (hooks_dir / name).is_file()]
    if missing:
        print(f"[错误] hooks 目录缺少脚本：{', '.join(missing)}（目录：{hooks_dir}）", file=sys.stderr)
        return 2

    existing_doc: dict[str, Any] = {}
    if hooks_json_path.exists():
        try:
            existing_doc = json.loads(hooks_json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[错误] 无法解析已有 {hooks_json_path}：{exc}；为安全起见不覆盖", file=sys.stderr)
            return 2
        if not isinstance(existing_doc, dict):
            print(f"[错误] 已有 {hooks_json_path} 顶层不是对象，拒绝覆盖", file=sys.stderr)
            return 2

    try:
        merged, changes = plan_hooks_merge(
            existing_doc, hooks_dir, python_exe, scope=args.scope, project=args.project_name
        )
    except ValueError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2
    merged_text = json.dumps(merged, ensure_ascii=False, indent=2) + "\n"

    toml_block = build_mcp_toml(python_exe, args.scope, allowed_scopes, args.project_name, profile)
    config_path = codex_home / "config.toml"
    existing_config = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
    new_config, config_status = plan_config_merge(existing_config, toml_block, args.replace_config)

    mode = "DRY-RUN（不写文件）" if args.dry_run else "执行"
    print(f"== semantic-memory 安装计划 [{mode}] ==")
    print(f"项目目录       : {project_dir}")
    print(f"Hooks 配置     : {hooks_json_path}")
    print(f"仓库 hooks 目录: {hooks_dir}")
    print(f"Python 解释器  : {python_exe}")
    print(f"Codex 配置目录 : {codex_home}")
    print("")
    print("[1/2] Hooks 合并")
    if changes:
        for line in changes:
            print(f"  {line}")
    else:
        print("  已是最新，无需改动（幂等）")
    if args.dry_run:
        print("  --dry-run：不写入 hooks.json")
    else:
        hooks_json_path.parent.mkdir(parents=True, exist_ok=True)
        if changes:
            backup = _write_with_backup(hooks_json_path, merged_text)
            print(f"  已写入 {hooks_json_path}")
            if backup is not None:
                print(f"  已备份原文件 → {backup}")
        else:
            if not hooks_json_path.exists():
                print("  [提示] 未生成 hooks.json（无变更且文件不存在，理论上不会发生）")
            else:
                print("  文件保持不变")

    print("")
    print("[2/2] MCP 配置（~/.codex/config.toml）")
    print("----- 以下为 [mcp_servers.semantic-memory] TOML 片段 -----")
    print(toml_block.rstrip("\n"))
    print("--------------------------------------------------------")
    if not args.write_config:
        print(f"未传入 --write-config：仅打印片段，不修改 {config_path}")
    elif args.dry_run:
        print(f"--dry-run：将向 {config_path} 执行写入（状态：{config_status}）")
    else:
        if config_status == "unchanged":
            print(f"{config_path} 已存在 [mcp_servers.{SERVER_NAME}] 段，保持不变（如需更新请加 --replace-config）")
        else:
            backup = _write_with_backup(config_path, new_config)
            print(f"已写入 {config_path}（状态：{config_status}）")
            if backup is not None:
                print(f"已备份原配置 → {backup}")
    print("")
    print("后续步骤：进入 Codex CLI 执行 /hooks 审阅并信任新增 Hook；重启 Codex 使 MCP 配置生效。")
    print("首次安装后可用 `codex mcp add semantic-memory -- python3 -m semantic_memory.mcp_server` 等价注册 MCP。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

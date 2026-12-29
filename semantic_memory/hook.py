"""Codex CLI Hooks 实现（8 个事件）：自动注入、观察写回、压缩衔接与会话收尾整理。

运行约定（与 docs/design.md 第 8 节一致）：
- 每个 Hook 进程由 CLI 以短生命周期子进程方式调用：stdin 读 JSON 事件，stdout 最多输出一条 JSON；
- **fail-open**：任何异常、超时或格式错误都静默退出（退出码 0，stdout 为空），不影响主流程；
- 注入类事件（SessionStart / UserPromptSubmit / PreToolUse）只输出
  ``{"hookSpecificOutput": {"hookEventName": ..., "additionalContext": ...}}``；
- 其它事件（PostToolUse / PreCompact / PostCompact / Stop / SessionEnd）只做副作用写回，默认静默；
- 仅自动注入已验证（默认 ``inject_validations=("verified",)``）的脱敏事实；
- 日志写 ``{home}/logs/hooks.jsonl``（只记录事件、ID、耗时、token 估算与错误摘要，不记录 prompt/正文），
  错误同时写 stderr；stdout 永不混入日志。

可信度映射：
    verified（已确认/实测/根因）→ validation="verified"，可被后续自动注入；
    hypothesis（推测/待验证）→ validation="hypothesis"，只能经只读 MCP 工具查阅；
    observation（工具输出/压缩摘要）→ validation="observation"，默认不自动注入。
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .config import Config
from .manager import MemoryManager, PROMPT_PREAMBLE
from .metrics import estimate_tokens
from .partitions import _ERROR_CODE_RE, _FILE_RE, extract_query_features
from .security import redact_text
from .store import utc_now

EVENT_NAMES = (
    "SessionStart",
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "PreCompact",
    "PostCompact",
    "Stop",
    "SessionEnd",
)

_EVENT_LOOKUP = {name.lower(): name for name in EVENT_NAMES}
for _name in EVENT_NAMES:
    _EVENT_LOOKUP[_name.lower().replace("_", "").replace("-", "")] = _name

MAX_STDIN_CHARS = 2_000_000
MAX_TRANSCRIPT_BYTES = 256_000

_ACTION_TOOL_RE = re.compile(
    r"(bash|shell|exec|command|terminal|powershell|cmd|apply[_-]?patch|patch|edit|write|create|delete|replace|str_replace|notebook|file[_-]?write|file[_-]?edit)",
    re.IGNORECASE,
)
_READ_TOOL_RE = re.compile(r"^(read|view|grep|search|glob|list|ls|find|cat|get)", re.IGNORECASE)
_VERIFIED_RE = re.compile(
    r"(已确认|已验证|已证实|确认了|根因是|根因|根本原因|实测|验证通过|复现并修复|confirmed|verified|root[ -]?cause|proven|reproduced and fixed)",
    re.IGNORECASE,
)
_HYPOTHESIS_RE = re.compile(
    r"(假设|推测|可能|疑似|待验证|未验证|猜测|也许|或许|怀疑|hypothesis|likely|maybe|possibly|suspect|might be|could be|unverified|to be verified)",
    re.IGNORECASE,
)
_FAIL_RE = re.compile(r"(traceback|error:|failed|failure|assertionerror|exit code [1-9]|非零退出|失败|报错|异常)", re.IGNORECASE)
_PASS_RE = re.compile(r"(passed|passing|no tests ran|exit code 0|成功|通过|ok\b|all good)", re.IGNORECASE)
_METRIC_LINE_RE = re.compile(
    r"(ttft|tpot|latency|throughput|qps|rps|hit rate|命中率|延迟|吞吐|耗时|显存|memory|ms\b|%|tokens?/s)",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"[\n\r]+|(?<=[。！？!?；;])")
_FACT_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)、]|\[[ xX]\])\s*")


def _reconfigure_stdio() -> None:
    for stream_name, kwargs in (
        ("stdin", {"encoding": "utf-8", "errors": "replace"}),
        ("stdout", {"encoding": "utf-8", "errors": "replace", "newline": "\n"}),
        ("stderr", {"encoding": "utf-8", "errors": "replace"}),
    ):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(**kwargs)
            except Exception:
                pass


reconfigure_stdio = _reconfigure_stdio


def normalize_event(event_name: str) -> str:
    key = str(event_name or "").strip().lower()
    if key in _EVENT_LOOKUP:
        return _EVENT_LOOKUP[key]
    key2 = key.replace("_", "").replace("-", "")
    if key2 in _EVENT_LOOKUP:
        return _EVENT_LOOKUP[key2]
    raise ValueError(f"未知 Hook 事件：{event_name}")


# ----------------------------------------------------------------------
# 输入抽取与日志
# ----------------------------------------------------------------------


def _as_text(value: Any, limit: int = 4000) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
    elif isinstance(value, (list, tuple)):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            else:
                try:
                    parts.append(json.dumps(item, ensure_ascii=False))
                except Exception:
                    parts.append(str(item))
        text = "\n".join(p for p in parts if p)
    elif isinstance(value, Mapping):
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except Exception:
            text = str(value)
    else:
        text = str(value)
    return text[:limit]


def _first_text(payload: Mapping[str, Any], keys: Sequence[str], limit: int = 4000) -> str:
    for key in keys:
        if key in payload and payload[key] not in (None, "", [], {}):
            text = _as_text(payload[key], limit)
            if text:
                return text
    return ""


def _first_value(payload: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in payload and payload[key] not in (None, ""):
            return payload[key]
    return None


def _extract_ids(payload: Mapping[str, Any]) -> dict[str, str]:
    session_id = _as_text(_first_value(payload, ("session_id", "sessionId", "conversation_id", "conversationId", "thread_id", "threadId")), 128) or "unknown"
    task_id = _as_text(_first_value(payload, ("task_id", "taskId")), 128)
    turn_id = _as_text(_first_value(payload, ("turn_id", "turnId")), 128)
    return {"session_id": session_id, "task_id": task_id, "turn_id": turn_id}


def _seen_task_key(ids: Mapping[str, str]) -> str:
    """注入去重作用域：task_id 优先，其次 turn_id（若有），否则 default。"""
    if ids.get("task_id"):
        return ids["task_id"]
    if ids.get("turn_id"):
        return "turn:" + ids["turn_id"]
    return "default"


def _hook_log_path(config: Config) -> Path:
    return config.hooks_log_path


def _sanitize_log_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """整行日志脱敏。优先 redact_text(json.dumps(record)) 后重新解析；
    若重新解析失败，回退为逐字段递归 redact_text，绝不落盘未脱敏原值。"""
    try:
        redacted_text = redact_text(json.dumps(record, ensure_ascii=False)).text
        parsed = json.loads(redacted_text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    def _redact_value(value: Any) -> Any:
        if isinstance(value, str):
            return redact_text(value).text
        if isinstance(value, Mapping):
            return {redact_text(str(k)).text: _redact_value(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_redact_value(v) for v in value]
        if value is None or isinstance(value, (int, float, bool)):
            return value
        return redact_text(str(value)).text

    try:
        return _redact_value(dict(record))
    except Exception:
        # 最坏情况仅保留不含正文/输入内容的元数据骨架
        return {
            key: record.get(key)
            for key in ("ts", "event", "trace_id", "status")
            if key in record
        }


def _write_hook_log(config: Config, record: Mapping[str, Any]) -> None:
    try:
        config.ensure_dirs()
        safe = _sanitize_log_record(record)
        with open(_hook_log_path(config), "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(safe, ensure_ascii=False, sort_keys=True) + "\n")
    except Exception:
        pass


def read_hook_log(config: Config, limit: int = 50) -> list[dict[str, Any]]:
    """读取最近 Hook 日志（供脚本/调试使用）。"""
    path = _hook_log_path(config)
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for line in lines[-max(1, int(limit)):]:
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                out.append(item)
        except Exception:
            continue
    return out


def _hook_preview(payload: Mapping[str, Any]) -> dict[str, str]:
    """只抽取不含正文的标识字段，用于所有日志行。"""
    ids = _extract_ids(payload)
    return {
        "session_id": ids["session_id"],
        "task_id": ids["task_id"],
        "turn_id": ids["turn_id"],
        "cwd": _as_text(_first_value(payload, ("cwd", "workspace", "project_dir")), 240),
        "tool": _as_text(_first_value(payload, ("tool_name", "toolName", "tool")), 80),
    }


# ----------------------------------------------------------------------
# 内容抽取辅助
# ----------------------------------------------------------------------


def _split_items(value: Any, limit: int = 20, max_chars: int = 600) -> list[str]:
    items: list[str] = []
    if value is None:
        return items
    if isinstance(value, str):
        raw_parts = [p for p in _SENTENCE_SPLIT_RE.split(value) if p and p.strip()]
    elif isinstance(value, (list, tuple)):
        raw_parts = []
        for item in value:
            if isinstance(item, str):
                raw_parts.extend(p for p in _SENTENCE_SPLIT_RE.split(item) if p and p.strip())
            elif isinstance(item, Mapping):
                txt = _as_text(item.get("text") or item.get("content") or item.get("fact") or item.get("summary") or item, 600)
                if txt:
                    raw_parts.append(txt)
            elif item is not None:
                raw_parts.append(str(item))
    elif isinstance(value, Mapping):
        raw_parts = [json.dumps(value, ensure_ascii=False)]
    else:
        raw_parts = [str(value)]
    for part in raw_parts:
        text = _FACT_PREFIX_RE.sub("", " ".join(str(part).split())).strip()
        if len(text) < 2:
            continue
        if len(text) > max_chars:
            text = text[: max_chars - 1] + "…"
        if text not in items:
            items.append(text)
        if len(items) >= limit:
            break
    return items


def _collect_items(payload: Mapping[str, Any], keys: Sequence[str], limit: int = 20, max_chars: int = 600) -> list[str]:
    collected: list[str] = []
    for key in keys:
        if key not in payload:
            continue
        for item in _split_items(payload.get(key), limit=limit, max_chars=max_chars):
            if item not in collected:
                collected.append(item)
            if len(collected) >= limit:
                return collected
    return collected


def _transcript_tail(payload: Mapping[str, Any], limit_chars: int = 3000) -> str:
    inline = _first_text(payload, ("transcript_tail", "transcript", "messages", "history"), limit_chars)
    if inline:
        return inline
    path_text = _first_text(payload, ("transcript_path", "transcriptPath"), 600)
    if not path_text:
        return ""
    try:
        path = Path(path_text).expanduser()
        if not path.is_file():
            return ""
        size = path.stat().st_size
        with open(path, "rb") as fh:
            if size > MAX_TRANSCRIPT_BYTES:
                fh.seek(max(0, size - MAX_TRANSCRIPT_BYTES))
            data = fh.read(MAX_TRANSCRIPT_BYTES)
        return data.decode("utf-8", errors="replace")[-limit_chars:]
    except Exception:
        return ""


def _extract_error_codes(text: str, limit: int = 8) -> list[str]:
    codes: list[str] = []
    for match in _ERROR_CODE_RE.findall(str(text or "").upper()):
        code = match.upper().replace("_", "-")
        if code not in codes:
            codes.append(code)
        if len(codes) >= limit:
            break
    return codes


def _extract_files(text: str, limit: int = 8) -> list[str]:
    files: list[str] = []
    for match in _FILE_RE.findall(str(text or "")):
        path = str(match).replace("\\", "/")
        if path not in files:
            files.append(path)
        if len(files) >= limit:
            break
    return files


def _extract_metric_lines(text: str, limit: int = 4) -> list[str]:
    lines: list[str] = []
    for raw_line in str(text or "").splitlines():
        line = " ".join(raw_line.split())
        if not line or not _METRIC_LINE_RE.search(line):
            continue
        if line not in lines:
            lines.append(line[:160])
        if len(lines) >= limit:
            break
    return lines


def _detect_status(text: str) -> str:
    if _FAIL_RE.search(text):
        return "failure"
    if _PASS_RE.search(text):
        return "success"
    return "recorded"


def _tool_input_text(tool_input: Any, limit: int = 1200) -> str:
    if tool_input is None:
        return ""
    if isinstance(tool_input, str):
        return tool_input[:limit]
    if isinstance(tool_input, Mapping):
        parts: list[str] = []
        for key in ("command", "cmd", "script", "file_path", "filePath", "path", "notebook_path", "patch", "input", "old_string", "new_string", "query"):
            val = tool_input.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        if not parts:
            parts.append(_as_text(tool_input, limit))
        return "\n".join(parts)[:limit]
    return _as_text(tool_input, limit)


def _is_action_tool(tool_name: str, tool_input: Any) -> bool:
    name = (tool_name or "").strip()
    if not name:
        return False
    if _READ_TOOL_RE.search(name) and not re.search(r"(edit|write|patch|replace|delete|create)", name, re.IGNORECASE):
        return False
    if _ACTION_TOOL_RE.search(name):
        return True
    if isinstance(tool_input, Mapping) and any(k in tool_input for k in ("command", "cmd", "patch", "file_path", "filePath", "path")):
        return True
    return bool(_tool_input_text(tool_input).strip())


def _tool_slug(tool_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (tool_name or "tool").lower()).strip("-")
    return slug[:32] or "tool"


def _hook_output(event_name: str, additional_context: str) -> str:
    payload = {
        "hookSpecificOutput": {
            "hookEventName": event_name,
            "additionalContext": additional_context,
        }
    }
    return json.dumps(payload, ensure_ascii=False)


# ----------------------------------------------------------------------
# 事件处理器：返回 (stdout_json_or_none, meta)
# ----------------------------------------------------------------------


def _handle_session_start(payload: Mapping[str, Any], manager: MemoryManager, cfg: Config, ids: Mapping[str, str], trace_id: str) -> tuple[str | None, dict[str, Any]]:
    session_id = ids["session_id"] if ids["session_id"] != "unknown" else ""
    query = "项目 架构 约定 偏好 编码规范 已验证 结论 历史经验"
    result = manager.build_context(
        query,
        max_tokens=cfg.hook_session_budget,
        top_n=3,
        session_id=session_id or None,
        task_id="session_start",
        exclude_seen=False,
        mark_seen=False,
        action="session_start",
    )
    context = result.get("context") or ""
    meta = {
        "status": "injected" if context else "empty",
        "record_ids": result.get("record_ids", []),
        "token_estimate": result.get("token_estimate", 0),
    }
    if not context:
        return None, meta
    return _hook_output("SessionStart", context), meta


def _handle_user_prompt(payload: Mapping[str, Any], manager: MemoryManager, cfg: Config, ids: Mapping[str, str], trace_id: str) -> tuple[str | None, dict[str, Any]]:
    prompt = _first_text(payload, ("prompt", "user_prompt", "userPrompt", "message", "query", "input"), 8000)
    if not prompt:
        return None, {"status": "empty", "record_ids": [], "token_estimate": 0}
    session_id = ids["session_id"] if ids["session_id"] != "unknown" else ""
    task_key = _seen_task_key(ids)
    result = manager.build_context(
        prompt,
        max_tokens=cfg.hook_token_budget,
        top_n=cfg.rerank_top_n,
        session_id=session_id or None,
        task_id=task_key,
        exclude_seen=True,
        mark_seen=bool(session_id),
        action="prompt_submit",
    )
    context = result.get("context") or ""
    meta = {
        "status": "injected" if context else "empty",
        "record_ids": result.get("record_ids", []),
        "token_estimate": result.get("token_estimate", 0),
        "fallback_full_search": bool(result.get("fallback_full_search", False)),
    }
    if not context:
        return None, meta
    return _hook_output("UserPromptSubmit", context), meta


def _handle_pre_tool_use(payload: Mapping[str, Any], manager: MemoryManager, cfg: Config, ids: Mapping[str, str], trace_id: str) -> tuple[str | None, dict[str, Any]]:
    tool_name = _as_text(_first_value(payload, ("tool_name", "toolName", "tool")), 80)
    tool_input = _first_value(payload, ("tool_input", "toolInput", "arguments", "input"))
    if not _is_action_tool(tool_name, tool_input):
        return None, {"status": "skipped", "record_ids": [], "token_estimate": 0}
    cmd_text = _tool_input_text(tool_input, 1200)
    query = f"{tool_name} {cmd_text}".strip()
    if not query:
        return None, {"status": "empty", "record_ids": [], "token_estimate": 0}
    session_id = ids["session_id"] if ids["session_id"] != "unknown" else ""
    task_key = _seen_task_key(ids)
    # PreToolUse 使用独立去重命名空间，避免与用户提示注入互相挤占。
    result = manager.build_context(
        query,
        max_tokens=cfg.pre_tool_token_budget,
        top_n=2,
        session_id=session_id or None,
        task_id=f"{task_key}:pretool",
        exclude_seen=True,
        mark_seen=bool(session_id),
        action="pre_tool",
    )
    context = result.get("context") or ""
    meta = {
        "status": "injected" if context else "empty",
        "record_ids": result.get("record_ids", []),
        "token_estimate": result.get("token_estimate", 0),
    }
    if not context:
        return None, meta
    return _hook_output("PreToolUse", context), meta


def _handle_post_tool_use(payload: Mapping[str, Any], manager: MemoryManager, cfg: Config, ids: Mapping[str, str], trace_id: str) -> tuple[str | None, dict[str, Any]]:
    tool_name = _as_text(_first_value(payload, ("tool_name", "toolName", "tool")), 80) or "unknown-tool"
    tool_input = _first_value(payload, ("tool_input", "toolInput", "arguments", "input"))
    response = _first_value(payload, ("tool_response", "toolResponse", "tool_output", "result", "output", "response"))
    response_text = _as_text(response, 3000)
    if not response_text:
        return None, {"status": "empty", "record_ids": [], "token_estimate": 0}
    cmd_text = _tool_input_text(tool_input, 800)
    combined = f"{response_text}\n{cmd_text}".strip()
    status = _detect_status(response_text)
    error_codes = _extract_error_codes(response_text)
    metrics = _extract_metric_lines(response_text)
    files = _extract_files(cmd_text + "\n" + response_text)
    tool_use_id = _as_text(_first_value(payload, ("tool_use_id", "toolUseId", "call_id", "callId")), 128)
    turn_id = ids.get("turn_id", "")
    snippet = " ".join(response_text.split())[:700]
    content_parts = [
        f"工具 {tool_name} 返回状态：{status}。",
    ]
    if cmd_text:
        content_parts.append("输入摘要：" + " ".join(cmd_text.split())[:400])
    if metrics:
        content_parts.append("关键指标：" + "；".join(metrics))
    if error_codes:
        content_parts.append("错误码：" + ", ".join(error_codes))
    if files:
        content_parts.append("证据文件：" + ", ".join(files))
    content_parts.append("输出片段：" + snippet)
    content = "\n".join(content_parts)[: cfg.max_content_chars]
    slug = _tool_slug(tool_name)
    title = f"工具观察：{tool_name}（{status}）"[: cfg.max_title_chars]
    tags = ["tool-observation", slug, status]
    source = {
        "type": "tool_output",
        "tool": tool_name,
        "event": "PostToolUse",
        "session_id": ids["session_id"],
    }
    if tool_use_id:
        source["tool_use_id"] = tool_use_id
    metadata = {
        "hook": "PostToolUse",
        "tool": tool_name,
        "status": status,
        "turn_id": turn_id,
        "error_codes": error_codes,
        "metrics": metrics,
    }
    rec = manager.store_memory(
        title=title,
        content=content,
        kind="episodic",
        validation="observation",
        confidence=0.6,
        tags=tags,
        entities=error_codes,
        files=files,
        error_codes=error_codes,
        source=source,
        metadata=metadata,
        session_id=ids["session_id"] if ids["session_id"] != "unknown" else "",
        task_id=ids.get("task_id", ""),
        partition="inbox" if not (metrics or error_codes or files) else None,
        actor="hook",
        dedupe=True,
    )
    meta = {
        "status": "written" if not rec.get("deduplicated") else "deduplicated",
        "record_ids": [rec["id"]],
        "token_estimate": 0,
        "observation_status": status,
    }
    return None, meta


def _handle_pre_compact(payload: Mapping[str, Any], manager: MemoryManager, cfg: Config, ids: Mapping[str, str], trace_id: str) -> tuple[str | None, dict[str, Any]]:
    summary = _first_text(payload, ("summary", "conversation_summary", "last_assistant_message", "text"), 2000)
    key_facts = _collect_items(payload, ("key_facts", "facts", "important_facts", "important", "decisions", "key_points"), limit=12)
    pending = _collect_items(payload, ("pending_tasks", "pending", "todo", "todos", "open_tasks", "next_steps"), limit=10)
    instructions = _collect_items(payload, ("custom_instructions", "instructions", "constraints"), limit=6)
    if not summary and not key_facts and not pending and not instructions:
        transcript = _transcript_tail(payload, 1600)
        if transcript:
            summary = " ".join(transcript.split())[-1600:]
    if not summary and not key_facts and not pending and not instructions:
        return None, {"status": "empty", "record_ids": [], "token_estimate": 0}
    parts: list[str] = []
    if summary:
        parts.append("压缩前摘要：" + " ".join(summary.split())[:1600])
    if key_facts:
        parts.append("关键事实：\n" + "\n".join(f"- {item}" for item in key_facts))
    if pending:
        parts.append("待办任务：\n" + "\n".join(f"- {item}" for item in pending))
    if instructions:
        parts.append("约束/指示：\n" + "\n".join(f"- {item}" for item in instructions))
    content = "\n".join(parts)[: cfg.max_content_chars]
    session_id = ids["session_id"] if ids["session_id"] != "unknown" else ""
    rec = manager.store_memory(
        title=f"压缩前工作记忆（{session_id or 'unknown'}）"[: cfg.max_title_chars],
        content=content,
        kind="working",
        validation="observation",
        confidence=0.6,
        tags=["pre-compact", "working-memory"],
        entities=[],
        files=_extract_files(content),
        error_codes=_extract_error_codes(content),
        source={"type": "hook", "event": "PreCompact", "session_id": session_id, "ref": f"compaction:pre:{session_id}"},
        metadata={"hook": "PreCompact", "turn_id": ids.get("turn_id", ""), "pending_tasks": pending[:10]},
        session_id=session_id,
        task_id=ids.get("task_id", ""),
        actor="hook",
        dedupe=True,
    )
    meta = {
        "status": "written" if not rec.get("deduplicated") else "deduplicated",
        "record_ids": [rec["id"]],
        "token_estimate": 0,
    }
    return None, meta


def _handle_post_compact(payload: Mapping[str, Any], manager: MemoryManager, cfg: Config, ids: Mapping[str, str], trace_id: str) -> tuple[str | None, dict[str, Any]]:
    summary = _first_text(payload, ("summary", "compact_summary", "compacted_summary", "new_summary", "last_assistant_message", "text"), 2500)
    facts = _collect_items(payload, ("key_facts", "facts", "important", "decisions"), limit=10)
    if not summary and not facts:
        transcript = _transcript_tail(payload, 1600)
        if transcript:
            summary = " ".join(transcript.split())[-1600:]
    if not summary and not facts:
        return None, {"status": "empty", "record_ids": [], "token_estimate": 0}
    parts: list[str] = []
    if summary:
        parts.append("压缩后摘要：" + " ".join(summary.split())[:2000])
    if facts:
        parts.append("保留事实：\n" + "\n".join(f"- {item}" for item in facts))
    content = "\n".join(parts)[: cfg.max_content_chars]
    session_id = ids["session_id"] if ids["session_id"] != "unknown" else ""
    rec = manager.store_memory(
        title=f"压缩后摘要（{session_id or 'unknown'}）"[: cfg.max_title_chars],
        content=content,
        kind="working",
        validation="observation",
        confidence=0.6,
        tags=["post-compact", "working-memory", "compaction-summary"],
        entities=[],
        files=_extract_files(content),
        error_codes=_extract_error_codes(content),
        source={"type": "compaction", "event": "PostCompact", "session_id": session_id, "ref": f"compaction:post:{session_id}"},
        metadata={"hook": "PostCompact", "turn_id": ids.get("turn_id", "")},
        session_id=session_id,
        task_id=ids.get("task_id", ""),
        actor="hook",
        dedupe=True,
    )
    # 关联证据：payload 指定的记录 ID + 同会话最近的 PreCompact 记录。
    linked: list[str] = []
    raw_ids: list[str] = []
    for key in ("record_ids", "evidence_ids", "source_ids", "retained_ids", "links", "references"):
        val = payload.get(key)
        if isinstance(val, str):
            raw_ids.extend(part.strip() for part in val.split(",") if part.strip())
        elif isinstance(val, (list, tuple)):
            raw_ids.extend(str(item).strip() for item in val if str(item).strip())
    for rid in raw_ids:
        if manager.get_record(rid, scope=manager.config.scope):
            if manager.store.add_link(rec["id"], rid, "post_compact_evidence"):
                linked.append(rid)
    scope = manager.config.scope
    project = manager.config.project
    pre_records = manager.store.list_records(scope, project, statuses=("active",), session_id=session_id or None)
    pre_candidates = [
        r
        for r in pre_records
        if str((r.get("metadata") or {}).get("hook")) == "PreCompact" and r["id"] != rec["id"]
    ]

    def _ts_key(r: Mapping[str, Any]) -> tuple[str, str, str, str]:
        created = str(r.get("created_at") or "")
        updated = str(r.get("updated_at") or "")
        # 取最新时间戳（created/updated 最大值），同时间戳按 created_at、id 确定性 tiebreak。
        latest = max(created, updated)
        return (latest, created, updated, str(r.get("id") or ""))

    pre_candidates.sort(key=_ts_key)
    for r in pre_candidates[-2:]:
        rid = r["id"]
        if manager.store.add_link(rec["id"], rid, "compacts"):
            linked.append(rid)
    meta = {
        "status": "written" if not rec.get("deduplicated") else "deduplicated",
        "record_ids": [rec["id"]],
        "linked_ids": linked,
        "token_estimate": 0,
    }
    return None, meta


def _classify_message(message: str) -> tuple[list[str], list[str]]:
    verified: list[str] = []
    hypotheses: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(str(message or "")):
        text = _FACT_PREFIX_RE.sub("", " ".join(raw.split())).strip()
        if len(text) < 6 or len(text) > 400:
            continue
        has_hyp = bool(_HYPOTHESIS_RE.search(text))
        has_ver = bool(_VERIFIED_RE.search(text))
        if has_ver and not has_hyp:
            if text not in verified:
                verified.append(text)
        elif has_hyp and not has_ver:
            if text not in hypotheses:
                hypotheses.append(text)
        if len(verified) >= 10 and len(hypotheses) >= 10:
            break
    return verified[:10], hypotheses[:10]


def _handle_stop(payload: Mapping[str, Any], manager: MemoryManager, cfg: Config, ids: Mapping[str, str], trace_id: str) -> tuple[str | None, dict[str, Any]]:
    verified = _collect_items(payload, ("verified_facts", "conclusions", "confirmed_facts", "findings"), limit=10, max_chars=400)
    hypotheses = _collect_items(payload, ("hypotheses", "unverified", "unverified_hypotheses", "open_questions", "suspicions"), limit=10, max_chars=400)
    message = _first_text(payload, ("last_assistant_message", "assistant_message", "final_message", "summary", "response", "text"), 6000)
    if not message:
        message = _transcript_tail(payload, 4000)
    if message and (not verified or not hypotheses):
        msg_verified, msg_hypotheses = _classify_message(message)
        for item in msg_verified:
            if item not in verified:
                verified.append(item)
        for item in msg_hypotheses:
            if item not in hypotheses:
                hypotheses.append(item)
        verified = verified[:10]
        hypotheses = hypotheses[:10]
    if not verified and not hypotheses:
        return None, {"status": "empty", "record_ids": [], "token_estimate": 0}
    session_id = ids["session_id"] if ids["session_id"] != "unknown" else ""
    written: list[str] = []
    verified_ids: list[str] = []
    hypothesis_ids: list[str] = []
    for fact in verified:
        rec = manager.store_memory(
            title=f"结论：{fact[:60]}"[: cfg.max_title_chars],
            content=fact,
            kind="semantic",
            validation="verified",
            confidence=0.85,
            tags=["stop", "conclusion"],
            entities=[],
            files=_extract_files(fact),
            error_codes=_extract_error_codes(fact),
            source={"type": "conclusion", "event": "Stop", "session_id": session_id, "ref": f"session:{session_id}:stop"},
            metadata={"hook": "Stop", "classification": "verified", "turn_id": ids.get("turn_id", "")},
            session_id=session_id,
            task_id=ids.get("task_id", ""),
            actor="hook",
            dedupe=True,
        )
        written.append(rec["id"])
        verified_ids.append(rec["id"])
    for hyp in hypotheses:
        rec = manager.store_memory(
            title=f"待验证假设：{hyp[:60]}"[: cfg.max_title_chars],
            content=hyp,
            kind="semantic",
            validation="hypothesis",
            confidence=0.4,
            tags=["stop", "hypothesis", "unverified"],
            entities=[],
            files=_extract_files(hyp),
            error_codes=_extract_error_codes(hyp),
            source={"type": "conclusion", "event": "Stop", "session_id": session_id, "ref": f"session:{session_id}:stop"},
            metadata={"hook": "Stop", "classification": "hypothesis", "turn_id": ids.get("turn_id", "")},
            session_id=session_id,
            task_id=ids.get("task_id", ""),
            actor="hook",
            dedupe=True,
        )
        written.append(rec["id"])
        hypothesis_ids.append(rec["id"])
    meta = {
        "status": "written",
        "record_ids": written,
        "verified_ids": verified_ids,
        "hypothesis_ids": hypothesis_ids,
        "token_estimate": 0,
    }
    return None, meta


def _handle_session_end(payload: Mapping[str, Any], manager: MemoryManager, cfg: Config, ids: Mapping[str, str], trace_id: str) -> tuple[str | None, dict[str, Any]]:
    session_id = ids["session_id"] if ids["session_id"] != "unknown" else ""
    # 持久队列：先入队，再在本次短生命周期内尝试同步处理；若进程提前退出，下次 SessionEnd 可继续消费。
    task_id = manager.enqueue_maintenance(
        scope=cfg.scope,
        project=cfg.project,
        task="consolidate",
        session_id=session_id,
        detail={"source": "SessionEnd", "turn_id": ids.get("turn_id", "")},
    )
    report = manager.drain_maintenance(scope=cfg.scope, project=cfg.project, limit=5, actor="hook")
    manager.store.log_audit(
        "session_end_maintenance",
        scope=cfg.scope,
        project=cfg.project,
        actor="hook",
        detail={"session_id": session_id, "enqueued_task_id": task_id, "processed": report["processed"]},
    )
    meta = {
        "status": "enqueued",
        "record_ids": [],
        "token_estimate": 0,
        "maintenance_task_id": task_id,
        "maintenance_processed": report["processed"],
        "maintenance_tasks": report["tasks"],
    }
    return None, meta


_HANDLERS: dict[str, Callable[[Mapping[str, Any], MemoryManager, Config, Mapping[str, str], str], tuple[str | None, dict[str, Any]]]] = {
    "SessionStart": _handle_session_start,
    "UserPromptSubmit": _handle_user_prompt,
    "PreToolUse": _handle_pre_tool_use,
    "PostToolUse": _handle_post_tool_use,
    "PreCompact": _handle_pre_compact,
    "PostCompact": _handle_post_compact,
    "Stop": _handle_stop,
    "SessionEnd": _handle_session_end,
}


# ----------------------------------------------------------------------
# 超时执行与入口
# ----------------------------------------------------------------------


def _run_with_timeout(fn: Callable[[], Any], timeout: float) -> tuple[str, Any, float]:
    started = time.perf_counter()
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - 线程内异常交回主线程统一处理
            box["error"] = exc

    worker = threading.Thread(target=target, daemon=True, name="semantic-memory-hook")
    worker.start()
    worker.join(max(0.05, float(timeout)))
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    if worker.is_alive():
        return "timeout", None, elapsed_ms
    if "error" in box:
        return "error", box["error"], elapsed_ms
    return "ok", box.get("value"), elapsed_ms


def execute_hook(event_name: str, payload: Mapping[str, Any], config: Config | None = None) -> str | None:
    """执行单个 Hook 事件，返回应写入 stdout 的 JSON 文本（无输出返回 None）。

    本函数 fail-open：任何内部错误只记录日志/ stderr，不向调用方抛出。
    """
    started = time.perf_counter()
    cfg = config or Config.from_env()
    trace_id = "hk_" + uuid.uuid4().hex[:12]
    preview = _hook_preview(payload) if isinstance(payload, Mapping) else {"session_id": "unknown", "task_id": "", "turn_id": "", "cwd": "", "tool": ""}
    event = EVENT_NAMES[0]
    try:
        event = normalize_event(event_name)
    except Exception as exc:
        _write_hook_log(cfg, {"ts": utc_now(), "event": str(event_name), "trace_id": trace_id, "status": "error", "error": str(exc), "latency_ms": round((time.perf_counter() - started) * 1000.0, 3), **preview})
        return None
    if not isinstance(payload, Mapping):
        _write_hook_log(cfg, {"ts": utc_now(), "event": event, "trace_id": trace_id, "status": "invalid_input", "latency_ms": round((time.perf_counter() - started) * 1000.0, 3), **preview})
        return None
    ids = _extract_ids(payload)

    def task() -> tuple[str | None, dict[str, Any]]:
        manager = MemoryManager(cfg)
        manager.current_trace_id = trace_id
        try:
            return _HANDLERS[event](payload, manager, cfg, ids, trace_id)
        finally:
            manager.close()

    timeout = float(getattr(cfg, "hook_timeout_seconds", 10.0) or 10.0)
    outcome, value, elapsed_ms = _run_with_timeout(task, timeout)
    log_record: dict[str, Any] = {
        "ts": utc_now(),
        "event": event,
        "trace_id": trace_id,
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 3),
        **preview,
    }
    if outcome == "timeout":
        log_record.update({"status": "timeout", "timeout_seconds": timeout, "internal_ms": elapsed_ms})
        _write_hook_log(cfg, log_record)
        print(f"[semantic-memory] hook {event} 超时（{timeout}s），按 fail-open 静默跳过", file=sys.stderr)
        return None
    if outcome == "error":
        exc = value
        log_record.update({"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
        _write_hook_log(cfg, log_record)
        print(f"[semantic-memory] hook {event} 失败，按 fail-open 静默跳过：{type(exc).__name__}: {exc}", file=sys.stderr)
        if getattr(cfg, "debug", False):
            import traceback

            traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
        return None
    stdout_text, meta = value if value is not None else (None, {})
    meta = dict(meta or {})
    status = str(meta.pop("status", "ok"))
    log_record.update({"status": status})
    for key in ("record_ids", "linked_ids", "verified_ids", "hypothesis_ids", "token_estimate", "observation_status", "fallback_full_search", "maintenance_task_id", "maintenance_processed"):
        if key in meta:
            log_record[key] = meta[key]
    _write_hook_log(cfg, log_record)
    return stdout_text


def _parse_hook_cli_overrides(argv: Sequence[str] | None = None) -> dict[str, str]:
    """解析 Hook 命令行的 --scope/--project-name 覆盖（命令行优先于环境变量）。"""
    args = list(sys.argv[1:] if argv is None else argv)
    overrides: dict[str, str] = {}
    i = 0
    while i < len(args):
        arg = str(args[i])
        if arg == "--scope" and i + 1 < len(args):
            overrides["scope"] = str(args[i + 1])
            i += 2
            continue
        if arg.startswith("--scope="):
            overrides["scope"] = arg.split("=", 1)[1]
            i += 1
            continue
        if arg in ("--project-name", "--project") and i + 1 < len(args):
            overrides["project"] = str(args[i + 1])
            i += 2
            continue
        if arg.startswith("--project-name=") or arg.startswith("--project="):
            overrides["project"] = arg.split("=", 1)[1]
            i += 1
            continue
        i += 1
    return {key: value for key, value in overrides.items() if value}


def _hook_config_from_env(argv: Sequence[str] | None = None) -> Config:
    cfg = Config.from_env()
    overrides = _parse_hook_cli_overrides(argv)
    if overrides:
        cfg = cfg.with_overrides(**overrides)
    return cfg


def hook_cli(event_name: str, stdin: Any = None, stdout: Any = None, stderr: Any = None) -> int:
    """Hook 命令行入口：读 stdin JSON → execute_hook → 可选写一条 stdout JSON；始终返回 0。"""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    if stdin is sys.stdin and stdout is sys.stdout:
        _reconfigure_stdio()
    try:
        raw = stdin.read(MAX_STDIN_CHARS + 1)
    except Exception:
        return 0
    if not raw or not str(raw).strip():
        return 0
    if len(str(raw)) > MAX_STDIN_CHARS:
        try:
            print("[semantic-memory] hook 输入超过大小上限，忽略", file=stderr)
        except Exception:
            pass
        return 0
    try:
        payload = json.loads(raw)
    except Exception:
        try:
            cfg = _hook_config_from_env()
            _write_hook_log(cfg, {"ts": utc_now(), "event": str(event_name), "status": "invalid_input", "error": "json_decode_error"})
        except Exception:
            pass
        return 0
    if not isinstance(payload, dict):
        return 0
    try:
        cfg = _hook_config_from_env()
        output = execute_hook(event_name, payload, cfg)
    except Exception as exc:  # 最外层兜底：永不阻断 Codex 主流程
        try:
            print(f"[semantic-memory] hook 入口异常（已忽略）：{type(exc).__name__}: {exc}", file=stderr)
        except Exception:
            pass
        return 0
    if output:
        try:
            stdout.write(output + "\n")
            stdout.flush()
        except Exception:
            pass
    return 0


def hook_cli_entry() -> int:
    """pyproject console_scripts 入口（顺序：事件名）。"""
    if len(sys.argv) < 2:
        return 0
    _reconfigure_stdio()
    try:
        return hook_cli(sys.argv[1])
    except Exception:
        return 0


if __name__ == "__main__":
    raise SystemExit(hook_cli_entry())

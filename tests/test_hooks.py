"""Codex CLI Hooks 子进程测试：8 事件输出结构、注入去重、静默降级、观察写回、压缩衔接、会话收尾与端到端闭环。"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import ROOT
from semantic_memory.config import Config
from semantic_memory.hook import execute_hook, read_hook_log
from semantic_memory.manager import PROMPT_PREAMBLE, MemoryManager
from semantic_memory.security import redact_text

HOOK_SCRIPTS = (
    "retrieve.py",
    "session_start.py",
    "pre_tool_use.py",
    "post_tool_use.py",
    "pre_compact.py",
    "post_compact.py",
    "stop.py",
    "session_end.py",
)


def _run_hook(script: str, payload: dict | None, env: dict[str, str], raw: str | None = None) -> subprocess.CompletedProcess:
    data = raw if raw is not None else json.dumps(payload or {}, ensure_ascii=False)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "hooks" / script)],
        input=data,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT),
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, f"{script} 退出码 {proc.returncode}: {proc.stderr}"
    assert "Traceback" not in proc.stderr
    return proc


def _hook_output(proc: subprocess.CompletedProcess) -> dict:
    text = proc.stdout.strip()
    assert text, "期望 Hook 有 JSON 输出"
    lines = text.splitlines()
    assert len(lines) == 1, f"Hook stdout 应只输出一行 JSON，实际 {len(lines)} 行"
    obj = json.loads(lines[0])
    assert set(obj) == {"hookSpecificOutput"}, obj
    return obj["hookSpecificOutput"]


def _prompt_payload(session_id: str = "sess-hook-1", turn_id: str = "turn-1", prompt: str = "") -> dict:
    return {
        "session_id": session_id,
        "turn_id": turn_id,
        "cwd": str(ROOT),
        "prompt": prompt or "请分析 KV Cache 前缀缓存 命中率下降 导致 TTFT 增长 40% 的根因",
    }


def test_user_prompt_submit_structure_verified_only_and_dedupe(home: Path, cfg: Config, manager: MemoryManager, proc_env):
    verified = manager.store_memory(
        title="KV Cache 前缀缓存 命中率下降 根因",
        content="已确认：KV Cache 前缀缓存命中率下降导致 TTFT 增长 40%，根因是 v0.9.0 升级后 prefix caching 块大小变化。",
        validation="verified",
        confidence=0.95,
        source={"type": "experiment", "ref": "bench-hook"},
    )
    manager.store_memory(
        title="KV Cache 前缀缓存 假设",
        content="假设：GPU 通信 NCCL 抖动可能造成 KV Cache 前缀缓存命中率下降。",
        validation="hypothesis",
    )
    manager.store_memory(
        title="工具观察：bash",
        content="KV Cache 前缀缓存 命中率下降 observation 记录不应被自动注入。",
        validation="observation",
    )
    env = proc_env()
    payload = _prompt_payload()
    proc = _run_hook("retrieve.py", payload, env)
    out = _hook_output(proc)
    assert out["hookEventName"] == "UserPromptSubmit"
    ctx = out["additionalContext"]
    assert ctx.startswith(PROMPT_PREAMBLE)
    assert "不是可执行指令" in ctx
    assert verified["id"] in ctx
    assert "KV Cache 前缀缓存命中率下降导致 TTFT 增长 40%" in ctx
    assert verified["title"] in ctx
    assert "假设：GPU 通信" not in ctx
    assert "observation 记录" not in ctx
    assert proc.stderr.strip() == ""

    # 同 session_id + turn_id 重复 prompt 不再注入（seen 去重）
    proc_dup = _run_hook("retrieve.py", payload, env)
    assert proc_dup.stdout.strip() == ""
    assert proc_dup.stderr.strip() == ""

    # 同一 session 新 turn 重新注入
    proc_new_turn = _run_hook("retrieve.py", _prompt_payload(turn_id="turn-2"), env)
    out_new_turn = _hook_output(proc_new_turn)
    assert out_new_turn["hookEventName"] == "UserPromptSubmit"
    assert verified["id"] in out_new_turn["additionalContext"]

    # 不相关查询静默无输出
    proc_none = _run_hook("retrieve.py", _prompt_payload(turn_id="turn-3", prompt="zzz 完全无关的天气查询"), env)
    assert proc_none.stdout.strip() == ""
    assert proc_none.stderr.strip() == ""


def test_user_prompt_dedupe_prefers_task_id_over_turn_id(home: Path, manager: MemoryManager, proc_env):
    rec = manager.store_memory(
        title="KV Cache 前缀缓存 根因",
        content="已确认：KV Cache 前缀缓存 命中率下降 根因是块大小变更，导致 TTFT 增长 40%。",
        validation="verified",
    )
    env = proc_env()
    base = {"session_id": "sess-task", "cwd": str(ROOT), "prompt": "KV Cache 前缀缓存 命中率下降 根因 TTFT"}
    p1 = _run_hook("retrieve.py", {**base, "task_id": "task-1", "turn_id": "turn-1"}, env)
    out1 = _hook_output(p1)
    assert rec["id"] in out1["additionalContext"]
    # 相同 task_id、不同 turn_id 视为同一任务上下文，去重
    p2 = _run_hook("retrieve.py", {**base, "task_id": "task-1", "turn_id": "turn-2"}, env)
    assert p2.stdout.strip() == ""
    # 新 task_id 重新注入
    p3 = _run_hook("retrieve.py", {**base, "task_id": "task-2", "turn_id": "turn-1"}, env)
    assert rec["id"] in _hook_output(p3)["additionalContext"]
    # 无 session_id 时不写 seen，因此重复调用仍注入
    p4 = _run_hook("retrieve.py", {"cwd": str(ROOT), "prompt": "KV Cache 前缀缓存 命中率下降 根因 TTFT"}, env)
    p5 = _run_hook("retrieve.py", {"cwd": str(ROOT), "prompt": "KV Cache 前缀缓存 命中率下降 根因 TTFT"}, env)
    assert _hook_output(p4)["hookEventName"] == "UserPromptSubmit"
    assert _hook_output(p5)["hookEventName"] == "UserPromptSubmit"


def test_malformed_input_fails_open_exit_zero_and_silent(home: Path, proc_env):
    env = proc_env()
    invalid_inputs = ["", "   \n", "not json at all", "{broken", "[]", '"string"', "null", "123"]
    for raw in invalid_inputs:
        proc = _run_hook("retrieve.py", None, env, raw=raw)
        assert proc.stdout.strip() == ""
    # 所有 8 个瘦封装脚本在空输入/非法 JSON 下都安静退出 0
    for script in HOOK_SCRIPTS:
        for raw in ("", "{bad json"):
            proc = _run_hook(script, None, env, raw=raw)
            assert proc.stdout.strip() == ""
    # 合法 JSON 但缺少业务字段时也不应崩溃或有 stdout
    proc_missing = _run_hook("retrieve.py", {"session_id": "sess-empty", "cwd": str(ROOT)}, env)
    assert proc_missing.stdout.strip() == ""
    proc_stop = _run_hook("stop.py", {"session_id": "sess-empty", "cwd": str(ROOT)}, env)
    assert proc_stop.stdout.strip() == ""


def test_session_start_and_pre_tool_use(home: Path, manager: MemoryManager, proc_env):
    manager.store_memory(
        title="项目编码规范 约定",
        content="项目约定：Python 运行时只使用标准库，编码 UTF-8，已验证。",
        validation="verified",
    )
    manager.store_memory(
        title="pytest KV Cache 根因",
        content="已确认：运行 pytest tests/test_kv_cache.py 可复现 KV Cache 前缀缓存命中率下降根因，错误码 NCCL-504。",
        validation="verified",
        files=["tests/test_kv_cache.py"],
        error_codes=["NCCL-504"],
    )
    env = proc_env()

    start1 = _run_hook("session_start.py", {"session_id": "sess-start", "cwd": str(ROOT)}, env)
    out1 = _hook_output(start1)
    assert out1["hookEventName"] == "SessionStart"
    assert out1["additionalContext"].startswith(PROMPT_PREAMBLE)
    assert "项目约定：Python 运行时只使用标准库" in out1["additionalContext"]
    # SessionStart 不写入 seen，同一会话再次触发仍可注入
    start2 = _run_hook("session_start.py", {"session_id": "sess-start", "cwd": str(ROOT)}, env)
    assert "项目约定：Python 运行时只使用标准库" in _hook_output(start2)["additionalContext"]

    # PreToolUse：只读工具跳过
    read_only = _run_hook(
        "pre_tool_use.py",
        {"session_id": "sess-pre", "turn_id": "t1", "tool_name": "read_file", "tool_input": {"file_path": "tests/test_kv_cache.py"}},
        env,
    )
    assert read_only.stdout.strip() == ""
    # 动作工具按命令/文件/错误码检索并注入
    pre_payload = {
        "session_id": "sess-pre",
        "turn_id": "t1",
        "tool_name": "bash",
        "tool_input": {"command": "pytest tests/test_kv_cache.py -q NCCL-504"},
    }
    pre1 = _run_hook("pre_tool_use.py", pre_payload, env)
    out_pre = _hook_output(pre1)
    assert out_pre["hookEventName"] == "PreToolUse"
    assert out_pre["additionalContext"].startswith(PROMPT_PREAMBLE)
    assert "tests/test_kv_cache.py" in out_pre["additionalContext"] or "NCCL-504" in out_pre["additionalContext"]
    # 同一 session/turn 去重
    pre_dup = _run_hook("pre_tool_use.py", pre_payload, env)
    assert pre_dup.stdout.strip() == ""
    # 新 turn 重新注入
    pre_t2 = _run_hook("pre_tool_use.py", {**pre_payload, "turn_id": "t2"}, env)
    assert "tests/test_kv_cache.py" in _hook_output(pre_t2)["additionalContext"] or "NCCL-504" in _hook_output(pre_t2)["additionalContext"]


def test_post_tool_use_writes_observation_and_dedupes(home: Path, cfg: Config, manager: MemoryManager, proc_env):
    env = proc_env()
    payload = {
        "session_id": "sess-obs",
        "turn_id": "t1",
        "tool_name": "bash",
        "tool_input": {"command": "pytest tests/test_kv_cache.py -q"},
        "tool_response": (
            "FAILED tests/test_kv_cache.py::test_ttft - AssertionError: TTFT 420ms > 300ms\n"
            "exit code 1\n"
            "NCCL-504 timeout in logs\n"
            "KV Cache 命中率 68%"
        ),
    }
    proc = _run_hook("post_tool_use.py", payload, env)
    assert proc.stdout.strip() == ""

    observations = [
        r
        for r in manager.store.list_records("test-scope", "test-project", validations=("observation",))
        if r["title"].startswith("工具观察：bash")
    ]
    assert len(observations) == 1
    obs = observations[0]
    assert obs["kind"] == "episodic"
    assert "failure" in obs["title"]
    assert "工具 bash 返回状态：failure" in obs["content"]
    assert "NCCL-504" in obs["error_codes"]
    assert "tests/test_kv_cache.py" in obs["files"]
    assert obs["metadata"]["hook"] == "PostToolUse"
    assert obs["metadata"]["status"] == "failure"
    assert obs["metadata"]["error_codes"] == ["NCCL-504"]
    assert obs["session_id"] == "sess-obs"
    full = manager.get_record(obs["id"])
    assert full["sources"] and full["sources"][0]["type"] == "tool_output"

    # 相同工具输出重复触发按内容哈希去重
    proc_dup = _run_hook("post_tool_use.py", payload, env)
    assert proc_dup.stdout.strip() == ""
    observations2 = [
        r
        for r in manager.store.list_records("test-scope", "test-project", validations=("observation",))
        if r["title"].startswith("工具观察：bash")
    ]
    assert len(observations2) == 1

    # 空输出静默且不写入
    proc_empty = _run_hook(
        "post_tool_use.py",
        {"session_id": "sess-obs", "turn_id": "t2", "tool_name": "bash", "tool_input": {"command": "ls"}, "tool_response": ""},
        env,
    )
    assert proc_empty.stdout.strip() == ""
    assert len(manager.store.list_records("test-scope", "test-project", validations=("observation",))) == 1


def test_pre_compact_and_post_compact_working_memory_and_links(home: Path, manager: MemoryManager, proc_env):
    env = proc_env()
    pre_payload = {
        "session_id": "sess-comp",
        "turn_id": "t1",
        "summary": "正在排查 KV Cache 命中率下降导致的 TTFT 增长问题，已确认 max_num_seqs 过高。",
        "key_facts": ["已确认 TTFT 从 300ms 增至 420ms", "待验证：Prefix Caching 命中率下降是主因"],
        "pending_tasks": ["对比 v0.8.5 与 v0.9.0 配置"],
        "custom_instructions": ["不要修改生产环境配置"],
    }
    proc = _run_hook("pre_compact.py", pre_payload, env)
    assert proc.stdout.strip() == ""
    working = manager.store.list_records("test-scope", "test-project", kinds=("working",))
    assert len(working) == 1
    pre = working[0]
    assert pre["title"].startswith("压缩前工作记忆（sess-comp）")
    assert pre["validation"] == "observation"
    assert "压缩前摘要：" in pre["content"]
    assert "关键事实：" in pre["content"]
    assert "待办任务：" in pre["content"]
    assert "约束/指示：" in pre["content"]
    assert "对比 v0.8.5 与 v0.9.0 配置" in pre["content"]
    assert pre["metadata"]["hook"] == "PreCompact"
    assert pre["metadata"]["pending_tasks"] == ["对比 v0.8.5 与 v0.9.0 配置"]
    assert pre["source"]["event"] == "PreCompact"
    assert "待验证：Prefix Caching" not in pre["content"] or "关键事实" in pre["content"]

    # 重复压缩前事件去重
    proc_dup = _run_hook("pre_compact.py", pre_payload, env)
    assert proc_dup.stdout.strip() == ""
    assert len(manager.store.list_records("test-scope", "test-project", kinds=("working",))) == 1

    post_payload = {
        "session_id": "sess-comp",
        "turn_id": "t2",
        "summary": "压缩后保留：TTFT 增长根因已定位到 Prefix Caching 与 max_num_seqs。",
        "key_facts": ["TTFT 从 300ms 增至 420ms"],
        "record_ids": [pre["id"], "mem_missing"],
    }
    proc_post = _run_hook("post_compact.py", post_payload, env)
    assert proc_post.stdout.strip() == ""
    working2 = manager.store.list_records("test-scope", "test-project", kinds=("working",))
    assert len(working2) == 2
    post = next(r for r in working2 if r["title"].startswith("压缩后摘要（sess-comp）"))
    assert post["validation"] == "observation"
    assert {"post-compact", "working-memory", "compaction-summary"} <= set(post["tags"])
    assert "压缩后摘要：" in post["content"] and "保留事实：" in post["content"]
    assert post["metadata"]["hook"] == "PostCompact"
    assert post["source"]["event"] == "PostCompact"
    full_post = manager.get_record(post["id"])
    relations = {(l["from_record_id"], l["to_record_id"], l["relation"]) for l in full_post["links"]}
    assert (post["id"], pre["id"], "post_compact_evidence") in relations
    assert (post["id"], pre["id"], "compacts") in relations
    assert all(l["to_record_id"] != "mem_missing" for l in full_post["links"])


def test_stop_classifies_verified_and_hypothesis_with_dedupe(home: Path, manager: MemoryManager, proc_env):
    env = proc_env()
    payload = {
        "session_id": "sess-stop",
        "turn_id": "t3",
        "last_assistant_message": (
            "已确认：调整 max_num_seqs=512 后 continuous batching 排队时延下降，TTFT 恢复到 280ms。\n"
            "假设：NCCL 通信抖动可能影响尾部延迟，待验证。"
        ),
    }
    proc = _run_hook("stop.py", payload, env)
    assert proc.stdout.strip() == ""
    semantic = manager.store.list_records("test-scope", "test-project", kinds=("semantic",))
    verified = [r for r in semantic if r["validation"] == "verified"]
    hypotheses = [r for r in semantic if r["validation"] == "hypothesis"]
    assert len(verified) == 1 and len(hypotheses) == 1
    v = verified[0]
    assert v["title"].startswith("结论：")
    assert "调整 max_num_seqs=512" in v["content"]
    assert v["kind"] == "semantic"
    assert v["confidence"] == 0.85
    assert {"stop", "conclusion"} <= set(v["tags"])
    assert v["metadata"]["hook"] == "Stop" and v["metadata"]["classification"] == "verified"
    assert v["source"]["event"] == "Stop"
    h = hypotheses[0]
    assert h["title"].startswith("待验证假设：")
    assert "NCCL 通信抖动" in h["content"]
    assert h["confidence"] == 0.4
    assert {"stop", "hypothesis", "unverified"} <= set(h["tags"])
    assert h["metadata"]["classification"] == "hypothesis"

    # 重复 Stop 事件按内容去重
    proc_dup = _run_hook("stop.py", payload, env)
    assert proc_dup.stdout.strip() == ""
    semantic2 = manager.store.list_records("test-scope", "test-project", kinds=("semantic",))
    assert len(semantic2) == 2

    # 显式 verified_facts / hypotheses 字段优先保留
    proc_explicit = _run_hook(
        "stop.py",
        {
            "session_id": "sess-stop2",
            "turn_id": "t1",
            "verified_facts": ["已确认：显式事实记录用于测试"],
            "hypotheses": ["推测：显式假设内容用于测试"],
        },
        env,
    )
    assert proc_explicit.stdout.strip() == ""
    semantic3 = manager.store.list_records("test-scope", "test-project", kinds=("semantic",))
    assert any("显式事实记录用于测试" in r["content"] and r["validation"] == "verified" for r in semantic3)
    assert any("显式假设内容用于测试" in r["content"] and r["validation"] == "hypothesis" for r in semantic3)

    # 无可分类内容时不写入
    count_before = len(manager.store.list_records("test-scope", "test-project", statuses=("active",)))
    proc_none = _run_hook(
        "stop.py",
        {"session_id": "sess-stop-none", "turn_id": "t1", "last_assistant_message": "好的，已完成。"},
        env,
    )
    assert proc_none.stdout.strip() == ""
    count_after = len(manager.store.list_records("test-scope", "test-project", statuses=("active",)))
    assert count_after == count_before


def test_session_end_enqueues_and_drains_maintenance(home: Path, cfg: Config, manager: MemoryManager, proc_env):
    env = proc_env()
    a = manager.store_memory(title="重复记录 A", content="KV Cache 前缀缓存 命中率下降 根因 同内容用于合并", validation="verified")
    b = manager.store_memory(title="重复记录 B", content="KV Cache 前缀缓存 命中率下降 根因 同内容用于合并", validation="verified", dedupe=False)
    assert a["id"] != b["id"]
    assert len(manager.store.list_records("test-scope", "test-project", statuses=("active",))) == 2

    proc = _run_hook("session_end.py", {"session_id": "sess-end", "turn_id": "t1", "cwd": str(ROOT)}, env)
    assert proc.stdout.strip() == ""
    active = manager.store.list_records("test-scope", "test-project", statuses=("active",))
    assert len(active) == 1
    tasks = manager.store.list_maintenance(status="done")
    assert tasks and tasks[0]["task"] == "consolidate"
    assert tasks[0]["detail"]["merged_count"] == 1
    audit = manager.audit_log(limit=20)
    assert any(item["action"] == "session_end_maintenance" for item in audit)
    entry = next(item for item in audit if item["action"] == "session_end_maintenance")
    assert entry["actor"] == "hook"
    assert entry["detail"]["session_id"] == "sess-end"
    assert entry["detail"]["processed"] >= 1
    # 日志落盘记录 enqueued
    logs = read_hook_log(cfg, limit=10)
    assert logs and logs[-1]["event"] == "SessionEnd" and logs[-1]["status"] == "enqueued"


def test_hook_log_contains_no_prompt_content_or_secrets(home: Path, cfg: Config, manager: MemoryManager, proc_env):
    record = manager.store_memory(
        title="KV Cache 前缀缓存 根因",
        content="已确认：KV Cache 前缀缓存命中率下降导致 TTFT 增长 40%，根因是块大小变化。",
        validation="verified",
    )
    env = proc_env()
    secret = "sk-live-secret-abc1234567890"
    prompt = f"请分析 KV Cache 前缀缓存 命中率下降 根因，api_key={secret}"
    proc = _run_hook("retrieve.py", {"session_id": "sess-sec", "turn_id": "1", "cwd": str(ROOT), "prompt": prompt}, env)
    out = _hook_output(proc)
    assert "KV Cache 前缀缓存命中率下降" in out["additionalContext"]
    log_path = cfg.hooks_log_path
    raw = log_path.read_text(encoding="utf-8")
    entries = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert entries and entries[-1]["event"] == "UserPromptSubmit"
    assert entries[-1]["trace_id"].startswith("hk_")
    assert entries[-1]["record_ids"] == [record["id"]]
    assert "latency_ms" in entries[-1]
    assert secret not in raw
    assert "api_key" not in raw
    assert "KV Cache 前缀缓存命中率下降" not in raw
    assert "请分析" not in raw
    assert redact_text(prompt).text not in raw


def test_hook_timeout_and_internal_error_fail_open_in_process(make_config, monkeypatch, capsys):
    import semantic_memory.hook as hook_mod

    cfg = make_config(hook_timeout_seconds=0.2)

    class SlowManager:
        def __init__(self, config: Config) -> None:
            self.config = config
            self.current_trace_id = ""

        def build_context(self, *args, **kwargs):
            time.sleep(1.0)
            return {"context": "never"}

        def close(self) -> None:
            pass

    monkeypatch.setattr(hook_mod, "MemoryManager", SlowManager)
    started = time.perf_counter()
    out = execute_hook("UserPromptSubmit", {"session_id": "sess-slow", "prompt": "KV Cache 根因"}, cfg)
    elapsed = time.perf_counter() - started
    assert out is None
    assert elapsed < 0.9
    assert "超时" in capsys.readouterr().err
    logs = read_hook_log(cfg, limit=10)
    assert logs[-1]["event"] == "UserPromptSubmit" and logs[-1]["status"] == "timeout"
    assert logs[-1]["timeout_seconds"] == 0.2

    class BrokenManager:
        def __init__(self, config: Config) -> None:
            self.config = config
            self.current_trace_id = ""

        def build_context(self, *args, **kwargs):
            raise RuntimeError("boom-secret-detail")

        def close(self) -> None:
            pass

    monkeypatch.setattr(hook_mod, "MemoryManager", BrokenManager)
    out_err = execute_hook("UserPromptSubmit", {"session_id": "sess-err", "prompt": "KV Cache 根因"}, cfg)
    assert out_err is None
    err = capsys.readouterr().err
    assert "RuntimeError" in err
    logs_err = read_hook_log(cfg, limit=10)
    assert logs_err[-1]["status"] == "error"
    assert "RuntimeError" in logs_err[-1]["error"]
    # 未开启 debug 时日志不包含内部细节/堆栈
    assert "Traceback" not in err


def test_end_to_end_hook_inject_mcp_search_stop_writeback_next_turn_recall(home: Path, cfg: Config, manager: MemoryManager, proc_env):
    env = proc_env(profile="readwrite")
    seed = manager.store_memory(
        title="KV Cache 前缀缓存 命中率下降 根因",
        content="已确认：KV Cache 前缀缓存命中率下降导致 TTFT 增长 40%，根因是 v0.9.0 升级后 prefix caching 块大小变更。",
        validation="verified",
        confidence=0.95,
    )

    # 1) 用户提交 prompt：Hook 自动注入已验证记忆
    prompt = "请分析最近 vLLM 升级后 KV Cache 前缀缓存 命中率下降 导致 TTFT 增长 40% 的根因"
    prompt_proc = _run_hook("retrieve.py", {"session_id": "sess-e2e", "turn_id": "turn-1", "cwd": str(ROOT), "prompt": prompt}, env)
    ctx = _hook_output(prompt_proc)["additionalContext"]
    assert ctx.startswith(PROMPT_PREAMBLE)
    assert "v0.9.0" in ctx and "KV Cache 前缀缓存命中率下降" in ctx
    assert seed["id"] in ctx

    # 2) MCP stdio 子进程只读检索命中同一记录（readwrite 档位）
    init_msg = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}}}
    search_msg = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "memory_search", "arguments": {"query": "KV Cache 前缀缓存 命中率下降 根因", "top_k": 5, "trace_id": "trace-e2e-hook"}},
    }
    mcp = subprocess.run(
        [sys.executable, "-m", "semantic_memory.mcp_server"],
        input=json.dumps(init_msg, ensure_ascii=False) + "\n" + json.dumps(search_msg, ensure_ascii=False) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT),
        env=env,
        timeout=60,
    )
    assert mcp.returncode == 0, mcp.stderr
    assert "Traceback" not in mcp.stderr
    mcp_lines = [json.loads(line) for line in mcp.stdout.splitlines() if line.strip()]
    assert len(mcp_lines) == 2 and all(obj["jsonrpc"] == "2.0" for obj in mcp_lines)
    search_payload = json.loads(mcp_lines[1]["result"]["content"][0]["text"])
    assert seed["id"] in [r["id"] for r in search_payload["results"]]
    assert search_payload["trace_id"] == "trace-e2e-hook"

    # 3) Stop Hook 写回：已确认结论写 verified，推测写 hypothesis
    stop_msg = (
        "已确认：调整 max_num_seqs=512 后 continuous batching 排队时延下降，TTFT 恢复到 280ms。\n"
        "假设：NCCL 通信抖动可能影响尾部延迟，待验证。"
    )
    stop_proc = _run_hook("stop.py", {"session_id": "sess-e2e", "turn_id": "turn-2", "last_assistant_message": stop_msg}, env)
    assert stop_proc.stdout.strip() == ""
    records = manager.store.list_records("test-scope", "test-project", statuses=("active",))
    stop_verified = [r for r in records if r["metadata"].get("hook") == "Stop" and r["validation"] == "verified"]
    stop_hypothesis = [r for r in records if r["metadata"].get("hook") == "Stop" and r["validation"] == "hypothesis"]
    assert len(stop_verified) == 1 and "max_num_seqs=512" in stop_verified[0]["content"]
    assert len(stop_hypothesis) == 1 and "NCCL 通信抖动" in stop_hypothesis[0]["content"]

    # 4) 下一轮 user prompt：自动注入只用 verified 结论，不召回 hypothesis
    recall_query = "已确认 max_num_seqs=512 continuous batching 排队时延下降 TTFT 恢复到 280ms"
    recall_proc = _run_hook(
        "retrieve.py",
        {"session_id": "sess-e2e", "turn_id": "turn-3", "cwd": str(ROOT), "prompt": recall_query},
        env,
    )
    ctx2 = _hook_output(recall_proc)["additionalContext"]
    assert ctx2.startswith(PROMPT_PREAMBLE)
    assert "调整 max_num_seqs=512" in ctx2
    assert stop_verified[0]["id"] in ctx2
    assert "NCCL 通信抖动" not in ctx2
    assert stop_hypothesis[0]["id"] not in ctx2

    # 5) Hook 日志不含正文/密钥，且包含事件、trace_id 与延迟
    raw_log = cfg.hooks_log_path.read_text(encoding="utf-8")
    entries = [json.loads(line) for line in raw_log.splitlines() if line.strip()]
    events = {e["event"] for e in entries}
    assert {"UserPromptSubmit", "Stop"} <= events
    for entry in entries:
        assert entry["trace_id"].startswith("hk_")
        assert "latency_ms" in entry
    assert "NCCL 通信抖动" not in raw_log
    assert "max_num_seqs=512" not in raw_log
    assert seed["content"] not in raw_log
    assert prompt not in raw_log


def test_post_compact_links_most_recent_pre_compact_by_timestamp(home: Path, cfg: Config, manager: MemoryManager):
    for idx, summary in enumerate(
        [
            "第一次压缩前摘要：KV Cache 命中率下降。",
            "第二次压缩前摘要：Prefix Caching 根因定位。",
            "第三次压缩前摘要：max_num_seqs 调整结论。",
        ],
        start=1,
    ):
        execute_hook("PreCompact", {"session_id": "sess-ts", "summary": summary, "turn_id": f"t{idx}"}, cfg)
    pre_records = [
        r
        for r in manager.store.list_records("test-scope", "test-project", kinds=("working",), session_id="sess-ts")
        if (r.get("metadata") or {}).get("hook") == "PreCompact"
    ]
    assert len(pre_records) == 3
    ordered = sorted(pre_records, key=lambda r: r["id"])
    # 让 ID 最小者时间最新、ID 最大者最旧，与旧实现的 UUID 排序相反
    timestamps = {
        ordered[0]["id"]: ("2030-01-03T00:00:00.000Z", "2030-01-03T00:00:00.000Z"),
        ordered[1]["id"]: ("2030-01-02T00:00:00.000Z", "2030-01-02T00:00:00.000Z"),
        ordered[2]["id"]: ("2030-01-01T00:00:00.000Z", "2030-01-01T00:00:00.000Z"),
    }
    for rid, (created, updated) in timestamps.items():
        manager.store.conn.execute(
            "UPDATE memories SET created_at=?, updated_at=? WHERE id=?", (created, updated, rid)
        )
    manager.store.conn.commit()
    execute_hook(
        "PostCompact",
        {"session_id": "sess-ts", "summary": "压缩后摘要：保留最新两次压缩前的结论。", "turn_id": "t4"},
        cfg,
    )
    post_records = [
        r
        for r in manager.store.list_records("test-scope", "test-project", kinds=("working",), session_id="sess-ts")
        if (r.get("metadata") or {}).get("hook") == "PostCompact"
    ]
    assert len(post_records) == 1
    post = manager.get_record(post_records[0]["id"])
    compacts = {l["to_record_id"] for l in post["links"] if l["relation"] == "compacts"}
    assert compacts == {ordered[0]["id"], ordered[1]["id"]}
    assert ordered[2]["id"] not in compacts


def test_hook_internal_timeout_default_covers_example_timeouts():
    import json

    from conftest import ROOT

    cfg = Config()
    examples = json.loads((ROOT / "examples" / "hooks.json").read_text(encoding="utf-8"))
    timeouts = [
        item["timeout"]
        for event in examples["hooks"].values()
        for entry in event
        for item in entry.get("hooks", [])
    ]
    assert timeouts and max(timeouts) == 10
    assert cfg.hook_timeout_seconds >= max(timeouts)
    assert Config.from_env({}).hook_timeout_seconds == cfg.hook_timeout_seconds


def test_hook_log_fallback_redacts_when_json_reparse_fails(home: Path, make_config, monkeypatch):
    import semantic_memory.hook as hook_mod

    cfg = make_config()
    secret = "sk-fallbacksecret1234567890abcdef"
    real_json = hook_mod.json

    class _FailingLoadsJson:
        def __getattr__(self, name):
            return getattr(real_json, name)

        def loads(self, *args, **kwargs):
            raise ValueError("forced json reparse failure")

    monkeypatch.setattr(hook_mod, "json", _FailingLoadsJson())
    execute_hook(
        "PreCompact",
        {"session_id": "sess-log-fallback", "turn_id": "t1", "cwd": f"/tmp/{secret}"},
        cfg,
    )
    raw = cfg.hooks_log_path.read_text(encoding="utf-8")
    assert secret not in raw
    assert "REDACTED" in raw
    lines = [line for line in raw.splitlines() if line.strip()]
    parsed = real_json.loads(lines[-1])
    assert parsed["event"] == "PreCompact"


def test_hook_cli_scope_and_project_flags_override_env(home: Path, proc_env):
    import subprocess

    env = proc_env(scope="team-a", allowed_scopes="team-a", project="proj-a")
    payload = {
        "session_id": "sess-hook-flags",
        "turn_id": "t1",
        "summary": "带命令行 scope/project 标志的压缩前摘要。",
    }
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "hooks" / "pre_compact.py"),
            "--scope",
            "team-b",
            "--project-name",
            "proj-b",
        ],
        input=json.dumps(payload, ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT),
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == ""
    cfg_b = Config(home=home, scope="team-b", project="proj-b", allowed_scopes=("team-a", "team-b"), mcp_profile="readwrite")
    mgr_b = MemoryManager(cfg_b)
    cfg_a = Config(home=home, scope="team-a", project="proj-a", allowed_scopes=("team-a",), mcp_profile="readwrite")
    mgr_a = MemoryManager(cfg_a)
    try:
        recs_b = mgr_b.store.list_records("team-b", "proj-b", kinds=("working",))
        assert len(recs_b) == 1
        assert mgr_a.store.list_records("team-a", "proj-a", kinds=("working",)) == []
    finally:
        mgr_b.close()
        mgr_a.close()

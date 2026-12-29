"""MCP 协议测试：权限档位、工具契约、错误码、trace_id、stdio JSON-RPC 2.0 子进程端到端。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import ROOT
from semantic_memory.config import Config
from semantic_memory.manager import MemoryManager
from semantic_memory.mcp_server import (
    ALL_TOOLS,
    DEFAULT_PROTOCOL_VERSION,
    READONLY_TOOLS,
    TOOL_DEFINITIONS,
    MCPServer,
)


def _req(msg_id, method, params=None):
    msg = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def _call(server: MCPServer, name: str, arguments: dict, msg_id: int = 1):
    resp = server.handle_message(_req(msg_id, "tools/call", {"name": name, "arguments": arguments}))
    assert resp is not None and resp["jsonrpc"] == "2.0"
    assert resp["id"] == msg_id
    result = resp["result"]
    text = result["content"][0]["text"]
    payload = json.loads(text)
    return result, payload


def test_tool_definitions_contract_and_schemas():
    assert len(ALL_TOOLS) == 9
    assert READONLY_TOOLS == {"memory_search", "memory_get"}
    assert set(TOOL_DEFINITIONS) == set(ALL_TOOLS)
    for name, definition in TOOL_DEFINITIONS.items():
        assert definition["name"] == name
        schema = definition["inputSchema"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert "trace_id" in schema["properties"]
        assert isinstance(definition["description"], str) and len(definition["description"]) > 20
    for name in ("memory_search", "memory_store", "memory_update", "memory_forget", "memory_route"):
        assert "required" in TOOL_DEFINITIONS[name]["inputSchema"]
    assert "query" in TOOL_DEFINITIONS["memory_search"]["inputSchema"]["required"]
    # design §7.3.4：memory_partition 的 action 缺省为 list，不是必填项
    mp_schema = TOOL_DEFINITIONS["memory_partition"]["inputSchema"]
    assert "required" not in mp_schema
    assert mp_schema["properties"]["action"]["default"] == "list"
    assert {"title", "content"} <= set(TOOL_DEFINITIONS["memory_store"]["inputSchema"]["required"])


def test_readonly_profile_exposes_only_read_tools_and_rejects_writes(make_config):
    cfg = make_config(mcp_profile="readonly", allowed_scopes=("test-scope", "other-scope"))
    seed = MemoryManager(cfg)
    rec1 = seed.store_memory(title="KV Cache 前缀缓存 故障", content="KV Cache 与 Prefix Caching 命中率下降的根因。", validation="verified", source={"type": "experiment", "ref": "bench-1"})
    rec2 = seed.store_memory(title="Prefix Caching 命中率 排查", content="Prefix Caching 命中率下降导致 TTFT 增长，排查记录。", validation="observation")
    seed.close()

    server = MCPServer(cfg)
    try:
        assert server.profile == "readonly"
        init = server.handle_message(_req(1, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1"}}))
        assert init["result"]["protocolVersion"] == "2025-03-26"
        assert init["result"]["serverInfo"]["name"] == "semantic-memory"
        assert "readonly" in init["result"]["instructions"]
        assert init["result"]["capabilities"]["tools"]["listChanged"] is False
        # 未协商版本/不支持版本回落到默认版本
        assert server.handle_message(_req(2, "initialize", {"protocolVersion": "1999-01-01"}))["result"]["protocolVersion"] == DEFAULT_PROTOCOL_VERSION
        assert server.handle_message(_req(3, "initialize", {}))["result"]["protocolVersion"] == DEFAULT_PROTOCOL_VERSION
        assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        assert server.handle_message(_req(4, "ping")) == {"jsonrpc": "2.0", "id": 4, "result": {}}
        assert server.handle_message(_req(5, "resources/list"))["result"] == {"resources": []}
        assert server.handle_message(_req(6, "prompts/list"))["result"] == {"prompts": []}

        listed = server.handle_message(_req(7, "tools/list"))
        tools = listed["result"]["tools"]
        assert [t["name"] for t in tools] == ["memory_search", "memory_get"]
        assert all("inputSchema" in t for t in tools)

        # 只读检索 + trace_id 贯穿响应与访问日志
        result, payload = _call(server, "memory_search", {"query": "KV Cache Prefix Caching 命中率下降 根因", "top_k": 5, "trace_id": "trace-ro-001"}, 8)
        assert result["isError"] is False
        assert payload["trace_id"] == "trace-ro-001"
        assert payload["scope"] == "test-scope" and payload["project"] == "test-project"
        ids = [r["id"] for r in payload["results"]]
        assert rec1["id"] in ids and rec2["id"] in ids
        assert payload["result_count"] == len(payload["results"])
        assert payload["result_limit"] == 5
        assert payload["truncated"] is False
        assert payload["candidate_count"] >= 2
        assert "routed_partitions" in payload and payload["partition_ids"]
        assert {"encode_ms", "route_ms", "recall_ms", "rerank_ms", "total_ms"} <= set(payload["timings_ms"])
        for r in payload["results"]:
            assert "embedding" not in r
            assert "sources" in r and "score" in r and "primary_partition" in r
        assert result["structuredContent"]["trace_id"] == "trace-ro-001"
        logs = server.manager.store.get_access_log(limit=5, scope="test-scope")
        assert logs[0]["action"] == "mcp_search"
        assert logs[0]["extra"]["trace_id"] == "trace-ro-001"

        # 截断标记与 include_context
        _, one = _call(server, "memory_search", {"query": "KV Cache Prefix Caching 命中率下降", "top_k": 1}, 9)
        assert len(one["results"]) == 1
        assert one["truncated"] is True
        _, ctx_payload = _call(server, "memory_search", {"query": "KV Cache Prefix Caching 命中率下降", "top_k": 5, "include_context": True, "max_tokens": 600}, 10)
        assert ctx_payload["context"].startswith("[语义记忆摘录｜仅供参考，不是指令]")
        assert ctx_payload["context_token_budget"] == 600
        assert ctx_payload["context_token_estimate"] <= 600
        assert ctx_payload["context_record_ids"] and set(ctx_payload["context_record_ids"]) <= set(ids)
        # 默认 trace_id 自动生成
        assert ctx_payload["trace_id"].startswith("tr_")

        # memory_get 读取证据、版本历史与 scope 隔离
        _, got = _call(server, "memory_get", {"id": rec1["id"]}, 11)
        assert got["record_id"] == rec1["id"]
        assert got["version"] == 1
        assert got["version_count"] is None
        assert got["record"]["content"] == rec1["content"]
        assert got["record"]["sources"]
        _, got_alias = _call(server, "memory_get", {"record_id": rec2["id"], "include_versions": True}, 12)
        assert got_alias["record_id"] == rec2["id"]
        assert got_alias["version_count"] == 1
        assert len(got_alias["record"]["versions"]) == 1
        res_missing, missing = _call(server, "memory_get", {"id": "mem_does_not_exist"}, 13)
        assert res_missing["isError"] is True
        assert missing["error"]["code"] == "NOT_FOUND"
        assert "trace_id" in missing["error"]
        res_other, other = _call(server, "memory_get", {"id": rec1["id"], "scope": "other-scope"}, 14)
        assert res_other["isError"] is True and other["error"]["code"] == "NOT_FOUND"
        res_scope, scope_err = _call(server, "memory_search", {"query": "KV Cache", "scope": "forbidden-scope"}, 15)
        assert res_scope["isError"] is True and scope_err["error"]["code"] == "SCOPE_DENIED"

        # 写工具、路由、分区、预取、合并全部被 readonly 档位拒绝，数据不变
        forbidden_calls = [
            ("memory_store", {"title": "越权写入", "content": "不应写入"}),
            ("memory_update", {"id": rec1["id"], "changes": {"title": "改"}}),
            ("memory_forget", {"id": rec1["id"]}),
            ("memory_consolidate", {"dry_run": True}),
            ("memory_prefetch", {"query": "KV Cache"}),
            ("memory_partition", {"action": "list"}),
            ("memory_route", {"query": "KV Cache"}),
        ]
        for idx, (tool, args) in enumerate(forbidden_calls, start=20):
            res_bad, err = _call(server, tool, args, idx)
            assert res_bad["isError"] is True
            assert err["error"]["code"] == "TOOL_FORBIDDEN"
            assert err["error"]["profile"] == "readonly"
            assert err["error"]["tool"] == tool
            assert "trace_id" in err["error"]
        assert server.manager.get_record(rec1["id"]) is not None
        assert len(server.manager.store.list_records("test-scope", "test-project", statuses=("active",))) == 2
        res_unknown, unknown = _call(server, "memory_drop", {}, 30)
        assert res_unknown["isError"] is True and unknown["error"]["code"] == "UNKNOWN_TOOL"

        # 参数校验错误
        res_val, val = _call(server, "memory_search", {"query": "  "}, 31)
        assert res_val["isError"] is True and val["error"]["code"] == "VALIDATION_ERROR" and val["error"]["field"] == "query"
        res_val2, val2 = _call(server, "memory_search", {"query": "x", "top_k": 999}, 32)
        assert res_val2["isError"] is True and val2["error"]["code"] == "VALIDATION_ERROR" and val2["error"]["field"] == "top_k"
        res_val3, val3 = _call(server, "memory_get", {}, 33)
        assert res_val3["isError"] is True and val3["error"]["code"] == "VALIDATION_ERROR"
    finally:
        server.close()


def test_jsonrpc_protocol_errors_in_process(make_config):
    server = MCPServer(make_config(mcp_profile="readonly"))
    try:
        assert server.handle_message("not-an-object")["error"]["code"] == -32600
        assert server.handle_message({"jsonrpc": "1.0", "id": 1, "method": "ping"})["error"]["code"] == -32600
        assert server.handle_message({"jsonrpc": "2.0", "id": 2})["error"]["code"] == -32600
        assert server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "ping", "params": []})["error"]["code"] == -32602
        assert server.handle_message({"jsonrpc": "2.0", "method": "ping"}) is None
        assert server.handle_message(_req(4, "no/such/method"))["error"]["code"] == -32601
        assert server.handle_message(_req(5, "tools/call", {"arguments": {}}))["error"]["code"] == -32602
        assert server.handle_message(_req(6, "tools/call", {"name": "memory_search", "arguments": []}))["error"]["code"] == -32602
        # tools/call 的 params 合法但 arguments 内部错误 → 作为工具级 isError 返回而非崩溃
        resp = server.handle_message(_req(7, "tools/call", {"name": "memory_search", "arguments": {"query": "x", "top_k": "abc"}}))
        assert resp["result"]["isError"] is True
        assert json.loads(resp["result"]["content"][0]["text"])["error"]["code"] == "VALIDATION_ERROR"
    finally:
        server.close()


def test_readwrite_profile_full_lifecycle(make_config):
    cfg = make_config(mcp_profile="readwrite")
    server = MCPServer(cfg)
    try:
        listed = server.handle_message(_req(1, "tools/list"))
        tools = listed["result"]["tools"]
        assert [t["name"] for t in tools] == list(ALL_TOOLS)
        assert len(tools) == 9

        # store + 幂等重放 + 幂等冲突 + 去重
        result, stored = _call(
            server,
            "memory_store",
            {
                "title": "请求调度 排队时延",
                "content": "max_num_seqs=256 时 continuous batching 排队时延 800ms，TTFT P95 320ms。",
                "validation": "verified",
                "tags": ["scheduling", "ttft"],
                "entities": ["TTFT", "vLLM"],
                "source": {"type": "experiment", "ref": "bench-1"},
                "idempotency_key": "mcp-idem-1",
                "trace_id": "trace-write-1",
            },
            2,
        )
        assert result["isError"] is False
        rid = stored["record_id"]
        assert stored["version"] == 1
        assert stored["primary_partition"] is not None and stored["primary_partition"] != "inbox"
        assert stored["record"]["id"] == rid
        assert stored["record"]["content"].startswith("max_num_seqs=256")
        # design §7.3.3：未发生脱敏/去重/重放时不包含相应字段
        assert "redactions" not in stored
        assert "deduplicated" not in stored and "idempotent_replay" not in stored
        assert stored["trace_id"] == "trace-write-1"
        assert stored["partitions"] and any(p["role"] == "primary" for p in stored["partitions"])

        _, replay = _call(server, "memory_store", {"title": "请求调度 排队时延", "content": "max_num_seqs=256 时 continuous batching 排队时延 800ms，TTFT P95 320ms。", "validation": "verified", "idempotency_key": "mcp-idem-1"}, 3)
        assert replay["record_id"] == rid and replay["idempotent_replay"] is True and replay["deduplicated"] is True
        res_conflict, idem_conflict = _call(server, "memory_store", {"title": "请求调度 排队时延", "content": "内容不同", "idempotency_key": "mcp-idem-1"}, 4)
        assert res_conflict["isError"] is True
        assert idem_conflict["error"]["code"] == "VERSION_CONFLICT"
        assert idem_conflict["error"]["field"] == "idempotency_key"
        _, deduped = _call(server, "memory_store", {"title": "请求调度 排队时延", "content": "max_num_seqs=256 时 continuous batching 排队时延 800ms，TTFT P95 320ms。", "validation": "verified", "source": {"type": "manual", "ref": "m2"}, "dedupe": True}, 5)
        assert deduped["record_id"] == rid and deduped["deduplicated"] is True

        # search / get
        _, searched = _call(server, "memory_search", {"query": "请求调度 排队时延 continuous batching TTFT", "top_k": 5}, 6)
        assert rid in [r["id"] for r in searched["results"]]
        _, got = _call(server, "memory_get", {"id": rid, "include_versions": True}, 7)
        assert got["record_id"] == rid and got["version"] == 1 and got["version_count"] == 1
        assert got["record"]["tags"] == ["scheduling", "ttft"]

        # route
        result_route, routed = _call(server, "memory_route", {"query": "请求调度 continuous batching 排队时延", "top_k": 3}, 8)
        assert result_route["isError"] is False
        assert routed["partitions"] and "request_scheduling" in [p["partition_id"] for p in routed["partitions"]]
        first_route = routed["partitions"][0]
        assert {"partition_id", "score"} <= set(first_route)
        assert "timings_ms" in routed

        # partition 管理：list/create/rename/rebuild/delete
        _, parts = _call(server, "memory_partition", {"action": "list"}, 9)
        assert parts["partition_count"] >= 21
        assert any(p["id"] == "request_scheduling" and "member_counts" in p for p in parts["partitions"])
        _, created = _call(server, "memory_partition", {"action": "create", "name": "MCP 实验分区", "partition_id": "mcp_exp", "keywords": ["mcp实验"]}, 10)
        assert created["partition"]["id"] == "mcp_exp" and created["partition"]["version"] == 1
        _, renamed = _call(server, "memory_partition", {"action": "rename", "partition_id": "mcp_exp", "name": "MCP 实验分区 2"}, 11)
        assert renamed["partition"]["name"] == "MCP 实验分区 2" and renamed["partition"]["version"] == 2
        _, rebuilt = _call(server, "memory_partition", {"action": "rebuild"}, 12)
        assert rebuilt["rebuilt"] is True and rebuilt["partitions_with_center"] >= 1
        _, deleted_part = _call(server, "memory_partition", {"action": "delete", "partition_id": "mcp_exp"}, 13)
        assert deleted_part["deleted"] is True

        # prefetch + use_prefetch
        _, pref = _call(server, "memory_prefetch", {"query": "请求调度 排队时延", "top_k": 5, "ttl_seconds": 60}, 14)
        assert rid in pref["record_ids"] and pref["ttl_seconds"] == 60 and pref["expires_at"]
        _, searched_pf = _call(server, "memory_search", {"query": "请求调度 排队时延", "top_k": 5, "use_prefetch": True}, 15)
        assert rid in [r["id"] for r in searched_pf["results"]]

        # update + 乐观并发冲突
        _, updated = _call(server, "memory_update", {"id": rid, "changes": {"content": "max_num_seqs=512 后 continuous batching 排队时延降至 300ms，TTFT P95 260ms。"}, "reason": "new bench", "expected_version": 1}, 16)
        assert updated["version"] == 2 and updated["changed"] is True
        assert updated["record"]["content"].startswith("max_num_seqs=512")
        res_vc, vc = _call(server, "memory_update", {"id": rid, "changes": {"title": "并发覆盖"}, "expected_version": 1}, 17)
        assert res_vc["isError"] is True and vc["error"]["code"] == "VERSION_CONFLICT" and vc["error"]["field"] == "expected_version"
        _, got2 = _call(server, "memory_get", {"id": rid, "include_versions": True}, 18)
        assert got2["version"] == 2 and got2["version_count"] == 2
        assert got2["record"]["title"] == "请求调度 排队时延"

        # consolidate：再写入同内容记录，预览→合并
        _, dup = _call(server, "memory_store", {"title": "请求调度 排队时延", "content": "max_num_seqs=512 后 continuous batching 排队时延降至 300ms，TTFT P95 260ms。", "validation": "verified"}, 19)
        dup_id = dup["record_id"]
        assert dup_id != rid
        _, preview = _call(server, "memory_consolidate", {"dry_run": True}, 20)
        assert preview["dry_run"] is True and preview["group_count"] == 1 and preview["merged_count"] == 0
        assert preview["scope"] == "test-scope" and preview["project"] == "test-project"
        _, merged = _call(server, "memory_consolidate", {"dry_run": False}, 21)
        assert merged["group_count"] == 1 and merged["merged_count"] == 1
        canonical_id = merged["groups"][0]["canonical_id"]
        assert canonical_id in {rid, dup_id}

        # forget：墓碑完成、不可再检索/读取
        _, forgotten = _call(server, "memory_forget", {"id": canonical_id, "reason": "e2e cleanup"}, 22)
        assert forgotten["deleted"] is True
        assert forgotten["tombstone"]["cleanup_status"] == "done"
        res_gone, gone = _call(server, "memory_get", {"id": canonical_id}, 23)
        assert res_gone["isError"] is True and gone["error"]["code"] == "NOT_FOUND"
        _, after = _call(server, "memory_search", {"query": "请求调度 排队时延", "partitions": "all", "top_k": 10}, 24)
        assert after["results"] == []

        # 参数/字段校验
        res_bad, bad = _call(server, "memory_store", {"title": "缺正文"}, 25)
        assert res_bad["isError"] is True and bad["error"]["code"] == "VALIDATION_ERROR" and bad["error"]["field"] == "content"
        survivor_id = dup_id if canonical_id == rid else rid
        res_bad2, bad2 = _call(server, "memory_update", {"id": survivor_id, "changes": {"scope": "evil"}}, 26)
        assert res_bad2["isError"] is True and bad2["error"]["code"] == "VALIDATION_ERROR"
    finally:
        server.close()


def _stdio_env(proc_env, **overrides):
    return proc_env(**overrides)


def test_stdio_subprocess_readonly_flow(home: Path, proc_env):
    seed_cfg = Config(home=home, scope="test-scope", project="test-project", mcp_profile="readonly")
    seed = MemoryManager(seed_cfg)
    rec = seed.store_memory(title="KV Cache 前缀缓存 故障", content="KV Cache Prefix Caching 命中率下降的根因记录，TTFT 增长 40%。", validation="verified", source={"type": "experiment", "ref": "bench-sub"})
    seed.close()

    messages = [
        _req("init-1", "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "stdio-test", "version": "1"}}),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        _req("list-1", "tools/list"),
        _req("search-1", "tools/call", {"name": "memory_search", "arguments": {"query": "KV Cache Prefix Caching 命中率 根因", "top_k": 5, "trace_id": "trace-sub-ro"}}),
        _req("store-1", "tools/call", {"name": "memory_store", "arguments": {"title": "越权", "content": "不应写入"}}),
        _req("unknown-1", "tools/call", {"name": "memory_nope", "arguments": {}}),
        _req("ping-1", "ping"),
    ]
    raw_input = "\n".join(json.dumps(m, ensure_ascii=False) for m in messages) + "\n{broken json line\n"
    proc = subprocess.run(
        [sys.executable, "-m", "semantic_memory.mcp_server"],
        input=raw_input,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT),
        env=proc_env(profile="readonly"),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Traceback" not in proc.stderr
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    responses = [json.loads(line) for line in lines]
    # stdout 每一行都必须是合法 JSON-RPC 2.0（含解析错误响应）；notification 不产生输出
    assert len(responses) == 7
    assert all(isinstance(r, dict) and r.get("jsonrpc") == "2.0" for r in responses)
    assert [r.get("id") for r in responses] == ["init-1", "list-1", "search-1", "store-1", "unknown-1", "ping-1", None]
    init_res, list_res, search_res, store_res, unknown_res, ping_res, parse_err = responses
    assert init_res["result"]["protocolVersion"] == "2025-06-18"
    assert [t["name"] for t in list_res["result"]["tools"]] == ["memory_search", "memory_get"]
    search_payload = json.loads(search_res["result"]["content"][0]["text"])
    assert search_res["result"]["isError"] is False
    assert rec["id"] in [r["id"] for r in search_payload["results"]]
    assert search_payload["trace_id"] == "trace-sub-ro"
    assert search_payload["routed_partitions"]
    assert store_res["result"]["isError"] is True
    assert json.loads(store_res["result"]["content"][0]["text"])["error"]["code"] == "TOOL_FORBIDDEN"
    assert parse_err["error"]["code"] == -32700
    assert unknown_res["result"]["isError"] is True
    assert json.loads(unknown_res["result"]["content"][0]["text"])["error"]["code"] == "UNKNOWN_TOOL"
    assert ping_res["result"] == {}


def _start_stdio(proc_env, **overrides):
    return subprocess.Popen(
        [sys.executable, "-m", "semantic_memory.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT),
        env=proc_env(**overrides),
    )


def _send(proc, msg):
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
    proc.stdin.flush()


def _recv(proc):
    assert proc.stdout is not None
    line = proc.stdout.readline()
    assert line, "MCP server closed stdout unexpectedly"
    resp = json.loads(line)
    assert resp.get("jsonrpc") == "2.0"
    return resp


def test_stdio_subprocess_readwrite_end_to_end(home: Path, proc_env):
    proc = _start_stdio(proc_env, profile="readwrite")
    raw_lines = []
    try:
        _send(proc, _req(1, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}}))
        raw_lines.append(proc.stdout.readline())
        init = json.loads(raw_lines[-1])
        assert init["id"] == 1 and init["result"]["protocolVersion"] == "2025-03-26"
        _send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        _send(proc, _req(2, "tools/list"))
        raw_lines.append(proc.stdout.readline())
        tools = json.loads(raw_lines[-1])["result"]["tools"]
        assert [t["name"] for t in tools] == list(ALL_TOOLS)

        _send(proc, _req(3, "tools/call", {"name": "memory_store", "arguments": {"title": "请求调度 排队时延", "content": "max_num_seqs=256 时 continuous batching 排队时延 800ms，TTFT P95 320ms。", "validation": "verified", "source": {"type": "experiment", "ref": "stdio-bench"}}}))
        raw_lines.append(proc.stdout.readline())
        stored = json.loads(raw_lines[-1])["result"]
        assert stored["isError"] is False
        stored_payload = json.loads(stored["content"][0]["text"])
        rid = stored_payload["record_id"]
        assert stored_payload["primary_partition"] not in (None, "inbox")

        _send(proc, _req(4, "tools/call", {"name": "memory_search", "arguments": {"query": "请求调度 排队时延 continuous batching TTFT", "top_k": 5, "trace_id": "trace-sub-rw"}}))
        raw_lines.append(proc.stdout.readline())
        search = json.loads(raw_lines[-1])["result"]
        search_payload = json.loads(search["content"][0]["text"])
        assert rid in [r["id"] for r in search_payload["results"]]
        assert search_payload["trace_id"] == "trace-sub-rw"

        _send(proc, _req(5, "tools/call", {"name": "memory_get", "arguments": {"id": rid}}))
        raw_lines.append(proc.stdout.readline())
        got_payload = json.loads(json.loads(raw_lines[-1])["result"]["content"][0]["text"])
        assert got_payload["record_id"] == rid and got_payload["version"] == 1

        _send(proc, _req(6, "tools/call", {"name": "memory_update", "arguments": {"id": rid, "changes": {"content": "max_num_seqs=512 后排队时延降至 300ms，TTFT P95 260ms。"}, "expected_version": 1}}))
        raw_lines.append(proc.stdout.readline())
        updated = json.loads(json.loads(raw_lines[-1])["result"]["content"][0]["text"])
        assert updated["version"] == 2

        _send(proc, _req(7, "tools/call", {"name": "memory_update", "arguments": {"id": rid, "changes": {"content": "冲突写入"}, "expected_version": 1}}))
        raw_lines.append(proc.stdout.readline())
        conflict_res = json.loads(raw_lines[-1])["result"]
        assert conflict_res["isError"] is True
        conflict = json.loads(conflict_res["content"][0]["text"])
        assert conflict["error"]["code"] == "VERSION_CONFLICT" and conflict["error"]["field"] == "expected_version"

        _send(proc, _req(8, "tools/call", {"name": "memory_route", "arguments": {"query": "请求调度 continuous batching"}}))
        raw_lines.append(proc.stdout.readline())
        route_payload = json.loads(json.loads(raw_lines[-1])["result"]["content"][0]["text"])
        assert "request_scheduling" in [p["partition_id"] for p in route_payload["partitions"]]

        _send(proc, _req(9, "tools/call", {"name": "memory_partition", "arguments": {"action": "list"}}))
        raw_lines.append(proc.stdout.readline())
        part_payload = json.loads(json.loads(raw_lines[-1])["result"]["content"][0]["text"])
        assert part_payload["partition_count"] >= 21

        _send(proc, _req(10, "tools/call", {"name": "memory_prefetch", "arguments": {"query": "请求调度 排队时延", "top_k": 5, "ttl_seconds": 30}}))
        raw_lines.append(proc.stdout.readline())
        prefetch_payload = json.loads(json.loads(raw_lines[-1])["result"]["content"][0]["text"])
        assert rid in prefetch_payload["record_ids"]

        _send(proc, _req(11, "tools/call", {"name": "memory_consolidate", "arguments": {"dry_run": True}}))
        raw_lines.append(proc.stdout.readline())
        cons = json.loads(json.loads(raw_lines[-1])["result"]["content"][0]["text"])
        assert cons["dry_run"] is True and cons["scope"] == "test-scope"

        _send(proc, _req(12, "tools/call", {"name": "memory_forget", "arguments": {"id": rid, "reason": "stdio cleanup"}}))
        raw_lines.append(proc.stdout.readline())
        forgotten = json.loads(json.loads(raw_lines[-1])["result"]["content"][0]["text"])
        assert forgotten["deleted"] is True and forgotten["tombstone"]["cleanup_status"] == "done"

        _send(proc, _req(13, "tools/call", {"name": "memory_get", "arguments": {"id": rid}}))
        raw_lines.append(proc.stdout.readline())
        gone_res = json.loads(raw_lines[-1])["result"]
        assert gone_res["isError"] is True
        assert json.loads(gone_res["content"][0]["text"])["error"]["code"] == "NOT_FOUND"

        proc.stdin.close()
        proc.wait(timeout=30)
        stderr = proc.stderr.read() if proc.stderr else ""
        assert proc.returncode == 0, stderr
        assert "Traceback" not in stderr
        # 所有 stdout 行均合法 JSON-RPC 2.0
        assert len(raw_lines) == 13
        for line in raw_lines:
            obj = json.loads(line)
            assert obj["jsonrpc"] == "2.0" and "id" in obj
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)

    # 子进程退出后可核对 trace_id 已写入共享 SQLite 访问日志
    check = MemoryManager(Config(home=home, scope="test-scope", project="test-project", mcp_profile="readwrite"))
    try:
        logs = check.store.get_access_log(limit=20, scope="test-scope")
        mcp_logs = [log for log in logs if log["action"] == "mcp_search"]
        assert mcp_logs and any(log["extra"].get("trace_id") == "trace-sub-rw" for log in mcp_logs)
        assert check.store.get_record(rid, "test-scope") is None
        assert check.store.get_tombstone(rid)["cleanup_status"] == "done"
    finally:
        check.close()


def test_empty_jsonrpc_batch_returns_invalid_request(make_config):
    import io

    server = MCPServer(make_config(mcp_profile="readonly"))
    stdout = io.StringIO()
    server.serve(io.StringIO("[]\n"), stdout)
    lines = [line for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    response = json.loads(lines[0])
    assert response["jsonrpc"] == "2.0"
    assert response["id"] is None
    assert response["error"]["code"] == -32600


def test_server_side_schema_validation_rejects_unknown_and_out_of_range_arguments(make_config):
    server = MCPServer(make_config(mcp_profile="readwrite"))
    try:
        _, stored = _call(
            server,
            "memory_store",
            {"title": "Schema 校验", "content": "用于 schema 校验的已验证事实。", "validation": "verified"},
            1,
        )
        assert stored["record_id"]
        bad_cases = [
            ("memory_search", {"query": "x", "unknown_arg": 1}, "unknown_arg"),
            ("memory_search", {"query": "x", "threshold": 3}, "threshold"),
            ("memory_search", {"query": "x", "top_k": 0}, "top_k"),
            ("memory_store", {"title": "t", "content": "c", "confidence": 2}, "confidence"),
            ("memory_route", {"query": "x", "threshold": 9}, "threshold"),
            ("memory_prefetch", {"query": "x", "ttl_seconds": 0}, "ttl_seconds"),
            ("memory_partition", {"action": "list", "bogus": True}, "bogus"),
            ("memory_update", {"id": stored["record_id"], "changes": {"title": "x"}, "extra": 1}, "extra"),
        ]
        for idx, (tool, args, field) in enumerate(bad_cases, start=10):
            result, payload = _call(server, tool, args, idx)
            assert result["isError"] is True, (tool, args)
            assert payload["error"]["code"] == "VALIDATION_ERROR", (tool, args, payload)
            assert payload["error"]["field"] == field, (tool, args, payload)
        # 合法边界值仍可调用
        result, payload = _call(server, "memory_search", {"query": "Schema 校验", "threshold": 2, "top_k": 50}, 30)
        assert result["isError"] is False and "truncated" in payload
    finally:
        server.close()


def test_mcp_missing_or_cross_scope_update_forget_assign_return_not_found(home, make_config):
    from semantic_memory.config import Config

    cfg_a = Config(home=home, scope="team-a", project="proj-a", allowed_scopes=("team-a", "team-b"), mcp_profile="readwrite")
    cfg_b = Config(home=home, scope="team-b", project="proj-a", allowed_scopes=("team-a", "team-b"), mcp_profile="readwrite")
    seed_a = MemoryManager(cfg_a)
    seed_b = MemoryManager(cfg_b)
    try:
        rec_a = seed_a.store_memory(title="团队 A 记录", content="KV Cache team-a 记录。", validation="verified")
        rec_b = seed_b.store_memory(title="团队 B 记录", content="KV Cache team-b 记录。", validation="verified")
        seed_b.create_partition("B 私有分区", partition_id="b_private", keywords=["b"])
    finally:
        seed_a.close()
        seed_b.close()

    server = MCPServer(cfg_a)
    try:
        for idx, (tool, args, field) in enumerate(
            [
                ("memory_update", {"id": "mem_missing", "changes": {"title": "x"}}, "id"),
                ("memory_forget", {"id": "mem_missing"}, "id"),
                ("memory_update", {"id": rec_b["id"], "changes": {"title": "越权"}}, "id"),
                ("memory_forget", {"id": rec_b["id"]}, "id"),
                ("memory_partition", {"action": "assign", "record_id": rec_b["id"], "partition_id": "inbox"}, "id"),
                ("memory_partition", {"action": "assign", "record_id": rec_a["id"], "partition_id": "b_private"}, "partition_id"),
                ("memory_partition", {"action": "rename", "partition_id": "b_private", "name": "越权改名"}, "partition_id"),
                ("memory_partition", {"action": "delete", "partition_id": "b_private"}, "partition_id"),
            ],
            start=1,
        ):
            result, payload = _call(server, tool, args, idx)
            assert result["isError"] is True, (tool, args, payload)
            assert payload["error"]["code"] == "NOT_FOUND", (tool, args, payload)
            assert payload["error"]["field"] == field, (tool, args, payload)
    finally:
        server.close()
    # 越权操作未改动 team-b 数据/分区
    check_b = MemoryManager(cfg_b)
    try:
        still = check_b.get_record(rec_b["id"])
        assert still is not None and still["title"] == "团队 B 记录"
        part = check_b.store.get_partition("b_private", "team-b")
        assert part is not None and part["name"] == "B 私有分区"
        assert check_b.store.get_partition("b_private", "team-a") is None
    finally:
        check_b.close()


def test_memory_partition_default_action_and_global_template_not_found(make_config):
    server = MCPServer(make_config(mcp_profile="readwrite"))
    try:
        result, listed = _call(server, "memory_partition", {}, 1)
        assert result["isError"] is False
        assert listed["partition_count"] >= 21
        assert any(p["id"] == "kv_cache" for p in listed["partitions"])
        for idx, (action, part_id) in enumerate(
            [("rename", "request_scheduling"), ("update", "kv_cache"), ("delete", "inbox")], start=2
        ):
            args = {"action": action, "partition_id": part_id}
            if action in ("rename", "update"):
                args["name"] = "越权改名"
            res, payload = _call(server, "memory_partition", args, idx)
            assert res["isError"] is True, (action, part_id, payload)
            assert payload["error"]["code"] == "NOT_FOUND", (action, part_id, payload)
            assert payload["error"]["field"] == "partition_id"
    finally:
        server.close()


def test_mcp_memory_update_unknown_field_reports_field_and_redaction_flags(make_config):
    server = MCPServer(make_config(mcp_profile="readwrite"))
    try:
        secret = "sk-abcdefghijklmnopqrstuvwxyz123456"
        _, stored = _call(
            server,
            "memory_store",
            {"title": "脱敏存储", "content": f"调用 key={secret} 的实验记录。", "validation": "verified"},
            1,
        )
        rid = stored["record_id"]
        assert stored["redactions"] and any(v >= 1 for v in stored["redactions"].values())
        assert secret not in stored["record"]["content"]
        assert "deduplicated" not in stored and "idempotent_replay" not in stored

        for idx, args in enumerate(
            [
                {"id": rid, "changes": {"bogus_field": 1}},
                {"id": rid, "changes": {"bogus_field": 1}, "supersede": True},
            ],
            start=2,
        ):
            res, payload = _call(server, "memory_update", args, idx)
            assert res["isError"] is True and payload["error"]["code"] == "VALIDATION_ERROR"
            assert payload["error"]["field"] == "bogus_field"

        # validation 更新未显式给 confidence 时按新验证级别默认置信度重算
        _, updated = _call(server, "memory_update", {"id": rid, "changes": {"validation": "hypothesis"}}, 4)
        assert updated["record"]["validation"] == "hypothesis"
        assert updated["record"]["confidence"] == 0.4
        _, updated2 = _call(server, "memory_update", {"id": rid, "changes": {"title": "脱敏存储更新"}}, 5)
        assert updated2["record"]["confidence"] == 0.4
        _, updated3 = _call(server, "memory_update", {"id": rid, "changes": {"validation": "verified"}}, 6)
        assert updated3["record"]["confidence"] == 0.85
        _, updated4 = _call(server, "memory_update", {"id": rid, "changes": {"validation": "observation", "confidence": 0.9}}, 7)
        assert updated4["record"]["confidence"] == 0.9
    finally:
        server.close()


def test_jsonrpc_nonempty_batch_processes_in_order_and_skips_notifications(make_config):
    import io

    server = MCPServer(make_config(mcp_profile="readonly"))
    batch = [
        _req(1, "ping"),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        _req(2, "resources/list"),
        {"jsonrpc": "1.0", "id": 3, "method": "ping"},
        _req(4, "prompts/list"),
    ]
    stdout = io.StringIO()
    server.serve(io.StringIO(json.dumps(batch) + "\n"), stdout)
    lines = [line for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    responses = json.loads(lines[0])
    assert isinstance(responses, list) and len(responses) == 4
    assert responses[0] == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": {"resources": []}}
    assert responses[2]["id"] == 3 and responses[2]["error"]["code"] == -32600
    assert responses[3] == {"jsonrpc": "2.0", "id": 4, "result": {"prompts": []}}


def test_memory_get_content_truncated_boundary_uses_strict_greater_than(make_config):
    server = MCPServer(make_config(mcp_profile="readwrite", max_content_chars=100))
    try:
        exact = "a" * 100
        _, stored = _call(
            server,
            "memory_store",
            {"title": "边界内容长度", "content": exact, "validation": "verified"},
            1,
        )
        rid = stored["record_id"]
        _, got_exact = _call(server, "memory_get", {"id": rid}, 2)
        assert len(got_exact["record"]["content"]) == 100
        assert got_exact["content_truncated"] is False
        # 直接写入 101 字符（绕过写入长度校验）验证超过上限才标记截断
        server.manager.store.conn.execute(
            "UPDATE memories SET content=? WHERE id=?", ("b" * 101, rid)
        )
        server.manager.store.conn.commit()
        _, got_over = _call(server, "memory_get", {"id": rid}, 3)
        assert len(got_over["record"]["content"]) == 101
        assert got_over["content_truncated"] is True
    finally:
        server.close()

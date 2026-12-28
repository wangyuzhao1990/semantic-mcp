"""Scope/Project 隔离、服务端白名单、缓存/审计隔离与分区中心隔离测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest

from semantic_memory.config import Config
from semantic_memory.manager import MemoryManager
from semantic_memory.security import ScopeError, ValidationError


def _open(home: Path, scope: str, project: str = "proj-a", allowed: tuple[str, ...] = ("team-a", "team-b")) -> MemoryManager:
    cfg = Config(home=home, scope=scope, project=project, allowed_scopes=allowed, mcp_profile="readwrite")
    return MemoryManager(cfg)


def test_scope_isolation_for_search_get_update_forget_and_prefetch(home: Path):
    a = _open(home, "team-a")
    b = _open(home, "team-b")
    try:
        rec_a = a.store_memory(title="KV Cache 前缀缓存 故障", content="team-a 的 KV Cache 命中率下降根因与修复结论。", validation="verified")
        rec_b = b.store_memory(title="KV Cache 前缀缓存 故障", content="team-b 的 KV Cache 命中率下降根因与修复结论。", validation="verified")
        assert rec_a["id"] != rec_b["id"]
        assert rec_a["scope"] == "team-a" and rec_b["scope"] == "team-b"

        res_a = a.search("KV Cache 前缀缓存 命中率下降 根因", top_k=10)
        res_b = b.search("KV Cache 前缀缓存 命中率下降 根因", top_k=10)
        assert [r["id"] for r in res_a] == [rec_a["id"]]
        assert [r["id"] for r in res_b] == [rec_b["id"]]
        assert all(r["scope"] == "team-a" for r in res_a)
        assert all(r["scope"] == "team-b" for r in res_b)
        # 全库/全分区检索也不能越权
        all_a = a.search("KV Cache", partitions="all", top_k=20)
        assert {r["id"] for r in all_a} == {rec_a["id"]}
        fallback_a = a.search("zzz 无关查询不会命中关键词", partitions="all", top_k=20)
        assert rec_b["id"] not in {r["id"] for r in fallback_a}

        # 跨 scope 按 id 读取 / 更新 / 删除都不可见
        assert b.get_record(rec_a["id"]) is None
        assert a.get_record(rec_b["id"]) is None
        with pytest.raises(ValidationError):
            b.update(rec_a["id"], {"title": "越权修改"})
        forget_cross = b.forget(rec_a["id"], reason="cross-scope")
        assert forget_cross["deleted"] is False
        assert a.get_record(rec_a["id"]) is not None

        # 预取缓存按 (scope, project, query_hash) 隔离
        q = "KV Cache 前缀缓存 命中率下降 根因"
        pf_a = a.prefetch(q, top_k=5)
        pf_b = b.prefetch(q, top_k=5)
        assert pf_a["record_ids"] == [rec_a["id"]]
        assert pf_b["record_ids"] == [rec_b["id"]]
        assert pf_a["query_hash"] == pf_b["query_hash"]
        assert a.store.get_prefetch("team-a", "proj-a", pf_a["query_hash"]) == [rec_a["id"]]
        assert b.store.get_prefetch("team-b", "proj-a", pf_b["query_hash"]) == [rec_b["id"]]
        assert a.store.get_prefetch("team-a", "proj-a", pf_b["query_hash"]) == [rec_a["id"]]
        via_prefetch_b = b.search_with_meta(q, use_prefetch=True, top_k=10)
        assert [r["id"] for r in via_prefetch_b["results"]] == [rec_b["id"]]
        assert all(r["scope"] == "team-b" for r in via_prefetch_b["results"])

        # 分区中心按 (scope, project) 隔离
        centers_a = a.store.get_partition_centers("team-a", "proj-a")
        centers_b = b.store.get_partition_centers("team-b", "proj-a")
        assert "kv_cache" in centers_a and "kv_cache" in centers_b
        assert a.store.get_partition_centers("team-a", "proj-b") == {}
        assert b.store.get_partition_centers("team-b", "proj-b") == {}

        # 访问日志指标按 scope 隔离
        metrics_a = a.access_metrics()
        metrics_b = b.access_metrics()
        assert metrics_a["total_calls"] >= 1 and metrics_b["total_calls"] >= 1
        assert metrics_a["total_calls"] != metrics_b["total_calls"] or metrics_a["actions"].get("prefetch", 0) == 1
        # 审计日志按 scope 隔离
        a.forget(rec_a["id"], reason="cleanup")
        audit_a = a.audit_log(limit=50)
        audit_b = b.audit_log(limit=50)
        assert audit_a and all(item["scope"] == "team-a" for item in audit_a)
        assert audit_b and all(item["scope"] == "team-b" for item in audit_b)
        assert any(item["action"] == "forget" for item in audit_a)
        assert not any(item["action"] == "forget" for item in audit_b)
        # 全局原始审计表仍可查到，但按 scope 过滤后互不可见
        all_audit = a.store.list_audit(None, limit=100)
        assert {item["scope"] for item in all_audit} >= {"team-a", "team-b"}
        assert not any(item["memory_id"] == rec_a["id"] for item in audit_b)
    finally:
        a.close()
        b.close()


def test_scope_whitelist_rejects_unconfigured_scope(home: Path):
    mgr = _open(home, "team-a", allowed=("team-a",))
    try:
        mgr.store_memory(title="团队 A 记录", content="KV Cache 记录", validation="verified")
        with pytest.raises(ScopeError):
            mgr.search("KV Cache", scope="team-b")
        with pytest.raises(ScopeError):
            mgr.store_memory(title="越权", content="x", scope="team-b")
        with pytest.raises(ScopeError):
            mgr.get_record("mem_x", scope="team-b")
        with pytest.raises(ScopeError):
            mgr.forget("mem_x", scope="team-b")
        with pytest.raises(ScopeError):
            mgr.prefetch("KV Cache", scope="team-b")
        with pytest.raises(ScopeError):
            mgr.audit_log(scope="team-b")
        with pytest.raises(ScopeError):
            mgr.access_metrics(scope="team-b")
        assert mgr.resolve_scope(None) == "team-a"
        assert mgr.resolve_scope("team-a") == "team-a"
    finally:
        mgr.close()


def test_cwd_project_is_only_a_filter_and_default_scope_cannot_be_escaped(home: Path):
    # 项目只是 scope 内的软过滤，不是权限边界：同一 scope 可通过 project="*" 查看全部项目
    a = _open(home, "team-a", project="proj-a")
    try:
        r_a = a.store_memory(title="KV Cache 项目 A", content="KV Cache 项目 A 的记录", project="proj-a", validation="verified")
        r_b = a.store_memory(title="KV Cache 项目 B", content="KV Cache 项目 B 的记录", project="proj-b", validation="verified")
        default = a.search("KV Cache 记录", top_k=10)
        assert {r["id"] for r in default} == {r_a["id"]}
        wildcard = a.search("KV Cache 记录", project="*", top_k=10)
        assert {r["id"] for r in wildcard} == {r_a["id"], r_b["id"]}
        only_b = a.search("KV Cache 记录", project="proj-b", top_k=10)
        assert {r["id"] for r in only_b} == {r_b["id"]}
        # 分区中心也是按项目隔离的
        assert "kv_cache" in a.store.get_partition_centers("team-a", "proj-a")
        assert "kv_cache" in a.store.get_partition_centers("team-a", "proj-b")
        assert a.store.get_partition_centers("team-a", "proj-c") == {}
        # 显式 project 必须是合法名字，不能借 project 参数逃逸
        with pytest.raises(ValidationError):
            a.search("KV Cache", project="../other")
    finally:
        a.close()


def test_seen_state_is_isolated_by_scope(home: Path):
    a = _open(home, "team-a")
    b = _open(home, "team-b")
    try:
        ra = a.store_memory(title="KV Cache 验证结论", content="KV Cache 前缀缓存验证结论 A", validation="verified")
        rb = b.store_memory(title="KV Cache 验证结论", content="KV Cache 前缀缓存验证结论 B", validation="verified")
        q = "KV Cache 前缀缓存 验证结论"
        ctx_a = a.build_context(q, top_n=3, session_id="sess-1", task_id="turn-1", max_tokens=800)
        assert ctx_a["record_ids"] == [ra["id"]]
        assert ctx_a["context"]
        # 同一 session_id/turn_id 在另一 scope 不受 seen 影响
        ctx_b = b.build_context(q, top_n=3, session_id="sess-1", task_id="turn-1", max_tokens=800)
        assert ctx_b["record_ids"] == [rb["id"]]
        assert rb["id"] not in ctx_a["record_ids"]
        # team-a 第二轮回执为空（已注入去重）
        ctx_a2 = a.build_context(q, top_n=3, session_id="sess-1", task_id="turn-1", max_tokens=800)
        assert ctx_a2["context"] == ""
        assert ctx_a2["record_ids"] == []
    finally:
        a.close()
        b.close()

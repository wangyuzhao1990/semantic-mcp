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


def test_partition_scope_ownership_blocks_cross_scope_access(home: Path):
    a = _open(home, "team-a")
    b = _open(home, "team-b")
    try:
        part_a = a.create_partition("A 分区", partition_id="a_exp", keywords=["a"])
        part_b = b.create_partition("B 分区", partition_id="b_exp", keywords=["b"])
        assert part_a["scope"] == "team-a" and part_b["scope"] == "team-b"
        assert part_a["id"] not in {p["id"] for p in b.list_partitions()}
        assert part_b["id"] not in {p["id"] for p in a.list_partitions()}
        # 全局默认模板对两个 scope 可见，但不属于任何单一 scope
        assert "kv_cache" in {p["id"] for p in a.list_partitions()}
        assert "kv_cache" in {p["id"] for p in b.list_partitions()}

        rec_a = a.store_memory(title="A 记录", content="KV Cache team-a 记录。", validation="verified", partition="a_exp")
        rec_b = b.store_memory(title="B 记录", content="KV Cache team-b 记录。", validation="verified", partition="b_exp")
        links_b_before = b.store.get_record_partitions(rec_b["id"], "team-b")

        # 跨 scope 的 rename / delete / assign / 指定父分区均拒绝且不触碰 B
        with pytest.raises(ValidationError):
            a.rename_partition("b_exp", name="越权改名")
        with pytest.raises(ValidationError):
            a.delete_partition("b_exp")
        with pytest.raises(ValidationError):
            a.create_partition("挂到 B 下", partition_id="a_child", parent_id="b_exp")
        with pytest.raises(ValidationError):
            a.assign_record(rec_b["id"], "inbox")
        with pytest.raises(ValidationError):
            a.assign_record(rec_a["id"], "b_exp")
        with pytest.raises(ValidationError):
            a.search("KV Cache", partition="b_exp")
        with pytest.raises(ValidationError):
            a.store.replace_record_partitions(
                rec_a["id"], [{"partition_id": "b_exp", "role": "primary", "similarity": 0.5}]
            )
        with pytest.raises(ValidationError):
            a.store.replace_record_partitions(
                rec_b["id"], [{"partition_id": "a_exp", "role": "primary", "similarity": 0.5}]
            )
        # B 的分区与记录链接保持不变
        assert b.store.get_partition("b_exp", "team-b")["name"] == "B 分区"
        assert b.store.get_record_partitions(rec_b["id"], "team-b") == links_b_before
        # 各 scope 的 partitions="all" 只包含自身可见分区与自身记录
        res_a = a.search("KV Cache", partitions="all", top_k=10)
        assert {r["id"] for r in res_a} == {rec_a["id"]}
        res_b = b.search("KV Cache", partitions="all", top_k=10)
        assert {r["id"] for r in res_b} == {rec_b["id"]}
        # 删除本 scope 分区只迁移本 scope 记录
        a.delete_partition("a_exp", reassign_to="inbox")
        assert a.store.get_partition("a_exp", "team-a") is None
        assert b.store.get_partition("b_exp", "team-b") is not None
        assert b.store.get_record_partitions(rec_b["id"], "team-b") == links_b_before
    finally:
        a.close()
        b.close()


def test_recluster_is_isolated_across_scopes(home: Path):
    a = _open(home, "team-a")
    b = _open(home, "team-b")
    try:
        topics = [
            ("KV Cache 显存 前缀缓存", "KV Cache 与 Prefix Caching 共享前缀，命中率下降。"),
            ("KV Cache 驱逐 策略", "KV Cache block 驱逐导致 TTFT 增长。"),
            ("PostgreSQL 表结构 索引", "PostgreSQL 数据库表结构与 pgvector 索引设计。"),
            ("React 前端 组件 缓存", "React 前端构建缓存与浏览器缓存策略。"),
        ]
        recs_a = [a.store_memory(title=t, content=c, validation="verified") for t, c in topics]
        recs_b = [b.store_memory(title=t, content=c, validation="verified") for t, c in topics]
        applied_b = b.recluster(k=2, apply=True, seed=0)
        links_b_before = {
            r["id"]: sorted((l["partition_id"], l["role"]) for l in b.store.get_record_partitions(r["id"], "team-b"))
            for r in recs_b
        }
        applied_a = a.recluster(k=2, apply=True, seed=0)
        # team-b 的自动分区仍归属 team-b，且链接不被 team-a recluster 破坏
        assert all(b.store.get_partition(pid)["scope"] == "team-b" for pid in applied_b["partition_ids"])
        assert all(a.store.get_partition(pid)["scope"] == "team-a" for pid in applied_a["partition_ids"])
        links_b_after = {
            r["id"]: sorted((l["partition_id"], l["role"]) for l in b.store.get_record_partitions(r["id"], "team-b"))
            for r in recs_b
        }
        assert links_b_after == links_b_before
        assert {r["id"] for r in b.search("KV Cache 数据库 前端", partitions="all", top_k=10)} == {
            r["id"] for r in recs_b
        }
        assert {r["id"] for r in a.search("KV Cache 数据库 前端", partitions="all", top_k=10)} == {
            r["id"] for r in recs_a
        }
    finally:
        a.close()
        b.close()


def test_partition_scope_migration_from_legacy_database(tmp_path: Path):
    import sqlite3
    from semantic_memory.store import MemoryStore

    db = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(str(db))
    conn.executescript(
        """
        CREATE TABLE partitions (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            parent_id TEXT,
            keywords TEXT NOT NULL DEFAULT '[]',
            routable INTEGER NOT NULL DEFAULT 1,
            is_system INTEGER NOT NULL DEFAULT 0,
            version INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        INSERT INTO partitions(id, name, description, parent_id, keywords, routable, is_system, version, created_at, updated_at)
        VALUES('custom_old', '旧自定义分区', '', NULL, '[]', 1, 0, 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        INSERT INTO partitions(id, name, description, parent_id, keywords, routable, is_system, version, created_at, updated_at)
        VALUES('inbox', '待整理', '', NULL, '[]', 0, 1, 1, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()
    store = MemoryStore(db, seed_default_partitions=False, default_scope="legacy-scope")
    try:
        cols = {row["name"] for row in store.conn.execute("PRAGMA table_info(partitions)").fetchall()}
        assert "scope" in cols
        assert store.get_partition("inbox")["scope"] == "*"
        assert store.get_partition("custom_old")["scope"] == "legacy-scope"
        assert store.get_partition("custom_old", "legacy-scope") is not None
        assert store.get_partition("custom_old", "other-scope") is None
    finally:
        store.close()


def test_partition_scope_migration_infers_owner_from_record_links(tmp_path: Path):
    import sqlite3

    home = tmp_path / "old-db"
    home.mkdir(parents=True, exist_ok=True)
    cfg_a = Config(home=home, scope="team-a", project="proj", allowed_scopes=("team-a", "team-b"), mcp_profile="readwrite")
    cfg_b = Config(home=home, scope="team-b", project="proj", allowed_scopes=("team-a", "team-b"), mcp_profile="readwrite")
    a = MemoryManager(cfg_a)
    b = MemoryManager(cfg_b)
    try:
        a.create_partition("A 旧分区", partition_id="legacy_a", keywords=["legacy"])
        b.create_partition("B 旧分区", partition_id="legacy_b", keywords=["legacy"])
        rec_a = a.store_memory(
            title="legacy A 记录", content="team-a legacy 记录内容。", validation="verified", partition="legacy_a"
        )
        rec_b = b.store_memory(
            title="legacy B 记录", content="team-b legacy 记录内容。", validation="verified", partition="legacy_b"
        )
    finally:
        a.close()
        b.close()
    # 模拟旧库：partitions 没有 scope 列
    conn = sqlite3.connect(str(cfg_a.db_path))
    conn.execute("ALTER TABLE partitions DROP COLUMN scope")
    conn.commit()
    conn.close()
    # 先由 team-a 打开旧库；legacy_b 仍应根据 record_partitions 推断归属 team-b
    first = MemoryManager(cfg_a)
    try:
        assert first.store.get_partition("legacy_a", "team-a") is not None
        assert first.store.get_partition("legacy_b", "team-b") is not None
        assert first.store.get_partition("legacy_b", "team-a") is None
        res_a = first.search("legacy 记录", partitions="all", top_k=10)
        assert {r["id"] for r in res_a} == {rec_a["id"]}
        assert "legacy_b" not in {p["id"] for p in first.list_partitions()}
        assert "legacy_a" in {p["id"] for p in first.list_partitions()}
    finally:
        first.close()
    second = MemoryManager(cfg_b)
    try:
        res_b = second.search("legacy 记录", partitions="all", top_k=10)
        assert {r["id"] for r in res_b} == {rec_b["id"]}
        assert second.store.get_partition("legacy_b", "team-b") is not None
        assert second.store.get_partition("legacy_a", "team-b") is None
    finally:
        second.close()


def test_store_forget_record_wrong_scope_does_not_delete_idempotency_keys(home: Path):
    mgr = _open(home, "team-b")
    try:
        rec = mgr.store_memory(
            title="跨 scope 保护记录",
            content="team-b 记录及其幂等键不得被 team-a 直接 store 路径删除。",
            validation="verified",
            idempotency_key="team-b-idem",
        )
        rid = rec["id"]
        # 错误 scope 直接调用 store.forget_record 不得删除记录或幂等键
        assert mgr.store.forget_record(rid, "team-a") is None
        assert mgr.store.get_record(rid, "team-b") is not None
        idem = mgr.store.get_idempotency("team-b", "team-b-idem")
        assert idem is not None and idem["memory_id"] == rid
        # 正确 scope 删除时返回实际版本行数并清理幂等键
        info = mgr.store.forget_record(rid, "team-b")
        assert info is not None and info["versions_deleted"] == 1
        assert mgr.store.get_record(rid, "team-b") is None
        assert mgr.store.get_idempotency("team-b", "team-b-idem") is None
    finally:
        mgr.close()


def test_rerank_uses_scope_filtered_partition_lexicon(home: Path):
    a = _open(home, "team-a")
    b = _open(home, "team-b")
    try:
        a.create_partition("专属词汇分区", partition_id="a_lex", keywords=["专属词汇"])
        candidate = {
            "id": "cand-1",
            "title": "专属 词汇",
            "content": "专属 词汇 说明",
            "validation": "verified",
            "vector_score": 0.5,
        }
        ranked_a = a.rerank("专属词汇", [candidate])[0]
        ranked_b = b.rerank("专属词汇", [candidate])[0]
        # team-b 的 rerank 词表不应包含 team-a 自定义分区的关键词，
        # 因此只有 bigram 命中，lexical 分（及总分）更高
        assert ranked_a["lexical_score"] < ranked_b["lexical_score"]
        assert ranked_a["score"] < ranked_b["score"]
        explicit_b = a.rerank("专属词汇", [candidate], scope="team-b")[0]
        assert explicit_b["lexical_score"] == ranked_b["lexical_score"]
    finally:
        a.close()
        b.close()

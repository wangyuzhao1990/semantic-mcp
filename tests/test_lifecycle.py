"""记忆生命周期：版本历史、supersede、失效/归档、幂等与去重、合并、墓碑删除与维护队列。"""

from __future__ import annotations

import pytest

from semantic_memory.manager import MemoryManager
from semantic_memory.security import ConflictError, ValidationError


def test_update_versions_optimistic_concurrency_and_history(manager: MemoryManager):
    rec = manager.store_memory(
        title="KV Cache 基线测试",
        content="Prefix Caching 命中率 68%，TTFT P95 320ms。",
        validation="verified",
        confidence=0.9,
        source={"type": "experiment", "ref": "bench-1"},
    )
    rid = rec["id"]
    assert rec["version"] == 1
    assert rec["content_hash"]

    updated = manager.update(rid, {"content": "Prefix Caching 命中率 21%，TTFT P95 450ms。"}, reason="rebench")
    assert updated["version"] == 2
    assert updated["content"].startswith("Prefix Caching 命中率 21%")
    assert updated["content_hash"] != rec["content_hash"]

    full = manager.get_record(rid, include_versions=True)
    assert full is not None
    versions = full["versions"]
    assert [v["version"] for v in versions] == [1, 2]
    assert versions[0]["status"] == "superseded"
    assert versions[0]["valid_to"] is not None
    assert "68%" in versions[0]["content"]
    assert versions[0]["change_reason"] == "store"
    assert versions[1]["status"] == "active"
    assert versions[1]["valid_to"] is None
    assert versions[1]["change_reason"] == "rebench"
    assert "21%" in versions[1]["content"]

    # 乐观并发：过旧版本号必须冲突
    with pytest.raises(ConflictError) as exc_info:
        manager.update(rid, {"content": "并发覆盖"}, expected_version=1)
    assert exc_info.value.field == "expected_version"
    assert "version=1" in str(exc_info.value) and "version=2" in str(exc_info.value)
    # 当前版本号可成功更新，version 继续递增
    v3 = manager.update(rid, {"tags": ["bench", "prefix"]}, expected_version=2)
    assert v3["version"] == 3
    assert v3["tags"] == ["bench", "prefix"]
    # content 未变时，旧版本快照仍逐个保留
    versions = manager.get_record(rid, include_versions=True)["versions"]
    assert [v["version"] for v in versions] == [1, 2, 3]
    assert [v["status"] for v in versions] == ["superseded", "superseded", "active"]

    with pytest.raises(ValidationError):
        manager.update(rid, {"scope": "evil"})
    with pytest.raises(ValidationError):
        manager.update(rid, {"project": "evil"})
    with pytest.raises(ValidationError):
        manager.update(rid, {"id": "mem_other"})
    with pytest.raises(ValidationError):
        manager.update(rid, {"no_such_field": 1})

    audit = manager.audit_log(memory_id=rid, limit=20)
    assert sum(1 for a in audit if a["action"] == "update") == 2


def test_supersede_creates_new_record_and_preserves_history(manager: MemoryManager):
    old = manager.store_memory(
        title="请求调度 参数",
        content="max_num_seqs=256 时排队时延稳定。",
        validation="verified",
        source={"type": "manual", "ref": "old"},
    )
    new = manager.update(old["id"], {"content": "max_num_seqs=512 后排队时延下降。"}, supersede=True, reason="new experiment", expected_version=1)
    assert new["id"] != old["id"]
    assert new["version"] == 1
    assert new["metadata"]["supersedes"] == old["id"]
    assert new["content"].startswith("max_num_seqs=512")
    old_now = manager.get_record(old["id"])
    assert old_now is not None
    assert old_now["status"] == "superseded"
    assert old_now["metadata"]["superseded_by"] == new["id"]
    # 新旧记录之间有 supersedes 关联
    links = manager.store.get_record(new["id"])["links"]
    assert any(l["to_record_id"] == old["id"] and l["relation"] == "supersedes" for l in links)
    # 默认检索只返回 active 的新记录
    results = manager.search("请求调度 max_num_seqs 排队时延", top_k=5)
    ids = [r["id"] for r in results]
    assert new["id"] in ids
    assert old["id"] not in ids
    # 历史版本仍可追溯
    assert [v["version"] for v in manager.get_record(old["id"], include_versions=True)["versions"]] == [1, 2]
    assert [v["version"] for v in manager.get_record(new["id"], include_versions=True)["versions"]] == [1]


def test_invalidate_and_archive_exclude_from_active_search(manager: MemoryManager):
    rec = manager.store_memory(title="GPU 通信 拓扑", content="NCCL 跨卡集合通信拓扑与 NCCL-504 排查。", validation="verified")
    inv = manager.invalidate(rec["id"], reason="环境已变更")
    assert inv["status"] == "invalidated"
    assert inv["version"] == 2
    assert manager.search("NCCL GPU 通信 拓扑", partitions="all", top_k=10) == []
    active = manager.store.list_records(manager.config.scope, manager.config.project, statuses=("active",))
    assert rec["id"] not in {r["id"] for r in active}
    with_inv = manager.store.list_records(manager.config.scope, manager.config.project, statuses=("invalidated",))
    assert [r["id"] for r in with_inv] == [rec["id"]]
    arc = manager.archive(rec["id"], reason="归档")
    assert arc["status"] == "archived"
    assert arc["version"] == 3
    assert manager.get_record(rec["id"])["status"] == "archived"
    assert manager.search("NCCL GPU 通信 拓扑", partitions="all", top_k=10) == []


def test_idempotency_key_and_content_hash_dedupe(manager: MemoryManager):
    first = manager.store_memory(
        title="PostgreSQL 表结构",
        content="memories 表与 memory_versions 表设计。",
        validation="verified",
        source={"type": "manual", "ref": "a"},
        idempotency_key="idem-1",
    )
    rid = first["id"]
    assert first["version"] == 1
    # 同 key + 同内容：重放原记录，不新增版本
    replay = manager.store_memory(
        title="PostgreSQL 表结构",
        content="memories 表与 memory_versions 表设计。",
        validation="verified",
        source={"type": "manual", "ref": "a"},
        idempotency_key="idem-1",
    )
    assert replay["id"] == rid
    assert replay["idempotent_replay"] is True
    assert replay["deduplicated"] is True
    assert replay["version"] == 1
    # 同 key + 不同内容：冲突
    with pytest.raises(ConflictError) as exc_info:
        manager.store_memory(
            title="PostgreSQL 表结构",
            content="完全不同的内容",
            validation="verified",
            idempotency_key="idem-1",
        )
    assert exc_info.value.field == "idempotency_key"
    # 新 key + 同内容 + dedupe=True：命中内容哈希去重，并追加来源
    deduped = manager.store_memory(
        title="PostgreSQL 表结构",
        content="memories 表与 memory_versions 表设计。",
        validation="verified",
        source={"type": "manual", "ref": "b"},
        idempotency_key="idem-2",
        dedupe=True,
    )
    assert deduped["id"] == rid
    assert deduped["deduplicated"] is True
    assert "idempotent_replay" not in deduped
    sources = manager.store.get_sources_map([rid])[rid]
    refs = {s.get("ref") for s in sources}
    assert {"a", "b"} <= refs
    # 相同内容不同 validation 不视为重复
    other = manager.store_memory(
        title="PostgreSQL 表结构",
        content="memories 表与 memory_versions 表设计。",
        validation="hypothesis",
        dedupe=True,
    )
    assert other["id"] != rid
    assert other["validation"] == "hypothesis"
    # 同 scope 下 idem_key 映射已落库
    idem = manager.store.get_idempotency(manager.config.scope, "idem-1")
    assert idem["memory_id"] == rid
    actions = [a["action"] for a in manager.audit_log(limit=50)]
    assert "store" in actions and "store_dedupe_hit" in actions


def test_redaction_applied_on_store_update_and_history(manager: MemoryManager):
    secret = "sk-abcdefghijklmnopqrstuvwxyz123456"
    rec = manager.store_memory(
        title="调用配置",
        content=f"使用 key={secret} 调用实验接口。",
        validation="verified",
    )
    assert secret not in rec["content"]
    assert "[REDACTED:" in rec["content"]
    assert rec["redactions"]
    updated = manager.update(rec["id"], {"content": f"新 token: ghp_abcdefghijklmnopqrstuvwxyz123456 仅本地。"}, reason="rotate")
    assert "ghp_" not in updated["content"]
    assert "[REDACTED:" in updated["content"]
    versions = manager.get_record(rec["id"], include_versions=True)["versions"]
    for v in versions:
        assert secret not in v["content"]
        assert "ghp_" not in v["content"]
    # 原始 SQLite 行与版本表都不包含明文
    row = manager.store.conn.execute("SELECT content FROM memories WHERE id=?", (rec["id"],)).fetchone()
    assert secret not in row["content"]
    vrows = manager.store.conn.execute("SELECT content FROM memory_versions WHERE memory_id=?", (rec["id"],)).fetchall()
    assert all(secret not in r["content"] and "ghp_" not in r["content"] for r in vrows)
    audit = manager.audit_log(memory_id=rec["id"], limit=10)
    assert all(secret not in str(a["detail"]) for a in audit)


def test_consolidate_dry_run_merges_sources_and_supersedes(manager: MemoryManager):
    low = manager.store_memory(
        title="KV Cache 驱逐 结论",
        content="驱逐策略从 LRU 改为优先级回收后命中率回升。",
        validation="observation",
        confidence=0.5,
        tags=["kv"],
        source={"type": "manual", "ref": "low"},
    )
    high = manager.store_memory(
        title="KV Cache 驱逐 结论",
        content="驱逐策略从 LRU 改为优先级回收后命中率回升。",
        validation="verified",
        confidence=0.95,
        tags=["prefix"],
        entities=["PagedAttention"],
        source={"type": "experiment", "ref": "high"},
    )
    assert low["id"] != high["id"]

    preview = manager.consolidate(dry_run=True)
    assert preview["dry_run"] is True
    assert preview["group_count"] == 1
    assert preview["merged_count"] == 0
    group = preview["groups"][0]
    assert group["canonical_id"] == high["id"]
    assert group["duplicate_ids"] == [low["id"]]
    assert group["source_count"] == 2
    assert manager.get_record(low["id"])["status"] == "active"

    nothing = manager.consolidate(by_hash=False, similarity_threshold=0.0)
    assert nothing["group_count"] == 0

    report = manager.consolidate()
    assert report["group_count"] == 1
    assert report["merged_count"] == 1
    canonical = manager.get_record(high["id"])
    assert canonical["status"] == "active"
    assert canonical["version"] == 2
    assert {"kv", "prefix"} <= set(canonical["tags"])
    assert "PagedAttention" in canonical["entities"]
    canonical_sources = manager.store.get_sources_map([high["id"]])[high["id"]]
    assert {s.get("ref") for s in canonical_sources} == {"low", "high"}
    duplicate = manager.get_record(low["id"])
    assert duplicate["status"] == "superseded"
    assert duplicate["metadata"]["consolidated_into"] == high["id"]
    links = manager.store.get_record(high["id"])["links"]
    assert any(l["to_record_id"] == low["id"] and l["relation"] == "consolidates" for l in links)
    audit_actions = [a["action"] for a in manager.audit_log(memory_id=high["id"], limit=20)]
    assert "consolidate" in audit_actions

    # 合并后 default 检索只返回 canonical
    results = manager.search("KV Cache 驱逐 优先级回收 命中率", partitions="all", top_k=10)
    assert [r["id"] for r in results] == [high["id"]]


def test_forget_tombstone_cleans_relations_versions_cache_and_audit(manager: MemoryManager):
    rid_keep = manager.store_memory(title="React 前端 缓存", content="Vite 构建缓存与浏览器缓存策略。", validation="verified")
    rec = manager.store_memory(
        title="KV Cache 前缀缓存 故障",
        content="KV Cache 与 Prefix Caching 命中率下降的根因记录。",
        validation="verified",
        source={"type": "experiment", "ref": "bench-x"},
    )
    rid = rec["id"]
    manager.update(rid, {"content": "KV Cache 与 Prefix Caching 命中率下降：更新后的根因记录。"}, reason="refine")
    manager.store.add_link(rid, rid_keep["id"], "evidence")
    pref = manager.prefetch(ids=[rid, rid_keep["id"]])
    assert set(pref["record_ids"]) == {rid, rid_keep["id"]}
    qh = pref["query_hash"]
    assert manager.store.get_prefetch(manager.config.scope, manager.config.project, qh) == pref["record_ids"]

    # 删除前：4 类派生数据都存在
    assert len(manager.get_record(rid, include_versions=True)["versions"]) == 2
    assert len(manager.store.get_sources_map([rid])[rid]) >= 1
    assert manager.store.get_record_partitions(rid, manager.config.scope)
    assert "kv_cache" in manager.store.get_partition_centers(manager.config.scope, manager.config.project)

    res = manager.forget(rid, reason="用户要求删除")
    assert res["deleted"] is True
    assert res["cleanup_resumed"] is False
    tomb = res["tombstone"]
    assert tomb["cleanup_status"] == "done"
    assert tomb["reason"] == "用户要求删除"
    assert tomb["version"] == 2
    assert tomb["content_hash"]
    cleanup = res["cleanup"]
    assert cleanup["deleted_versions"] == 2
    assert cleanup["prefetch_entries_purged"] >= 1
    assert cleanup["vector_cache_purged"] is True
    assert "kv_cache" in cleanup["partitions_rebuilt"]
    # 所有读取/检索路径立即不可见
    assert manager.get_record(rid) is None
    assert manager.get_record(rid, include_versions=True) is None
    hidden = manager.search("KV Cache Prefix Caching 命中率 根因", partitions="all", top_k=10)
    assert rid not in {r["id"] for r in hidden}
    assert rid_keep["id"] in {r["id"] for r in hidden}
    # 关系库全部清理
    assert manager.store.get_versions(rid) == []
    assert manager.store.get_sources_map([rid]).get(rid, []) == []
    assert manager.store.get_record_partitions(rid, manager.config.scope) == []
    assert not any(
        l["to_record_id"] == rid or l["from_record_id"] == rid
        for l in manager.store.get_record(rid_keep["id"])["links"]
    )
    # 预取缓存条目整条失效清除，分区中心重算
    assert manager.store.get_prefetch(manager.config.scope, manager.config.project, qh) is None
    counts = manager.store.partition_member_counts(manager.config.scope, manager.config.project)
    assert counts.get("kv_cache", {}).get("primary", 0) == 0
    # 审计保留删除凭据但不包含正文
    audit = manager.audit_log(memory_id=rid, limit=10)
    forget_audit = [a for a in audit if a["action"] == "forget"]
    assert len(forget_audit) == 1
    assert forget_audit[0]["detail"]["cleanup_status"] == "done"
    assert "命中率下降" not in str(forget_audit[0]["detail"])
    assert any(t["record_id"] == rid for t in manager.store.list_tombstones(manager.config.scope))
    # 幂等：再次删除返回 deleted=False，不重复写审计
    again = manager.forget(rid)
    assert again["deleted"] is False
    assert len([a for a in manager.audit_log(memory_id=rid, limit=10) if a["action"] == "forget"]) == 1


def test_forget_tombstone_hides_immediately_and_resumes_after_failure(manager: MemoryManager, monkeypatch: pytest.MonkeyPatch):
    rec = manager.store_memory(
        title="NCCL GPU 通信 超时",
        content="NCCL-504 跨卡通信超时根因与修复。",
        validation="verified",
    )
    rid = rec["id"]
    original = manager.store.forget_record

    def boom(*args, **kwargs):
        raise RuntimeError("simulated storage failure during cleanup")

    monkeypatch.setattr(manager.store, "forget_record", boom)
    with pytest.raises(RuntimeError):
        manager.forget(rid, reason="先写墓碑")
    # 清理中断：墓碑 pending，但记录已从读取/检索隐藏
    tomb = manager.store.get_tombstone(rid)
    assert tomb is not None and tomb["cleanup_status"] == "pending"
    assert manager.get_record(rid) is None
    assert manager.store.list_records(manager.config.scope, manager.config.project, statuses=("active",)) == []
    assert manager.search("NCCL GPU 通信 超时 NCCL-504", partitions="all", top_k=10) == []
    # 原始记录实际还在表中，等待续删
    assert manager.store.conn.execute("SELECT 1 FROM memories WHERE id=?", (rid,)).fetchone() is not None

    monkeypatch.setattr(manager.store, "forget_record", original)
    resumed = manager.forget(rid, reason="续删")
    assert resumed["deleted"] is True
    assert resumed["cleanup_resumed"] is True
    assert resumed["tombstone"]["cleanup_status"] == "done"
    assert manager.store.conn.execute("SELECT 1 FROM memories WHERE id=?", (rid,)).fetchone() is None
    assert manager.store.get_versions(rid) == []
    assert manager.get_record(rid) is None


def test_prefetch_cache_ttl_expiry(manager: MemoryManager):
    rec = manager.store_memory(title="软件版本 vLLM 升级", content="vLLM v0.8.5 升级到 v0.9.0 的配置变更。", validation="verified")
    pref = manager.prefetch("软件版本 vLLM 升级", ttl_seconds=60)
    assert rec["id"] in pref["record_ids"]
    qh = pref["query_hash"]
    assert manager.store.get_prefetch(manager.config.scope, manager.config.project, qh) == pref["record_ids"]
    # 人为把过期时间改到过去，验证惰性过期清理
    manager.store._execute(
        "UPDATE prefetch_cache SET expires_at=? WHERE scope=? AND project=? AND query_hash=?",
        ("2000-01-01T00:00:00.000Z", manager.config.scope, manager.config.project, qh),
    )
    assert manager.store.get_prefetch(manager.config.scope, manager.config.project, qh) is None
    row = manager.store.conn.execute(
        "SELECT 1 FROM prefetch_cache WHERE scope=? AND project=? AND query_hash=?",
        (manager.config.scope, manager.config.project, qh),
    ).fetchone()
    assert row is None


def test_maintenance_queue_enqueue_drain_and_scope_filter(make_config):
    other_scope = "other-scope"
    manager = MemoryManager(make_config(allowed_scopes=("test-scope", other_scope)))
    try:
        first = manager.store_memory(title="数据库 索引", content="PostgreSQL pgvector 索引优化方案。", validation="verified", source={"type": "manual", "ref": "m1"})
        second = manager.store_memory(title="数据库 索引", content="PostgreSQL pgvector 索引优化方案。", validation="verified", source={"type": "manual", "ref": "m2"})
        # 另一个 scope 的任务不应被当前 scope 的 drain 处理
        other_id = manager.enqueue_maintenance(scope=other_scope, project=manager.config.project, task="consolidate", session_id="s-other")
        t1 = manager.enqueue_maintenance(task="consolidate", session_id="sess-1", detail={"trigger": "SessionEnd"})
        t2 = manager.enqueue_maintenance(task="unknown_task", session_id="sess-1")
        pending = manager.store.list_maintenance(status="pending", limit=50)
        pending_ids = {item["id"] for item in pending}
        assert {t1, t2, other_id} <= pending_ids
        drained = manager.drain_maintenance(scope=manager.config.scope, project=manager.config.project, limit=10)
        statuses = {item["id"]: item["status"] for item in drained["tasks"]}
        assert statuses[t1] == "done"
        assert statuses[t2] == "skipped"
        assert other_id not in statuses
        # 当前 scope 的 consolidate 任务已合并重复记录
        assert drained["tasks"][0]["merged_count"] == 1
        active = manager.store.list_records(manager.config.scope, manager.config.project, statuses=("active",))
        assert len(active) == 1
        assert active[0]["id"] == first["id"]
        assert manager.get_record(second["id"])["status"] == "superseded"
        # 其他 scope 的任务仍 pending
        remaining = manager.store.list_maintenance(status="pending", limit=50)
        assert [item["id"] for item in remaining] == [other_id]
        # 指定 scope 的 drain 能处理它（无重复记录，合并 0 条）
        drained_other = manager.drain_maintenance(scope=other_scope, limit=10)
        assert [t["id"] for t in drained_other["tasks"]] == [other_id]
        assert drained_other["tasks"][0]["status"] == "done"
        done = manager.store.list_maintenance(status="done", limit=50)
        done_ids = {item["id"] for item in done}
        assert {t1, other_id} <= done_ids
    finally:
        manager.close()


def test_consolidate_canonical_is_deterministic_by_creation_order(tmp_path):
    """回归：canonical 必须按创建/插入顺序确定，不依赖随机 uuid，多次重放先写入者始终保留。"""
    from semantic_memory.config import Config

    for i in range(8):
        mgr = MemoryManager(Config(home=tmp_path / f"home-{i}", scope="test-scope", project="test-project", mcp_profile="readwrite"))
        try:
            first = mgr.store_memory(
                title="数据库 索引",
                content="PostgreSQL pgvector 索引优化方案。",
                validation="verified",
                source={"type": "manual", "ref": "m1"},
            )
            second = mgr.store_memory(
                title="数据库 索引",
                content="PostgreSQL pgvector 索引优化方案。",
                validation="verified",
                source={"type": "manual", "ref": "m2"},
            )
            report = mgr.consolidate()
            assert report["group_count"] == 1 and report["merged_count"] == 1
            assert report["groups"][0]["canonical_id"] == first["id"]
            active = mgr.store.list_records("test-scope", "test-project", statuses=("active",))
            assert [r["id"] for r in active] == [first["id"]]
            assert mgr.get_record(second["id"])["status"] == "superseded"
        finally:
            mgr.close()

    # 同一毫秒（created_at 相同）时按插入顺序 rowid 兜底
    mgr = MemoryManager(Config(home=tmp_path / "same-ms", scope="test-scope", project="test-project", mcp_profile="readwrite"))
    try:
        first = mgr.store_memory(title="数据库 索引", content="PostgreSQL pgvector 索引优化方案。", validation="verified", source={"type": "manual", "ref": "m1"})
        second = mgr.store_memory(title="数据库 索引", content="PostgreSQL pgvector 索引优化方案。", validation="verified", source={"type": "manual", "ref": "m2"})
        with mgr.store._lock:
            mgr.store.conn.execute(
                "UPDATE memories SET created_at=? WHERE id IN (?,?)",
                ("2026-01-01T00:00:00.000Z", first["id"], second["id"]),
            )
            mgr.store.conn.commit()
        report = mgr.consolidate()
        assert report["groups"][0]["canonical_id"] == first["id"]
        assert mgr.get_record(second["id"])["status"] == "superseded"
        active = mgr.store.list_records("test-scope", "test-project", statuses=("active",))
        assert [r["id"] for r in active] == [first["id"]]
    finally:
        mgr.close()


def test_update_persists_session_id_and_task_id(manager: MemoryManager):
    rec = manager.store_memory(
        title="会话归属记录",
        content="记录初始 session 与 task 归属。",
        validation="verified",
        session_id="sess-1",
        task_id="task-1",
    )
    assert rec["session_id"] == "sess-1" and rec["task_id"] == "task-1"
    updated = manager.update(rec["id"], {"session_id": "sess-2", "task_id": "task-2"}, reason="rebind")
    assert updated["session_id"] == "sess-2"
    assert updated["task_id"] == "task-2"
    # 直接读取 SQLite 当前行确认真实持久化（旧实现静默丢弃这两列）
    row = manager.store.conn.execute(
        "SELECT session_id, task_id FROM memories WHERE id=?", (rec["id"],)
    ).fetchone()
    assert row["session_id"] == "sess-2" and row["task_id"] == "task-2"
    versions = manager.get_record(rec["id"], include_versions=True)["versions"]
    assert versions[0]["session_id"] == "sess-1" and versions[0]["task_id"] == "task-1"
    assert versions[-1]["session_id"] == "sess-2" and versions[-1]["task_id"] == "task-2"


def test_forget_removes_idempotency_keys(manager: MemoryManager):
    rec = manager.store_memory(
        title="幂等键删除测试",
        content="该记录带幂等键写入，遗忘后键映射必须一并删除。",
        validation="verified",
        idempotency_key="idem-forget-1",
    )
    rid = rec["id"]
    assert manager.store.get_idempotency(manager.config.scope, "idem-forget-1")["memory_id"] == rid
    result = manager.forget(rid, reason="remove idempotency")
    assert result["deleted"] is True
    assert manager.store.get_idempotency(manager.config.scope, "idem-forget-1") is None
    # 键映射清除后，同 key 重新写入会创建新记录而非静默指向已删除记录
    again = manager.store_memory(
        title="幂等键删除测试",
        content="该记录带幂等键写入，遗忘后键映射必须一并删除。",
        validation="verified",
        idempotency_key="idem-forget-1",
    )
    assert again["id"] != rid
    assert not again.get("idempotent_replay")
    assert manager.store.get_idempotency(manager.config.scope, "idem-forget-1")["memory_id"] == again["id"]


def test_prefetch_direct_cache_path_vector_cache_and_prefetch_hits(manager: MemoryManager):
    rec1 = manager.store_memory(
        title="KV Cache 前缀缓存 命中率",
        content="KV Cache 与 Prefix Caching 命中率下降的根因记录。",
        validation="verified",
    )
    rec2 = manager.store_memory(
        title="KV Cache 驱逐 策略",
        content="KV Cache block 驱逐策略与显存回收记录。",
        validation="verified",
    )
    # 普通检索会装载进程内向量缓存
    manager.search("KV Cache 驱逐", partitions="all", top_k=10)
    assert rec1["id"] in manager._vector_cache and rec2["id"] in manager._vector_cache

    # 按 ids 预取：写入 ids 键缓存并预热向量缓存
    pref = manager.prefetch(ids=[rec1["id"]])
    assert pref["record_ids"] == [rec1["id"]]
    assert manager.store.get_prefetch(manager.config.scope, manager.config.project, pref["query_hash"]) == [rec1["id"]]
    manager._vector_cache.pop(rec1["id"], None)
    manager.prefetch(ids=[rec1["id"]])
    assert rec1["id"] in manager._vector_cache

    # 按 query 预取 top_k=1：检索 use_prefetch=True 命中缓存时直接对缓存 ID 集合打分，
    # 不再走分区召回（即使 rec2 也匹配查询，也只返回缓存中的 rec1）
    query = "KV Cache 前缀缓存 驱逐 策略"
    pf_query = manager.prefetch(query, top_k=1)
    assert pf_query["record_ids"] == [rec1["id"]]
    hit = manager.search_with_meta(query, use_prefetch=True, top_k=10)
    assert [r["id"] for r in hit["results"]] == [rec1["id"]]
    assert hit["prefetch_hits"] == 1
    # 日志也上报 prefetch_hits
    log = manager.store.get_access_log(limit=1, scope=manager.config.scope)[0]
    assert log["extra"]["prefetch_hits"] == 1

    # 按 query 预取 top_k=2 命中全部缓存候选
    pf_query2 = manager.prefetch(query, top_k=2)
    assert len(pf_query2["record_ids"]) == 2
    hit2 = manager.search_with_meta(query, use_prefetch=True, top_k=10)
    assert hit2["prefetch_hits"] == 2
    assert {r["id"] for r in hit2["results"]} == set(pf_query2["record_ids"])

    # 未命中预取（不同查询）回退普通分区召回，prefetch_hits 保持 0
    miss = manager.search_with_meta("PostgreSQL 数据库索引", use_prefetch=True, top_k=10)
    assert miss["prefetch_hits"] == 0

    # forget 同步清除向量缓存条目
    manager.forget(rec1["id"], reason="cleanup")
    assert rec1["id"] not in manager._vector_cache


def test_prefetch_shortcut_respects_explicit_partition_filters(manager: MemoryManager):
    from semantic_memory.store import query_hash

    rec_kv = manager.store_memory(
        title="KV Cache 前缀缓存 命中率",
        content="KV Cache 与 Prefix Caching 命中率下降的根因记录。",
        validation="verified",
        partition="kv_cache",
    )
    rec_pg = manager.store_memory(
        title="PostgreSQL 数据库 索引",
        content="PostgreSQL 数据库表结构与索引设计记录。",
        validation="verified",
        partition="database_design",
    )
    query = "KV Cache PostgreSQL 数据库"
    qh = query_hash(query)
    # 模拟预取缓存同时包含两个分区的记录
    manager.store.put_prefetch(
        manager.config.scope,
        manager.config.project,
        qh,
        [rec_kv["id"], rec_pg["id"]],
        300,
    )
    # 无显式分区过滤：走预取快捷路径返回缓存中的两条
    hit = manager.search_with_meta(query, use_prefetch=True, top_k=10)
    assert {r["id"] for r in hit["results"]} == {rec_kv["id"], rec_pg["id"]}
    assert hit["prefetch_hits"] == 2
    # 显式 partition / partitions 过滤优先，不得返回请求分区外的缓存记录
    only_kv = manager.search_with_meta(query, partition="kv_cache", use_prefetch=True, top_k=10)
    assert {r["id"] for r in only_kv["results"]} == {rec_kv["id"]}
    assert only_kv["prefetch_hits"] == 0
    only_pg = manager.search_with_meta(query, partitions=["database_design"], use_prefetch=True, top_k=10)
    assert {r["id"] for r in only_pg["results"]} == {rec_pg["id"]}
    assert only_pg["prefetch_hits"] == 0
    all_res = manager.search_with_meta(query, partitions="all", use_prefetch=True, top_k=10)
    assert {r["id"] for r in all_res["results"]} == {rec_kv["id"], rec_pg["id"]}
    assert all_res["prefetch_hits"] == 0


def test_update_validation_recomputes_confidence_unless_explicit(manager: MemoryManager):
    rec = manager.store_memory(
        title="验证级别与置信度",
        content="记录初始为 verified 且自定义置信度 0.95。",
        validation="verified",
        confidence=0.95,
    )
    rid = rec["id"]
    assert rec["confidence"] == 0.95
    # 仅改 validation：按新 validation 的默认置信度重算
    updated = manager.update(rid, {"validation": "hypothesis"})
    assert updated["validation"] == "hypothesis"
    assert updated["confidence"] == 0.4
    # 仅改其它字段：保留现有 confidence
    updated = manager.update(rid, {"title": "验证级别与置信度（标题更新）"})
    assert updated["confidence"] == 0.4
    updated = manager.update(rid, {"validation": "verified"})
    assert updated["confidence"] == 0.85
    # 显式提供 confidence 时以显式值为准
    updated = manager.update(rid, {"validation": "observation", "confidence": 0.9})
    assert updated["confidence"] == 0.9
    # supersede 路径同样重算
    superseded = manager.update(rid, {"validation": "hypothesis"}, supersede=True)
    assert superseded["confidence"] == 0.4


def test_forget_reports_actual_memory_versions_count(manager: MemoryManager):
    rec = manager.store_memory(
        title="版本清理计数",
        content="初始内容用于版本清理计数测试。",
        validation="verified",
    )
    rid = rec["id"]
    manager.update(rid, {"content": "第二次内容用于版本清理计数测试。"}, reason="v2")
    manager.update(rid, {"content": "第三次内容用于版本清理计数测试。"}, reason="v3")
    # 人为删除一个历史版本行，使「版本号」与「实际 memory_versions 行数」不同
    manager.store.conn.execute(
        "DELETE FROM memory_versions WHERE memory_id=? AND version=2", (rid,)
    )
    manager.store.conn.commit()
    before = manager.get_record(rid)
    assert before["version"] == 3
    res = manager.forget(rid, reason="count versions")
    assert res["deleted"] is True
    assert res["cleanup"]["deleted_versions"] == 2
    audit = manager.audit_log(memory_id=rid, limit=10)
    forget_audit = next(a for a in audit if a["action"] == "forget")
    assert forget_audit["detail"]["deleted_versions"] == 2
    assert forget_audit["detail"]["version"] == 3

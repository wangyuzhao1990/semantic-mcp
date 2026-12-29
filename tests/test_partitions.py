"""分区 CRUD、层级环检测、确定性 K-Means 与可选重聚类测试。"""

from __future__ import annotations

import pytest

from semantic_memory.manager import MemoryManager
from semantic_memory.partitions import kmeans, suggest_cluster_count
from semantic_memory.security import ValidationError


def test_kmeans_is_deterministic_and_clusters_obvious_groups():
    vectors = [
        [1.0, 0.0, 0.0],
        [0.95, 0.05, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.9, 0.1],
        [0.1, 0.0, 0.99],
        [0.0, 0.1, 0.99],
    ]
    r1 = kmeans(vectors, 3, seed=7)
    r2 = kmeans(vectors, 3, seed=7)
    assert r1["labels"] == r2["labels"]
    assert r1["centroids"] == r2["centroids"]
    assert r1["inertia"] == r2["inertia"]
    assert r1["iterations"] >= 1
    # 三组各 2 条且组内标签一致
    assert r1["labels"][0] == r1["labels"][1]
    assert r1["labels"][2] == r1["labels"][3]
    assert r1["labels"][4] == r1["labels"][5]
    assert len(set(r1["labels"])) == 3
    assert r1["inertia"] >= 0.0


def test_suggest_cluster_count_bounds():
    assert suggest_cluster_count(0) == 1
    assert suggest_cluster_count(1) == 1
    assert suggest_cluster_count(2) == 2
    assert suggest_cluster_count(4) == 2
    assert suggest_cluster_count(8) == 2
    assert suggest_cluster_count(10) == 3
    assert suggest_cluster_count(18) == 3
    assert suggest_cluster_count(50) == 5


def _seed_four(manager: MemoryManager) -> list[dict]:
    topics = [
        ("KV Cache 显存 前缀缓存", "KV Cache 与 Prefix Caching 共享前缀，命中率下降。"),
        ("KV Cache 驱逐 策略", "KV Cache block 驱逐导致 TTFT 增长。"),
        ("PostgreSQL 表结构 索引", "PostgreSQL 数据库表结构与 pgvector 索引设计。"),
        ("React 前端 组件 缓存", "React 前端构建缓存与浏览器缓存策略。"),
    ]
    return [manager.store_memory(title=t, content=c, validation="verified") for t, c in topics]


def test_partition_crud_and_audit(manager: MemoryManager):
    created = manager.create_partition("实验分区", partition_id="exp_part", description="临时实验", keywords=["实验", "临时"], parent_id="engineering_experience")
    assert created["id"] == "exp_part"
    assert created["version"] == 1
    assert created["is_system"] is False
    assert created["parent_id"] == "engineering_experience"
    with pytest.raises(ValidationError):
        manager.create_partition("重复", partition_id="exp_part")
    with pytest.raises(ValidationError):
        manager.create_partition("坏ID", partition_id="Bad-ID!")
    with pytest.raises(ValidationError):
        manager.create_partition("无父", partition_id="orphan_p", parent_id="missing_parent")

    listed = {p["id"]: p for p in manager.list_partitions()}
    assert listed["exp_part"]["member_counts"]["primary"] == 0
    assert listed["inbox"]["is_system"] is True

    updated = manager.rename_partition("exp_part", name="实验分区改名", keywords=["实验", "改名"], routable=True)
    assert updated["name"] == "实验分区改名"
    assert updated["keywords"] == ["实验", "改名"]
    assert updated["version"] == 2

    # 层级：exp_part -> child_exp，再尝试把 exp_part 挂到 child_exp 下形成环
    manager.create_partition("子实验", partition_id="child_exp", parent_id="exp_part")
    with pytest.raises(ValidationError):
        manager.rename_partition("exp_part", parent_id="child_exp")
    with pytest.raises(ValidationError):
        manager.rename_partition("exp_part", parent_id="exp_part")
    with pytest.raises(ValidationError):
        manager.delete_partition("exp_part")  # 存在子分区不可删
    with pytest.raises(ValidationError):
        manager.delete_partition("inbox")  # 系统分区不可删

    rec = manager.store_memory(title="实验记录", content="实验内容", partition="child_exp")
    assert rec["primary_partition"] == "child_exp"
    manager.delete_partition("child_exp", reassign_to="inbox")
    moved = manager.store.get_record(rec["id"])
    assert moved["primary_partition"] == "inbox"
    assert manager.store.get_partition("child_exp") is None
    result = manager.delete_partition("exp_part", reassign_to="inbox")
    assert result["deleted"] is True
    audit = [a["action"] for a in manager.store.list_audit(None, limit=50)]
    assert "partition_create" in audit and "partition_update" in audit and "partition_delete" in audit

    with pytest.raises(ValidationError):
        manager.memory_partition("bogus")


def test_recluster_preview_is_deterministic_and_apply_creates_auto_partitions(manager: MemoryManager):
    records = _seed_four(manager)
    preview1 = manager.recluster(k=2, apply=False, seed=0)
    preview2 = manager.recluster(k=2, apply=False, seed=0)
    assert preview1["applied"] is False
    assert preview1["clusters"] == preview2["clusters"]
    assert preview1["records_total"] == 4
    assert sum(c["size"] for c in preview1["clusters"]) == 4
    assert all(c["partition_id"] is None for c in preview1["clusters"])
    # 预览不创建自动分区
    assert not [p for p in manager.store.list_partitions() if p["parent_id"] == "auto_clusters"]
    # 预览不改动原主分区
    primaries_before = {r["id"]: manager.store.get_record(r["id"])["primary_partition"] for r in records}
    assert primaries_before[records[0]["id"]] == "kv_cache"

    applied = manager.recluster(k=2, apply=True, seed=0)
    assert applied["applied"] is True
    auto_ids = applied["partition_ids"]
    assert auto_ids == ["auto_cluster_1", "auto_cluster_2"]
    parent = manager.store.get_partition("auto_clusters")
    assert parent is not None and parent["routable"] is False
    after = {r["id"]: manager.store.get_record(r["id"]) for r in records}
    for r in records:
        assert after[r["id"]]["primary_partition"] in auto_ids
    # 相同主题的 KV 记录应聚到同一簇
    assert after[records[0]["id"]]["primary_partition"] == after[records[1]["id"]]["primary_partition"]
    # 自动聚类分区可被检索路由
    clusters = {c["partition_id"]: c["record_ids"] for c in applied["clusters"]}
    assert set(clusters[auto_ids[0]]) | set(clusters[auto_ids[1]]) == {r["id"] for r in records}

    # 再次 apply 会清理旧自动分区并重建
    applied2 = manager.recluster(k=3, apply=True, seed=1)
    assert applied2["partition_ids"] == ["auto_cluster_1", "auto_cluster_2", "auto_cluster_3"]
    assert manager.store.get_partition("auto_cluster_1") is not None
    audit_actions = [a["action"] for a in manager.store.list_audit(None, limit=100)]
    assert "partition_recluster" in audit_actions

    with pytest.raises(ValidationError):
        manager.recluster(k=0, apply=False)
    with pytest.raises(ValidationError):
        manager.recluster(k=99, apply=False)


def test_recluster_requires_at_least_two_records(manager: MemoryManager):
    manager.store_memory(title="唯一记录", content="KV Cache 单条")
    with pytest.raises(ValidationError):
        manager.recluster(k=1, apply=False)


def test_memory_partition_dispatch_actions(manager: MemoryManager):
    res = manager.memory_partition("list")
    assert len(res["partitions"]) == len(manager.store.list_partitions())
    res = manager.memory_partition("create", name="Dispatch 分区", partition_id="dispatch_p", keywords=["dispatch"])
    assert res["partition"]["id"] == "dispatch_p"
    res = manager.memory_partition("rename", partition_id="dispatch_p", name="Dispatch 分区 2")
    assert res["partition"]["name"] == "Dispatch 分区 2"
    rec = manager.store_memory(title="dispatch 记录", content="dispatch 关键词测试", partition="dispatch_p")
    res = manager.memory_partition("assign", record_id=rec["id"], partition_id="inbox")
    assert res["primary_partition"] == "inbox"
    res = manager.memory_partition("rebuild")
    assert res["rebuilt"] is True
    res = manager.memory_partition("delete", partition_id="dispatch_p")
    assert res["deleted"] is True


def test_recluster_is_stable_across_managers_and_insertion_orders(tmp_path):
    """回归：多次新建 manager、不同插入顺序重放时，相同数据 + seed 的聚类成员完全一致且同主题同簇。"""
    from semantic_memory.config import Config

    topics = [
        ("KV Cache 显存 前缀缓存", "KV Cache 与 Prefix Caching 共享前缀，命中率下降。"),
        ("KV Cache 驱逐 策略", "KV Cache block 驱逐导致 TTFT 增长。"),
        ("PostgreSQL 表结构 索引", "PostgreSQL 数据库表结构与 pgvector 索引设计。"),
        ("React 前端 组件 缓存", "React 前端构建缓存与浏览器缓存策略。"),
    ]
    baseline = None
    for i, order in enumerate([topics, list(reversed(topics)), topics]):
        mgr = MemoryManager(Config(home=tmp_path / f"replay-{i}", scope="test-scope", project="test-project", mcp_profile="readwrite"))
        try:
            stored = {}
            for title, content in order:
                rec = mgr.store_memory(title=title, content=content, validation="verified")
                stored[title] = rec["id"]
            preview = mgr.recluster(k=2, apply=False, seed=0)
            groups = sorted(
                sorted(title for title, rid in stored.items() if rid in set(cluster["record_ids"]))
                for cluster in preview["clusters"]
            )
            if baseline is None:
                baseline = groups
            else:
                assert groups == baseline
            kv_titles = {"KV Cache 显存 前缀缓存", "KV Cache 驱逐 策略"}
            kv_cluster = next(c for c in preview["clusters"] if stored["KV Cache 显存 前缀缓存"] in c["record_ids"])
            assert {stored[t] for t in kv_titles} <= set(kv_cluster["record_ids"])

            applied = mgr.recluster(k=2, apply=True, seed=0)
            preview_label = {rid: c["index"] for c in preview["clusters"] for rid in c["record_ids"]}
            after = {rid: mgr.store.get_record(rid)["primary_partition"] for rid in stored.values()}
            for rid, idx in preview_label.items():
                assert after[rid] == f"auto_cluster_{idx + 1}"
            assert applied["partition_ids"] == ["auto_cluster_1", "auto_cluster_2"]
        finally:
            mgr.close()


def test_recluster_isolates_scope_and_project_membership(manager: MemoryManager):
    scope = manager.config.scope
    proj_a = [
        manager.store_memory(
            title=t, content=c, validation="verified", project="proj-a"
        )
        for t, c in [
            ("KV Cache 显存 前缀缓存", "KV Cache 与 Prefix Caching 共享前缀，命中率下降。"),
            ("KV Cache 驱逐 策略", "KV Cache block 驱逐导致 TTFT 增长。"),
            ("PostgreSQL 表结构 索引", "PostgreSQL 数据库表结构与 pgvector 索引设计。"),
            ("React 前端 组件 缓存", "React 前端构建缓存与浏览器缓存策略。"),
        ]
    ]
    proj_b = [
        manager.store_memory(
            title=t, content=c, validation="verified", project="proj-b"
        )
        for t, c in [
            ("KV Cache 容量 规划", "KV Cache 显存容量规划与 prefix caching 命中率。"),
            ("请求调度 排队 时延", "continuous batching 与 max_num_seqs 排队时延。"),
            ("数据库 事务 隔离", "PostgreSQL 事务隔离级别与索引。"),
            ("前端 构建 缓存", "Vite 前端构建缓存与浏览器缓存。"),
        ]
    ]
    # 先重聚类 proj-b，再重聚类 proj-a（k 更小），proj-b 的链接与可检索性不得受影响
    res_b = manager.recluster(k=2, project="proj-b", seed=0)
    links_b_before = {
        r["id"]: sorted(
            (l["partition_id"], l["role"])
            for l in manager.store.get_record_partitions(r["id"], scope)
        )
        for r in proj_b
    }
    res_a = manager.recluster(k=1, project="proj-a", seed=0)
    assert res_a["partition_ids"] == ["auto_cluster_1"]
    # 旧 auto 分区若仍被 proj-b 引用则保留，不能被 proj-a 的 recluster 删除
    for pid in res_b["partition_ids"]:
        assert manager.store.get_partition(pid, scope) is not None
    links_b_after = {
        r["id"]: sorted(
            (l["partition_id"], l["role"])
            for l in manager.store.get_record_partitions(r["id"], scope)
        )
        for r in proj_b
    }
    assert links_b_after == links_b_before
    # proj-b 记录在 partitions="all" 与自身分区下仍可检索
    all_b = manager.search("KV Cache 数据库 请求调度 前端", partitions="all", project="proj-b", top_k=10)
    assert {r["id"] for r in all_b} == {r["id"] for r in proj_b}
    for pid in {p for links in links_b_before.values() for p, _ in links}:
        if not pid.startswith("auto_cluster_"):
            continue
        expected = {
            rid for rid, links in links_b_before.items() if any(p == pid for p, _ in links)
        }
        got = manager.search("缓存 显存 数据库 调度", partition=pid, project="proj-b", top_k=10)
        assert {r["id"] for r in got} == expected
    # proj-a 记录全部重新归属单一主分区且可检索
    assert {r["id"] for r in proj_a} <= {
        r["id"]
        for r in manager.search("KV Cache 数据库 前端", partitions="all", project="proj-a", top_k=10)
    }
    # 分区归属当前 scope
    for pid in res_a["partition_ids"] + res_b["partition_ids"]:
        assert manager.store.get_partition(pid)["scope"] == scope


def test_recluster_reassigns_records_that_lose_old_auto_partition(manager: MemoryManager):
    records = _seed_four(manager)
    applied = manager.recluster(k=3, apply=True, seed=0)
    assert "auto_cluster_3" in applied["partition_ids"]
    target = records[0]["id"]
    manager.store.replace_record_partitions(
        target, [{"partition_id": "auto_cluster_3", "role": "primary", "similarity": 0.5}]
    )
    # 模拟无向量记录（不参与聚类）：其旧自动分区在下次 recluster 后不再存在
    manager.store.conn.execute("UPDATE memories SET embedding=NULL WHERE id=?", (target,))
    manager.store.conn.commit()
    applied2 = manager.recluster(k=1, apply=True, seed=0)
    assert applied2["partition_ids"] == ["auto_cluster_1"]
    assert manager.store.get_partition("auto_cluster_3") is None
    links = manager.store.get_record_partitions(target, manager.config.scope)
    assert links and links[0]["role"] == "primary"
    assert links[0]["partition_id"] == "inbox"
    candidates = manager.store.get_partition_candidates("inbox", manager.config.scope, manager.config.project)
    assert target in {row["id"] for row in candidates}


def test_delete_partition_upgrades_existing_spill_target_to_primary(manager: MemoryManager):
    manager.create_partition("待删源分区", partition_id="src_p", keywords=["src"])
    rec_user = manager.store_memory(
        title="迁移主分区记录",
        content="源分区为主分区、目标分区已有 spill 的记录。",
        validation="verified",
        partition="src_p",
    )
    rec_target_primary = manager.store_memory(
        title="目标分区主分区记录",
        content="目标分区已是主分区、源分区为 spill 的记录。",
        validation="verified",
        partition="inbox",
    )
    scope = manager.config.scope
    manager.store.replace_record_partitions(
        rec_user["id"],
        [
            {"partition_id": "src_p", "role": "primary", "similarity": 0.9},
            {"partition_id": "inbox", "role": "spill", "similarity": 0.5, "spill_score": 0.4, "residual_orthogonality": 0.2},
        ],
    )
    manager.store.replace_record_partitions(
        rec_target_primary["id"],
        [
            {"partition_id": "inbox", "role": "primary", "similarity": 0.8},
            {"partition_id": "src_p", "role": "spill", "similarity": 0.3, "spill_score": 0.2, "residual_orthogonality": 0.1},
        ],
    )
    result = manager.delete_partition("src_p", reassign_to="inbox")
    assert result["deleted"] is True and result["reassigned_links"] == 2
    links_user = manager.store.get_record_partitions(rec_user["id"], scope)
    assert [l["partition_id"] for l in links_user] == ["inbox"]
    assert links_user[0]["role"] == "primary"
    assert links_user[0]["spill_score"] is None
    assert links_user[0]["residual_orthogonality"] is None
    assert manager.get_record(rec_user["id"])["primary_partition"] == "inbox"
    # 目标已为 primary 的记录保持 primary，源分区 spill 链接已清除
    links_other = manager.store.get_record_partitions(rec_target_primary["id"], scope)
    assert [l["partition_id"] for l in links_other] == ["inbox"]
    assert links_other[0]["role"] == "primary"
    assert manager.store.get_partition("src_p", scope) is None

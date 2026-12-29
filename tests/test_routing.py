"""语义路由、跨分区去重、低置信度回退与 SOAR spill 边界测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import FixedEmbedder
from semantic_memory.config import Config
from semantic_memory.manager import MemoryManager
from semantic_memory.partitions import extract_query_features, extract_versions
from semantic_memory.security import ValidationError

from demo import MAIN_QUERY, SEED_RECORDS, seed_demo_records


def _seed(manager: MemoryManager) -> dict[str, dict]:
    return seed_demo_records(manager)


def test_seed_records_assigned_to_distinct_topic_partitions(manager: MemoryManager):
    records = _seed(manager)
    assert records["root_cause"]["primary_partition"] == "prefix_caching"
    assert records["prefix_caching"]["primary_partition"] == "prefix_caching"
    assert records["kv_cache"]["primary_partition"] == "kv_cache"
    assert records["scheduling"]["primary_partition"] == "request_scheduling"
    assert records["baseline"]["primary_partition"] == "testing_validation"
    assert records["gpu_comm"]["primary_partition"] == "gpu_communication"
    assert records["frontend"]["primary_partition"] == "frontend_development"
    assert records["database"]["primary_partition"] == "database_design"
    # 不应因向量相近全部坍缩到同一分区或 inbox
    primaries = {r["primary_partition"] for r in records.values()}
    assert len(primaries) >= 7
    assert "inbox" not in primaries


def test_ttft_query_routes_relevant_partitions_and_excludes_unrelated(manager: MemoryManager):
    records = _seed(manager)
    payload = manager.search_with_meta(MAIN_QUERY, top_k=5)
    routed_ids = [p["partition_id"] for p in payload["routed_partitions"]]
    assert payload["fallback_full_search"] is False
    assert "prefix_caching" in routed_ids
    assert {"frontend_development", "database_design", "gpu_communication"}.isdisjoint(set(routed_ids))
    # 路由得分最高的分区应包含根因语义（前缀缓存/性能/调度/KV）
    assert routed_ids[0] in {"prefix_caching", "performance_optimization", "request_scheduling", "kv_cache"}
    result_ids = [r["id"] for r in payload["results"]]
    assert result_ids[0] == records["root_cause"]["id"]
    top3 = result_ids[:3]
    assert records["prefix_caching"]["id"] in top3
    # 无关主题记录不应出现在主查询结果里
    for unrelated in ("frontend", "database", "gpu_comm"):
        assert records[unrelated]["id"] not in result_ids
    assert payload["candidate_count"] >= 3
    for key in ("encode_ms", "route_ms", "recall_ms", "rerank_ms", "total_ms"):
        assert key in payload["timings_ms"]


@pytest.mark.parametrize(
    ("query", "expected_partition", "expected_key"),
    [
        ("Prefix Caching 前缀缓存 命中率 下降 排查", "prefix_caching", "prefix_caching"),
        ("vLLM 请求调度 continuous batching TTFT 等待队列", "request_scheduling", "scheduling"),
        ("NCCL GPU 通信 超时 NCCL-504", "gpu_communication", "gpu_comm"),
        ("React 前端 缓存 构建 优化", "frontend_development", "frontend"),
        ("PostgreSQL 记忆表 pgvector 索引设计", "database_design", "database"),
    ],
)
def test_variant_queries_route_and_return_expected_top1(manager: MemoryManager, query: str, expected_partition: str, expected_key: str):
    records = _seed(manager)
    payload = manager.search_with_meta(query, top_k=5)
    routed_ids = [p["partition_id"] for p in payload["routed_partitions"]]
    assert expected_partition in routed_ids
    assert payload["results"], f"query {query!r} returned no results"
    top = payload["results"][0]
    assert top["id"] == records[expected_key]["id"]
    assert top["primary_partition"] == expected_partition


def test_explicit_partition_and_all_partitions(manager: MemoryManager):
    records = _seed(manager)
    wrong = manager.search_with_meta("TTFT 增长 40% 根因", partition="frontend_development", top_k=5)
    assert wrong["partition_ids"] == ["frontend_development"]
    assert wrong["fallback_full_search"] is False
    # 显式分区只在该分区内召回：结果只能来自 frontend，不能混入根因记录
    wrong_ids = [r["id"] for r in wrong["results"]]
    assert wrong_ids == [records["frontend"]["id"]]
    assert records["root_cause"]["id"] not in wrong_ids
    assert all(r["matched_partitions"][0]["partition_id"] == "frontend_development" for r in wrong["results"])
    all_res = manager.search_with_meta("TTFT 增长 40% 根因", partitions="all", top_k=10)
    assert all_res["results"]
    ids = [r["id"] for r in all_res["results"]]
    assert records["root_cause"]["id"] in ids
    with pytest.raises(ValidationError):
        manager.search("x", partition="no_such_partition")
    with pytest.raises(ValidationError):
        manager.search("x", partitions=["no_such_partition"])


def test_partition_version_increments_on_rename(manager: MemoryManager):
    # 创建 scope 自有分区并验证 version 随 rename/update 递增
    created = manager.create_partition("临时实验分区", partition_id="temp_exp", description="test", keywords=["临时实验"])
    assert created["version"] == 1
    updated = manager.rename_partition("temp_exp", description="请求排队与批处理（更新）")
    assert updated["version"] == 2
    assert manager.store.get_partition("temp_exp")["version"] == 2
    # 冲突检测基于版本号递增，不依赖时间戳
    again = manager.store.update_partition("temp_exp", {"description": "changed"}, scope=manager.config.scope)
    assert again["version"] == 3
    # 全局系统模板分区（scope='*'）对 scoped API 只读，避免跨 scope 修改共享模板
    with pytest.raises(ValidationError):
        manager.rename_partition("request_scheduling", description="不应修改全局模板")


def test_low_confidence_route_falls_back_to_full_store(tmp_path: Path):
    cfg = Config(home=tmp_path / "fb", scope="s", project="p", route_top_k=3)
    embedder = FixedEmbedder([("REC_MARK", [1.0, 0.0, 0.0, 0.0]), ("QUERY_MARK", [0.0, 1.0, 0.0, 0.0])])
    with MemoryManager(cfg, embedder=embedder) as mgr:
        rec = mgr.store_memory(title="请求调度 排队", content="REC_MARK 调度经验")
        assert rec["primary_partition"] == "request_scheduling"
        # 查询向量与分区中心正交（cosine=0），且没有任何关键词/文件/错误码命中，路由得分低于阈值
        payload = mgr.search_with_meta("QUERY_MARK 完全无关的查询", top_k=5)
        assert payload["routed_partitions"] == []
        assert payload["fallback_full_search"] is True
        assert payload["partition_ids"] and "request_scheduling" in payload["partition_ids"]
        assert any(r["id"] == rec["id"] for r in payload["results"])
        # 关闭回退前的显式单分区检索仍可对照：无关分区没有候选
        limited = mgr.search_with_meta("QUERY_MARK", partition="frontend_development", top_k=5)
        assert limited["results"] == []


def test_cross_partition_dedupe_keeps_single_record(manager: MemoryManager):
    rec = manager.store_memory(
        title="KV Cache Prefix Caching 共享前缀",
        content="KV Cache 与 Prefix Caching 共享前缀，命中率提升。",
        validation="verified",
    )
    # 手工让同一记录同时挂在两个分区（主 + spill），模拟多分区召回
    manager.store.replace_record_partitions(
        rec["id"],
        [
            {"partition_id": "kv_cache", "role": "primary", "similarity": 0.9},
            {"partition_id": "prefix_caching", "role": "spill", "similarity": 0.8, "spill_score": 0.7},
        ],
    )
    manager.store.rebuild_partition_centers("test-scope", "test-project")
    payload = manager.search_with_meta("KV Cache Prefix Caching 命中率", partitions=["kv_cache", "prefix_caching"], top_k=5)
    hits = [r for r in payload["results"] if r["id"] == rec["id"]]
    assert len(hits) == 1
    matched = {m["partition_id"] for m in hits[0]["matched_partitions"]}
    assert matched == {"kv_cache", "prefix_caching"}
    assert payload["candidate_count"] == 1
    assert hits[0]["primary_partition"] == "kv_cache"


def _spill_embedder() -> FixedEmbedder:
    return FixedEmbedder(
        [
            ("A_MARK", [1.0, 0.0, 0.0, 0.0]),
            ("B_MARK", [0.6, 0.5, 0.624, 0.0]),
            ("X_MARK", [0.6, 0.8, 0.0, 0.0]),
            ("QUERY_MARK", [1.0, 0.0, 0.0, 0.0]),
        ]
    )


def _seed_spill_scenario(home: Path, *, spill_enabled: bool):
    cfg = Config(
        home=home,
        scope="spill-scope",
        project="spill-project",
        route_top_k=1,
        spill_enabled=spill_enabled,
        spill_count=1,
        spill_min_similarity=0.22,
        spill_alpha=0.35,
    )
    mgr = MemoryManager(cfg, embedder=_spill_embedder())
    rec_a = mgr.store_memory(title="请求调度 排队", content="A_MARK 调度经验")
    rec_b = mgr.store_memory(title="KV Cache 显存", content="B_MARK 缓存经验")
    rec_x = mgr.store_memory(title="KV Cache 显存 边界", content="X_MARK 边界经验")
    return mgr, rec_a, rec_b, rec_x


def test_soar_spill_boundary_record_recalled_without_direct_partition_route(tmp_path: Path):
    mgr, rec_a, rec_b, rec_x = _seed_spill_scenario(tmp_path / "with-spill", spill_enabled=True)
    try:
        assert rec_a["primary_partition"] == "request_scheduling"
        assert rec_b["primary_partition"] == "kv_cache"
        assert rec_x["primary_partition"] == "kv_cache"
        links = mgr.store.get_record_partitions(rec_x["id"], "spill-scope")
        roles = {(l["partition_id"], l["role"]) for l in links}
        assert ("kv_cache", "primary") in roles
        assert ("request_scheduling", "spill") in roles
        # 查询向量 [1,0,0,0] 只路由到 request_scheduling（top_k=1），kv_cache 未进入路由
        payload = mgr.search_with_meta("QUERY_MARK 请求调度 排队", top_k=10)
        assert [p["partition_id"] for p in payload["routed_partitions"]] == ["request_scheduling"]
        ids = [r["id"] for r in payload["results"]]
        assert rec_x["id"] in ids, "spill 边界记录应通过副分区入口被召回"
        hit = next(r for r in payload["results"] if r["id"] == rec_x["id"])
        matched = {(m["partition_id"], m["role"]) for m in hit["matched_partitions"]}
        assert ("request_scheduling", "spill") in matched
        spill_link = next(l for l in links if l["role"] == "spill")
        assert spill_link["spill_score"] is not None and 0.0 <= spill_link["spill_score"] <= 1.5
        assert spill_link["residual_orthogonality"] is not None
    finally:
        mgr.close()


def test_soar_spill_disabled_misses_boundary_record(tmp_path: Path):
    mgr, rec_a, rec_b, rec_x = _seed_spill_scenario(tmp_path / "no-spill", spill_enabled=False)
    try:
        assert rec_x["primary_partition"] == "kv_cache"
        links = mgr.store.get_record_partitions(rec_x["id"], "spill-scope")
        assert [l["role"] for l in links] == ["primary"]
        payload = mgr.search_with_meta("QUERY_MARK 请求调度 排队", top_k=10)
        assert [p["partition_id"] for p in payload["routed_partitions"]] == ["request_scheduling"]
        ids = [r["id"] for r in payload["results"]]
        assert rec_a["id"] in ids
        assert rec_x["id"] not in ids, "关闭 spill 后仅靠主分区路由不应召回边界记录"
        assert rec_b["id"] not in ids
    finally:
        mgr.close()


def test_query_feature_extraction_versions_and_error_codes():
    features = extract_query_features("vLLM v0.8.5 升级到 v0.9.0 后 NCCL-504 CUDA OOM serving_chat.py")
    assert "0.8.5" in features.versions and "0.9.0" in features.versions
    assert features.version_intent is True
    assert "NCCL-504" in features.error_codes
    assert any(f.endswith("serving_chat.py") for f in features.files)
    assert extract_versions("v1.2.3 and 0.9.0 and v1.2.3") == ["1.2.3", "0.9.0"]

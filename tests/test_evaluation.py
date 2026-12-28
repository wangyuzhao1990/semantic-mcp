"""指标函数、A/B/C/D1/D2/D3 离线实验与 45 条历史排障评测集测试。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from conftest import ROOT
from evaluate_cases import evaluate_dataset, load_cases
from semantic_memory.evaluation import (
    build_relevant_map,
    evaluate_retrieval,
    format_evaluation,
    run_abc_d_experiment,
    token_savings,
)
from semantic_memory.manager import MemoryManager
from semantic_memory.metrics import (
    estimate_tokens,
    latency_stats,
    mean_reciprocal_rank,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    token_reduction_ratio,
)

from demo import seed_demo_records


def test_estimate_tokens_cjk_and_ascii():
    assert estimate_tokens("") == 0
    assert estimate_tokens("TTFT") == 1
    assert estimate_tokens("TTFT测试") == 3  # 2 CJK + ceil(4/4)
    assert estimate_tokens("Prefix Caching 命中率") == 7  # 3 CJK + ceil(15/4)
    assert estimate_tokens("命中率") == 3
    assert estimate_tokens("a" * 8) == 2


def test_percentile_and_latency_stats():
    assert percentile([], 50) == 0.0
    assert percentile([5.0], 95) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == pytest.approx(2.5)
    assert percentile([1.0, 2.0, 3.0, 4.0], 95) == pytest.approx(3.85)
    assert percentile([1.0, 2.0, 3.0, 4.0], 100) == 4.0
    stats = latency_stats([10.0, 20.0, 30.0, 40.0])
    assert stats["count"] == 4
    assert stats["mean"] == pytest.approx(25.0)
    assert stats["p50"] == pytest.approx(25.0)
    assert stats["p95"] == pytest.approx(38.5)
    assert stats["p99"] == pytest.approx(39.7)
    assert stats["max"] == 40.0
    assert latency_stats([]) == {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}


def test_ranking_metrics_and_token_reduction():
    results = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    relevant = {"a", "c"}
    assert recall_at_k(results, relevant, 1) == 0.5
    assert recall_at_k(results, relevant, 2) == 0.5
    assert recall_at_k(results, relevant, 3) == 1.0
    assert recall_at_k(["a", "c"], {"a"}, 1) == 1.0
    assert recall_at_k(results, set(), 3) == 0.0
    assert precision_at_k(results, relevant, 1) == 1.0
    assert precision_at_k(results, relevant, 3) == pytest.approx(2 / 3)
    assert precision_at_k([], relevant, 3) == 0.0
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(results, relevant, 3) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(results, relevant, 1) == 1.0
    assert ndcg_at_k(results, set(), 3) == 0.0
    assert mean_reciprocal_rank(results, relevant) == 1.0
    assert mean_reciprocal_rank(results, {"c"}) == pytest.approx(1 / 3)
    assert mean_reciprocal_rank(results, {"z"}) == 0.0
    assert token_reduction_ratio(1000, 400) == pytest.approx(0.6)
    assert token_reduction_ratio(0, 100) == 0.0
    assert token_savings(1000, 250) == pytest.approx(0.75)


def test_evaluate_retrieval_on_seeded_records(manager: MemoryManager):
    records = seed_demo_records(manager)
    cases = [
        {"query": "TTFT 增长 40% Prefix Caching 命中率 根因", "relevant_ids": [records["root_cause"]["id"], records["prefix_caching"]["id"]]},
        {"query": "NCCL GPU 通信 超时 NCCL-504", "relevant_ids": [records["gpu_comm"]["id"]]},
        {"query": "PostgreSQL 数据库 表结构 索引", "relevant_ids": [records["database"]["id"]]},
    ]
    report = evaluate_retrieval(manager, cases, k=5)
    assert report["k"] == 5
    assert report["case_count"] == 3
    assert report["recall_at_k_mean"] >= 0.99
    assert report["mrr_mean"] >= 0.99
    assert report["precision_at_k_mean"] > 0
    assert report["ndcg_at_k_mean"] > 0.5
    assert report["latency_ms"]["count"] == 3
    assert set(report["latency_ms"]) == {"count", "mean", "p50", "p95", "p99", "max"}
    for row in report["cases"]:
        assert row["result_ids"]
        assert row["candidate_count"] >= 1
        assert "routed_partitions" in row
    text = format_evaluation(report)
    assert "Recall@5 mean=" in text
    assert len(text.splitlines()) == 4


def test_run_abc_d_experiment_groups_and_token_comparison(manager: MemoryManager):
    seed_demo_records(manager)
    query = "KV Cache 前缀缓存 命中率 TTFT 增长根因"
    records = manager.search("TTFT 增长 40% Prefix Caching 根因", partitions="all", top_k=1)
    relevant = [records[0]["id"]]
    cases = [{"query": query, "relevant_ids": relevant, "baseline_tokens": 1200}]
    exp = run_abc_d_experiment(manager, cases, k=4, token_budget=1200)
    assert set(exp["summary"]) == {"A", "B", "C", "D1", "D2", "D3"}
    assert set(exp["rows"]) == {"A", "B", "C", "D1", "D2", "D3"}
    s = exp["summary"]
    assert s["A"]["avg_tokens"] == 1200.0
    assert s["A"]["recall_at_k_mean"] == 0.0
    for group in ("B", "C", "D1", "D2", "D3"):
        assert 0 < s[group]["avg_tokens"] <= 1200
        assert s[group]["recall_at_k_mean"] > 0
        assert s[group]["latency_ms"]["count"] == 1
        assert "token_reduction_vs_A" in s[group]
    for group in ("D1", "D2", "D3"):
        assert "token_reduction_vs_C" in s[group]
    # B 全库（k=4）包含无关主题，C 分区路由 token 不应更多
    assert s["C"]["avg_tokens"] <= s["B"]["avg_tokens"]
    d1 = exp["rows"]["D1"][0]
    d2 = exp["rows"]["D2"][0]
    d3 = exp["rows"]["D3"][0]
    assert d1["stable_prefix"] is True
    assert d2["cache_aware_routing"] is True and d2["prefetch_cached"] >= 1
    assert d3["stable_prefix"] is True and d3["cache_aware_routing"] is True
    assert d1["tokens"] == s["D1"]["avg_tokens"]
    # 缺省 baseline_tokens 时 A 组用 B + 200 保守估计
    exp2 = run_abc_d_experiment(manager, [{"query": query, "relevant_ids": relevant}], k=3, token_budget=800)
    assert exp2["summary"]["A"]["avg_tokens"] == exp2["summary"]["B"]["avg_tokens"] + 200
    assert exp2["rows"]["A"][0]["tokens"] == int(exp2["summary"]["B"]["avg_tokens"] + 200)
    assert build_relevant_map(records) == {records[0]["title"]: [records[0]["id"]]}


def test_full_eval_dataset_recall_quality_and_negative_rejection(manager: MemoryManager):
    dataset_path = ROOT / "examples" / "eval_cases.jsonl"
    cases = load_cases(dataset_path)
    assert len(cases) == 45
    answerable = [c for c in cases if c["expected_titles"]]
    negatives = [c for c in cases if not c["expected_titles"]]
    assert len(answerable) == 36 and len(negatives) == 9
    assert all(c["expect_no_answer"] == (not c["expected_titles"]) for c in cases)

    records = seed_demo_records(manager)
    title_to_id = {rec["title"]: rec["id"] for rec in records.values()}
    result = evaluate_dataset(manager, cases, title_to_id, k=5)
    assert result["missing_titles"] == []
    assert result["total_cases"] == 45
    assert result["answerable_cases"] == 36
    assert result["negative_cases"] == 9
    r = result["retrieval"]
    # 历史排障评测集基线门槛：召回质量高、负例几乎不误召回
    assert r["recall_at_k_mean"] >= 0.95
    assert r["precision_at_k_mean"] >= 0.4
    assert r["ndcg_at_k_mean"] >= 0.9
    assert r["mrr_mean"] >= 0.95
    assert result["negative_false_positive_rate"] <= 0.15
    assert result["fallback_full_search_rate"] <= 0.1
    low_cases = [c for c in r["cases"] if c["recall_at_k"] < 1.0]
    assert len(low_cases) <= 2
    # 负例得分应普遍低于阈值
    fp = [row for row in result["negatives"] if row["false_positive"]]
    assert len(fp) <= 1


def test_load_cases_rejects_invalid_json_and_missing_query(tmp_path: Path):
    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_cases(bad_json)
    no_query = tmp_path / "no_query.jsonl"
    no_query.write_text(json.dumps({"expected_titles": ["x"]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_cases(no_query)
    sample = tmp_path / "sample.jsonl"
    sample.write_text(
        json.dumps({"query": "仅 query"}) + "\n\n" + json.dumps({"id": "n1", "query": "负例", "expect_no_answer": True}) + "\n",
        encoding="utf-8",
    )
    cases = load_cases(sample)
    assert [c["id"] for c in cases] == ["case-1", "n1"]
    assert cases[0]["expected_titles"] == [] and cases[0]["expect_no_answer"] is True
    assert cases[1]["expect_no_answer"] is True

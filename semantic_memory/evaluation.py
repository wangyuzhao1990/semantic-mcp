"""离线评测：Recall@K、检索延迟、注入 token 节省比例，以及 A/B/C/D1/D2/D3 实验脚手架。

与设计文档第 9 节一致：
    A 基线（无记忆注入）
    B 全库检索（不分分区路由，统一 rerank 与 token 预算）
    C 分区路由（同 rerank 与预算）
    D1 = C + 稳定前缀组织（按主分区/ID 稳定排序后打包）
    D2 = C + 预取/缓存感知路由（use_prefetch=True）
    D3 = D1 + D2 组合

运行时只依赖标准库，可直接在测试或 CI 中构造小规模用例。
"""

from __future__ import annotations

import time
from typing import Any, Iterable, Mapping, Sequence

from .manager import MemoryManager
from .metrics import (
    estimate_tokens,
    latency_stats,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    token_reduction_ratio,
)

DEFAULT_K = 5


def _ids(results: Sequence[Mapping[str, Any]]) -> list[str]:
    return [str(r.get("id")) for r in results if r.get("id")]


def evaluate_retrieval(
    manager: MemoryManager,
    cases: Sequence[Mapping[str, Any]],
    *,
    k: int = DEFAULT_K,
    scope: str | None = None,
    project: str | None = None,
    partitions: Any = None,
    use_prefetch: bool = False,
) -> dict[str, Any]:
    """逐条运行检索用例并汇总 Recall@K、MRR、延迟与候选数。

    ``cases`` 每项形如 ``{"query": "...", "relevant_ids": ["mem_..."]}``。
    """
    per_case: list[dict[str, Any]] = []
    latencies: list[float] = []
    recalls: list[float] = []
    precisions: list[float] = []
    ndcgs: list[float] = []
    reciprocal_ranks: list[float] = []
    for case in cases:
        query = str(case.get("query") or "")
        relevant = [str(x) for x in case.get("relevant_ids") or []]
        started = time.perf_counter()
        payload = manager.search_with_meta(
            query,
            top_k=k,
            scope=scope,
            project=project,
            partitions=partitions,
            use_prefetch=use_prefetch,
            action="evaluate",
        )
        elapsed = (time.perf_counter() - started) * 1000.0
        results = payload["results"]
        ids = _ids(results)
        recall = recall_at_k(results, relevant, k) if relevant else 0.0
        precision = precision_at_k(results, relevant, k) if relevant else 0.0
        ndcg = ndcg_at_k(results, relevant, k) if relevant else 0.0
        mrr = mean_reciprocal_rank(results, relevant) if relevant else 0.0
        per_case.append(
            {
                "query": query,
                "relevant_ids": relevant,
                "result_ids": ids,
                "recall_at_k": round(recall, 4),
                "precision_at_k": round(precision, 4),
                "ndcg_at_k": round(ndcg, 4),
                "mrr": round(mrr, 4),
                "latency_ms": round(elapsed, 3),
                "candidate_count": payload["candidate_count"],
                "fallback_full_search": bool(payload.get("fallback_full_search", False)),
                "routed_partitions": [d["partition_id"] for d in payload["routed_partitions"]],
            }
        )
        latencies.append(elapsed)
        recalls.append(recall)
        precisions.append(precision)
        ndcgs.append(ndcg)
        reciprocal_ranks.append(mrr)
    count = len(per_case)
    return {
        "k": k,
        "cases": per_case,
        "case_count": count,
        "recall_at_k_mean": round(sum(recalls) / count, 4) if count else 0.0,
        "precision_at_k_mean": round(sum(precisions) / count, 4) if count else 0.0,
        "ndcg_at_k_mean": round(sum(ndcgs) / count, 4) if count else 0.0,
        "mrr_mean": round(sum(reciprocal_ranks) / count, 4) if count else 0.0,
        "latency_ms": latency_stats(latencies),
    }


def _pack_stable_prefix(
    manager: MemoryManager,
    query: str,
    *,
    results: Sequence[Mapping[str, Any]],
    max_tokens: int,
) -> str:
    """D 组：在 token 预算内按稳定顺序（主分区、ID）组织相同条目，便于上游 Prefix Cache 复用。"""
    ordered = sorted(
        results,
        key=lambda r: (str(r.get("primary_partition") or r.get("partition") or ""), str(r.get("id") or "")),
    )
    return manager.pack_context(ordered, max_tokens=max_tokens)


def run_abc_d_experiment(
    manager: MemoryManager,
    cases: Sequence[Mapping[str, Any]],
    *,
    k: int = DEFAULT_K,
    token_budget: int | None = None,
    scope: str | None = None,
    project: str | None = None,
) -> dict[str, Any]:
    """离线运行 A/B/C/D 分层对照（评审建议把 D 拆为 3 组，共 6 组）。

    - A 基线：不注入记忆，只统计基线上下文体量（用例可提供 ``baseline_tokens``，
      否则以 ``baseline_text`` 估算，再否则取 B 组结果 + 200 作为保守基线）。
    - B 全库检索：``partitions="all"``，返回 top-k 用于打包。
    - C 分区路由：默认路由，返回 top-k 用于打包。
    - D1 = C + 稳定前缀组织（相同条目按主分区/ID 稳定排序后打包）。
    - D2 = C + 缓存感知路由（预取 + ``use_prefetch=True``，结果按相关度排序打包）。
    - D3 = D1 + D2（预取热缓存 + 稳定前缀打包）。
    """
    budget = manager.config.context_token_budget if token_budget is None else int(token_budget)
    groups = ("A", "B", "C", "D1", "D2", "D3")
    group_rows: dict[str, list[dict[str, Any]]] = {g: [] for g in groups}

    def _row(query: str, relevant: list[str], results: Sequence[Mapping[str, Any]], context: str, elapsed: float, **extra: Any) -> dict[str, Any]:
        row: dict[str, Any] = {
            "query": query,
            "tokens": estimate_tokens(context),
            "recall_at_k": round(recall_at_k(results, relevant, k), 4) if relevant else 0.0,
            "ndcg_at_k": round(ndcg_at_k(results, relevant, k), 4) if relevant else 0.0,
            "latency_ms": round(elapsed, 3),
        }
        row.update(extra)
        return row

    for case in cases:
        query = str(case.get("query") or "")
        relevant = [str(x) for x in case.get("relevant_ids") or []]

        # A：基线无注入
        baseline_tokens = case.get("baseline_tokens")
        if baseline_tokens is None and case.get("baseline_text"):
            baseline_tokens = estimate_tokens(str(case["baseline_text"]))
        group_rows["A"].append(
            {
                "query": query,
                "tokens": int(baseline_tokens) if baseline_tokens is not None else None,
                "recall_at_k": 0.0,
                "ndcg_at_k": 0.0,
                "latency_ms": 0.0,
            }
        )

        # B / C：相同 top-k 与 token 预算，仅检索范围不同
        for group, partitions in (("B", "all"), ("C", None)):
            started = time.perf_counter()
            payload = manager.search_with_meta(
                query,
                partitions=partitions,
                top_k=k,
                scope=scope,
                project=project,
                action=f"experiment_{group}",
            )
            results = payload["results"]
            context = manager.pack_context(results, max_tokens=budget)
            elapsed = (time.perf_counter() - started) * 1000.0
            group_rows[group].append(
                _row(
                    query,
                    relevant,
                    results,
                    context,
                    elapsed,
                    routed_partitions=[d["partition_id"] for d in payload["routed_partitions"]],
                    fallback_full_search=bool(payload.get("fallback_full_search", False)),
                )
            )

        # D1：C + 稳定前缀组织（不预取）
        started = time.perf_counter()
        payload_c = manager.search_with_meta(query, top_k=k, scope=scope, project=project, action="experiment_D1")
        context_d1 = _pack_stable_prefix(manager, query, results=payload_c["results"], max_tokens=budget)
        elapsed = (time.perf_counter() - started) * 1000.0
        group_rows["D1"].append(
            _row(
                query,
                relevant,
                payload_c["results"],
                context_d1,
                elapsed,
                stable_prefix=True,
                routed_partitions=[d["partition_id"] for d in payload_c["routed_partitions"]],
            )
        )

        # D2：C + 缓存感知路由（预取 + use_prefetch），保持相关度排序
        started = time.perf_counter()
        prefetch = manager.prefetch(query, top_k=max(k, manager.config.prefetch_top_k), scope=scope, project=project)
        results_d2, meta_d2 = manager._search_impl(
            query,
            None,
            top_k=k,
            scope=scope,
            project=project,
            use_prefetch=True,
            action="experiment_D2",
            log=True,
        )
        context_d2 = manager.pack_context(results_d2, max_tokens=budget)
        elapsed = (time.perf_counter() - started) * 1000.0
        group_rows["D2"].append(
            _row(
                query,
                relevant,
                results_d2,
                context_d2,
                elapsed,
                cache_aware_routing=True,
                prefetch_hits=meta_d2.get("prefetch_hits", 0),
                prefetch_cached=prefetch["count"],
                routed_partitions=[d["partition_id"] for d in meta_d2["routed_partitions"]],
            )
        )

        # D3：D1 + D2 组合
        started = time.perf_counter()
        results_d3, meta_d3 = manager._search_impl(
            query,
            None,
            top_k=k,
            scope=scope,
            project=project,
            use_prefetch=True,
            action="experiment_D3",
            log=True,
        )
        context_d3 = _pack_stable_prefix(manager, query, results=results_d3, max_tokens=budget)
        elapsed = (time.perf_counter() - started) * 1000.0
        group_rows["D3"].append(
            _row(
                query,
                relevant,
                results_d3,
                context_d3,
                elapsed,
                stable_prefix=True,
                cache_aware_routing=True,
                prefetch_hits=meta_d3.get("prefetch_hits", 0),
                prefetch_cached=prefetch["count"],
                routed_partitions=[d["partition_id"] for d in meta_d3["routed_partitions"]],
            )
        )

    # 汇总；基线 token 缺失时用 B 组 tokens + 200 作为保守估计
    b_tokens = [row["tokens"] for row in group_rows["B"]]
    a_rows = group_rows["A"]
    for i, row in enumerate(a_rows):
        if row["tokens"] is None:
            row["tokens"] = (b_tokens[i] if i < len(b_tokens) else 0) + 200

    def summarize(group: str) -> dict[str, Any]:
        rows = group_rows[group]
        tokens = [int(r["tokens"] or 0) for r in rows]
        recalls = [float(r["recall_at_k"]) for r in rows]
        ndcgs = [float(r["ndcg_at_k"]) for r in rows]
        latencies = [float(r["latency_ms"]) for r in rows]
        return {
            "group": group,
            "cases": len(rows),
            "avg_tokens": round(sum(tokens) / len(tokens), 2) if tokens else 0.0,
            "recall_at_k_mean": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
            "ndcg_at_k_mean": round(sum(ndcgs) / len(ndcgs), 4) if ndcgs else 0.0,
            "latency_ms": latency_stats(latencies),
        }

    summary = {g: summarize(g) for g in groups}
    a_avg = summary["A"]["avg_tokens"]
    for group in ("B", "C", "D1", "D2", "D3"):
        summary[group]["token_reduction_vs_A"] = round(
            token_reduction_ratio(a_avg, summary[group]["avg_tokens"]), 4
        )
    for group in ("D1", "D2", "D3"):
        summary[group]["token_reduction_vs_C"] = round(
            token_reduction_ratio(summary["C"]["avg_tokens"], summary[group]["avg_tokens"]), 4
        )
    return {
        "k": k,
        "token_budget": budget,
        "summary": summary,
        "rows": group_rows,
    }


def format_evaluation(report: Mapping[str, Any]) -> str:
    """把 evaluate_retrieval 结果格式化为终端可读摘要。"""
    lines = [
        f"Recall@{report.get('k')} mean={report.get('recall_at_k_mean')} "
        f"MRR={report.get('mrr_mean')} cases={report.get('case_count')} "
        f"latency_p95={report.get('latency_ms', {}).get('p95', 0)}ms"
    ]
    for case in report.get("cases", []):
        lines.append(
            f"  - {case['query'][:48]} | recall@{report.get('k')}={case['recall_at_k']} "
            f"| routed={','.join(case.get('routed_partitions', [])) or '-'} | {case['latency_ms']}ms"
        )
    return "\n".join(lines)


def token_savings(baseline_tokens: int, injected_tokens: int) -> float:
    """输入 token 节省比例（0–1）；基线为 0 时返回 0。"""
    return token_reduction_ratio(baseline_tokens, injected_tokens)


def build_relevant_map(records: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """按标题索引记录 ID，便于在测试或演示中快速声明相关记录集合。"""
    out: dict[str, list[str]] = {}
    for rec in records:
        out.setdefault(str(rec.get("title") or ""), []).append(str(rec.get("id") or ""))
    return out

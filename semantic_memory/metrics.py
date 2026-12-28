"""检索指标：token 估算、分位数、Recall@K、token 节省比例。"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, Mapping, Sequence

_CJK_RE = re.compile(r"[㐀-䶿一-鿿぀-ヿ가-힯]")


def estimate_tokens(text: str) -> int:
    """轻量 token 估算：CJK 字符约 1 token/字，其他字符约 4 字符/token。

    该口径用于上下文预算与对照实验的内部统计，不等同于任何具体分词器的结果。
    """
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return int(cjk + math.ceil(other / 4.0))


def percentile(values: Sequence[float], p: float) -> float:
    """线性插值分位数；空序列返回 0.0。``p`` 取 0–100。"""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (max(0.0, min(100.0, p)) / 100.0)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def latency_stats(samples: Iterable[float]) -> dict[str, float | int]:
    """返回 count / mean / p50 / p95 / p99 / max（单位由调用方决定，通常为毫秒）。"""
    vals = [float(x) for x in samples]
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": len(vals),
        "mean": sum(vals) / len(vals),
        "p50": percentile(vals, 50),
        "p95": percentile(vals, 95),
        "p99": percentile(vals, 99),
        "max": max(vals),
    }


def recall_at_k(results: Sequence[Mapping[str, Any]] | Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Recall@K = 前 K 条结果中命中的相关记录数 ÷ 全部已标注相关记录数（按 ID 去重）。"""
    relevant = {str(r) for r in relevant_ids}
    if not relevant:
        return 0.0
    top_ids: set[str] = set()
    for item in list(results)[: max(0, int(k))]:
        if isinstance(item, Mapping):
            rid = item.get("id") or item.get("record_id")
        else:
            rid = item
        if rid is not None:
            top_ids.add(str(rid))
    return len(top_ids & relevant) / len(relevant)


def precision_at_k(results: Sequence[Mapping[str, Any]] | Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = {str(r) for r in relevant_ids}
    top = list(results)[: max(0, int(k))]
    if not top:
        return 0.0
    hits = 0
    for item in top:
        rid = item.get("id") if isinstance(item, Mapping) else item
        if str(rid) in relevant:
            hits += 1
    return hits / len(top)


def token_reduction_ratio(baseline_tokens: int, experimental_tokens: int) -> float:
    """输入 Token 减少比例 =（基线 − 实验组）÷ 基线；基线为 0 时返回 0。"""
    if baseline_tokens <= 0:
        return 0.0
    return (baseline_tokens - experimental_tokens) / baseline_tokens


def ndcg_at_k(results: Sequence[Mapping[str, Any]] | Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """二值相关性 nDCG@K：DCG = Σ rel_i / log2(i+1)，IDCG 为理想排序的前 K 项。"""
    relevant = {str(r) for r in relevant_ids}
    if not relevant:
        return 0.0
    kk = max(0, int(k))
    dcg = 0.0
    for idx, item in enumerate(list(results)[:kk], start=1):
        rid = item.get("id") if isinstance(item, Mapping) else item
        if str(rid) in relevant:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(kk, len(relevant))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def mean_reciprocal_rank(results: Sequence[Mapping[str, Any]], relevant_ids: Iterable[str]) -> float:
    relevant = {str(r) for r in relevant_ids}
    for rank, item in enumerate(results, start=1):
        if str(item.get("id")) in relevant:
            return 1.0 / rank
    return 0.0

#!/usr/bin/env python3
"""离线评测脚本：加载 examples/eval_cases.jsonl，写入演示记忆后验证召回质量与端到端增益。

示例：
    python scripts/evaluate_cases.py
    python scripts/evaluate_cases.py --experiment
    python scripts/evaluate_cases.py --json
    python scripts/evaluate_cases.py --cases examples/eval_cases.jsonl --k 5

指标：
- 可回答用例：Recall@K、Precision@K、nDCG@K、MRR、路由命中率、回退全库检索率、延迟 P50/P95/P99；
- 无答案负例：首条结果得分低于 ``--negative-threshold`` 视为正确拒绝，否则记为误召回；
- ``--experiment``：A / B / C / D1 / D2 / D3 六组离线对照（见 semantic_memory.evaluation）。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from demo import seed_demo_records  # noqa: E402
from semantic_memory.config import Config  # noqa: E402
from semantic_memory.evaluation import (  # noqa: E402
    evaluate_retrieval,
    format_evaluation,
    run_abc_d_experiment,
)
from semantic_memory.manager import MemoryManager  # noqa: E402


def _reconfigure_stdio() -> None:
    for name, kwargs in (
        ("stdout", {"encoding": "utf-8", "errors": "replace", "newline": "\n"}),
        ("stderr", {"encoding": "utf-8", "errors": "replace"}),
    ):
        stream = getattr(sys, name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(**kwargs)
            except Exception:
                pass


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = line.strip()
        if not text:
            continue
        try:
            item = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno} JSON 解析失败：{exc}") from exc
        if not isinstance(item, dict) or not item.get("query"):
            raise ValueError(f"{path}:{lineno} 缺少 query")
        item.setdefault("id", f"case-{lineno}")
        item["expected_titles"] = list(item.get("expected_titles") or [])
        item["expect_no_answer"] = bool(item.get("expect_no_answer", not item["expected_titles"]))
        cases.append(item)
    return cases


def evaluate_dataset(
    manager: MemoryManager,
    cases: list[dict[str, Any]],
    title_to_id: dict[str, str],
    *,
    k: int = 5,
    negative_threshold: float = 0.35,
) -> dict[str, Any]:
    answerable_raw = [c for c in cases if c["expected_titles"]]
    negatives = [c for c in cases if not c["expected_titles"]]
    mapped: list[dict[str, Any]] = []
    missing_titles: list[str] = []
    for case in answerable_raw:
        rel: list[str] = []
        for title in case["expected_titles"]:
            rid = title_to_id.get(title)
            if rid is None:
                missing_titles.append(title)
            elif rid not in rel:
                rel.append(rid)
        mapped.append({"id": case["id"], "query": case["query"], "relevant_ids": rel, "expected_titles": case["expected_titles"]})

    report = evaluate_retrieval(manager, mapped, k=k)
    fallback_count = sum(1 for c in report["cases"] if c.get("fallback_full_search"))
    negative_rows: list[dict[str, Any]] = []
    false_positives = 0
    for case in negatives:
        payload = manager.search_with_meta(case["query"], top_k=k, action="evaluate_negative")
        top = payload["results"][0] if payload["results"] else None
        top_score = float(top.get("score", 0.0)) if top else 0.0
        is_fp = top is not None and top_score >= negative_threshold
        if is_fp:
            false_positives += 1
        negative_rows.append(
            {
                "id": case["id"],
                "query": case["query"],
                "top_score": round(top_score, 4),
                "top_title": top["title"] if top else None,
                "false_positive": is_fp,
                "fallback_full_search": bool(payload.get("fallback_full_search", False)),
                "result_count": len(payload["results"]),
            }
        )
    return {
        "k": k,
        "total_cases": len(cases),
        "answerable_cases": len(answerable_raw),
        "negative_cases": len(negatives),
        "negative_threshold": negative_threshold,
        "negative_false_positives": false_positives,
        "negative_false_positive_rate": round(false_positives / len(negatives), 4) if negatives else 0.0,
        "fallback_full_search_count": fallback_count,
        "fallback_full_search_rate": round(fallback_count / len(mapped), 4) if mapped else 0.0,
        "missing_titles": sorted(set(missing_titles)),
        "retrieval": report,
        "negatives": negative_rows,
    }


def _print_report(result: dict[str, Any]) -> None:
    r = result["retrieval"]
    lat = r["latency_ms"]
    print("== 评测结果 ==")
    print(
        f"用例总数={result['total_cases']}（可回答={result['answerable_cases']}，无答案负例={result['negative_cases']}）"
        f" K={result['k']}"
    )
    print(
        f"Recall@K={r['recall_at_k_mean']} Precision@K={r['precision_at_k_mean']} "
        f"nDCG@K={r['ndcg_at_k_mean']} MRR={r['mrr_mean']}"
    )
    print(
        f"延迟(ms): mean={lat['mean']:.3f} P50={lat['p50']:.3f} P95={lat['p95']:.3f} "
        f"P99={lat['p99']:.3f} max={lat['max']:.3f}"
    )
    print(f"回退全库检索: {result['fallback_full_search_count']} / {result['answerable_cases']} "
          f"({result['fallback_full_search_rate']:.1%})")
    print(
        f"负例误召回(首条得分≥{result['negative_threshold']}): {result['negative_false_positives']} / "
        f"{result['negative_cases']} ({result['negative_false_positive_rate']:.1%})"
    )
    if result["missing_titles"]:
        print("警告：以下 expected_titles 在种子数据中不存在：", result["missing_titles"])
    print("")
    print("-- 可回答用例明细 --")
    for case in r["cases"]:
        marker = "OK " if case["recall_at_k"] >= 1.0 else "LOW"
        print(
            f"  [{marker}] {case['query'][:44]:44s} recall={case['recall_at_k']:.2f} "
            f"p={case['precision_at_k']:.2f} ndcg={case['ndcg_at_k']:.2f} "
            f"routed={','.join(case['routed_partitions']) or '-'} "
            f"cand={case['candidate_count']} fb={case['fallback_full_search']}"
        )
    print("-- 无答案负例明细 --")
    for row in result["negatives"]:
        marker = "FP " if row["false_positive"] else "OK "
        print(
            f"  [{marker}] {row['query'][:34]:34s} top_score={row['top_score']:.3f} "
            f"results={row['result_count']} top={row['top_title'] or '-'}"
        )


def _print_experiment(experiment: dict[str, Any]) -> None:
    print("")
    print("== A/B/C/D 离线对照（A 基线无注入；B 全库；C 分区路由；D1=稳定前缀；D2=预取缓存感知；D3=组合）==")
    header = f"{'组':>3} {'用例':>4} {'平均tokens':>10} {'Recall@K':>8} {'nDCG@K':>7} {'P95ms':>8} {'vsA节省':>8} {'vsC节省':>8}"
    print(header)
    for group in ("A", "B", "C", "D1", "D2", "D3"):
        s = experiment["summary"][group]
        vs_a = s.get("token_reduction_vs_A", 0.0)
        vs_c = s.get("token_reduction_vs_C")
        vs_c_txt = f"{vs_c:.1%}" if vs_c is not None else "-"
        print(
            f"{group:>3} {s['cases']:>4} {s['avg_tokens']:>10.1f} {s['recall_at_k_mean']:>8.3f} "
            f"{s['ndcg_at_k_mean']:>7.3f} {s['latency_ms']['p95']:>8.2f} {vs_a:>8.1%} {vs_c_txt:>8}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="semantic-memory 离线检索评测")
    parser.add_argument("--cases", default=str(REPO_ROOT / "examples" / "eval_cases.jsonl"), help="JSONL 用例路径")
    parser.add_argument("--k", type=int, default=5, help="Recall@K 的 K（默认 5）")
    parser.add_argument("--negative-threshold", type=float, default=0.35, help="负例首条得分判定阈值（默认 0.35）")
    parser.add_argument("--experiment", action="store_true", help="追加 A/B/C/D 六组离线对照")
    parser.add_argument("--json", action="store_true", help="输出 JSON 结果")
    parser.add_argument("--home", default="", help="可选：指定数据目录父目录（写入 eval-data/）；默认临时目录")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _reconfigure_stdio()
    args = parse_args(argv)
    cases = load_cases(Path(args.cases).expanduser())
    temp_dir: str | None = None
    if args.home:
        home = Path(args.home).expanduser() / "eval-data"
        if home.exists():
            shutil.rmtree(home, ignore_errors=True)
        home.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir = tempfile.mkdtemp(prefix="semantic-memory-eval-")
        home = Path(temp_dir)
    cfg = Config(home=home, scope="vllm-team", project="vllm", mcp_profile="readonly")
    manager = MemoryManager(cfg)
    try:
        records = seed_demo_records(manager)
        title_to_id = {rec["title"]: rec["id"] for rec in records.values()}
        result = evaluate_dataset(manager, cases, title_to_id, k=args.k, negative_threshold=args.negative_threshold)
        experiment = None
        if args.experiment:
            answerable = [
                {"query": c["query"], "relevant_ids": [title_to_id[t] for t in c["expected_titles"] if t in title_to_id]}
                for c in cases
                if c["expected_titles"]
            ]
            experiment = run_abc_d_experiment(manager, answerable, k=args.k)
            result["experiment"] = {
                "k": experiment["k"],
                "token_budget": experiment["token_budget"],
                "summary": experiment["summary"],
            }
    finally:
        manager.close()
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_report(result)
        if experiment is not None:
            _print_experiment(experiment)
        print("")
        print(format_evaluation(result["retrieval"]).splitlines()[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

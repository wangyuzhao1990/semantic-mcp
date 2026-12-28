#!/usr/bin/env python3
"""端到端演示：vLLM TTFT 增长 40% 场景 + 语义分区路由 + 记忆生命周期 + Hook 注入/写回闭环。

运行：
    python scripts/demo.py
默认在系统临时目录创建隔离数据目录（不会向仓库写入数据），可用 ``--home DIR`` 指定。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from semantic_memory.config import Config  # noqa: E402
from semantic_memory.evaluation import evaluate_retrieval  # noqa: E402
from semantic_memory.hook import execute_hook  # noqa: E402
from semantic_memory.manager import MemoryManager  # noqa: E402
from semantic_memory.metrics import estimate_tokens  # noqa: E402
from semantic_memory.security import ConflictError  # noqa: E402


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


# 8 条 vLLM 团队主题记忆；title 同时被 examples/eval_cases.jsonl 引用。
SEED_RECORDS: list[dict] = [
    {
        "key": "root_cause",
        "title": "vLLM 升级后 TTFT 增长 40% 根因：请求模板破坏公共前缀",
        "content": (
            "2026-11 将 vLLM 从 v0.8.5 升级到 v0.9.0 后，线上 TTFT P95 从 320ms 上升到 450ms（+40.6%）。"
            "定位过程：对比升级前后请求日志发现，新版本 chat template 把每个请求的 request_id 与时间戳拼在了 "
            "system prompt 之前，导致不同请求的公共前缀不再一致，Automatic Prefix Caching 命中率从 68% 降到 21%，"
            "GPU KV Cache 无法复用，prefill 阶段显著变长。修复方案：在 serving_chat.py 中恢复稳定前缀顺序"
            "（system prompt → 工具定义 → 历史对话 → 动态 request_id 放到最后），并在网关层统一模板版本；"
            "修复后 Prefix Caching 命中率恢复到 66%，TTFT P95 回落到 332ms。"
        ),
        "kind": "semantic",
        "validation": "verified",
        "confidence": 0.95,
        "tags": ["vllm", "ttft", "prefix-caching", "root-cause"],
        "entities": ["vLLM", "TTFT", "Prefix Caching", "KV Cache", "serving_chat.py"],
        "files": ["vllm/entrypoints/openai/serving_chat.py"],
        "version_range": "v0.8.5..v0.9.0",
        "error_codes": ["TTFT-040"],
        "source": {"type": "experiment", "ref": "bench-ttft-2026-11", "file": "bench/ttft_p95.csv"},
    },
    {
        "key": "prefix_caching",
        "title": "vLLM Prefix Caching 机制与命中率排查清单",
        "content": (
            "vLLM 的 Automatic Prefix Caching 以 KV block 的 token 序列哈希为键；只有前缀 token 完全一致"
            "（相同模板、相同 system prompt、相同工具定义顺序）才可能命中，属于精确复用而非语义相似复用。"
            "命中率下降常见原因：动态字段（request_id、时间戳、随机 nonce）插到前缀前部、不同请求工具定义顺序不同、"
            "多租户混用同一模型但模板版本不一致。排查步骤：开启 prefix_cache_hit_rate 指标与日志，按租户/模板版本"
            "分组对比 prefill token 数与 TTFT；修复后观察命中率与 KV Cache 显存占用是否同步恢复。"
        ),
        "kind": "semantic",
        "validation": "verified",
        "confidence": 0.9,
        "tags": ["vllm", "prefix-caching", "kv-cache", "ttft"],
        "entities": ["vLLM", "Prefix Caching", "TTFT", "KV Cache"],
        "files": ["vllm/v1/core/block_pool.py"],
        "version_range": "v0.8.x..v0.9.x",
        "error_codes": [],
        "source": {"type": "document", "ref": "docs/prefix-caching.md"},
    },
    {
        "key": "kv_cache",
        "title": "KV Cache 与 PagedAttention 原理及显存排查",
        "content": (
            "vLLM 使用 PagedAttention 把 KV Cache 切分为固定大小 block（默认 16 tokens），通过 block table 映射，"
            "减少显存碎片。显存不足时可调整 gpu_memory_utilization 与 max_num_seqs，并关注 kv_cache_usage、"
            "preemption 次数和 swap 次数。KV Cache 占用高不等于命中率高：命中率取决于前缀复用，显存占用取决于并发序列"
            "长度与 block 管理；两者需要分别监控。KVCache 分块聚类与选择性召回属于后端研究项，与语义记忆分区不是同一概念。"
        ),
        "kind": "semantic",
        "validation": "verified",
        "confidence": 0.9,
        "tags": ["vllm", "kv-cache", "pagedattention", "gpu"],
        "entities": ["vLLM", "KV Cache", "PagedAttention", "GPU"],
        "files": ["vllm/attention/backends/flash_attn.py"],
        "version_range": "v0.8.x..v0.9.x",
        "error_codes": ["CUDA-OOM"],
        "source": {"type": "code", "ref": "vllm/attention/backends/flash_attn.py"},
    },
    {
        "key": "scheduling",
        "title": "vLLM 请求调度与 Continuous Batching 调优经验",
        "content": (
            "vLLM 调度器按先到先服务结合 prefill/decode 优先级运行 Continuous Batching；升级 v0.9.0 后注意 "
            "max_num_batched_tokens、max_num_seqs、chunked_prefill 默认值变化。TTFT 突然上升时先看等待队列长度、"
            "running/waiting 队列、preemption 与调度延迟，再检查 prefix cache 命中率；如果只调整调度参数而公共前缀被破坏，"
            "长 prefill 仍会让 TTFT 恶化。请求调度优化可降低排队延迟，但无法弥补 prefix cache 失效带来的 prefill 计算量。"
        ),
        "kind": "semantic",
        "validation": "verified",
        "confidence": 0.88,
        "tags": ["vllm", "scheduling", "continuous-batching", "ttft"],
        "entities": ["vLLM", "Continuous Batching", "TTFT", "Prefill"],
        "files": ["vllm/core/scheduler.py"],
        "version_range": "v0.8.5..v0.9.0",
        "error_codes": [],
        "source": {"type": "experiment", "ref": "bench-scheduler-2026-10"},
    },
    {
        "key": "baseline",
        "title": "历史性能测试基线：TTFT P95 320ms 与测试方法",
        "content": (
            "2026-10 在 8×H100、Qwen2.5-32B、并发 64、输入 2k tokens 条件下测得历史基线：TTFT P50=210ms、"
            "P95=320ms、TPOT=28ms、吞吐 1450 tokens/s，prefix cache 命中率 68%。压测脚本位于 bench/ttft_bench.py，"
            "使用固定随机种子与固定请求模板，结果保存到 bench/results/2026-10-baseline.json。任何版本升级前后必须用同一"
            "压测配置与相同缓存冷热状态对比，否则 TTFT 数据不可比。"
        ),
        "kind": "episodic",
        "validation": "verified",
        "confidence": 0.93,
        "tags": ["vllm", "ttft", "benchmark", "baseline", "performance"],
        "entities": ["vLLM", "TTFT", "H100", "Qwen2.5-32B", "TPOT"],
        "files": ["bench/ttft_bench.py", "bench/results/2026-10-baseline.json"],
        "version_range": "v0.8.5",
        "error_codes": [],
        "source": {"type": "experiment", "ref": "bench/results/2026-10-baseline.json"},
    },
    {
        "key": "gpu_comm",
        "title": "NCCL GPU 通信超时排查经验（NCCL-504）",
        "content": (
            "多卡张量并行推理中出现 NCCL 通信超时（NCCL-504 / watchdog timeout）通常与网卡拓扑、NCCL_P2P_DISABLE、"
            "IB 网卡 MTU、某张 GPU 掉卡或某 rank 进入死锁有关。排查顺序：nvidia-smi topo -m 确认 NVLink/PCIe 拓扑，"
            "检查 dmesg 与 Xid 错误，确认 NCCL_DEBUG=INFO 日志中最后完成的 collective，逐卡压测带宽。"
            "升级 vLLM 后若同时出现 TP 通信超时，应先单独验证 GPU 通信，再判断是否与请求调度或 KV Cache 相关。"
        ),
        "kind": "semantic",
        "validation": "verified",
        "confidence": 0.9,
        "tags": ["gpu", "nccl", "communication", "timeout"],
        "entities": ["NCCL", "GPU", "NVLink", "IB", "vLLM"],
        "files": [],
        "version_range": "",
        "error_codes": ["NCCL-504", "NCCL-TIMEOUT"],
        "source": {"type": "issue", "ref": "INFRA-2041"},
    },
    {
        "key": "frontend",
        "title": "React 前端缓存与构建优化记录",
        "content": (
            "推理控制台前端使用 React + Vite：接口响应通过 React Query 设置 staleTime=30s 缓存，静态资源用内容哈希"
            "文件名配合 CDN 长缓存，避免发布后旧 chunk 404；大表格使用虚拟列表。排查页面卡顿先用 React DevTools "
            "Profiler 定位重复渲染，再检查 useMemo/useCallback 依赖；不要用记忆服务里的历史前端结论替代当前代码与构建产物。"
        ),
        "kind": "semantic",
        "validation": "verified",
        "confidence": 0.85,
        "tags": ["frontend", "react", "cache", "vite"],
        "entities": ["React", "Vite", "CDN", "React Query"],
        "files": ["web/src/App.tsx"],
        "version_range": "",
        "error_codes": [],
        "source": {"type": "document", "ref": "web/docs/cache.md"},
    },
    {
        "key": "database",
        "title": "PostgreSQL 记忆表设计与 pgvector 索引",
        "content": (
            "生产环境使用 PostgreSQL 16 存储共享记忆，表 memory_item(id, scope, project, title, content, "
            "embedding vector(1024), valid_from, valid_to, content_hash)，并按 (scope, project) 建分区与索引。"
            "向量检索使用 pgvector HNSW（m=16, ef_construction=64），过滤条件先走 scope/project B-tree 索引；"
            "更新采用闭区间版本表而不是原地覆盖，删除采用 tombstone + 异步清理。SQLite 本地原型保留相同逻辑字段。"
        ),
        "kind": "semantic",
        "validation": "verified",
        "confidence": 0.88,
        "tags": ["database", "postgresql", "pgvector", "schema"],
        "entities": ["PostgreSQL", "pgvector", "HNSW", "SQLite"],
        "files": ["migrations/001_memory.sql"],
        "version_range": "PostgreSQL 16",
        "error_codes": [],
        "source": {"type": "document", "ref": "docs/db-design.md"},
    },
]

MAIN_QUERY = "请分析最近 vLLM 升级后 TTFT 增长 40% 的原因，并修复相关问题"
VARIANT_QUERIES = [
    "KV Cache 前缀缓存 命中率 下降 怎么排查",
    "vLLM 请求调度 continuous batching TTFT 等待队列",
    "NCCL GPU 通信 超时 NCCL-504",
    "React 前端 缓存 构建 优化",
    "PostgreSQL 记忆表 pgvector 索引设计",
]


def seed_demo_records(manager: MemoryManager) -> dict[str, dict]:
    """写入 8 条种子记忆并返回 key → record 映射（重复调用会新建，仅用于独立数据目录）。"""
    out: dict[str, dict] = {}
    for spec in SEED_RECORDS:
        payload = {k: v for k, v in spec.items() if k != "key"}
        rec = manager.store_memory(**payload, actor="demo")
        out[spec["key"]] = rec
    return out


def _print_partition_table(routed: list[dict]) -> None:
    if not routed:
        print("  （无命中分区）")
        return
    for idx, part in enumerate(routed, 1):
        print(
            f"  {idx}. {part['name']} [{part['partition_id']}] score={part['score']:.4f} "
            f"(cos={part.get('cosine', 0):.3f}, kw={part.get('keyword_score', 0):.3f}, "
            f"ent={part.get('entity_score', 0):.2f}, file={part.get('file_score', 0):.2f}, "
            f"err={part.get('error_score', 0):.2f}, has_center={part.get('has_center')})"
        )


def _print_results(results: list[dict], indent: str = "  ") -> None:
    if not results:
        print(f"{indent}（无结果）")
        return
    for idx, rec in enumerate(results, 1):
        srcs = rec.get("sources") or []
        src_txt = srcs[0].get("ref") or srcs[0].get("url") or srcs[0].get("type") if srcs else "-"
        matched = ",".join(f"{m['partition_id']}({m.get('role', 'primary')})" for m in rec.get("matched_partitions", []))
        print(
            f"{indent}{idx}. {rec['title']}\n"
            f"{indent}   id={rec['id']} | 分区={rec.get('primary_partition_name') or rec.get('primary_partition')} | "
            f"score={rec['score']:.4f} (vec={rec.get('vector_score', 0):.3f}, lex={rec.get('lexical_score', 0):.3f}, "
            f"meta={rec.get('metadata_score', 0):.2f}, ver={rec.get('version_score', 0):.2f}) | "
            f"验证={rec.get('validation')} | v{rec.get('version')} | 命中分区={matched} | 来源={src_txt}"
        )


def run_demo(home: Path | None = None, cleanup: bool = True, *, verbose: bool = True, view=None) -> dict:
    """运行完整演示；返回关键指标字典（供测试或 README 引用）。"""
    import contextlib
    import io

    buf = io.StringIO()
    stack = contextlib.ExitStack()
    if view is None and verbose:
        stack.enter_context(contextlib.redirect_stdout(buf))
    elif view is not None:
        stack.enter_context(contextlib.redirect_stdout(view))

    temp_dir: str | None = None
    if home is None:
        temp_dir = tempfile.mkdtemp(prefix="semantic-memory-demo-")
        home = Path(temp_dir)
    home = Path(home)
    if home.exists():
        # 使用独立子目录，避免污染 --home 指定目录中其它数据
        demo_home = home / "demo-data"
        if demo_home.exists():
            shutil.rmtree(demo_home, ignore_errors=True)
    else:
        demo_home = home
        home.mkdir(parents=True, exist_ok=True)

    summary: dict = {}
    try:
        with stack:
            cfg = Config(home=demo_home, scope="vllm-team", project="vllm", mcp_profile="readwrite")
            manager = MemoryManager(cfg)
            print("== 1. 初始化与种子记忆 ==")
            print(f"数据目录: {demo_home}")
            print(f"scope={cfg.scope} project={cfg.project} embedding={manager.embedding_model_tag} "
                  f"context_budget={cfg.context_token_budget} tokens")
            records = seed_demo_records(manager)
            for key, rec in records.items():
                print(f"  - {key:14s} {rec['id']} → 主分区 {rec['primary_partition']:24s} validation={rec['validation']}")
            summary["seeded"] = {k: v["id"] for k, v in records.items()}

            print("\n== 2. 主查询：语义分区路由 ==")
            print(f"查询: {MAIN_QUERY}")
            route = manager.route(MAIN_QUERY)
            _print_partition_table(route)
            print("  路由耗时(ms):", {k: round(v, 3) for k, v in manager.last_stage_timings.items()})
            search = manager.search_with_meta(MAIN_QUERY, top_k=5)
            print(f"  路由分区数={len(search['routed_partitions'])} fallback_full_search={search['fallback_full_search']} "
                  f"候选数={search['candidate_count']} 去重后池={search['pool_count']} 结果数={len(search['results'])}")
            print("  阶段耗时(ms):", {k: round(v, 3) for k, v in search["timings_ms"].items()})
            _print_results(search["results"])
            main_relevant = [records["root_cause"]["id"], records["prefix_caching"]["id"], records["baseline"]["id"]]
            eval_main = evaluate_retrieval(manager, [{"query": MAIN_QUERY, "relevant_ids": main_relevant}], k=5)
            print(f"  Recall@5={eval_main['recall_at_k_mean']} Precision@5={eval_main['precision_at_k_mean']} "
                  f"nDCG@5={eval_main['ndcg_at_k_mean']} MRR={eval_main['mrr_mean']}")

            contexts = manager.build_context(MAIN_QUERY, session_id="demo-session", task_id="demo", action="prompt_submit")
            packed_tokens = contexts["token_estimate"]
            print(f"\n  Context Packing: 注入 {len(contexts['record_ids'])} 条，估算 {packed_tokens} tokens / 预算 {contexts['token_budget']}")
            print("  摘录预览:")
            for line in (contexts["context"] or "").splitlines()[:9]:
                print("    " + line)
            full = manager.search_with_meta(MAIN_QUERY, partitions="all", top_k=5)
            full_tokens = estimate_tokens(manager.pack_context(full["results"], max_tokens=cfg.context_token_budget))
            savings = round((full_tokens - packed_tokens) / full_tokens * 100, 1) if full_tokens else 0.0
            print(f"  全量 top5 打包估算: {full_tokens} tokens；分区路由打包 {packed_tokens} tokens"
                  f"（相对全库候选节省 {savings}%）")
            summary["main_tokens"] = packed_tokens
            summary["main_context_ids"] = contexts["record_ids"]

            print("\n== 3. 变体查询（路由 + Top1） ==")
            variant_reports = []
            for query in VARIANT_QUERIES:
                payload = manager.search_with_meta(query, top_k=5)
                routed = [p["partition_id"] for p in payload["routed_partitions"]]
                top = payload["results"][0] if payload["results"] else None
                top_title = top["title"] if top else "（无）"
                top_part = (top.get("primary_partition") if top else "") or ""
                print(f"  Q: {query}")
                print(f"     路由={routed} fallback={payload['fallback_full_search']} 候选={payload['candidate_count']} "
                      f"Top1=【{top_part}】{top_title}")
                variant_reports.append({"query": query, "routed": routed, "top1": top_title, "top1_partition": top_part})
            summary["variants"] = variant_reports

            print("\n== 4. 记忆生命周期：update / 版本冲突 / consolidate / forget ==")
            root_id = records["root_cause"]["id"]
            updated = manager.update(root_id, {"summary": "根因：chat template 将 request_id 放在 system prompt 之前破坏了 Prefix Caching 公共前缀。"}, reason="demo 更新摘要", expected_version=1, actor="demo")
            print(f"  update {root_id} → version={updated['version']}，历史版本数={len(manager.store.get_versions(root_id))}")
            try:
                manager.update(root_id, {"summary": "过时的并发写入"}, expected_version=1, actor="demo")
            except ConflictError as exc:
                print(f"  乐观并发冲突已拦截（expected_version=1）: {exc}")
            # 重复内容写入两条（不启用 dedupe），演示 consolidate 合并来源
            dup_content = "重复经验：vLLM 压测前需先预热 prefix cache，并在报告中记录命中率与缓存冷热状态，否则 TTFT 对比不可比。"
            dup_a = manager.store_memory(title="压测经验：预热 prefix cache（A）", content=dup_content, validation="observation", tags=["benchmark"], source={"type": "experiment", "ref": "bench-note-A"}, actor="demo")
            dup_b = manager.store_memory(title="压测经验：预热 prefix cache（B）", content=dup_content, validation="observation", tags=["benchmark"], source={"type": "experiment", "ref": "bench-note-B"}, actor="demo")
            report = manager.consolidate(scope=cfg.scope, project=cfg.project, by_hash=True, actor="demo")
            print(f"  consolidate: 组数={report['group_count']} 合并重复={report['merged_count']} "
                  f"canonical={report['groups'][0]['canonical_id'] if report['groups'] else '-'} "
                  f"来源数={report['groups'][0]['source_count'] if report['groups'] else '-'}")
            canonical_rec = manager.get_record(dup_a["id"] if dup_a["status"] == "active" else dup_b["id"]) if report["groups"] else None
            if report["groups"]:
                canonical_id = report["groups"][0]["canonical_id"]
                canonical_rec = manager.get_record(canonical_id)
                print(f"    合并后记录 {canonical_id} sources={[s.get('ref') for s in canonical_rec['sources']]} status={canonical_rec['status']}")
            # 待遗忘记录
            temp_rec = manager.store_memory(
                title="临时调试记录：含敏感令牌待清理",
                content="临时调试：api_key=sk-demo-secret-1234567890abcdef 仅用于演示脱敏与遗忘。",
                validation="observation",
                tags=["temp", "demo"],
                actor="demo",
            )
            print(f"  脱敏写入: redactions={temp_rec.get('redactions')} 内容已替换={('sk-demo' not in temp_rec['content'])}")
            forget_res = manager.forget(temp_rec["id"], reason="demo 清理", actor="demo")
            tomb = manager.store.get_tombstone(temp_rec["id"])
            print(f"  forget {temp_rec['id']}: deleted={forget_res['deleted']} tombstone.cleanup_status={tomb['cleanup_status']} "
                  f"audit={forget_res['audit_id']}")
            print(f"  清理详情: {json.dumps(tomb['cleanup_detail'], ensure_ascii=False)}")
            summary["update_version"] = updated["version"]
            summary["consolidate_merged"] = report["merged_count"]
            summary["forget_cleanup"] = tomb["cleanup_status"]

            print("\n== 5. Hook 注入 / 去重 / 写回闭环 ==")
            hook_session = "demo-hook-session"
            out1 = execute_hook("UserPromptSubmit", {"session_id": hook_session, "prompt": MAIN_QUERY}, cfg)
            inj1 = json.loads(out1) if out1 else {}
            ctx1 = inj1.get("hookSpecificOutput", {})
            print(f"  UserPromptSubmit #1 → hookEventName={ctx1.get('hookEventName')} "
                  f"additionalContext 长度={len(ctx1.get('additionalContext', ''))} tokens≈{estimate_tokens(ctx1.get('additionalContext', ''))}")
            out2 = execute_hook("UserPromptSubmit", {"session_id": hook_session, "prompt": MAIN_QUERY}, cfg)
            print(f"  重复 UserPromptSubmit #2 → stdout={out2!r}（会话级去重，无重复注入）")
            execute_hook("Stop", {
                "session_id": hook_session,
                "verified_facts": ["已验证回滚 vLLM 到 v0.8.5 后 Prefix Caching 命中率恢复到 68%，TTFT P95 恢复 320ms"],
                "hypotheses": ["可能是 v0.9.0 调度器默认参数变化放大了 TTFT 波动，待验证"],
            }, cfg)
            stop_recs = manager.store.list_records(cfg.scope, cfg.project, statuses=("active",), session_id=hook_session)
            verified = [r for r in stop_recs if r["validation"] == "verified" and "回滚 vLLM" in r["content"]]
            hypotheses = [r for r in stop_recs if r["validation"] == "hypothesis"]
            print(f"  Stop 写回：verified={len(verified)} 条 ({[r['id'] for r in verified]})，"
                  f"hypothesis={len(hypotheses)} 条 ({[r['id'] for r in hypotheses]})")
            next_query = "回滚 vLLM 到 v0.8.5 后 Prefix Caching 命中率和 TTFT 恢复了吗？"
            out3 = execute_hook("UserPromptSubmit", {"session_id": hook_session, "prompt": next_query}, cfg)
            inj3 = json.loads(out3) if out3 else {}
            ctx3 = inj3.get("hookSpecificOutput", {}).get("additionalContext", "")
            print(f"  下一轮 UserPromptSubmit → 返回 {len(ctx3)} 字符；包含 Stop 写回的已验证结论="
                  f"{'回滚 vLLM 到 v0.8.5' in ctx3}；包含待验证假设="
                  f"{'调度器默认参数' in ctx3}（默认只注入 verified）")
            post_out = execute_hook("PostToolUse", {
                "session_id": hook_session,
                "tool_name": "bash",
                "tool_input": {"command": "pytest tests/test_ttft.py -q"},
                "tool_response": "2 passed in 0.42s; TTFT P95=332ms prefix cache hit rate=66%",
            }, cfg)
            post_recs = [r for r in manager.store.list_records(cfg.scope, cfg.project, statuses=("active",), session_id=hook_session)
                         if r["validation"] == "observation"]
            print(f"  PostToolUse 静默写回 observation={len(post_recs)} 条；stdout={post_out!r}；"
                  f"title={post_recs[0]['title'] if post_recs else '-'}")
            execute_hook("SessionEnd", {"session_id": hook_session}, cfg)
            pending = manager.store.list_maintenance(status="pending")
            print(f"  SessionEnd 持久维护队列：pending={len(pending)}（consolidate 已在队列中同步消费）")
            summary["hook_next_turn_verified"] = "回滚 vLLM 到 v0.8.5" in ctx3
            summary["hook_next_turn_hypothesis_excluded"] = "调度器默认参数" not in ctx3

            print("\n== 6. 访问指标 ==")
            metrics = manager.access_metrics()
            print(f"  调用总数={metrics.get('total_calls')} actions={metrics.get('actions')}")
            lat = metrics.get("latency_ms") or {}
            print(f"  延迟(ms): P50={lat.get('p50')} P95={lat.get('p95')} P99={lat.get('p99')} max={lat.get('max')}")
            summary["metrics"] = {"total_calls": metrics.get("total_calls"), "latency_p95": lat.get("p95")}
            manager.close()
    finally:
        if temp_dir and cleanup:
            shutil.rmtree(temp_dir, ignore_errors=True)

    if verbose and view is None:
        text = buf.getvalue()
        if text:
            print(text, end="")
        summary["output"] = text
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="semantic-memory 端到端演示（vLLM TTFT 40% 场景）")
    parser.add_argument("--home", default="", help="指定数据目录的父目录（演示写入其下 demo-data/；默认使用临时目录）")
    parser.add_argument("--keep-home", action="store_true", help="保留临时演示数据目录以便检查")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _reconfigure_stdio()
    args = parse_args(argv)
    home = Path(args.home).expanduser() if args.home else None
    if home is not None:
        home.mkdir(parents=True, exist_ok=True)
    run_demo(home=home, cleanup=not args.keep_home, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

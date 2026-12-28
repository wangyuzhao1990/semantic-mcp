"""HashEmbedder 确定性、维度/归一化与中文相似度测试（零网络依赖）。"""

from __future__ import annotations

import math

import pytest

from semantic_memory.embedding import HashEmbedder, build_embedder, cosine_similarity
from semantic_memory.config import Config


def _norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def test_hash_embedder_deterministic_same_text():
    e1 = HashEmbedder(dim=128)
    e2 = HashEmbedder(dim=128)
    text = "vLLM 升级后 TTFT 增长 40%，Prefix Caching 命中率下降"
    assert e1.embed(text) == e2.embed(text)
    assert e1.embed(text) == e1.embed(text)


def test_hash_embedder_dimension_and_normalization():
    emb = HashEmbedder(dim=256)
    vec = emb.embed("KV Cache 与 PagedAttention 显存排查 NCCL-504")
    assert len(vec) == 256
    assert all(isinstance(x, float) for x in vec)
    assert _norm(vec) == pytest.approx(1.0, abs=1e-6)


def test_hash_embedder_empty_text_zero_vector():
    emb = HashEmbedder(dim=64)
    vec = emb.embed("")
    assert len(vec) == 64
    assert all(x == 0.0 for x in vec)
    assert cosine_similarity(vec, emb.embed("ttft")) == 0.0


def test_hash_embedder_dim_mismatch_cosine_is_zero():
    a = HashEmbedder(dim=64).embed("ttft")
    b = HashEmbedder(dim=128).embed("ttft")
    assert cosine_similarity(a, b) == 0.0
    assert cosine_similarity([], []) == 0.0


def test_hash_embedder_chinese_similarity_ordering():
    emb = HashEmbedder(dim=256)
    anchor = emb.embed("vLLM 升级后 TTFT 首字延迟增长 40%，前缀缓存命中率下降")
    related = emb.embed("vLLM TTFT 延迟增长，Prefix Caching 命中率下降原因分析")
    unrelated = emb.embed("PostgreSQL 数据库表结构索引设计")
    sim_related = cosine_similarity(anchor, related)
    sim_unrelated = cosine_similarity(anchor, unrelated)
    assert sim_related > sim_unrelated
    assert sim_related > 0.2
    assert sim_unrelated < 0.15


def test_hash_embedder_english_tokens_and_camel_case():
    emb = HashEmbedder(dim=256)
    anchor = emb.embed("PagedAttention KV cache block eviction and TTFT latency")
    related = emb.embed("PagedAttention eviction TTFT latency")
    unrelated = emb.embed("React frontend Vite build cache")
    assert cosine_similarity(anchor, related) > cosine_similarity(anchor, unrelated)
    assert cosine_similarity(anchor, related) > 0.25


def test_build_embedder_defaults_to_hash():
    emb = build_embedder(Config())
    assert isinstance(emb, HashEmbedder)
    assert emb.dimension == 256
    assert emb.model_name == "hash-v1"


def test_build_embedder_respects_dim():
    emb = build_embedder(Config(embedding_dim=96))
    assert len(emb.embed("测试")) == 96

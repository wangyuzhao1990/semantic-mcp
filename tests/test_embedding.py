"""HashEmbedder 确定性、维度/归一化与中文相似度测试（零网络依赖）。"""

from __future__ import annotations

import math

import pytest

from semantic_memory.embedding import (
    EmbeddingError,
    HashEmbedder,
    OpenAICompatibleEmbedder,
    build_embedder,
    cosine_similarity,
)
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


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._body = __import__("json").dumps(payload).encode("utf-8")

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._body


def test_openai_compatible_embedder_request_parse_and_model_tag(monkeypatch):
    import json
    import urllib.request

    captured: dict = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["data"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeHTTPResponse(
            {
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0, 0.0]},
                    {"index": 0, "embedding": [1.0, 0.0, 0.0]},
                ]
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    emb = OpenAICompatibleEmbedder(
        base_url="http://localhost:9999/v1",
        model="BAAI/bge-m3",
        api_key="test-key",
        timeout=1.5,
    )
    vectors = emb.embed_batch(["first", "second"])
    assert vectors == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert emb.dimension == 3
    assert emb.last_fallback is False and emb.last_error is None
    assert captured["url"] == "http://localhost:9999/v1/embeddings"
    assert captured["data"] == {"model": "BAAI/bge-m3", "input": ["first", "second"]}
    assert captured["headers"].get("Authorization") == "Bearer test-key"
    assert captured["timeout"] == 1.5
    cfg = Config(
        embedding_provider="openai_compatible",
        embedding_model="BAAI/bge-m3",
        embedding_base_url="http://localhost:9999/v1",
    )
    built = build_embedder(cfg)
    assert isinstance(built, OpenAICompatibleEmbedder)
    assert built.model_name == "BAAI/bge-m3"


def test_openai_compatible_embedder_falls_back_to_hash_on_network_error(monkeypatch):
    import urllib.error
    import urllib.request

    def failing_urlopen(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    emb = OpenAICompatibleEmbedder(base_url="http://127.0.0.1:1", fallback=True, fallback_dim=64)
    text = "KV Cache 前缀缓存 TTFT"
    vec = emb.embed(text)
    assert emb.last_fallback is True
    assert "connection refused" in (emb.last_error or "")
    assert vec == HashEmbedder(dim=64).embed(text)
    strict = OpenAICompatibleEmbedder(base_url="http://127.0.0.1:1", fallback=False, fallback_dim=64)
    with pytest.raises(EmbeddingError):
        strict.embed(text)

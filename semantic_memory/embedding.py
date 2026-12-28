"""文本向量化：默认零依赖的确定性 HashEmbedder，可选 OpenAI 兼容远端服务。

向量约定：
- ``HashEmbedder`` 输出固定 ``dim`` 维、L2 归一化（全零文本返回零向量）；
- ``OpenAICompatibleEmbedder`` 调用 ``{base_url}/v1/embeddings``（base_url 已带 /v1 时自动去重），
  用于对接 vLLM / TEI 暴露的 BGE-M3、Qwen3-Embedding 等模型；网络失败时可按配置降级为 HashEmbedder。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from typing import Any, Protocol, Sequence

from .config import Config


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    dimension: int
    model_name: str

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...


_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*")
_HAN_RUN_RE = re.compile(r"[㐀-䶿一-鿿]+")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").lower()


def extract_hash_features(text: str) -> Counter[str]:
    """把中英文混合文本拆成可共享的子串/词特征。

    - 英文/标识符：小写单词、驼峰拆分结果、相邻二元组、长词 3-gram；
    - 中文：单字、二元组、三元组（共享子串即可产生相似度）；
    - 特征本身参与哈希，因此同义改写中的共同词/子串会落在同一维度上。
    """
    normalized = _normalize(text)
    raw_original = unicodedata.normalize("NFKC", text or "")
    features: Counter[str] = Counter()

    ascii_tokens = _ASCII_TOKEN_RE.findall(normalized)
    for tok in ascii_tokens:
        features[f"w:{tok}"] += 1
        parts = [p for p in re.split(r"[._/-]+", tok) if p]
        if len(parts) > 1:
            for p in parts:
                features[f"w:{p}"] += 1
        if len(tok) >= 4 and tok.isalpha():
            for i in range(len(tok) - 2):
                features[f"c3:{tok[i:i + 3]}"] += 1
    for a, b in zip(ascii_tokens, ascii_tokens[1:]):
        features[f"w2:{a}|{b}"] += 1

    # 驼峰标识符（vLLM、PrefixCaching 等）拆分出子词，帮助小写查询与文档对齐。
    for token in re.findall(r"[A-Za-z][A-Za-z0-9]{2,}", raw_original):
        pieces = [p.lower() for p in _CAMEL_RE.findall(token) if p]
        if len(pieces) > 1:
            for p in pieces:
                features[f"w:{p}"] += 1

    for run in _HAN_RUN_RE.findall(normalized):
        for ch in run:
            features[f"h1:{ch}"] += 1
        for i in range(len(run) - 1):
            features[f"h2:{run[i:i + 2]}"] += 1
        for i in range(len(run) - 2):
            features[f"h3:{run[i:i + 3]}"] += 1
    return features


def _feature_weight(feature: str) -> float:
    if feature.startswith("h1:"):
        return 0.25
    if feature.startswith("h2:"):
        return 1.0
    if feature.startswith("h3:"):
        return 0.45
    if feature.startswith("w2:"):
        return 0.55
    if feature.startswith("c3:"):
        return 0.3
    return 1.0


class HashEmbedder:
    """无网络、确定性的特征哈希向量器；对中英文共享词与共享子串敏感。"""

    def __init__(self, dim: int = 256) -> None:
        if not 32 <= int(dim) <= 8192:
            raise ValueError("dim 必须在 32–8192 之间")
        self.dimension = int(dim)
        self.model_name = "hash-v1"

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        counts = extract_hash_features(text)
        if not counts:
            return vec
        for feature, count in counts.items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8, person=b"semem-v1").digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            tf = 1.0 + math.log(count)
            vec[idx] += sign * _feature_weight(feature) * tf
        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 1e-12:
            return vec
        return [v / norm for v in vec]


class OpenAICompatibleEmbedder:
    """通过 ``{base_url}/v1/embeddings`` 调用远端嵌入服务，可降级到 HashEmbedder。"""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        model: str = "BAAI/bge-m3",
        api_key: str = "",
        timeout: float = 5.0,
        fallback: bool = True,
        fallback_dim: int = 256,
        dimension: int | None = None,
    ) -> None:
        base = (base_url or "").strip().rstrip("/")
        if not base:
            base = "http://127.0.0.1:8000"
        if base.endswith("/embeddings"):
            self.endpoint = base
        elif base.endswith("/v1"):
            self.endpoint = base + "/embeddings"
        else:
            self.endpoint = base + "/v1/embeddings"
        self.base_url = base
        self.model_name = model or "BAAI/bge-m3"
        self.api_key = api_key or ""
        self.timeout = float(timeout)
        self.fallback_enabled = bool(fallback)
        self._fallback = HashEmbedder(fallback_dim)
        self.dimension = int(dimension) if dimension else int(fallback_dim)
        self.last_fallback = False
        self.last_error: str | None = None

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        texts = [str(t or "") for t in texts]
        if not texts:
            return []
        try:
            vectors = self._request(texts)
            self.last_fallback = False
            self.last_error = None
            if vectors:
                self.dimension = len(vectors[0])
            return vectors
        except Exception as exc:  # 网络/解析错误统一降级，避免阻塞 CLI
            self.last_error = f"{type(exc).__name__}: {exc}"
            if not self.fallback_enabled:
                if isinstance(exc, EmbeddingError):
                    raise
                raise EmbeddingError(self.last_error) from exc
            self.last_fallback = True
            return [self._fallback.embed(t) for t in texts]

    def _request(self, texts: Sequence[str]) -> list[list[float]]:
        payload = {"model": self.model_name, "input": list(texts)}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.endpoint, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read(300).decode("utf-8", errors="replace")
            except Exception:
                pass
            raise EmbeddingError(f"嵌入服务返回 HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise EmbeddingError(f"无法连接嵌入服务 {self.endpoint}: {exc.reason}") from exc
        except TimeoutError as exc:
            raise EmbeddingError(f"嵌入服务超时（{self.timeout}s）") from exc

        try:
            parsed: Any = json.loads(body.decode("utf-8"))
            items = parsed["data"]
            if not isinstance(items, list):
                raise ValueError("data 不是数组")
            items = sorted(items, key=lambda item: int(item.get("index", 0)))
            vectors: list[list[float]] = []
            for item in items:
                emb = item["embedding"]
                if not isinstance(emb, list) or not emb:
                    raise ValueError("embedding 为空")
                vectors.append([float(v) for v in emb])
            if len(vectors) != len(texts):
                raise ValueError(f"返回向量数 {len(vectors)} 与输入数 {len(texts)} 不一致")
            dims = {len(v) for v in vectors}
            if len(dims) != 1:
                raise ValueError("返回向量维度不一致")
            return vectors
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"无法解析嵌入服务响应：{exc}") from exc


def build_embedder(config: Config) -> Embedder:
    """按配置构造向量器。"""
    if config.embedding_provider == "openai_compatible":
        return OpenAICompatibleEmbedder(
            base_url=config.embedding_base_url,
            model=config.effective_embedding_model,
            api_key=config.embedding_api_key,
            timeout=config.embedding_timeout,
            fallback=config.embedding_fallback,
            fallback_dim=config.embedding_dim,
        )
    return HashEmbedder(dim=config.embedding_dim)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """余弦相似度；维度不一致、长度为零或零向量返回 0.0。"""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 1e-18 or nb <= 1e-18:
        return 0.0
    return dot / math.sqrt(na * nb)

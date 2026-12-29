"""配置加载：全部来自环境变量，并提供可直接构造的默认值。

设计约定：
- 数据目录默认 ``~/.semantic-memory``，可用 ``SEMANTIC_MEMORY_HOME`` 覆盖；
- MCP 默认只读（readonly），只有显式设置 readwrite 才向模型暴露写入类工具；
- scope 是服务端强制隔离边界，allowed_scopes 是白名单，模型传参不能越权。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping


def _env_bool(value: str | None, default: bool) -> bool:
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


def _env_int(value: str | None, default: int, minimum: int | None = None, maximum: int | None = None) -> int:
    if value is None or str(value).strip() == "":
        return default
    try:
        parsed = int(str(value).strip())
    except ValueError:
        return default
    if minimum is not None:
        parsed = max(minimum, parsed)
    if maximum is not None:
        parsed = min(maximum, parsed)
    return parsed


def _env_float(value: str | None, default: float, minimum: float | None = None, maximum: float | None = None) -> float:
    if value is None or str(value).strip() == "":
        return default
    try:
        parsed = float(str(value).strip())
    except ValueError:
        return default
    if minimum is not None:
        parsed = max(minimum, parsed)
    if maximum is not None:
        parsed = min(maximum, parsed)
    return parsed


def default_home() -> Path:
    """默认数据目录：``~/.semantic-memory``（不是当前目录，避免在仓库里写入数据）。"""
    return Path(os.path.expanduser("~")) / ".semantic-memory"


@dataclass
class Config:
    """服务配置。所有字段都有安全默认值。"""

    home: Path = field(default_factory=default_home)
    scope: str = "default"
    allowed_scopes: tuple[str, ...] = ()
    project: str = "default"
    mcp_profile: str = "readonly"

    embedding_provider: str = "hash"
    embedding_model: str = ""
    embedding_dim: int = 256
    embedding_base_url: str = "http://127.0.0.1:8000"
    embedding_api_key: str = ""
    embedding_timeout: float = 5.0
    embedding_fallback: bool = True

    route_top_k: int = 3
    route_threshold: float = 0.10
    spill_enabled: bool = True
    spill_count: int = 1
    spill_min_similarity: float = 0.22
    spill_alpha: float = 0.35

    recall_limit: int = 80
    per_partition_limit: int = 40
    rerank_top_n: int = 5
    context_token_budget: int = 2000
    context_item_chars: int = 360
    hook_token_budget: int = 2000
    hook_session_budget: int = 900
    hook_timeout_seconds: float = 10.0
    pre_tool_token_budget: int = 600
    # 自动注入（Hook additionalContext）只允许已确认事实；需要放宽时显式配置。
    inject_validations: tuple[str, ...] = ("verified",)
    # 自动注入的最低精排相关度阈值：低置信度全库回退时避免把无关记忆注入上下文。
    inject_min_score: float = 0.25

    max_content_chars: int = 20000
    max_title_chars: int = 200
    max_query_chars: int = 8000
    consolidate_threshold: float = 0.94
    prefetch_ttl_seconds: int = 300
    prefetch_top_k: int = 10

    audit_recent_limit: int = 200
    debug: bool = False

    def __post_init__(self) -> None:
        self.home = Path(os.path.expanduser(str(self.home)))
        self.scope = (self.scope or "default").strip() or "default"
        scopes: list[str] = []
        for item in (self.allowed_scopes or ()):
            item = str(item).strip()
            if item and item not in scopes:
                scopes.append(item)
        if self.scope not in scopes:
            scopes.insert(0, self.scope)
        self.allowed_scopes = tuple(scopes)
        self.project = (self.project or "default").strip() or "default"
        self.mcp_profile = (self.mcp_profile or "readonly").strip().lower()
        if self.mcp_profile not in {"readonly", "readwrite"}:
            self.mcp_profile = "readonly"
        self.embedding_provider = (self.embedding_provider or "hash").strip().lower()
        if self.embedding_provider not in {"hash", "openai_compatible"}:
            self.embedding_provider = "hash"
        self.embedding_dim = int(self.embedding_dim)
        if not 32 <= self.embedding_dim <= 8192:
            self.embedding_dim = 256
        self.route_top_k = max(1, int(self.route_top_k))
        self.route_threshold = float(self.route_threshold)
        self.spill_count = max(0, min(4, int(self.spill_count)))
        self.spill_alpha = max(0.0, min(1.0, float(self.spill_alpha)))
        self.spill_min_similarity = max(-1.0, min(1.0, float(self.spill_min_similarity)))
        self.recall_limit = max(1, int(self.recall_limit))
        self.per_partition_limit = max(1, int(self.per_partition_limit))
        self.rerank_top_n = max(1, int(self.rerank_top_n))
        self.context_token_budget = max(40, int(self.context_token_budget))
        self.context_item_chars = max(40, int(self.context_item_chars))
        self.hook_token_budget = max(40, int(self.hook_token_budget))
        self.hook_session_budget = max(40, int(self.hook_session_budget))
        self.hook_timeout_seconds = max(0.2, float(self.hook_timeout_seconds))
        self.pre_tool_token_budget = max(40, int(self.pre_tool_token_budget))
        valid_choices = ("verified", "observation", "hypothesis")
        inject_vals: list[str] = []
        for item in (self.inject_validations or ()):
            val = str(item).strip().lower()
            if val in valid_choices and val not in inject_vals:
                inject_vals.append(val)
        self.inject_validations = tuple(inject_vals) if inject_vals else ("verified",)
        self.inject_min_score = max(0.0, min(1.0, float(self.inject_min_score)))
        self.max_content_chars = max(100, int(self.max_content_chars))
        self.max_title_chars = max(16, int(self.max_title_chars))
        self.max_query_chars = max(100, int(self.max_query_chars))
        self.consolidate_threshold = max(0.0, min(1.0, float(self.consolidate_threshold)))
        self.prefetch_ttl_seconds = max(1, int(self.prefetch_ttl_seconds))
        self.prefetch_top_k = max(1, int(self.prefetch_top_k))

    # ---- 派生路径 ----
    @property
    def db_path(self) -> Path:
        return self.home / "memory.sqlite3"

    @property
    def logs_dir(self) -> Path:
        return self.home / "logs"

    @property
    def hooks_log_path(self) -> Path:
        return self.logs_dir / "hooks.jsonl"

    @property
    def effective_embedding_model(self) -> str:
        if self.embedding_model.strip():
            return self.embedding_model.strip()
        return "hash-v1" if self.embedding_provider == "hash" else "BAAI/bge-m3"

    @property
    def is_readwrite(self) -> bool:
        return self.mcp_profile == "readwrite"

    def ensure_dirs(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def with_overrides(self, **kwargs: Any) -> "Config":
        """返回覆盖部分字段的新配置（重新执行校验）。"""
        return replace(self, **kwargs)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **overrides: Any) -> "Config":
        """从环境变量读取配置；``overrides`` 优先于环境变量。"""
        env = os.environ if env is None else env
        scope = (env.get("SEMANTIC_MEMORY_SCOPE") or "default").strip() or "default"
        allowed_raw = env.get("SEMANTIC_MEMORY_ALLOWED_SCOPES", "")
        allowed: Iterable[str] = [part.strip() for part in allowed_raw.split(",") if part.strip()]
        if not allowed_raw.strip():
            allowed = [scope]
        config = cls(
            home=Path(env.get("SEMANTIC_MEMORY_HOME") or str(default_home())),
            scope=scope,
            allowed_scopes=tuple(allowed),
            project=env.get("SEMANTIC_MEMORY_PROJECT") or "default",
            mcp_profile=(env.get("SEMANTIC_MEMORY_MCP_PROFILE") or "readonly").lower(),
            embedding_provider=(env.get("SEMANTIC_MEMORY_EMBEDDING_PROVIDER") or "hash").lower(),
            embedding_model=env.get("SEMANTIC_MEMORY_EMBEDDING_MODEL", ""),
            embedding_dim=_env_int(env.get("SEMANTIC_MEMORY_EMBEDDING_DIM"), 256, 32, 8192),
            embedding_base_url=env.get("SEMANTIC_MEMORY_EMBEDDING_BASE_URL") or "http://127.0.0.1:8000",
            embedding_api_key=env.get("SEMANTIC_MEMORY_EMBEDDING_API_KEY", ""),
            embedding_timeout=_env_float(env.get("SEMANTIC_MEMORY_EMBEDDING_TIMEOUT"), 5.0, 0.2, 120.0),
            embedding_fallback=_env_bool(env.get("SEMANTIC_MEMORY_EMBEDDING_FALLBACK"), True),
            route_top_k=_env_int(env.get("SEMANTIC_MEMORY_ROUTE_TOP_K"), 3, 1, 32),
            route_threshold=_env_float(env.get("SEMANTIC_MEMORY_ROUTE_THRESHOLD"), 0.10, -10.0, 10.0),
            spill_enabled=_env_bool(env.get("SEMANTIC_MEMORY_SPILL_ENABLED"), True),
            spill_count=_env_int(env.get("SEMANTIC_MEMORY_SPILL_COUNT"), 1, 0, 4),
            spill_min_similarity=_env_float(env.get("SEMANTIC_MEMORY_SPILL_MIN_SIMILARITY"), 0.22, -1.0, 1.0),
            spill_alpha=_env_float(env.get("SEMANTIC_MEMORY_SPILL_ALPHA"), 0.35, 0.0, 1.0),
            recall_limit=_env_int(env.get("SEMANTIC_MEMORY_RECALL_LIMIT"), 80, 1, 5000),
            per_partition_limit=_env_int(env.get("SEMANTIC_MEMORY_PER_PARTITION_LIMIT"), 40, 1, 5000),
            rerank_top_n=_env_int(env.get("SEMANTIC_MEMORY_RERANK_TOP_N"), 5, 1, 100),
            context_token_budget=_env_int(env.get("SEMANTIC_MEMORY_CONTEXT_TOKEN_BUDGET"), 2000, 40, 200000),
            context_item_chars=_env_int(env.get("SEMANTIC_MEMORY_CONTEXT_ITEM_CHARS"), 360, 40, 5000),
            hook_token_budget=_env_int(env.get("SEMANTIC_MEMORY_HOOK_TOKEN_BUDGET"), 2000, 40, 200000),
            hook_session_budget=_env_int(env.get("SEMANTIC_MEMORY_HOOK_SESSION_BUDGET"), 900, 40, 200000),
            hook_timeout_seconds=_env_float(env.get("SEMANTIC_MEMORY_HOOK_TIMEOUT_SECONDS"), 10.0, 0.2, 60.0),
            pre_tool_token_budget=_env_int(env.get("SEMANTIC_MEMORY_PRE_TOOL_TOKEN_BUDGET"), 600, 40, 20000),
            inject_validations=tuple(
                part.strip().lower()
                for part in (env.get("SEMANTIC_MEMORY_INJECT_VALIDATIONS", "verified") or "verified").split(",")
                if part.strip()
            ),
            inject_min_score=_env_float(env.get("SEMANTIC_MEMORY_INJECT_MIN_SCORE"), 0.25, 0.0, 1.0),
            max_content_chars=_env_int(env.get("SEMANTIC_MEMORY_MAX_CONTENT_CHARS"), 20000, 100, 500000),
            max_title_chars=_env_int(env.get("SEMANTIC_MEMORY_MAX_TITLE_CHARS"), 200, 16, 1000),
            max_query_chars=_env_int(env.get("SEMANTIC_MEMORY_MAX_QUERY_CHARS"), 8000, 100, 200000),
            consolidate_threshold=_env_float(env.get("SEMANTIC_MEMORY_CONSOLIDATE_THRESHOLD"), 0.94, 0.0, 1.0),
            prefetch_ttl_seconds=_env_int(env.get("SEMANTIC_MEMORY_PREFETCH_TTL_SECONDS"), 300, 1, 86400),
            prefetch_top_k=_env_int(env.get("SEMANTIC_MEMORY_PREFETCH_TOP_K"), 10, 1, 100),
            debug=_env_bool(env.get("SEMANTIC_MEMORY_DEBUG"), False),
        )
        if overrides:
            config = replace(config, **overrides)
        return config

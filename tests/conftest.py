"""pytest 公共夹具：所有测试使用独立临时数据目录，禁止访问网络与真实用户目录。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from semantic_memory.config import Config  # noqa: E402
from semantic_memory.manager import MemoryManager  # noqa: E402


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "memhome"
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture
def make_config(home: Path) -> Callable[..., Config]:
    def _make(**overrides: Any) -> Config:
        params: dict[str, Any] = {
            "home": home,
            "scope": "test-scope",
            "project": "test-project",
            "mcp_profile": "readwrite",
        }
        params.update(overrides)
        return Config(**params)

    return _make


@pytest.fixture
def cfg(make_config: Callable[..., Config]) -> Config:
    return make_config()


@pytest.fixture
def manager(cfg: Config):
    mgr = MemoryManager(cfg)
    try:
        yield mgr
    finally:
        mgr.close()


@pytest.fixture
def proc_env(home: Path) -> Callable[..., dict[str, str]]:
    """构造子进程环境：强制隔离数据目录，并保证 UTF-8 输出。"""

    def _env(**extra: Any) -> dict[str, str]:
        env = os.environ.copy()
        env["SEMANTIC_MEMORY_HOME"] = str(home)
        env["SEMANTIC_MEMORY_SCOPE"] = str(extra.pop("scope", "test-scope"))
        env["SEMANTIC_MEMORY_ALLOWED_SCOPES"] = str(extra.pop("allowed_scopes", "test-scope"))
        env["SEMANTIC_MEMORY_PROJECT"] = str(extra.pop("project", "test-project"))
        env["SEMANTIC_MEMORY_MCP_PROFILE"] = str(extra.pop("profile", "readonly"))
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env.pop("SEMANTIC_MEMORY_INJECT_VALIDATIONS", None)
        env.pop("SEMANTIC_MEMORY_INJECT_MIN_SCORE", None)
        env.pop("SEMANTIC_MEMORY_SPILL_ENABLED", None)
        env.pop("SEMANTIC_MEMORY_HOOK_TIMEOUT_SECONDS", None)
        env.update({k: str(v) for k, v in extra.items()})
        return env

    return _env


class FixedEmbedder:
    """按标记返回固定向量的测试 Embedder，用于精确控制向量关系与分位数边界。"""

    model_name = "fixed-test-v1"

    def __init__(self, rules: list[tuple[str, list[float]]], default: list[float] | None = None) -> None:
        self.rules = rules
        self.default = default or [0.0, 0.0, 0.0, 0.0]

    def embed(self, text: str) -> list[float]:
        for marker, vec in self.rules:
            if marker in text:
                return list(vec)
        return list(self.default)

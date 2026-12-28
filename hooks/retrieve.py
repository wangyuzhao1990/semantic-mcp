#!/usr/bin/env python3
"""Codex Hook 瘦封装：UserPromptSubmit（逻辑全部在 semantic_memory.hook 中，失败时静默 exit 0）。"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from semantic_memory.hook import hook_cli, reconfigure_stdio  # noqa: E402

EVENT = "UserPromptSubmit"

if __name__ == "__main__":
    reconfigure_stdio()
    raise SystemExit(hook_cli(EVENT))

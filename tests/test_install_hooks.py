"""install_hooks.py 测试：幂等合并、保留已有配置、备份、dry-run、MCP TOML 合并与示例一致性。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import ROOT
import install_hooks
from install_hooks import (
    HOOK_EVENTS,
    build_hook_command,
    build_mcp_toml,
    plan_config_merge,
    plan_hooks_merge,
)

SCRIPT = ROOT / "scripts" / "install_hooks.py"
HOOKS_DIR = ROOT / "hooks"
FAKE_PYTHON = r"C:\Program Files\Python312\python.exe"


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT),
        env=env,
        timeout=30,
    )


def _commands_for_event(doc: dict, event: str) -> list[str]:
    out: list[str] = []
    for entry in doc.get("hooks", {}).get(event, []):
        for item in entry.get("hooks", []):
            if isinstance(item, dict) and isinstance(item.get("command"), str):
                out.append(item["command"])
    return out


def test_plan_hooks_merge_preserves_existing_and_is_idempotent():
    existing = {
        "version": 1,
        "custom": {"keep": True},
        "hooks": {
            "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "echo custom-user-prompt", "timeout": 3}]}],
            "Stop": [{"hooks": [{"type": "command", "command": "echo custom-stop", "timeout": 2}]}],
        },
    }
    merged, changes = plan_hooks_merge(existing, HOOKS_DIR, FAKE_PYTHON)
    assert merged["version"] == 1 and merged["custom"] == {"keep": True}
    assert len(changes) == 8
    assert all(change.startswith("+ ") for change in changes)
    for event, script_name, timeout in HOOK_EVENTS:
        commands = _commands_for_event(merged, event)
        assert len(commands) == 2 if event in ("UserPromptSubmit", "Stop") else len(commands) == 1
        generated = build_hook_command(FAKE_PYTHON, HOOKS_DIR / script_name)
        assert generated in commands
        assert FAKE_PYTHON in generated  # 含空格路径应加引号，且仍可被读取
        assert f'"{FAKE_PYTHON}"' in generated
        assert str((HOOKS_DIR / script_name).resolve()) in generated
        entries = merged["hooks"][event]
        ours = next(e for e in entries if any(c == generated for c in [h.get("command") for h in e.get("hooks", [])]))
        assert ours["hooks"][0]["timeout"] == timeout
        assert ours["hooks"][0]["type"] == "command"
    assert "echo custom-user-prompt" in _commands_for_event(merged, "UserPromptSubmit")
    assert "echo custom-stop" in _commands_for_event(merged, "Stop")
    # 原对象不被修改
    assert len(existing["hooks"]) == 2

    merged2, changes2 = plan_hooks_merge(merged, HOOKS_DIR, FAKE_PYTHON)
    assert changes2 == []
    assert merged2 == merged
    assert len(_commands_for_event(merged2, "UserPromptSubmit")) == 2


def test_cli_dry_run_prints_plan_and_writes_nothing(tmp_path: Path):
    project = tmp_path / "project"
    project.mkdir()
    codex_home = tmp_path / "codex-home"
    proc = _run_cli(
        [
            "--project",
            str(project),
            "--codex-home",
            str(codex_home),
            "--hooks-dir",
            str(HOOKS_DIR),
            "--python",
            FAKE_PYTHON,
            "--scope",
            "team-a",
            "--allowed-scopes",
            "team-a,team-b",
            "--project-name",
            "proj-x",
            "--readwrite",
            "--write-config",
            "--dry-run",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    assert "DRY-RUN" in proc.stdout
    assert "UserPromptSubmit" in proc.stdout and "SessionEnd" in proc.stdout
    assert "不写入 hooks.json" in proc.stdout
    assert "将向" in proc.stdout
    assert "[mcp_servers.semantic-memory]" in proc.stdout
    assert 'SEMANTIC_MEMORY_SCOPE = "team-a"' in proc.stdout
    assert 'SEMANTIC_MEMORY_ALLOWED_SCOPES = "team-a,team-b"' in proc.stdout
    assert 'SEMANTIC_MEMORY_PROJECT = "proj-x"' in proc.stdout
    assert json.dumps(FAKE_PYTHON) in proc.stdout  # TOML 中路径按 JSON 字符串转义
    assert 'SEMANTIC_MEMORY_MCP_PROFILE = "readwrite"' in proc.stdout
    assert not (project / ".codex").exists()
    assert not (codex_home / "config.toml").exists()


def test_cli_merges_idempotently_backs_up_and_preserves_existing(tmp_path: Path):
    project = tmp_path / "project"
    codex_dir = project / ".codex"
    codex_dir.mkdir(parents=True)
    hooks_path = codex_dir / "hooks.json"
    original = {
        "version": 1,
        "hooks": {
            "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "echo keep-me", "timeout": 3}]}],
            "Stop": [{"hooks": [{"type": "command", "command": "echo stop-keep", "timeout": 2}]}],
        },
    }
    original_text = json.dumps(original, ensure_ascii=False, indent=2) + "\n"
    hooks_path.write_text(original_text, encoding="utf-8")
    codex_home = tmp_path / "codex-home"
    args = [
        "--project",
        str(project),
        "--codex-home",
        str(codex_home),
        "--hooks-dir",
        str(HOOKS_DIR),
        "--python",
        sys.executable,
    ]
    first = _run_cli(args)
    assert first.returncode == 0, first.stderr
    assert "已写入" in first.stdout and "已备份原文件" in first.stdout
    assert f'"{FAKE_PYTHON}"' not in first.stdout
    doc = json.loads(hooks_path.read_text(encoding="utf-8"))
    assert doc["version"] == 1
    assert _commands_for_event(doc, "UserPromptSubmit")[0] == "echo keep-me"
    assert "echo stop-keep" in _commands_for_event(doc, "Stop")
    for event, script_name, _ in HOOK_EVENTS:
        commands = _commands_for_event(doc, event)
        assert any(script_name in cmd for cmd in commands), f"{event} 缺少 {script_name}"
    backups = list(codex_dir.glob("hooks.json.bak-*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == original_text
    after_first = hooks_path.read_text(encoding="utf-8")

    second = _run_cli(args)
    assert second.returncode == 0, second.stderr
    assert "已是最新，无需改动（幂等）" in second.stdout
    assert "文件保持不变" in second.stdout
    assert hooks_path.read_text(encoding="utf-8") == after_first
    assert len(list(codex_dir.glob("hooks.json.bak-*"))) == 1
    # 未传 --write-config 时 config.toml 不被创建
    assert not (codex_home / "config.toml").exists()


def test_cli_write_config_merge_keep_replace_and_backups(tmp_path: Path):
    project = tmp_path / "project"
    project.mkdir()
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    config_path = codex_home / "config.toml"
    config_path.write_text('[mcp_servers.other]\ncommand = "other-server"\n', encoding="utf-8")
    base_args = [
        "--project",
        str(project),
        "--codex-home",
        str(codex_home),
        "--hooks-dir",
        str(HOOKS_DIR),
        "--python",
        sys.executable,
        "--scope",
        "team-a",
        "--project-name",
        "proj-a",
        "--write-config",
    ]
    first = _run_cli(base_args)
    assert first.returncode == 0, first.stderr
    text1 = config_path.read_text(encoding="utf-8")
    assert '[mcp_servers.other]\ncommand = "other-server"' in text1
    assert "[mcp_servers.semantic-memory]" in text1
    assert 'SEMANTIC_MEMORY_SCOPE = "team-a"' in text1
    assert 'SEMANTIC_MEMORY_PROJECT = "proj-a"' in text1
    assert 'SEMANTIC_MEMORY_MCP_PROFILE = "readonly"' in text1
    assert '"-m", "semantic_memory.mcp_server"' in text1
    backups = sorted(codex_home.glob("config.toml.bak-*"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == '[mcp_servers.other]\ncommand = "other-server"\n'

    # 再次写入：hooks 幂等，MCP 段保持不覆盖
    second = _run_cli(base_args)
    assert second.returncode == 0, second.stderr
    assert "保持不变" in second.stdout
    assert config_path.read_text(encoding="utf-8") == text1
    assert len(list(codex_home.glob("config.toml.bak-*"))) == 1

    # --replace-config + --readwrite 更新已有段，保留其它 server 段
    third = _run_cli(base_args + ["--replace-config", "--readwrite", "--scope", "team-b"])
    assert third.returncode == 0, third.stderr
    text3 = config_path.read_text(encoding="utf-8")
    assert '[mcp_servers.other]\ncommand = "other-server"' in text3
    assert text3.count("[mcp_servers.semantic-memory]") == 1
    assert 'SEMANTIC_MEMORY_SCOPE = "team-b"' in text3
    assert 'SEMANTIC_MEMORY_MCP_PROFILE = "readwrite"' in text3
    assert 'SEMANTIC_MEMORY_SCOPE = "team-a"' not in text3
    backups3 = sorted(codex_home.glob("config.toml.bak-*"))
    assert len(backups3) == 2


def test_plan_config_merge_preserves_following_sections_and_refuses_bad_inputs(tmp_path: Path):
    block = build_mcp_toml("python3", "team-a", "team-a", "proj-a", "readonly")
    existing = (
        '[mcp_servers.semantic-memory]\ncommand = "old"\n\n'
        '[mcp_servers.semantic-memory.env]\nSEMANTIC_MEMORY_SCOPE = "old"\n\n'
        '[profiles.work]\nmodel = "x"\n'
    )
    unchanged, status = plan_config_merge(existing, block, replace=False)
    assert status == "unchanged" and unchanged == existing
    replaced, status2 = plan_config_merge(existing, block, replace=True)
    assert status2 == "replaced"
    assert "[mcp_servers.semantic-memory]" in replaced
    assert 'SEMANTIC_MEMORY_SCOPE = "team-a"' in replaced
    assert '"old"' not in replaced
    assert '[profiles.work]\nmodel = "x"' in replaced
    appended, status3 = plan_config_merge('[a]\nx = 1\n', block, replace=False)
    assert status3 == "appended" and appended.startswith("[a]\nx = 1")
    assert "[mcp_servers.semantic-memory]" in appended

    # 缺少 hooks 脚本 → 返回码 2，不写文件
    empty_hooks = tmp_path / "empty-hooks"
    empty_hooks.mkdir()
    project = tmp_path / "proj-missing"
    project.mkdir()
    proc = _run_cli(["--project", str(project), "--hooks-dir", str(empty_hooks), "--dry-run"])
    assert proc.returncode == 2 and "缺少脚本" in proc.stderr
    assert not (project / ".codex").exists()

    # 已有 hooks.json 非法 JSON → 拒绝覆盖，返回码 2
    bad_project = tmp_path / "proj-bad"
    (bad_project / ".codex").mkdir(parents=True)
    bad_hooks = bad_project / ".codex" / "hooks.json"
    bad_hooks.write_text("{not valid json", encoding="utf-8")
    proc_bad = _run_cli(["--project", str(bad_project), "--hooks-dir", str(HOOKS_DIR), "--python", sys.executable])
    assert proc_bad.returncode == 2
    assert "无法解析已有" in proc_bad.stderr
    assert bad_hooks.read_text(encoding="utf-8") == "{not valid json"


def test_examples_are_consistent_with_installer_and_events():
    hooks_doc = json.loads((ROOT / "examples" / "hooks.json").read_text(encoding="utf-8"))
    events = hooks_doc["hooks"]
    assert list(events) == [event for event, _, _ in HOOK_EVENTS]
    for event, script_name, timeout in HOOK_EVENTS:
        entries = events[event]
        assert len(entries) == 1
        hook = entries[0]["hooks"][0]
        assert hook["type"] == "command"
        assert hook["command"] == f"python3 hooks/{script_name}"
        assert hook["timeout"] == timeout
    config_text = (ROOT / "examples" / "codex-config.toml").read_text(encoding="utf-8")
    assert "[mcp_servers.semantic-memory]" in config_text
    assert 'command = "python3"' in config_text
    assert '"-m", "semantic_memory.mcp_server"' in config_text
    assert "SEMANTIC_MEMORY_MCP_PROFILE" in config_text


def test_hook_commands_embed_scope_and_project_flags(tmp_path: Path):
    merged, changes = plan_hooks_merge(
        {}, HOOKS_DIR, FAKE_PYTHON, scope="team-a", project="proj-x"
    )
    assert len(changes) == 8
    assert all("scope=team-a" in c and "project=proj-x" in c for c in changes)
    for event, script_name, _ in HOOK_EVENTS:
        commands = _commands_for_event(merged, event)
        assert len(commands) == 1
        command = commands[0]
        assert script_name in command
        assert " --scope team-a --project-name proj-x" in command
    # 显式构造命令同样包含 quoted 参数
    cmd = build_hook_command(FAKE_PYTHON, HOOKS_DIR / "retrieve.py", scope="team-a", project="proj x")
    assert cmd.endswith('--scope team-a --project-name "proj x"')

    project = tmp_path / "project"
    project.mkdir()
    codex_home = tmp_path / "codex-home"
    proc = _run_cli(
        [
            "--project",
            str(project),
            "--codex-home",
            str(codex_home),
            "--hooks-dir",
            str(HOOKS_DIR),
            "--python",
            sys.executable,
            "--scope",
            "team-a",
            "--project-name",
            "proj-x",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    hooks_path = project / ".codex" / "hooks.json"
    doc = json.loads(hooks_path.read_text(encoding="utf-8"))
    for event, _, _ in HOOK_EVENTS:
        commands = _commands_for_event(doc, event)
        assert commands and "--scope team-a --project-name proj-x" in commands[-1]


def test_plan_hooks_merge_upgrades_legacy_commands_and_updates_on_scope_change():
    legacy_hooks: dict = {}
    for event, script_name, timeout in HOOK_EVENTS:
        legacy_cmd = build_hook_command(FAKE_PYTHON, HOOKS_DIR / script_name)  # 旧版：不带 scope/project
        legacy_hooks[event] = [{"hooks": [{"type": "command", "command": legacy_cmd, "timeout": timeout}]}]
    legacy_hooks["UserPromptSubmit"].insert(
        0, {"hooks": [{"type": "command", "command": "echo custom-user", "timeout": 3}]}
    )
    # 模拟旧版重复条目：Stop 同时存在旧命令与已带标志的新命令
    dup_new = build_hook_command(FAKE_PYTHON, HOOKS_DIR / "stop.py", scope="team-a", project="proj-x")
    legacy_hooks["Stop"].append({"hooks": [{"type": "command", "command": dup_new, "timeout": 8}]})
    legacy_doc = {"version": 1, "hooks": legacy_hooks}

    merged, changes = plan_hooks_merge(
        legacy_doc, HOOKS_DIR, FAKE_PYTHON, scope="team-a", project="proj-x"
    )
    assert len(changes) == 8 and all(c.startswith("~ ") for c in changes)
    for event, script_name, timeout in HOOK_EVENTS:
        commands = _commands_for_event(merged, event)
        script_cmds = [c for c in commands if script_name in c]
        assert len(script_cmds) == 1, (event, commands)
        assert script_cmds[0] == build_hook_command(
            FAKE_PYTHON, HOOKS_DIR / script_name, scope="team-a", project="proj-x"
        )
        items = [
            h
            for entry in merged["hooks"][event]
            for h in entry.get("hooks", [])
            if script_name in h.get("command", "")
        ]
        assert len(items) == 1 and items[0]["timeout"] == timeout
    assert "echo custom-user" in _commands_for_event(merged, "UserPromptSubmit")
    assert len(_commands_for_event(merged, "Stop")) == 1

    # 相同 scope/project 重跑：幂等，无变化
    merged2, changes2 = plan_hooks_merge(
        merged, HOOKS_DIR, FAKE_PYTHON, scope="team-a", project="proj-x"
    )
    assert changes2 == [] and merged2 == merged

    # 不同 scope/project 重跑：原地更新为最新标志，不产生重复条目
    merged3, changes3 = plan_hooks_merge(
        merged, HOOKS_DIR, FAKE_PYTHON, scope="team-b", project="proj-y"
    )
    assert len(changes3) == 8
    for event, script_name, _ in HOOK_EVENTS:
        commands = _commands_for_event(merged3, event)
        script_cmds = [c for c in commands if script_name in c]
        assert len(script_cmds) == 1, (event, commands)
        assert "--scope team-b --project-name proj-y" in script_cmds[0]
        assert "--scope team-a" not in script_cmds[0]


def test_mixed_entries_remove_stale_flat_command_on_upgrade_and_scope_rerun():
    def _mixed_doc(scope: str | None = None, project: str | None = None) -> dict:
        hooks: dict = {}
        for event, script_name, timeout in HOOK_EVENTS:
            cmd = build_hook_command(FAKE_PYTHON, HOOKS_DIR / script_name, scope=scope, project=project)
            hooks[event] = [
                {
                    "hooks": [{"type": "command", "command": cmd, "timeout": timeout}],
                    "command": cmd,
                }
            ]
        return {"version": 1, "hooks": hooks}

    # 旧版混合条目升级：嵌套 hooks 与平铺 command 都指向同一脚本，平铺 command 应被移除
    legacy = _mixed_doc()
    merged, changes = plan_hooks_merge(
        legacy, HOOKS_DIR, FAKE_PYTHON, scope="team-a", project="proj-a"
    )
    assert len(changes) == 8 and all(c.startswith("~ ") for c in changes)
    for event, script_name, timeout in HOOK_EVENTS:
        entries = merged["hooks"][event]
        assert len(entries) == 1
        entry = entries[0]
        assert "command" not in entry, (event, entry)
        assert len(entry["hooks"]) == 1
        assert entry["hooks"][0]["timeout"] == timeout
        assert entry["hooks"][0]["command"] == build_hook_command(
            FAKE_PYTHON, HOOKS_DIR / script_name, scope="team-a", project="proj-a"
        )
    # 原对象未被修改
    assert all("command" in legacy["hooks"][event][0] for event, _, _ in HOOK_EVENTS)

    # 相同 scope 重跑：幂等
    merged_same, changes_same = plan_hooks_merge(
        merged, HOOKS_DIR, FAKE_PYTHON, scope="team-a", project="proj-a"
    )
    assert changes_same == [] and merged_same == merged

    # 不同 scope 重跑的混合条目：嵌套命令更新，平铺 command 移除，不残留旧 scope
    mixed_scope = _mixed_doc(scope="team-a", project="proj-a")
    updated, changes2 = plan_hooks_merge(
        mixed_scope, HOOKS_DIR, FAKE_PYTHON, scope="team-b", project="proj-b"
    )
    assert len(changes2) == 8
    serialized = json.dumps(updated, ensure_ascii=False)
    assert "--scope team-a" not in serialized and "--project-name proj-a" not in serialized
    for event, script_name, _ in HOOK_EVENTS:
        entry = updated["hooks"][event][0]
        assert "command" not in entry, (event, entry)
        assert entry["hooks"][0]["command"] == build_hook_command(
            FAKE_PYTHON, HOOKS_DIR / script_name, scope="team-b", project="proj-b"
        )

    # 非本脚本的平铺 command 不属于混合命中，应原样保留
    custom_entry = {
        "hooks": [
            {
                "type": "command",
                "command": build_hook_command(FAKE_PYTHON, HOOKS_DIR / "stop.py"),
                "timeout": 8,
            }
        ],
        "command": "echo custom-flat",
    }
    preserved, _ = plan_hooks_merge(
        {"version": 1, "hooks": {"Stop": [custom_entry]}},
        HOOKS_DIR,
        FAKE_PYTHON,
        scope="team-a",
        project="proj-a",
    )
    kept = preserved["hooks"]["Stop"][0]
    assert kept["command"] == "echo custom-flat"
    assert kept["hooks"][0]["command"] == build_hook_command(
        FAKE_PYTHON, HOOKS_DIR / "stop.py", scope="team-a", project="proj-a"
    )


def test_cli_upgrades_mixed_entries_and_reruns_different_scope(tmp_path: Path):
    project = tmp_path / "project"
    codex_dir = project / ".codex"
    codex_dir.mkdir(parents=True)
    hooks_path = codex_dir / "hooks.json"
    mixed = {"version": 1, "hooks": {}}
    for event, script_name, timeout in HOOK_EVENTS:
        legacy_cmd = build_hook_command(FAKE_PYTHON, HOOKS_DIR / script_name)
        mixed["hooks"][event] = [
            {
                "hooks": [{"type": "command", "command": legacy_cmd, "timeout": timeout}],
                "command": legacy_cmd,
            }
        ]
    hooks_path.write_text(json.dumps(mixed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    codex_home = tmp_path / "codex-home"
    base = [
        "--project", str(project),
        "--codex-home", str(codex_home),
        "--hooks-dir", str(HOOKS_DIR),
        "--python", sys.executable,
    ]
    first = _run_cli(base + ["--scope", "team-a", "--project-name", "proj-a"])
    assert first.returncode == 0, first.stderr
    doc1 = json.loads(hooks_path.read_text(encoding="utf-8"))
    for event, script_name, _ in HOOK_EVENTS:
        entry = doc1["hooks"][event][0]
        assert "command" not in entry, (event, entry)
        commands = _commands_for_event(doc1, event)
        assert len(commands) == 1
        assert " --scope team-a --project-name proj-a" in commands[0]

    second = _run_cli(base + ["--scope", "team-b", "--project-name", "proj-b"])
    assert second.returncode == 0, second.stderr
    doc2 = json.loads(hooks_path.read_text(encoding="utf-8"))
    assert "--scope team-a" not in hooks_path.read_text(encoding="utf-8")
    for event, script_name, _ in HOOK_EVENTS:
        entry = doc2["hooks"][event][0]
        assert "command" not in entry, (event, entry)
        commands = _commands_for_event(doc2, event)
        assert len(commands) == 1
        assert " --scope team-b --project-name proj-b" in commands[0]


def test_cli_upgrades_legacy_hooks_json_without_duplicates_and_reruns_scope(tmp_path: Path):
    project = tmp_path / "project"
    codex_dir = project / ".codex"
    codex_dir.mkdir(parents=True)
    hooks_path = codex_dir / "hooks.json"
    legacy = {"version": 1, "hooks": {}}
    for event, script_name, timeout in HOOK_EVENTS:
        legacy["hooks"][event] = [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": build_hook_command(FAKE_PYTHON, HOOKS_DIR / script_name),
                        "timeout": timeout,
                    }
                ]
            }
        ]
    hooks_path.write_text(json.dumps(legacy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    codex_home = tmp_path / "codex-home"
    base = [
        "--project", str(project),
        "--codex-home", str(codex_home),
        "--hooks-dir", str(HOOKS_DIR),
        "--python", sys.executable,
    ]
    first = _run_cli(base + ["--scope", "team-a", "--project-name", "proj-a"])
    assert first.returncode == 0, first.stderr
    doc1 = json.loads(hooks_path.read_text(encoding="utf-8"))
    for event, script_name, _ in HOOK_EVENTS:
        commands = _commands_for_event(doc1, event)
        assert len(commands) == 1, (event, commands)
        assert " --scope team-a --project-name proj-a" in commands[0]

    second = _run_cli(base + ["--scope", "team-b", "--project-name", "proj-b"])
    assert second.returncode == 0, second.stderr
    doc2 = json.loads(hooks_path.read_text(encoding="utf-8"))
    for event, script_name, _ in HOOK_EVENTS:
        commands = _commands_for_event(doc2, event)
        assert len(commands) == 1, (event, commands)
        assert " --scope team-b --project-name proj-b" in commands[0]
        assert "--scope team-a" not in commands[0]

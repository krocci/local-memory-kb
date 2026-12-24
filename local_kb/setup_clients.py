"""Workspace initializer and client configuration generator/applier for Codex, Claude Code, and Antigravity."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from typing import Any

from .config import DEFAULT_HOME_DIR, EmbedderConfig, LocalKBConfig, REPO_ROOT, load_config
from .storage_sqlite import SQLiteStore

SUPPORTED_CLIENTS = ("codex", "claude-code", "antigravity")


def init_workspace(
    *,
    config_path: str | Path | None = None,
    embedder: str = "none",
    openai_base_url: str | None = None,
    openai_model: str | None = None,
    ollama_base_url: str | None = None,
    ollama_model: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Initialize config.json, projects.yaml, data directory, and empty SQLite KB."""
    target_cfg = Path(config_path).expanduser().resolve() if config_path else (DEFAULT_HOME_DIR / "config.json")
    base_dir = target_cfg.parent
    data_dir = base_dir / "data"
    db_path = data_dir / "kb.sqlite"
    queue_path = data_dir / "hook_queue.sqlite"
    projects_path = base_dir / "projects.yaml"

    base_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    emb_cfg = EmbedderConfig(
        provider=embedder,
        base_url=openai_base_url or "https://api.openai.com/v1",
        model=openai_model or "text-embedding-3-small",
        ollama_base_url=ollama_base_url or "http://127.0.0.1:11434",
        ollama_model=ollama_model or "bge-m3",
    )
    cfg = LocalKBConfig(
        config_path=target_cfg,
        data_dir=data_dir,
        db_path=db_path,
        queue_db_path=queue_path,
        projects_registry=projects_path,
        embedder=emb_cfg,
    )

    created_files: list[str] = []
    if force or not target_cfg.exists():
        target_cfg.write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        created_files.append(str(target_cfg))

    if force or not projects_path.exists():
        example = REPO_ROOT / "config" / "projects.example.yaml"
        if example.is_file():
            projects_path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            projects_path.write_text("version: 1\nprojects: []\n", encoding="utf-8")
        created_files.append(str(projects_path))

    # Initialize SQLite schema immediately so hooks and MCP can read right away
    store = SQLiteStore(db_path)
    store.close()
    if str(db_path) not in created_files:
        created_files.append(str(db_path))

    return {
        "initialized": True,
        "config_path": str(target_cfg),
        "db_path": str(db_path),
        "queue_db_path": str(queue_path),
        "projects_registry": str(projects_path),
        "embedder_provider": embedder,
        "files": created_files,
    }


def _quote_cmd(parts: list[str]) -> str:
    out = []
    for p in parts:
        if " " in p:
            out.append(f'"{p}"')
        else:
            out.append(p)
    return " ".join(out)


def generate_client_config(
    client: str,
    *,
    config_path: str | Path | None = None,
    python_exe: str | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Generate ready-to-use MCP & Hook snippets for codex, claude-code, or antigravity."""
    c = client.strip().lower()
    if c not in SUPPORTED_CLIENTS:
        raise ValueError(f"Unsupported client '{client}'. Choose one of: {', '.join(SUPPORTED_CLIENTS)}")

    cfg = load_config(config_path)
    py = str(Path(python_exe or sys.executable).resolve())
    root = Path(repo_root or REPO_ROOT).resolve()
    cfg_str = str(cfg.config_path)
    env_map = {"PYTHONPATH": str(root), "LOCAL_KB_CONFIG": cfg_str}

    if c == "codex":
        hook_script = str(root / "hooks" / "codex_hook.py")
        hook_cmd = _quote_cmd([py, "-IB", hook_script, "--config", cfg_str])
        hooks_json = {
            "hooks": {
                "UserPromptSubmit": [{"hooks": [{"type": "command", "command": hook_cmd, "timeout": 5}]}],
                "Stop": [{"hooks": [{"type": "command", "command": hook_cmd, "timeout": 5}]}],
                "Interrupt": [{"hooks": [{"type": "command", "command": hook_cmd, "timeout": 5}]}],
            }
        }
        py_toml = py.replace("\\", "\\\\")
        root_toml = str(root).replace("\\", "\\\\")
        cfg_toml = cfg_str.replace("\\", "\\\\")
        mcp_toml = (
            "[mcp_servers.local_kb]\n"
            f'command = "{py_toml}"\n'
            f'args = ["-IB", "-m", "local_kb.cli", "--config", "{cfg_toml}", "--allow-write", "serve-mcp"]\n'
            f'env = {{ PYTHONPATH = "{root_toml}", LOCAL_KB_CONFIG = "{cfg_toml}" }}\n'
        )
        return {
            "client": "codex",
            "mcp_target": str(Path.home() / ".codex" / "config.toml"),
            "mcp_toml": mcp_toml,
            "hooks_target": str(Path.home() / ".codex" / "hooks.json"),
            "hooks_json": hooks_json,
        }

    if c == "claude-code":
        hook_script = str(root / "hooks" / "claude_code_hook.py")
        hook_cmd = _quote_cmd([py, "-IB", hook_script, "--config", cfg_str])
        guard_cmd = _quote_cmd([py, "-IB", hook_script, "--config", cfg_str, "--guard"])
        mcp_json = {
            "mcpServers": {
                "local_kb": {
                    "command": py,
                    "args": ["-IB", "-m", "local_kb.cli", "--config", cfg_str, "--allow-write", "serve-mcp"],
                    "env": env_map,
                }
            }
        }
        settings_hooks = {
            "hooks": {
                "UserPromptSubmit": [{"hooks": [{"type": "command", "command": hook_cmd, "timeout": 5}]}],
                "Stop": [{"hooks": [{"type": "command", "command": hook_cmd, "timeout": 5}]}],
                "PreToolUse": [{"matcher": "mcp__local_kb__.*", "hooks": [{"type": "command", "command": guard_cmd, "timeout": 5}]}],
            }
        }
        return {
            "client": "claude-code",
            "mcp_target": str(Path.home() / ".claude.json"),
            "mcp_json": mcp_json,
            "hooks_target": str(Path.home() / ".claude" / "settings.json"),
            "hooks_json": settings_hooks,
        }

    # antigravity
    hook_script = str(root / "hooks" / "antigravity_hook.py")
    hook_cmd = _quote_cmd([py, "-IB", hook_script, "--config", cfg_str])
    guard_cmd = _quote_cmd([py, "-IB", hook_script, "--config", cfg_str, "--guard"])
    plugin_root = Path.home() / ".gemini" / "config" / "plugins" / "local-memory-kb"
    return {
        "client": "antigravity",
        "plugin_dir": str(plugin_root),
        "mcp_json": {
            "mcpServers": {
                "local_kb": {
                    "command": py,
                    "args": ["-IB", "-m", "local_kb.cli", "--config", cfg_str, "--allow-write", "serve-mcp"],
                    "env": env_map,
                }
            }
        },
        "hooks_json": {
            "hooks": {
                "PreInvocation": [{"hooks": [{"type": "command", "command": hook_cmd, "timeout": 5}]}],
                "Stop": [{"hooks": [{"type": "command", "command": hook_cmd, "timeout": 5}]}],
                "PreToolUse": [{"hooks": [{"type": "command", "command": guard_cmd, "timeout": 5}]}],
            }
        },
    }


def _backup_if_exists(path: Path) -> str | None:
    if not path.is_file():
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    bak = path.with_name(f"{path.name}.bak-{stamp}")
    shutil.copy2(path, bak)
    return str(bak)


def _merge_json_hooks(target_path: Path, new_hooks_section: dict[str, Any]) -> tuple[Path, str | None]:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    backup = _backup_if_exists(target_path)
    data: dict[str, Any] = {}
    if target_path.is_file():
        try:
            loaded = json.loads(target_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except ValueError:
            data = {}
    hooks = data.get("hooks") if isinstance(data.get("hooks"), dict) else {}
    for ev_name, entries in (new_hooks_section.get("hooks") or {}).items():
        existing = list(hooks.get(ev_name) or []) if isinstance(hooks.get(ev_name), list) else []
        # Replace any prior local-memory-kb entry to stay idempotent
        filtered = [
            e for e in existing
            if "local-memory-kb" not in json.dumps(e, ensure_ascii=False)
            and "local_kb" not in json.dumps(e, ensure_ascii=False)
        ]
        filtered.extend(entries)
        hooks[ev_name] = filtered
    data["hooks"] = hooks
    target_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target_path, backup


def apply_client_config(
    client: str,
    *,
    config_path: str | Path | None = None,
    python_exe: str | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Safely merge MCP & Hook configuration into the target client's config files (with .bak backup)."""
    gen = generate_client_config(client, config_path=config_path, python_exe=python_exe, repo_root=repo_root)
    c = gen["client"]
    applied: list[str] = []
    backups: list[str] = []

    if c == "codex":
        hooks_path, bak = _merge_json_hooks(Path(gen["hooks_target"]), gen["hooks_json"])
        applied.append(str(hooks_path))
        if bak:
            backups.append(bak)
        toml_path = Path(gen["mcp_target"])
        toml_path.parent.mkdir(parents=True, exist_ok=True)
        toml_text = toml_path.read_text(encoding="utf-8") if toml_path.is_file() else ""
        if "[mcp_servers.local_kb]" not in toml_text:
            tbak = _backup_if_exists(toml_path)
            if tbak:
                backups.append(tbak)
            sep = "\n\n" if toml_text.strip() else ""
            toml_path.write_text(toml_text.rstrip() + sep + gen["mcp_toml"], encoding="utf-8")
            applied.append(str(toml_path))
        return {"client": c, "applied": applied, "backups": backups, "generated": gen}

    if c == "claude-code":
        hooks_path, bak = _merge_json_hooks(Path(gen["hooks_target"]), gen["hooks_json"])
        applied.append(str(hooks_path))
        if bak:
            backups.append(bak)
        mcp_path = Path(gen["mcp_target"])
        mcp_path.parent.mkdir(parents=True, exist_ok=True)
        mbak = _backup_if_exists(mcp_path)
        if mbak:
            backups.append(mbak)
        mcp_data: dict[str, Any] = {}
        if mcp_path.is_file():
            try:
                loaded = json.loads(mcp_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    mcp_data = loaded
            except ValueError:
                mcp_data = {}
        servers = mcp_data.get("mcpServers") if isinstance(mcp_data.get("mcpServers"), dict) else {}
        servers["local_kb"] = gen["mcp_json"]["mcpServers"]["local_kb"]
        mcp_data["mcpServers"] = servers
        mcp_path.write_text(json.dumps(mcp_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        applied.append(str(mcp_path))
        return {"client": c, "applied": applied, "backups": backups, "generated": gen}

    # antigravity plugin bundle
    pdir = Path(gen["plugin_dir"])
    (pdir / "hooks").mkdir(parents=True, exist_ok=True)
    plugin_json = pdir / "plugin.json"
    mcp_json = pdir / ".mcp.json"
    hooks_json = pdir / "hooks" / "hooks.json"
    plugin_json.write_text(
        json.dumps(
            {
                "name": "local-memory-kb",
                "version": "0.1.0",
                "description": "Local-first memory & knowledge base (SQLite + MCP + lifecycle hooks)",
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    mcp_json.write_text(json.dumps(gen["mcp_json"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    hooks_json.write_text(json.dumps(gen["hooks_json"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    applied.extend([str(plugin_json), str(mcp_json), str(hooks_json)])
    return {"client": c, "applied": applied, "backups": backups, "generated": gen}

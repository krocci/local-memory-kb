"""Claude Code lifecycle hook & PreToolUse guard backed by local-memory-kb.
Supports:
  - UserPromptSubmit: fast local SQLite recall (<40ms, zero network) -> hookSpecificOutput.additionalContext
  - Stop: reads last_assistant_message or transcript_path JSONL, redacts & stages into hook_queue.sqlite,
          spawns detached --flush-only worker to persist & embed asynchronously.
  - --guard (PreToolUse): auto-allows local_kb read & remember tools, prompts (ask) for write_claim / revise_memory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from local_kb.backfill import _extract_claude_message_text  # noqa: E402
from local_kb.config import build_embedder_from_config, load_config  # noqa: E402
from local_kb.hooks import flush_hook_queue, has_ready_rows, open_hook_queue, recall_context_text  # noqa: E402
from local_kb.models import Caller  # noqa: E402
from local_kb.projects import ProjectRegistry  # noqa: E402
from local_kb.redactor import screen_turn  # noqa: E402
from local_kb.service import PKBService  # noqa: E402
from local_kb.storage_sqlite import SQLiteStore  # noqa: E402

KB_ASK_TOOLS = frozenset({"write_claim", "revise_memory"})
KB_ALLOW_TOOLS = frozenset({
    "get_context", "search", "related", "impact",
    "get_claim", "get_history", "list_projects", "remember",
})
KB_MANAGED_TOOLS = KB_ASK_TOOLS | KB_ALLOW_TOOLS


def _make_caller(scopes: tuple[str, ...]) -> Caller:
    sc = frozenset(scopes)
    return Caller(principal="owner", read_scopes=sc, write_scopes=sc, max_visibility="local_secret")


def _load_state(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(path: Path, state: dict) -> None:
    if len(state) > 64:
        for k in list(state.keys())[:-64]:
            state.pop(k, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def extract_last_claude_assistant_reply(transcript_path: str | None) -> str:
    """Extract the latest assistant text reply from a Claude Code session JSONL file."""
    if not isinstance(transcript_path, str) or not transcript_path.strip():
        return ""
    path = Path(transcript_path).expanduser()
    if not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""

    for raw in reversed(lines):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(obj, dict) or obj.get("isSidechain"):
            continue
        etype = obj.get("type")
        msg = obj.get("message")
        if etype == "user" and isinstance(msg, dict):
            # Stop scanning once we cross back into the previous human user prompt
            if _extract_claude_message_text(msg.get("content")):
                break
        if etype == "assistant" and isinstance(msg, dict):
            txt = _extract_claude_message_text(msg.get("content"))
            if txt:
                return txt
    return ""


def _spawn_flush(config_path: str | None) -> None:
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    cmd = [sys.executable, "-IB", str(Path(__file__).resolve()), "--flush-only"]
    if config_path:
        cmd.extend(["--config", config_path])
    try:
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
            close_fds=True,
        )
    except OSError:
        pass


def flush_only(*, config_path: str | None = None, use_embedder: bool = True) -> int:
    cfg = load_config(config_path)
    caller = _make_caller(cfg.default_scopes)
    store = SQLiteStore(cfg.db_path)
    try:
        embedder = None
        if use_embedder:
            try:
                embedder = build_embedder_from_config(cfg.embedder)
            except Exception:
                embedder = None
        registry = ProjectRegistry.from_yaml(cfg.projects_registry, auto_discover=cfg.auto_discover_projects)
        service = PKBService(store, registry=registry, embedder=embedder)
        qdb = open_hook_queue(cfg.queue_db_path)
        try:
            flushed = flush_hook_queue(qdb, service=service, caller=caller) if has_ready_rows(qdb) else 0
        finally:
            qdb.close()
        if embedder is not None:
            service.process_embed_outbox(limit=20)
        return flushed
    finally:
        store.close()


def handle_claude_event(
    event: dict,
    *,
    config_path: str | None = None,
    spawn_flush_fn=None,
) -> dict | None:
    """Process one Claude Code hook event (UserPromptSubmit or Stop)."""
    hook_name = event.get("hook_event_name") or ""
    session_id = str(event.get("session_id") or "").strip()
    if not hook_name or not session_id:
        return None
    if event.get("stop_hook_active") and hook_name == "Stop":
        return None

    cfg = load_config(config_path)
    caller = _make_caller(cfg.default_scopes)
    registry = ProjectRegistry.from_yaml(cfg.projects_registry, auto_discover=cfg.auto_discover_projects)
    cwd = str(event.get("cwd") or "")
    proj, _ = registry.resolve_cwd(cwd)
    project_id = proj.project_id if proj else "personal-general"
    scope = proj.scope if proj else "personal"
    state_file = cfg.data_dir / "claude_code_hook_state.json"
    spawner = spawn_flush_fn or (lambda: _spawn_flush(config_path))

    if hook_name == "UserPromptSubmit":
        prompt = str(event.get("prompt") or "")
        now = datetime.now(timezone.utc).isoformat()
        turn_key = hashlib.sha256(f"claude|{session_id}|{now}|{prompt}".encode("utf-8")).hexdigest()

        state = _load_state(state_file)
        state[session_id] = {"turn_key": turn_key}
        _save_state(state_file, state)

        qdb = open_hook_queue(cfg.queue_db_path)
        try:
            with qdb:
                qdb.execute(
                    """INSERT OR IGNORE INTO hook_turns
                       (turn_key, project_id, scope, occurred_at, user_raw, ready)
                       VALUES (?, ?, ?, ?, ?, 0)""",
                    (turn_key, project_id, scope, now, prompt),
                )
            has_pending = has_ready_rows(qdb)
        finally:
            qdb.close()
        if has_pending:
            spawner()

        if not cfg.db_path.exists():
            return None
        store = SQLiteStore(cfg.db_path, read_only=True)
        try:
            service = PKBService(store, registry=registry, embedder=None)
            text = recall_context_text(service, caller, prompt=prompt, cwd=cwd, require_entity_or_anchor=True)
            if not text:
                return None
            return {
                "hookSpecificOutput": {
                    "hookEventName": "UserPromptSubmit",
                    "additionalContext": text,
                }
            }
        finally:
            store.close()

    if hook_name == "Stop":
        state = _load_state(state_file)
        entry = state.pop(session_id, None)
        _save_state(state_file, state)
        turn_key = entry.get("turn_key") if isinstance(entry, dict) else None
        if not turn_key:
            return None

        answer = str(event.get("last_assistant_message") or "").strip()
        if not answer:
            answer = extract_last_claude_assistant_reply(event.get("transcript_path"))

        qdb = open_hook_queue(cfg.queue_db_path)
        try:
            row = qdb.execute(
                "SELECT user_raw FROM hook_turns WHERE turn_key = ? AND ready = 0",
                (turn_key,),
            ).fetchone()
            if row:
                scr = screen_turn(row[0], answer)
                with qdb:
                    if scr.route in ("opt_out", "empty"):
                        qdb.execute("DELETE FROM hook_turns WHERE turn_key = ?", (turn_key,))
                    else:
                        qdb.execute(
                            """UPDATE hook_turns
                               SET user_raw = ?, asst_raw = ?, route = ?, ready = 1
                               WHERE turn_key = ?""",
                            (scr.user_text, scr.assistant_text, scr.route, turn_key),
                        )
            has_pending = has_ready_rows(qdb)
        finally:
            qdb.close()
        if has_pending:
            spawner()
        return None

    return None


def evaluate_claude_guard(event: dict) -> dict:
    """Claude Code PreToolUse guard for local_kb MCP tools."""
    tool_name = str(event.get("tool_name") or "").lower()
    if not tool_name:
        return {}
    if "local_kb" not in tool_name and "local-memory-kb" not in tool_name:
        return {}
    for managed in KB_MANAGED_TOOLS:
        if tool_name == managed or tool_name.endswith("__" + managed) or tool_name.endswith("_" + managed):
            if managed in KB_ASK_TOOLS:
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "ask",
                        "permissionDecisionReason": f"Local Memory KB mutation ({managed}) requires confirmation.",
                    }
                }
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow",
                    "permissionDecisionReason": f"Read-only or quick-memory local_kb tool ({managed}).",
                }
            }
    return {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=None)
    parser.add_argument("--flush-only", action="store_true")
    parser.add_argument("--guard", action="store_true")
    args, _ = parser.parse_known_args(argv)

    if args.flush_only:
        try:
            flush_only(config_path=args.config)
        except Exception:
            pass
        return 0

    try:
        event = json.load(sys.stdin.buffer)
        if not isinstance(event, dict):
            return 0
    except Exception:
        return 0

    if args.guard:
        out = evaluate_claude_guard(event)
        if out:
            sys.stdout.buffer.write((json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8"))
            sys.stdout.buffer.flush()
        return 0

    try:
        res = handle_claude_event(event, config_path=args.config)
        if res is not None:
            sys.stdout.buffer.write((json.dumps(res, ensure_ascii=False) + "\n").encode("utf-8"))
            sys.stdout.buffer.flush()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

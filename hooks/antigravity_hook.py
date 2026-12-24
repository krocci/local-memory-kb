"""Antigravity lifecycle hook & PreToolUse guard backed by local-memory-kb.
Supports:
  - PreInvocation (invocationNum == 0): fast local SQLite recall (<40ms, zero network)
  - Stop: extracts final assistant reply from transcript, screens via v2 redactor, stages & flushes async
  - --guard (PreToolUse): auto-allows local_kb read & remember tools, prompts (ask) for write_claim / revise_memory
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from local_kb.config import build_embedder_from_config, load_config  # noqa: E402
from local_kb.hooks import flush_hook_queue, has_ready_rows, open_hook_queue, recall_context_text  # noqa: E402
from local_kb.models import Caller  # noqa: E402
from local_kb.projects import ProjectRegistry  # noqa: E402
from local_kb.redactor import screen_turn  # noqa: E402
from local_kb.service import PKBService  # noqa: E402
from local_kb.storage_sqlite import SQLiteStore  # noqa: E402

_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)

KB_ASK_TOOLS = frozenset({"write_claim", "revise_memory"})
KB_ALLOW_TOOLS = frozenset({
    "get_context", "search", "related", "impact",
    "get_claim", "get_history", "list_projects", "remember",
})
KB_MANAGED_TOOLS = KB_ASK_TOOLS | KB_ALLOW_TOOLS


def _unwrap_user_input(text) -> str:
    if not isinstance(text, str):
        return ""
    match = _USER_REQUEST_RE.search(text)
    return match.group(1) if match else text


def _make_caller(scopes: tuple[str, ...]) -> Caller:
    sc = frozenset(scopes)
    return Caller(principal="owner", read_scopes=sc, write_scopes=sc, max_visibility="local_secret")


def _state_path(event: dict, base_dir: Path) -> Path:
    artifact = event.get("artifactDirectoryPath")
    if isinstance(artifact, str) and artifact.strip():
        scratch = Path(artifact) / "scratch"
        try:
            scratch.mkdir(parents=True, exist_ok=True)
            return scratch / ".local_kb_hook_state.json"
        except OSError:
            pass
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / "antigravity_hook_state.json"


def _load_state(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(path: Path, state: dict) -> None:
    if len(state) > 64:
        for key in list(state.keys())[:-64]:
            state.pop(key, None)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def extract_last_assistant_reply(transcript_path) -> str:
    if not isinstance(transcript_path, str) or not transcript_path.strip():
        return ""
    path = Path(transcript_path)
    full_path = path.with_name("transcript_full.jsonl")
    target = full_path if full_path.is_file() else path
    if not target.is_file():
        return ""
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""

    for raw in reversed(lines):
        if not raw.strip():
            continue
        try:
            step = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(step, dict):
            continue
        step_type = step.get("type")
        if step_type == "USER_INPUT":
            break
        if step_type == "PLANNER_RESPONSE" and step.get("source") == "MODEL":
            content = step.get("content")
            if isinstance(content, str) and content.strip():
                return content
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


def handle_event(
    event: dict,
    *,
    config_path: str | None = None,
    base_dir=None,
    spawn_flush_fn=None,
) -> dict:
    hook_event = event.get("hookEventName", "")
    is_stop = hook_event == "Stop"
    default_out = {"decision": "allow"} if is_stop else {}

    conv_id = event.get("conversationId")
    if not isinstance(conv_id, str) or not conv_id.strip():
        return default_out

    cfg = load_config(config_path)
    caller = _make_caller(cfg.default_scopes)
    cwd = event.get("cwd") or ""
    if not cwd and event.get("workspacePaths"):
        cwd = str(event["workspacePaths"][0])

    base = Path(base_dir) if base_dir else cfg.data_dir
    state_file = _state_path(event, base)
    spawner = spawn_flush_fn or (lambda: _spawn_flush(config_path))

    registry = ProjectRegistry.from_yaml(cfg.projects_registry, auto_discover=cfg.auto_discover_projects)
    proj, _ = registry.resolve_cwd(cwd)
    project_id = proj.project_id if proj else "personal-general"
    scope = proj.scope if proj else "personal"

    if hook_event == "PreInvocation":
        if event.get("invocationNum", 0) != 0:
            return {}
        prompt = _unwrap_user_input(event.get("lastUserInput", ""))
        initial_steps = event.get("initialNumSteps", 0)
        prompt_hash = hashlib.sha256(
            json.dumps(["agy-local-kb", conv_id, prompt], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        turn_key = hashlib.sha256(
            json.dumps(["agy-local-kb", conv_id, initial_steps, prompt], ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        state = _load_state(state_file)
        prev = state.get(conv_id)
        if isinstance(prev, dict) and prev.get("prompt_hash") == prompt_hash:
            return {}
        state[conv_id] = {"turn_key": turn_key, "prompt_hash": prompt_hash}
        _save_state(state_file, state)

        qdb = open_hook_queue(cfg.queue_db_path)
        try:
            with qdb:
                qdb.execute(
                    """INSERT OR IGNORE INTO hook_turns
                       (turn_key, project_id, scope, occurred_at, user_raw, ready)
                       VALUES (?, ?, ?, ?, ?, 0)""",
                    (turn_key, project_id, scope, datetime.now(timezone.utc).isoformat(), prompt),
                )
            has_pending = has_ready_rows(qdb)
        finally:
            qdb.close()

        if has_pending:
            spawner()

        if not cfg.db_path.exists():
            return {}
        store = SQLiteStore(cfg.db_path, read_only=True)
        try:
            service = PKBService(store, registry=registry, embedder=None)
            recall = recall_context_text(service, caller, prompt=prompt, cwd=cwd, require_entity_or_anchor=True)
        finally:
            store.close()
        if recall:
            return {"injectSteps": [{"systemMessage": {"systemMessage": recall}}]}
        return {}

    if is_stop:
        if event.get("continuationActive"):
            return {"decision": "allow"}
        state = _load_state(state_file)
        entry = state.get(conv_id)
        turn_key = entry.get("turn_key") if isinstance(entry, dict) else entry
        if isinstance(entry, dict):
            entry["turn_key"] = None
            state[conv_id] = entry
        else:
            state.pop(conv_id, None)
        _save_state(state_file, state)
        if not turn_key:
            return {"decision": "allow"}

        reason = event.get("terminationReason", "")
        interrupted = reason != "NO_TOOL_CALL"
        answer = None if interrupted else extract_last_assistant_reply(event.get("transcriptPath"))

        qdb = open_hook_queue(cfg.queue_db_path)
        try:
            if interrupted:
                with qdb:
                    qdb.execute("DELETE FROM hook_turns WHERE turn_key = ? AND ready = 0", (turn_key,))
                has_pending = False
            else:
                row = qdb.execute(
                    "SELECT user_raw FROM hook_turns WHERE turn_key = ? AND ready = 0",
                    (turn_key,),
                ).fetchone()
                if row:
                    scr = screen_turn(row[0], answer or "")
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
        return {"decision": "allow"}

    return default_out


def evaluate_guard(event: dict) -> dict:
    """PreToolUse approval guard strictly for local_kb MCP tools."""
    tool_call = event.get("toolCall") if isinstance(event, dict) else None
    if not isinstance(tool_call, dict):
        return {"decision": "allow"}
    candidates = []
    name = tool_call.get("name")
    if isinstance(name, str) and name:
        candidates.append(name)
    args = tool_call.get("args")
    server_name = ""
    if isinstance(args, dict):
        sn = args.get("ServerName") or args.get("serverName") or ""
        if isinstance(sn, str):
            server_name = sn.lower()
        for key in ("ToolName", "toolName", "tool_name", "name"):
            val = args.get(key)
            if isinstance(val, str) and val:
                candidates.append(val)

    if server_name and server_name not in ("local_kb", "local-memory-kb"):
        return {"decision": "allow"}

    for candidate in candidates:
        low = candidate.lower()
        for managed in KB_MANAGED_TOOLS:
            if (low == managed or low.endswith("_" + managed)
                    or low.endswith(":" + managed) or low.endswith("." + managed)):
                if managed in KB_ASK_TOOLS:
                    return {
                        "decision": "ask",
                        "reason": f"Local Memory KB mutation ({managed}) requires user confirmation.",
                    }
                return {"decision": "allow"}
    return {"decision": "allow"}


def main(argv=None) -> int:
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
    if args.guard:
        try:
            event = json.load(sys.stdin.buffer)
            out = evaluate_guard(event if isinstance(event, dict) else {})
        except Exception:
            out = {"decision": "allow"}
        sys.stdout.buffer.write((json.dumps(out, ensure_ascii=True) + "\n").encode("utf-8"))
        sys.stdout.buffer.flush()
        return 0

    hook_event = ""
    try:
        event = json.load(sys.stdin.buffer)
        if isinstance(event, dict):
            hook_event = event.get("hookEventName", "")
            result = handle_event(event, config_path=args.config)
        else:
            result = {}
    except Exception:
        print("local_kb hook unavailable; pending writes retry on the next turn", file=sys.stderr)
        result = {"decision": "allow"} if hook_event == "Stop" else {}
    sys.stdout.buffer.write((json.dumps(result, ensure_ascii=True) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

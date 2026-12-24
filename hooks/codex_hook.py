"""Codex lifecycle hook entry point (UserPromptSubmit, Stop, Interrupt) backed by local-memory-kb.
Fast local SQLite recall (<40ms, zero network on prompt) + background embedding flush on Stop.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from local_kb.config import build_embedder_from_config, load_config  # noqa: E402
from local_kb.hooks import flush_hook_queue, handle_hook_event, open_hook_queue  # noqa: E402
from local_kb.models import Caller  # noqa: E402
from local_kb.projects import ProjectRegistry  # noqa: E402
from local_kb.service import PKBService  # noqa: E402
from local_kb.storage_sqlite import SQLiteStore  # noqa: E402


def _make_caller(scopes: tuple[str, ...]) -> Caller:
    sc = frozenset(scopes)
    return Caller(principal="owner", read_scopes=sc, write_scopes=sc, max_visibility="local_secret")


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
            flushed = flush_hook_queue(qdb, service=service, caller=caller)
        finally:
            qdb.close()
        if embedder is not None:
            service.process_embed_outbox(limit=20)
        return flushed
    finally:
        store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=None)
    parser.add_argument("--flush-only", action="store_true")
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

    cfg = load_config(args.config)
    hook_name = event.get("hook_event_name") or ""
    caller = _make_caller(cfg.default_scopes)
    store = SQLiteStore(cfg.db_path, read_only=cfg.db_path.exists())
    try:
        registry = ProjectRegistry.from_yaml(cfg.projects_registry, auto_discover=cfg.auto_discover_projects)
        service = PKBService(store, registry=registry, embedder=None)
        res = handle_hook_event(
            event,
            service=service,
            caller=caller,
            queue_db_path=cfg.queue_db_path,
            auto_flush=False,
        )
        if hook_name == "Stop":
            _spawn_flush(args.config)
        if res is not None:
            sys.stdout.buffer.write((json.dumps(res, ensure_ascii=False) + "\n").encode("utf-8"))
            sys.stdout.buffer.flush()
    except Exception:
        pass
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

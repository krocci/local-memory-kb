"""local-kb CLI: init, setup-client, context, search, related, impact, remember, backfill, serve-http, serve-mcp."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from .api import make_http_server
from .backfill import backfill_claude_code_history, backfill_codex_history
from .config import build_embedder_from_config, build_extractor_from_config, load_config
from .hooks import flush_hook_queue, handle_hook_event, open_hook_queue
from .mcp_server import PKBMCPServer
from .models import Caller
from .projects import ProjectRegistry
from .service import PKBService
from .setup_clients import SUPPORTED_CLIENTS, apply_client_config, generate_client_config, init_workspace
from .storage_sqlite import SQLiteStore


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="local-kb", description="Local Memory KB — Zero-dependency AI memory base")
    parser.add_argument("--config", default=None, help="Path to config.json (default: ~/.local-memory-kb/config.json)")
    parser.add_argument("--db", default=None, help="Override SQLite database path")
    parser.add_argument("--registry", default=None, help="Override projects.yaml path")
    parser.add_argument("--embedder", choices=("none", "local-hash", "openai", "ollama", "cloudflare"), default=None)
    parser.add_argument("--scopes", default=None, help="Comma-separated scopes (default from config)")
    parser.add_argument("--visibility", default=None, choices=("public", "project", "personal", "local_secret"))
    parser.add_argument("--allow-write", action="store_true")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize local config, projects.yaml, and SQLite database")
    p_init.add_argument("--embedder", dest="init_embedder", choices=("none", "local-hash", "openai", "ollama", "cloudflare"), default="none")
    p_init.add_argument("--openai-base-url", default=None)
    p_init.add_argument("--openai-model", default=None)
    p_init.add_argument("--ollama-base-url", default=None)
    p_init.add_argument("--ollama-model", default=None)
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config.json and projects.yaml")

    p_setup = sub.add_parser("setup-client", help="Generate or apply MCP + Hook config for Codex / Claude Code / Antigravity")
    p_setup.add_argument("client", choices=SUPPORTED_CLIENTS)
    p_setup.add_argument("--apply", action="store_true", help="Write directly to client config files (creates .bak backups)")
    p_setup.add_argument("--python", dest="python_exe", default=None, help="Override Python executable path")

    p_ctx = sub.add_parser("context", help="Resolve project context from cwd or project_id")
    p_ctx.add_argument("--cwd", default=str(Path.cwd()))
    p_ctx.add_argument("--project", default=None)
    p_ctx.add_argument("--query", default="")

    p_search = sub.add_parser("search", help="Hybrid + typed-graph 2-hop search")
    p_search.add_argument("query")
    p_search.add_argument("--limit", type=int, default=5)
    p_search.add_argument("--project", default=None)
    p_search.add_argument("--valid-at", default=None)
    p_search.add_argument("--include-obsolete", action="store_true")

    p_rel = sub.add_parser("related", help="Show active typed relations for an entity")
    p_rel.add_argument("entity")
    p_rel.add_argument("--direction", choices=("in", "out", "both"), default="both")

    p_imp = sub.add_parser("impact", help="Analyze change/downtime impact for an entity")
    p_imp.add_argument("entity")

    p_rem = sub.add_parser("remember", help="Record an explicit memory immediately")
    p_rem.add_argument("--scope", default="dev")
    p_rem.add_argument("--project", default=None)
    p_rem.add_argument("--subject", required=True)
    p_rem.add_argument("--predicate", required=True)
    p_rem.add_argument("--body", required=True)
    p_rem.add_argument("--visibility", dest="rem_vis", default="personal", choices=("public", "project", "personal", "local_secret"))

    sub.add_parser("projects", help="List registered and auto-discovered projects")
    sub.add_parser("doctor", help="Inspect database stats and active configuration")

    p_view = sub.add_parser("render-view", help="Render read-only .knowledge/ view for a project")
    p_view.add_argument("project_id")
    p_view.add_argument("--out", required=True)

    p_bf_codex = sub.add_parser("backfill-codex", help="Idempotent rollback-safe Codex history backfill")
    p_bf_codex.add_argument("--codex-dir", default=str(Path.home() / ".codex"))
    p_bf_codex.add_argument("--batch-id", required=True)
    p_bf_codex.add_argument("--project", default=None)
    p_bf_codex.add_argument("--limit-threads", type=int, default=100)
    p_bf_codex.add_argument("--max-turns-per-thread", type=int, default=100)
    p_bf_codex.add_argument("--batch-size", type=int, default=8)
    p_bf_codex.add_argument("--workers", type=int, default=2)
    p_bf_codex.add_argument("--include-subagents", action="store_true")
    p_bf_codex.add_argument("--skip-zst", action="store_true")
    p_bf_codex.add_argument("--dry-run", action="store_true")
    p_bf_codex.add_argument("--extract", action="store_true", help="Enable LLM claim extraction via configured extractor")

    p_bf_claude = sub.add_parser("backfill-claude", help="Idempotent rollback-safe Claude Code history backfill")
    p_bf_claude.add_argument("--claude-dir", default=str(Path.home() / ".claude"))
    p_bf_claude.add_argument("--batch-id", required=True)
    p_bf_claude.add_argument("--project", default=None)
    p_bf_claude.add_argument("--limit-sessions", type=int, default=100)
    p_bf_claude.add_argument("--max-turns-per-session", type=int, default=100)
    p_bf_claude.add_argument("--batch-size", type=int, default=8)
    p_bf_claude.add_argument("--workers", type=int, default=2)
    p_bf_claude.add_argument("--include-sidechains", action="store_true")
    p_bf_claude.add_argument("--dry-run", action="store_true")
    p_bf_claude.add_argument("--extract", action="store_true", help="Enable LLM claim extraction via configured extractor")

    p_rb = sub.add_parser("rollback-batch", help="Roll back exclusive contributions of an ingest batch")
    p_rb.add_argument("batch_id")

    sub.add_parser("batches", help="List ingest batches and coverage reports")

    p_hook = sub.add_parser("hook", help="Handle Codex/Claude hook JSON on stdin")
    p_hook.add_argument("--queue-db", default=None)

    p_flush = sub.add_parser("flush-hooks", help="Flush pending hook turns and embed outbox")
    p_flush.add_argument("--queue-db", default=None)
    p_flush.add_argument("--limit", type=int, default=32)

    p_http = sub.add_parser("serve-http", help="Run zero-dependency local HTTP API + Web Review Console")
    p_http.add_argument("--host", default=None)
    p_http.add_argument("--port", type=int, default=None)
    p_http.add_argument("--bearer-token", default=os.environ.get("LOCAL_KB_BEARER_TOKEN"))

    sub.add_parser("serve-mcp", help="Run unified stdio MCP server")

    args = parser.parse_args(argv)

    if args.cmd == "init":
        out = init_workspace(
            config_path=args.config,
            embedder=args.init_embedder,
            openai_base_url=args.openai_base_url,
            openai_model=args.openai_model,
            ollama_base_url=args.ollama_base_url,
            ollama_model=args.ollama_model,
            force=args.force,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "setup-client":
        if args.apply:
            out = apply_client_config(args.client, config_path=args.config, python_exe=args.python_exe)
        else:
            out = generate_client_config(args.client, config_path=args.config, python_exe=args.python_exe)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    cfg = load_config(args.config)
    db_path = Path(args.db).expanduser() if args.db else cfg.db_path
    reg_path = Path(args.registry).expanduser() if args.registry else cfg.projects_registry
    scopes = frozenset(
        s.strip() for s in (args.scopes.split(",") if args.scopes else cfg.default_scopes) if s.strip()
    )
    visibility = args.visibility or cfg.default_visibility
    write_cmds = {"remember", "backfill-codex", "backfill-claude", "rollback-batch", "hook", "flush-hooks", "serve-http"}
    write_scopes = scopes if (args.allow_write or args.cmd in write_cmds) else frozenset()
    caller = Caller(principal="owner", read_scopes=scopes, write_scopes=write_scopes, max_visibility=visibility)

    store = SQLiteStore(db_path)
    registry = ProjectRegistry.from_yaml(reg_path, auto_discover=cfg.auto_discover_projects)
    embedder = None
    try:
        embedder = build_embedder_from_config(cfg.embedder, override_provider=args.embedder)
    except Exception as exc:
        if args.embedder and args.embedder != "none":
            raise
        sys.stderr.write(f"[local-kb] embedder disabled ({exc}); falling back to FTS5\n")
        embedder = None

    service = PKBService(store, registry=registry, embedder=embedder)

    try:
        if args.cmd == "context":
            out = service.get_context(caller, cwd=args.cwd, project_id=args.project, query=args.query)
        elif args.cmd == "search":
            out = service.search(
                caller,
                args.query,
                limit=args.limit,
                project_id=args.project,
                valid_at=args.valid_at,
                include_obsolete=args.include_obsolete,
            )
        elif args.cmd == "related":
            out = service.related(caller, args.entity, direction=args.direction)
        elif args.cmd == "impact":
            out = service.impact(caller, args.entity)
        elif args.cmd == "remember":
            out = service.remember(
                caller,
                scope=args.scope,
                subject=args.subject,
                predicate=args.predicate,
                body=args.body,
                visibility=args.rem_vis,
                project_id=args.project,
                source_ref="cli/remember",
            )
        elif args.cmd == "projects":
            out = {"projects": service.list_projects(caller)}
        elif args.cmd == "doctor":
            out = {
                "config_path": str(cfg.config_path),
                "config_exists": cfg.config_path.is_file(),
                "db": str(db_path),
                "registry": str(reg_path),
                "auto_discover_projects": cfg.auto_discover_projects,
                "embedder": embedder.model_id if embedder else "none",
                "extractor_model": cfg.extractor.primary_model if cfg.extractor.enabled else "disabled",
                "registered_projects": len(registry.list_projects()),
                "stats": service.stats(caller),
            }
        elif args.cmd == "render-view":
            out = {"rendered": service.render_project_view(caller, args.project_id, args.out)}
        elif args.cmd == "backfill-codex":
            ext = build_extractor_from_config(cfg.extractor) if args.extract else None
            out = backfill_codex_history(
                store,
                caller,
                registry,
                args.codex_dir,
                batch_id=args.batch_id,
                limit_threads=args.limit_threads,
                project_filter=args.project,
                include_worker_subagents=args.include_subagents,
                include_zst=not args.skip_zst,
                dry_run=args.dry_run,
                extractor=ext,
                embedder=embedder,
                max_turns_per_thread=args.max_turns_per_thread,
                extract_batch_size=args.batch_size,
                max_workers=args.workers,
            )
        elif args.cmd == "backfill-claude":
            ext = build_extractor_from_config(cfg.extractor) if args.extract else None
            out = backfill_claude_code_history(
                store,
                caller,
                registry,
                args.claude_dir,
                batch_id=args.batch_id,
                limit_sessions=args.limit_sessions,
                project_filter=args.project,
                include_sidechains=args.include_sidechains,
                dry_run=args.dry_run,
                extractor=ext,
                embedder=embedder,
                max_turns_per_session=args.max_turns_per_session,
                extract_batch_size=args.batch_size,
                max_workers=args.workers,
            )
        elif args.cmd == "rollback-batch":
            out = store.rollback_batch(caller, args.batch_id)
        elif args.cmd == "batches":
            out = {"batches": store.list_batches(caller)}
        elif args.cmd == "hook":
            raw = sys.stdin.read().strip()
            ev = json.loads(raw) if raw else {}
            qpath = Path(args.queue_db).expanduser() if args.queue_db else cfg.queue_db_path
            res = handle_hook_event(ev, service=service, caller=caller, queue_db_path=qpath)
            if res is not None:
                print(json.dumps(res, ensure_ascii=False))
            return 0
        elif args.cmd == "flush-hooks":
            qpath = Path(args.queue_db).expanduser() if args.queue_db else cfg.queue_db_path
            qdb = open_hook_queue(qpath)
            try:
                flushed = flush_hook_queue(qdb, service=service, caller=caller, limit=args.limit)
            finally:
                qdb.close()
            outbox = service.process_embed_outbox(limit=args.limit) if embedder else {"processed": 0}
            out = {"flushed_turns": flushed, "embed_outbox": outbox}
        elif args.cmd == "serve-http":
            host = args.host or cfg.http_host
            port = args.port or cfg.http_port
            srv = make_http_server(service, caller, host=host, port=port, bearer_token=args.bearer_token)
            print(f"Local Memory KB Web Console listening on http://{host}:{port}/", flush=True)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.server_close()
            return 0
        elif args.cmd == "serve-mcp":
            mcp = PKBMCPServer(service, caller)
            mcp.serve_stdio()
            return 0
        else:
            return 1

        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())

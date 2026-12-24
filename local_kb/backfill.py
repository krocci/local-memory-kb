"""Rollback-safe history backfill engine for Codex (.jsonl / .jsonl.zst) and Claude Code (~/.claude/projects/*/*.jsonl).
Key properties:
  1. Codex: excludes internal 'guardian' subagents by default and isolates malformed JSON lines.
  2. Claude Code: parses ~/.claude/projects/<slug>/<session>.jsonl, skips sidechains & meta/tool-only wrappers.
  3. Fully idempotent on re-run and cleanly reversible via store.rollback_batch(batch_id).
  4. Zero external side effects: never executes commands or revives old authorizations.
  5. Hard privacy gate: local_only turns NEVER get sent to remote cloud embedders or extractors.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
from typing import Any

from .embeddings import BaseEmbedder
from .extractor import OpenAICompatibleExtractor, apply_extracted_claim_replay_safe, validate_extracted_claims
from .models import Caller, PKBError
from .projects import ProjectRegistry
from .redactor import screen_turn
from .storage_sqlite import SQLiteStore


def _find_zstd_cli() -> str | None:
    found = shutil.which("zstd")
    if found:
        return found
    for candidate in (r"C:\Program Files\Git\usr\bin\zstd.exe", r"C:\Tools\zstd.exe"):
        if Path(candidate).exists():
            return candidate
    return None


def _iter_rollout_lines(path: Path):
    """Yield physical lines from .jsonl or .jsonl.zst without decompressing to disk."""
    if path.suffix != ".zst":
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                yield line
        return

    try:
        import zstandard as zstd  # type: ignore

        with open(path, "rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                for line in io.TextIOWrapper(reader, encoding="utf-8", errors="replace"):
                    yield line
        return
    except ImportError:
        pass

    zstd_cli = _find_zstd_cli()
    if not zstd_cli:
        raise RuntimeError("zstd_decoder_unavailable")
    proc = subprocess.Popen([zstd_cli, "-dc", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            yield raw.decode("utf-8", errors="replace")
    finally:
        proc.wait()


def _classify_codex_source(source_raw: str | dict | None) -> str:
    if isinstance(source_raw, dict):
        s = json.dumps(source_raw, ensure_ascii=False)
    else:
        s = str(source_raw or "")
    if '"guardian"' in s or "guardian" in s:
        return "guardian"
    if "subagent" in s:
        return "worker_subagent"
    if "vscode" in s:
        return "human_vscode"
    if "exec" in s:
        return "human_exec"
    return "human_other"


def _build_codex_file_index(codex_dir: Path) -> dict[str, Path]:
    by_id: dict[str, Path] = {}
    for sub in ("sessions", "archived_sessions"):
        root = codex_dir / sub
        if not root.exists():
            continue
        for p in root.rglob("rollout-*"):
            if not p.is_file() or p.suffix not in (".jsonl", ".zst"):
                continue
            stem = p.name
            for suf in (".jsonl.zst", ".jsonl"):
                if stem.endswith(suf):
                    stem = stem[: -len(suf)]
            if len(stem) >= 36:
                tid = stem[-36:]
                if tid not in by_id or p.suffix == ".jsonl":
                    by_id[tid] = p
    return by_id


def resolve_rollout_file(codex_dir: Path, thread_id: str, recorded_path: str | None, file_index: dict[str, Path]) -> Path | None:
    if recorded_path:
        norm = recorded_path[4:] if recorded_path.startswith("\\\\?\\") else recorded_path
        p = Path(norm)
        if p.exists() and p.is_file():
            return p
        pz = Path(str(p) + ".zst")
        if pz.exists() and pz.is_file():
            return pz
    return file_index.get(thread_id)


def parse_rollout_turns(path: Path, expected_thread_id: str | None = None) -> dict:
    """Parse a Codex rollout file into ordered (user, assistant) turns."""
    warnings: list[str] = []
    meta_id: str | None = None
    meta_cwd: str = ""
    turns: list[dict] = []
    pending_user: list[str] = []
    pending_ts: str | None = None
    turn_seq = 0
    bad_line_start: int | None = None
    bad_line_end: int | None = None

    def flush_bad() -> None:
        nonlocal bad_line_start, bad_line_end
        if bad_line_start is not None:
            warnings.append(f"malformed_json_lines:{bad_line_start}-{bad_line_end}")
            bad_line_start = None
            bad_line_end = None

    for lineno, line in enumerate(_iter_rollout_lines(path), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            flush_bad()
        except ValueError:
            if bad_line_start is None:
                bad_line_start = lineno
            bad_line_end = lineno
            continue

        t = obj.get("type")
        pl = obj.get("payload") or {}
        ts = obj.get("timestamp")
        if t == "session_meta" and isinstance(pl, dict):
            meta_id = pl.get("id")
            meta_cwd = pl.get("cwd") or ""
            if expected_thread_id and meta_id and meta_id != expected_thread_id:
                return {
                    "id_mismatch": True,
                    "expected_id": expected_thread_id,
                    "actual_id": meta_id,
                    "cwd": meta_cwd,
                    "turns": [],
                    "warnings": [f"thread_id_mismatch:{meta_id}"],
                }
        elif t == "response_item" and isinstance(pl, dict) and pl.get("type") == "message":
            role = pl.get("role")
            if role not in ("user", "assistant"):
                continue
            txt = "\n".join(
                c.get("text", "")
                for c in (pl.get("content") or [])
                if isinstance(c, dict) and c.get("text")
            ).strip()
            if not txt:
                continue
            if role == "user":
                if any(txt.startswith(p) for p in ("# AGENTS.md", "<environment_context>", "<permissions", "<INSTRUCTIONS>", "<subagent_notification>")):
                    continue
                pending_user.append(txt)
                if pending_ts is None:
                    pending_ts = ts
            elif role == "assistant":
                if pending_user:
                    turn_seq += 1
                    turns.append({
                        "turn_seq": turn_seq,
                        "occurred_at": ts or pending_ts or datetime.now(timezone.utc).isoformat(),
                        "user": "\n\n".join(pending_user),
                        "assistant": txt,
                    })
                    pending_user = []
                    pending_ts = None

    flush_bad()
    if pending_user:
        turn_seq += 1
        turns.append({
            "turn_seq": turn_seq,
            "occurred_at": pending_ts or datetime.now(timezone.utc).isoformat(),
            "user": "\n\n".join(pending_user),
            "assistant": "",
        })

    return {
        "id_mismatch": False,
        "thread_id": meta_id or expected_thread_id,
        "cwd": meta_cwd,
        "turns": turns,
        "warnings": warnings,
    }


def scan_codex_threads(codex_dir: str | Path, registry: ProjectRegistry) -> list[dict]:
    """Read-only inventory of Codex threads from state_5.sqlite + dual-dir file resolution."""
    cdir = Path(codex_dir).expanduser()
    dbp = cdir / "state_5.sqlite"
    file_index = _build_codex_file_index(cdir)
    records: list[dict] = []

    if dbp.exists():
        con = sqlite3.connect(dbp.as_uri() + "?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            rows = con.execute(
                "SELECT id, rollout_path, created_at, updated_at, source, cwd FROM threads ORDER BY created_at DESC"
            ).fetchall()
            for r in rows:
                tid = r["id"]
                kind = _classify_codex_source(r["source"])
                fpath = resolve_rollout_file(cdir, tid, r["rollout_path"], file_index)
                proj, match_kind = registry.resolve_cwd(r["cwd"] or "")
                records.append({
                    "thread_id": tid,
                    "source_kind": kind,
                    "cwd": r["cwd"] or "",
                    "project_id": proj.project_id if proj else "personal-general",
                    "scope": proj.scope if proj else "personal",
                    "path_match": match_kind,
                    "file": fpath,
                    "format": "zst" if (fpath and fpath.suffix == ".zst") else ("jsonl" if fpath else "missing"),
                    "created_at": r["created_at"],
                })
        finally:
            con.close()
    else:
        for tid, fpath in sorted(file_index.items()):
            records.append({
                "thread_id": tid,
                "source_kind": "human_vscode",
                "cwd": "",
                "project_id": "personal-general",
                "scope": "personal",
                "path_match": "none",
                "file": fpath,
                "format": "zst" if fpath.suffix == ".zst" else "jsonl",
                "created_at": None,
            })
    return records


def _extract_claude_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str) and block.strip():
                parts.append(block.strip())
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str) and block["text"].strip():
                    parts.append(block["text"].strip())
        return "\n".join(parts).strip()
    return ""


def parse_claude_code_turns(path: Path, *, include_sidechains: bool = False) -> dict:
    """Parse a Claude Code session JSONL (~/.claude/projects/<slug>/<session>.jsonl) into ordered turns."""
    warnings: list[str] = []
    session_id = path.stem
    cwd = ""
    turns: list[dict] = []
    pending_user: list[str] = []
    pending_ts: str | None = None
    turn_seq = 0
    bad_line_start: int | None = None
    bad_line_end: int | None = None
    sidechains_skipped = 0

    def flush_bad() -> None:
        nonlocal bad_line_start, bad_line_end
        if bad_line_start is not None:
            warnings.append(f"malformed_json_lines:{bad_line_start}-{bad_line_end}")
            bad_line_start = None
            bad_line_end = None

    for lineno, line in enumerate(_iter_rollout_lines(path), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            flush_bad()
        except ValueError:
            if bad_line_start is None:
                bad_line_start = lineno
            bad_line_end = lineno
            continue

        if not isinstance(obj, dict):
            continue
        if obj.get("sessionId"):
            session_id = str(obj["sessionId"])
        if obj.get("cwd") and not cwd:
            cwd = str(obj["cwd"])
        if obj.get("isSidechain") and not include_sidechains:
            sidechains_skipped += 1
            continue
        if obj.get("isMeta"):
            continue

        entry_type = obj.get("type")
        msg = obj.get("message")
        if entry_type not in ("user", "assistant") or not isinstance(msg, dict):
            continue
        role = msg.get("role") or entry_type
        if role not in ("user", "assistant"):
            continue
        txt = _extract_claude_message_text(msg.get("content"))
        if not txt:
            continue

        ts = obj.get("timestamp")
        if role == "user":
            if txt.startswith(("<command-name>", "<local-command-stdout>", "<system-reminder>")):
                continue
            pending_user.append(txt)
            if pending_ts is None:
                pending_ts = ts
        elif role == "assistant":
            if pending_user:
                turn_seq += 1
                turns.append({
                    "turn_seq": turn_seq,
                    "occurred_at": ts or pending_ts or datetime.now(timezone.utc).isoformat(),
                    "user": "\n\n".join(pending_user),
                    "assistant": txt,
                })
                pending_user = []
                pending_ts = None

    flush_bad()
    if pending_user:
        turn_seq += 1
        turns.append({
            "turn_seq": turn_seq,
            "occurred_at": pending_ts or datetime.now(timezone.utc).isoformat(),
            "user": "\n\n".join(pending_user),
            "assistant": "",
        })

    return {
        "session_id": session_id,
        "cwd": cwd,
        "turns": turns,
        "sidechains_skipped": sidechains_skipped,
        "warnings": warnings,
    }


def scan_claude_code_sessions(claude_dir: str | Path, registry: ProjectRegistry) -> list[dict]:
    """Read-only inventory of Claude Code sessions under ~/.claude/projects."""
    root = Path(claude_dir).expanduser()
    projects_dir = root / "projects" if (root / "projects").is_dir() else root
    if not projects_dir.exists():
        return []
    files = sorted(
        (p for p in projects_dir.rglob("*.jsonl") if p.is_file() and "subagents" not in p.parts),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    records: list[dict] = []
    for fpath in files:
        cwd = ""
        sid = fpath.stem
        try:
            with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                for _ in range(25):
                    raw = fh.readline()
                    if not raw:
                        break
                    try:
                        obj = json.loads(raw)
                    except ValueError:
                        continue
                    if isinstance(obj, dict):
                        if obj.get("sessionId"):
                            sid = str(obj["sessionId"])
                        if obj.get("cwd"):
                            cwd = str(obj["cwd"])
                            break
        except OSError:
            continue
        proj, match_kind = registry.resolve_cwd(cwd)
        records.append({
            "session_id": sid,
            "cwd": cwd,
            "project_id": proj.project_id if proj else "personal-general",
            "scope": proj.scope if proj else "personal",
            "path_match": match_kind,
            "file": fpath,
        })
    return records


def _run_ingest_and_extract_pipeline(
    store: SQLiteStore,
    caller: Caller,
    *,
    source_id: str,
    batch_id: str,
    pending_ingests: list[dict],
    cloud_extract_queue: list[dict],
    coverage: dict,
    embedder: BaseEmbedder | None,
    extractor: OpenAICompatibleExtractor | None,
    extract_batch_size: int,
    max_workers: int,
) -> None:
    is_cloud_embedder = bool(getattr(embedder, "is_remote_cloud", False)) if embedder else False
    embed_indices = [
        i for i, item in enumerate(pending_ingests)
        if item["route"] == "cloud_ok" or not is_cloud_embedder
    ]
    vecs_by_idx: dict[int, list[float]] = {}
    if embedder and embed_indices:
        embed_texts = [pending_ingests[i]["combined"] for i in embed_indices]
        for chunk_start in range(0, len(embed_texts), 64):
            sub_texts = embed_texts[chunk_start : chunk_start + 64]
            sub_vecs = embedder.embed(sub_texts)
            for offset, vec in enumerate(sub_vecs):
                vecs_by_idx[embed_indices[chunk_start + offset]] = vec

    is_cloud_extractor = bool(getattr(extractor, "is_remote_cloud", True)) if extractor else True

    for idx, item in enumerate(pending_ingests):
        vec = vecs_by_idx.get(idx)
        try:
            art = store.ingest_artifact(
                caller,
                source_id=source_id,
                native_event_id=item["native_ev"],
                body_text=item["combined"],
                scope=item["scope"],
                visibility=item["vis"],
                project_id=item["project_id"],
                origin_speaker="user",
                occurred_at=item["occurred_at"],
                raw_ref=item["raw_ref"],
                batch_id=batch_id,
                env="history",
                status="active",
                embedding=vec,
                embedding_model=embedder.model_id if vec is not None else None,
            )
        except PKBError as exc:
            if exc.code == "TOMBSTONED_EVENT":
                coverage["turns_tombstoned_skipped"] += 1
                continue
            raise

        coverage["artifacts_ingested"] += 1
        if extractor and (item["route"] == "cloud_ok" or not is_cloud_extractor):
            cloud_extract_queue.append({
                "turn_id": len(cloud_extract_queue) + 1,
                "scope": item["scope"],
                "project_id": item["project_id"],
                "visibility": item["vis"],
                "artifact_id": art["artifact_id"],
                "chunk_id": art["chunk_id"],
                "occurred_at": item["occurred_at"],
                "source_ref": item["raw_ref"],
                "user": item["user_text"],
                "assistant": item["assistant_text"],
                "existing": [],
            })

    if extractor and cloud_extract_queue:
        batches = [
            cloud_extract_queue[start : start + extract_batch_size]
            for start in range(0, len(cloud_extract_queue), extract_batch_size)
        ]

        def _run_one(b: list[dict]) -> tuple[list[dict], dict | None, str | None]:
            try:
                return b, extractor.extract_batch(b), None
            except Exception as exc:
                return b, None, type(exc).__name__

        def _apply_one_result(batch: list[dict], res: dict | None, err: str | None) -> None:
            if err or res is None:
                coverage["extraction_batch_errors"] += 1
                coverage["parse_warnings"].append(f"extract_batch_error:{err}")
                return
            u = res["usage"]
            coverage["llm_usage"]["prompt_tokens"] += u.get("prompt_tokens", 0)
            coverage["llm_usage"]["completion_tokens"] += u.get("completion_tokens", 0)
            coverage["llm_usage"]["review_prompt_tokens"] += u.get("review_prompt_tokens", 0)
            coverage["llm_usage"]["review_completion_tokens"] += u.get("review_completion_tokens", 0)
            ext_ver = f"{res['model']}" + (f"+{res['review_model']}" if res.get("review_model") else "")

            for item in batch:
                raw_claims = res["by_turn"].get(item["turn_id"], [])
                valid_claims = validate_extracted_claims(item, raw_claims)
                coverage["claims_extracted"] += len(valid_claims)
                for vc in valid_claims:
                    wr = apply_extracted_claim_replay_safe(
                        store,
                        caller,
                        scope=item["scope"],
                        project_id=item["project_id"],
                        visibility=item["visibility"],
                        artifact_id=item["artifact_id"],
                        chunk_id=item["chunk_id"],
                        occurred_at=item["occurred_at"],
                        source_ref=item["source_ref"],
                        extractor_ver=ext_ver,
                        batch_id=batch_id,
                        claim=vc,
                        embedder=embedder,
                    )
                    if wr.get("replayed"):
                        coverage["claims_replayed_or_older_skipped"] += 1
                    else:
                        coverage["claims_written"] += 1
                store.mark_artifact_extracted(item["artifact_id"], batch_id, ext_ver)

        workers = max(1, min(max_workers, len(batches)))
        if workers == 1:
            for b in batches:
                batch, res, err = _run_one(b)
                _apply_one_result(batch, res, err)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_one, b) for b in batches]
                for fut in as_completed(futs):
                    batch, res, err = fut.result()
                    _apply_one_result(batch, res, err)


def _new_coverage(batch_id: str, dry_run: bool, project_filter: str | None, total: int) -> dict:
    return {
        "batch_id": batch_id,
        "dry_run": dry_run,
        "project_filter": project_filter,
        "total_indexed_threads": total,
        "excluded_guardian": 0,
        "excluded_worker_subagent": 0,
        "excluded_other_project": 0,
        "skipped_zst_no_decoder": 0,
        "missing_files": 0,
        "quarantined_id_mismatch": 0,
        "threads_selected": 0,
        "threads_processed": 0,
        "turns_total": 0,
        "turns_cloud_ok": 0,
        "turns_local_only": 0,
        "turns_opt_out": 0,
        "turns_tombstoned_skipped": 0,
        "code_blocks_summarized": 0,
        "secrets_redacted": 0,
        "artifacts_ingested": 0,
        "claims_extracted": 0,
        "claims_written": 0,
        "claims_replayed_or_older_skipped": 0,
        "extraction_batch_errors": 0,
        "parse_warnings": [],
        "llm_usage": {"prompt_tokens": 0, "completion_tokens": 0, "review_prompt_tokens": 0, "review_completion_tokens": 0},
        "by_project": {},
    }


def backfill_codex_history(
    store: SQLiteStore,
    caller: Caller,
    registry: ProjectRegistry,
    codex_dir: str | Path,
    *,
    batch_id: str,
    limit_threads: int = 10,
    project_filter: str | None = None,
    include_worker_subagents: bool = False,
    include_zst: bool = True,
    dry_run: bool = False,
    extractor: OpenAICompatibleExtractor | None = None,
    embedder: BaseEmbedder | None = None,
    max_turns_per_thread: int = 100,
    extract_batch_size: int = 8,
    max_workers: int = 3,
) -> dict:
    """Run an idempotent, rollback-safe backfill batch over local Codex threads."""
    threads = scan_codex_threads(codex_dir, registry)
    coverage = _new_coverage(batch_id, dry_run, project_filter, len(threads))

    selected: list[dict] = []
    for t in threads:
        sk = t["source_kind"]
        if sk == "guardian":
            coverage["excluded_guardian"] += 1
            continue
        if sk == "worker_subagent" and not include_worker_subagents:
            coverage["excluded_worker_subagent"] += 1
            continue
        if t["file"] is None:
            coverage["missing_files"] += 1
            continue
        if t["format"] == "zst" and not include_zst:
            coverage["skipped_zst_no_decoder"] += 1
            continue
        if project_filter and t["project_id"] != project_filter:
            coverage["excluded_other_project"] += 1
            continue
        coverage["by_project"][t["project_id"]] = coverage["by_project"].get(t["project_id"], 0) + 1
        if len(selected) < limit_threads:
            selected.append(t)

    coverage["threads_selected"] = len(selected)
    if dry_run:
        return coverage

    source_id = "codex-history"
    store.register_source(
        caller,
        source_id=source_id,
        kind="codex_history",
        label="Local Codex Historical Sessions",
        default_scope="personal",
        max_visibility="personal",
        allow_cloud_llm=True,
    )
    store.start_batch(caller, batch_id, source_id, mode="backfill")

    cloud_extract_queue: list[dict] = []
    pending_ingests: list[dict] = []
    is_cloud_extractor = bool(getattr(extractor, "is_remote_cloud", True)) if extractor else True

    for t in selected:
        try:
            parsed = parse_rollout_turns(t["file"], expected_thread_id=t["thread_id"])
        except RuntimeError as exc:
            if "zstd_decoder_unavailable" in str(exc):
                coverage["skipped_zst_no_decoder"] += 1
                continue
            raise
        if parsed["id_mismatch"]:
            coverage["quarantined_id_mismatch"] += 1
            coverage["parse_warnings"].extend(parsed["warnings"])
            continue
        if parsed["warnings"]:
            coverage["parse_warnings"].extend(f"{t['thread_id']}:{w}" for w in parsed["warnings"])

        proj, _ = registry.resolve_cwd(parsed["cwd"] or t["cwd"])
        project_id = proj.project_id if proj else t["project_id"]
        scope = proj.scope if proj else t["scope"]
        if not caller.can_write_scope(scope):
            scope = "personal"

        coverage["threads_processed"] += 1
        for turn in parsed["turns"][:max_turns_per_thread]:
            coverage["turns_total"] += 1
            scr = screen_turn(turn["user"], turn["assistant"])
            coverage["code_blocks_summarized"] += scr.code_blocks_summarized
            coverage["secrets_redacted"] += scr.secrets_redacted

            if scr.route == "empty":
                continue
            if scr.route == "opt_out":
                coverage["turns_opt_out"] += 1
                continue

            vis = "local_secret" if scr.route == "local_only" else "personal"
            if scr.route == "local_only":
                coverage["turns_local_only"] += 1
                if not caller.can_read(scope, vis):
                    continue
            else:
                coverage["turns_cloud_ok"] += 1

            combined = f"User: {scr.user_text}\nAssistant: {scr.assistant_text}".strip()
            native_ev = f"codex:{t['thread_id']}:turn:{turn['turn_seq']}"
            raw_ref = f"codex://threads/{t['thread_id']}#turn-{turn['turn_seq']}"
            existing_art = store.conn.execute(
                """SELECT a.artifact_id, c.chunk_id FROM artifact a
                   LEFT JOIN artifact_chunk c ON c.artifact_id = a.artifact_id AND c.chunk_index = 0
                   WHERE a.source_id=? AND a.native_event_id=? AND a.native_revision='1' AND a.deleted_at IS NULL""",
                (source_id, native_ev),
            ).fetchone()
            if existing_art is not None:
                store.conn.execute(
                    "INSERT OR IGNORE INTO ingest_batch_member (batch_id, artifact_id) VALUES (?, ?)",
                    (batch_id, existing_art["artifact_id"]),
                )
                if extractor and (scr.route == "cloud_ok" or not is_cloud_extractor) and not store.is_artifact_extracted(existing_art["artifact_id"]):
                    cloud_extract_queue.append({
                        "turn_id": len(cloud_extract_queue) + 1,
                        "scope": scope,
                        "project_id": project_id,
                        "visibility": vis,
                        "artifact_id": existing_art["artifact_id"],
                        "chunk_id": existing_art["chunk_id"],
                        "occurred_at": turn["occurred_at"],
                        "source_ref": raw_ref,
                        "user": scr.user_text,
                        "assistant": scr.assistant_text,
                        "existing": [],
                    })
                else:
                    coverage["claims_replayed_or_older_skipped"] += 1
                continue

            pending_ingests.append({
                "occurred_at": turn["occurred_at"],
                "scope": scope,
                "project_id": project_id,
                "vis": vis,
                "route": scr.route,
                "user_text": scr.user_text,
                "assistant_text": scr.assistant_text,
                "combined": combined,
                "native_ev": native_ev,
                "raw_ref": raw_ref,
            })

    _run_ingest_and_extract_pipeline(
        store,
        caller,
        source_id=source_id,
        batch_id=batch_id,
        pending_ingests=pending_ingests,
        cloud_extract_queue=cloud_extract_queue,
        coverage=coverage,
        embedder=embedder,
        extractor=extractor,
        extract_batch_size=extract_batch_size,
        max_workers=max_workers,
    )
    store.commit_batch(caller, batch_id, coverage_report=coverage)
    return coverage


def backfill_claude_code_history(
    store: SQLiteStore,
    caller: Caller,
    registry: ProjectRegistry,
    claude_dir: str | Path,
    *,
    batch_id: str,
    limit_sessions: int = 20,
    project_filter: str | None = None,
    include_sidechains: bool = False,
    dry_run: bool = False,
    extractor: OpenAICompatibleExtractor | None = None,
    embedder: BaseEmbedder | None = None,
    max_turns_per_session: int = 100,
    extract_batch_size: int = 8,
    max_workers: int = 3,
) -> dict:
    """Run an idempotent, rollback-safe backfill batch over local Claude Code sessions."""
    sessions = scan_claude_code_sessions(claude_dir, registry)
    coverage = _new_coverage(batch_id, dry_run, project_filter, len(sessions))
    coverage["sidechains_skipped"] = 0

    selected: list[dict] = []
    for s in sessions:
        if project_filter and s["project_id"] != project_filter:
            coverage["excluded_other_project"] += 1
            continue
        coverage["by_project"][s["project_id"]] = coverage["by_project"].get(s["project_id"], 0) + 1
        if len(selected) < limit_sessions:
            selected.append(s)

    coverage["threads_selected"] = len(selected)
    if dry_run:
        return coverage

    source_id = "claude-code-history"
    store.register_source(
        caller,
        source_id=source_id,
        kind="claude_code_history",
        label="Local Claude Code Historical Sessions",
        default_scope="personal",
        max_visibility="personal",
        allow_cloud_llm=True,
    )
    store.start_batch(caller, batch_id, source_id, mode="backfill")

    cloud_extract_queue: list[dict] = []
    pending_ingests: list[dict] = []
    is_cloud_extractor = bool(getattr(extractor, "is_remote_cloud", True)) if extractor else True

    for s in selected:
        parsed = parse_claude_code_turns(s["file"], include_sidechains=include_sidechains)
        coverage["sidechains_skipped"] += parsed["sidechains_skipped"]
        if parsed["warnings"]:
            coverage["parse_warnings"].extend(f"{s['session_id']}:{w}" for w in parsed["warnings"])

        proj, _ = registry.resolve_cwd(parsed["cwd"] or s["cwd"])
        project_id = proj.project_id if proj else s["project_id"]
        scope = proj.scope if proj else s["scope"]
        if not caller.can_write_scope(scope):
            scope = "personal"

        coverage["threads_processed"] += 1
        sid = parsed["session_id"] or s["session_id"]
        for turn in parsed["turns"][:max_turns_per_session]:
            coverage["turns_total"] += 1
            scr = screen_turn(turn["user"], turn["assistant"])
            coverage["code_blocks_summarized"] += scr.code_blocks_summarized
            coverage["secrets_redacted"] += scr.secrets_redacted

            if scr.route == "empty":
                continue
            if scr.route == "opt_out":
                coverage["turns_opt_out"] += 1
                continue

            vis = "local_secret" if scr.route == "local_only" else "personal"
            if scr.route == "local_only":
                coverage["turns_local_only"] += 1
                if not caller.can_read(scope, vis):
                    continue
            else:
                coverage["turns_cloud_ok"] += 1

            combined = f"User: {scr.user_text}\nAssistant: {scr.assistant_text}".strip()
            native_ev = f"claude-code:{sid}:turn:{turn['turn_seq']}"
            raw_ref = f"claude-code://sessions/{sid}#turn-{turn['turn_seq']}"
            existing_art = store.conn.execute(
                """SELECT a.artifact_id, c.chunk_id FROM artifact a
                   LEFT JOIN artifact_chunk c ON c.artifact_id = a.artifact_id AND c.chunk_index = 0
                   WHERE a.source_id=? AND a.native_event_id=? AND a.native_revision='1' AND a.deleted_at IS NULL""",
                (source_id, native_ev),
            ).fetchone()
            if existing_art is not None:
                store.conn.execute(
                    "INSERT OR IGNORE INTO ingest_batch_member (batch_id, artifact_id) VALUES (?, ?)",
                    (batch_id, existing_art["artifact_id"]),
                )
                if extractor and (scr.route == "cloud_ok" or not is_cloud_extractor) and not store.is_artifact_extracted(existing_art["artifact_id"]):
                    cloud_extract_queue.append({
                        "turn_id": len(cloud_extract_queue) + 1,
                        "scope": scope,
                        "project_id": project_id,
                        "visibility": vis,
                        "artifact_id": existing_art["artifact_id"],
                        "chunk_id": existing_art["chunk_id"],
                        "occurred_at": turn["occurred_at"],
                        "source_ref": raw_ref,
                        "user": scr.user_text,
                        "assistant": scr.assistant_text,
                        "existing": [],
                    })
                else:
                    coverage["claims_replayed_or_older_skipped"] += 1
                continue

            pending_ingests.append({
                "occurred_at": turn["occurred_at"],
                "scope": scope,
                "project_id": project_id,
                "vis": vis,
                "route": scr.route,
                "user_text": scr.user_text,
                "assistant_text": scr.assistant_text,
                "combined": combined,
                "native_ev": native_ev,
                "raw_ref": raw_ref,
            })

    _run_ingest_and_extract_pipeline(
        store,
        caller,
        source_id=source_id,
        batch_id=batch_id,
        pending_ingests=pending_ingests,
        cloud_extract_queue=cloud_extract_queue,
        coverage=coverage,
        embedder=embedder,
        extractor=extractor,
        extract_batch_size=extract_batch_size,
        max_workers=max_workers,
    )
    store.commit_batch(caller, batch_id, coverage_report=coverage)
    return coverage

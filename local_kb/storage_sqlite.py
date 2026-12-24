"""Local SQLite + FTS5 + vector cosine + bi-temporal graph backend (Phase 3 M1 hardened).
Guarantees:
  - Thread-safe per-thread connections for file DBs + RLock for shared :memory: DBs
  - Explicit BEGIN IMMEDIATE write transactions with busy-retry
  - SQL-first scope/visibility/project/temporal pre-filtering BEFORE LIMIT
  - Single-TX claim revision + old projection invalidation + auto-evidence + change_log + embed_outbox
  - Strict local_secret privacy closure across evidence, relations, stats, and batches
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
import time

from .embeddings import cosine_similarity, pack_vector, unpack_vector
from .models import (
    Caller,
    PKBError,
    VALID_CLAIM_STATUSES,
    VALID_CLAIM_TIERS,
    VALID_ENTITY_TYPES,
    VALID_EVIDENCE_KINDS,
    VALID_REL_TYPES,
    VALID_SOURCE_KINDS,
    VALID_VISIBILITIES,
    VISIBILITY_RANK,
    allow_cloud_processing,
    canonical_request_hash,
    fts_tokenize,
    normalize_iso,
    require_nonempty,
    sha256_text,
    stable_key,
)

SQLITE_DDL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS source_registry (
    source_id       TEXT PRIMARY KEY,
    kind            TEXT NOT NULL,
    label           TEXT NOT NULL,
    owner_node      TEXT NOT NULL DEFAULT 'local',
    default_scope   TEXT NOT NULL,
    max_visibility  TEXT NOT NULL DEFAULT 'personal',
    allow_cloud_llm INTEGER NOT NULL DEFAULT 0,
    enabled         INTEGER NOT NULL DEFAULT 1,
    config_json     TEXT NOT NULL DEFAULT '{}',
    cursor_json     TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingest_batch (
    batch_id        TEXT PRIMARY KEY,
    source_id       TEXT NOT NULL REFERENCES source_registry(source_id),
    mode            TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'running',
    coverage_json   TEXT NOT NULL DEFAULT '{}',
    started_at      TEXT NOT NULL,
    finished_at     TEXT
);

CREATE TABLE IF NOT EXISTS deletion_tombstone (
    source_id       TEXT NOT NULL,
    native_event_id TEXT NOT NULL,
    reason          TEXT NOT NULL,
    deleted_at      TEXT NOT NULL,
    PRIMARY KEY (source_id, native_event_id)
);

CREATE TABLE IF NOT EXISTS artifact (
    artifact_id     TEXT PRIMARY KEY,
    source_id       TEXT NOT NULL REFERENCES source_registry(source_id),
    native_event_id TEXT NOT NULL,
    native_revision TEXT NOT NULL DEFAULT '1',
    weak_identity   INTEGER NOT NULL DEFAULT 0,
    scope           TEXT NOT NULL,
    project_id      TEXT,
    visibility      TEXT NOT NULL DEFAULT 'project',
    origin_speaker  TEXT NOT NULL DEFAULT 'document',
    occurred_at     TEXT NOT NULL,
    recorded_at     TEXT NOT NULL,
    content_sha256  TEXT NOT NULL,
    raw_ref         TEXT,
    body_text       TEXT NOT NULL,
    parse_warnings  TEXT NOT NULL DEFAULT '[]',
    deleted_at      TEXT,
    UNIQUE (source_id, native_event_id, native_revision)
);

CREATE TABLE IF NOT EXISTS ingest_batch_member (
    batch_id        TEXT NOT NULL REFERENCES ingest_batch(batch_id),
    artifact_id     TEXT NOT NULL REFERENCES artifact(artifact_id),
    PRIMARY KEY (batch_id, artifact_id)
);

CREATE TABLE IF NOT EXISTS extraction_checkpoint (
    artifact_id     TEXT PRIMARY KEY REFERENCES artifact(artifact_id),
    batch_id        TEXT NOT NULL,
    extractor_ver   TEXT NOT NULL,
    extracted_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifact_chunk (
    chunk_id        TEXT PRIMARY KEY,
    artifact_id     TEXT NOT NULL REFERENCES artifact(artifact_id),
    chunk_index     INTEGER NOT NULL,
    scope           TEXT NOT NULL,
    project_id      TEXT,
    visibility      TEXT NOT NULL,
    env             TEXT NOT NULL DEFAULT 'default',
    status          TEXT NOT NULL DEFAULT 'active',
    valid_from      TEXT NOT NULL DEFAULT '-infinity',
    valid_until     TEXT,
    chunk_text      TEXT NOT NULL,
    char_start      INTEGER NOT NULL DEFAULT 0,
    char_end        INTEGER NOT NULL DEFAULT 0,
    embedding_model TEXT,
    embedding_dims  INTEGER,
    chunk_ver       INTEGER NOT NULL DEFAULT 1,
    embedding_blob  BLOB,
    created_at      TEXT NOT NULL,
    claim_scope     TEXT,
    claim_key       TEXT,
    claim_revision  INTEGER,
    projection_kind TEXT NOT NULL DEFAULT 'source',
    UNIQUE (artifact_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunk_filter ON artifact_chunk (scope, visibility, status, project_id);

CREATE VIRTUAL TABLE IF NOT EXISTS artifact_chunk_fts USING fts5(
    chunk_id UNINDEXED,
    tokens
);

CREATE TABLE IF NOT EXISTS entity (
    entity_id       TEXT PRIMARY KEY,
    scope           TEXT NOT NULL,
    entity_type     TEXT NOT NULL,
    label           TEXT NOT NULL,
    visibility      TEXT NOT NULL DEFAULT 'project',
    owner_node      TEXT NOT NULL DEFAULT 'local',
    metadata_json   TEXT NOT NULL DEFAULT '{}',
    archived_at     TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entity_alias (
    scope           TEXT NOT NULL,
    alias           TEXT NOT NULL,
    lookup_key      TEXT NOT NULL,
    entity_id       TEXT NOT NULL REFERENCES entity(entity_id),
    is_unique       INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (scope, lookup_key, entity_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_alias_unique ON entity_alias (scope, lookup_key) WHERE is_unique = 1;

CREATE TABLE IF NOT EXISTS relation (
    relation_id       TEXT PRIMARY KEY,
    scope             TEXT NOT NULL,
    visibility        TEXT NOT NULL DEFAULT 'project',
    src_entity_id     TEXT NOT NULL REFERENCES entity(entity_id),
    rel_type          TEXT NOT NULL,
    dst_entity_id     TEXT NOT NULL REFERENCES entity(entity_id),
    env               TEXT NOT NULL DEFAULT 'prod',
    status            TEXT NOT NULL DEFAULT 'active',
    valid_from        TEXT NOT NULL DEFAULT '-infinity',
    valid_until       TEXT,
    known_from        TEXT NOT NULL,
    known_until       TEXT,
    evidence_chunk_id TEXT REFERENCES artifact_chunk(chunk_id),
    evidence_note     TEXT NOT NULL DEFAULT '',
    batch_id          TEXT REFERENCES ingest_batch(batch_id),
    metadata_json     TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_rel_src ON relation (src_entity_id, rel_type, status);
CREATE INDEX IF NOT EXISTS idx_rel_dst ON relation (dst_entity_id, rel_type, status);

CREATE TABLE IF NOT EXISTS claim (
    scope            TEXT NOT NULL,
    claim_key        TEXT NOT NULL,
    current_revision INTEGER NOT NULL,
    PRIMARY KEY (scope, claim_key)
);

CREATE TABLE IF NOT EXISTS claim_revision (
    scope             TEXT NOT NULL,
    claim_key         TEXT NOT NULL,
    revision          INTEGER NOT NULL,
    supersedes        INTEGER,
    tier              TEXT NOT NULL,
    status            TEXT NOT NULL,
    visibility        TEXT NOT NULL DEFAULT 'project',
    project_id        TEXT,
    subject_entity_id TEXT REFERENCES entity(entity_id),
    predicate         TEXT NOT NULL,
    object_value      TEXT,
    env               TEXT NOT NULL DEFAULT 'default',
    body              TEXT,
    source_ref        TEXT NOT NULL,
    origin_speaker    TEXT NOT NULL DEFAULT 'user',
    extractor_ver     TEXT NOT NULL DEFAULT 'manual',
    valid_from        TEXT NOT NULL DEFAULT '-infinity',
    valid_until       TEXT,
    known_from        TEXT NOT NULL,
    known_until       TEXT,
    observed_on       TEXT,
    batch_id          TEXT REFERENCES ingest_batch(batch_id),
    local_material_rev INTEGER,
    creator_grant_id  TEXT,
    actor_principal   TEXT,
    operation_id      TEXT,
    PRIMARY KEY (scope, claim_key, revision),
    FOREIGN KEY (scope, claim_key) REFERENCES claim(scope, claim_key)
);

CREATE TABLE IF NOT EXISTS claim_evidence (
    scope            TEXT NOT NULL,
    claim_key        TEXT NOT NULL,
    revision         INTEGER NOT NULL,
    artifact_id      TEXT NOT NULL REFERENCES artifact(artifact_id),
    root_artifact_id TEXT NOT NULL REFERENCES artifact(artifact_id),
    chunk_id         TEXT REFERENCES artifact_chunk(chunk_id),
    verbatim_quote   TEXT NOT NULL,
    batch_id         TEXT REFERENCES ingest_batch(batch_id),
    evidence_kind    TEXT NOT NULL DEFAULT 'source_document',
    PRIMARY KEY (scope, claim_key, revision, artifact_id, verbatim_quote),
    FOREIGN KEY (scope, claim_key, revision) REFERENCES claim_revision(scope, claim_key, revision)
);

CREATE TABLE IF NOT EXISTS task (
    scope            TEXT NOT NULL,
    task_key         TEXT NOT NULL,
    project_id       TEXT,
    goal             TEXT NOT NULL,
    constraints_json TEXT NOT NULL DEFAULT '{}',
    state            TEXT NOT NULL DEFAULT 'queued',
    attempt          INTEGER NOT NULL DEFAULT 0,
    lease_owner      TEXT,
    lease_until      TEXT,
    available_at     TEXT NOT NULL DEFAULT '-infinity',
    external_refs    TEXT NOT NULL DEFAULT '[]',
    result_json      TEXT,
    created_at       TEXT NOT NULL,
    finished_at      TEXT,
    PRIMARY KEY (scope, task_key)
);

-- ============================================================================
-- Phase 3 M1 Governance, Sync, Idempotency & Outbox Tables (SQLite mirror)
-- ============================================================================
CREATE TABLE IF NOT EXISTS idempotency_record (
    principal        TEXT NOT NULL,
    grant_id         TEXT NOT NULL DEFAULT '',
    operation        TEXT NOT NULL,
    idempotency_key  TEXT NOT NULL,
    request_hash     TEXT NOT NULL,
    receipt_json     TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    PRIMARY KEY (principal, grant_id, operation, idempotency_key)
);

CREATE TABLE IF NOT EXISTS change_seq_head (
    id               INTEGER PRIMARY KEY CHECK (id = 1),
    last_seq         INTEGER NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO change_seq_head (id, last_seq) VALUES (1, 0);

CREATE TABLE IF NOT EXISTS change_log (
    seq              INTEGER PRIMARY KEY,
    tx_group         TEXT NOT NULL,
    object_type      TEXT NOT NULL,
    object_id        TEXT NOT NULL,
    revision         INTEGER,
    operation        TEXT NOT NULL,
    scope            TEXT NOT NULL,
    project_id       TEXT,
    visibility       TEXT NOT NULL,
    is_deletion      INTEGER NOT NULL DEFAULT 0,
    payload_json     TEXT NOT NULL DEFAULT '{}',
    occurred_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS embed_outbox (
    outbox_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id         TEXT NOT NULL REFERENCES artifact_chunk(chunk_id),
    claim_scope      TEXT,
    claim_key        TEXT,
    claim_revision   INTEGER,
    embedding_model  TEXT NOT NULL,
    input_sha256     TEXT NOT NULL,
    visibility       TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'pending',
    attempts         INTEGER NOT NULL DEFAULT 0,
    last_error       TEXT,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_embed_outbox_status ON embed_outbox (status, outbox_id);

CREATE TABLE IF NOT EXISTS audit_event (
    audit_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts               TEXT NOT NULL,
    principal        TEXT NOT NULL,
    client_id        TEXT,
    grant_id         TEXT,
    channel          TEXT NOT NULL,
    action           TEXT NOT NULL,
    object_id        TEXT,
    decision         TEXT NOT NULL,
    revision         INTEGER,
    error_code       TEXT
);

CREATE TABLE IF NOT EXISTS deletion_job (
    deletion_id      TEXT PRIMARY KEY,
    object_type      TEXT NOT NULL,
    object_id        TEXT NOT NULL,
    reason           TEXT NOT NULL,
    status           TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_state (
    peer_id          TEXT PRIMARY KEY,
    last_applied_seq INTEGER NOT NULL DEFAULT 0,
    last_pulled_at   TEXT,
    auth_status      TEXT NOT NULL DEFAULT 'ok'
);

CREATE TABLE IF NOT EXISTS local_outbox (
    operation_id     TEXT PRIMARY KEY,
    operation        TEXT NOT NULL,
    scope            TEXT NOT NULL,
    claim_key        TEXT NOT NULL,
    base_revision    INTEGER NOT NULL,
    idempotency_key  TEXT NOT NULL,
    payload_json     TEXT NOT NULL,
    state            TEXT NOT NULL DEFAULT 'pending',
    remote_conflict_json TEXT,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _ts_in_range(point: str, start: str, end: str | None) -> bool:
    if start != "-infinity" and point < start:
        return False
    if end is not None and point >= end:
        return False
    return True


def _sql_caller_clause(caller: Caller, alias: str, params: list) -> str:
    """Build SQL-first scope + visibility + project pre-filter BEFORE any LIMIT."""
    vis = caller.allowed_visibilities()
    scopes = tuple(sorted(caller.read_scopes))
    if not vis or not scopes:
        return "1 = 0"
    vis_ph = ",".join("?" for _ in vis)
    sc_ph = ",".join("?" for _ in scopes)
    parts = [f"{alias}.scope IN ({sc_ph})", f"{alias}.visibility IN ({vis_ph})"]
    params.extend(scopes)
    params.extend(vis)
    if caller.allowed_projects is not None:
        projs = tuple(sorted(caller.allowed_projects))
        if not projs:
            if caller.allow_unassigned:
                parts.append(f"{alias}.project_id IS NULL")
            else:
                return "1 = 0"
        else:
            p_ph = ",".join("?" for _ in projs)
            if caller.allow_unassigned:
                parts.append(f"({alias}.project_id IN ({p_ph}) OR {alias}.project_id IS NULL)")
            else:
                parts.append(f"{alias}.project_id IN ({p_ph})")
            params.extend(projs)
    return " AND ".join(parts)


class SQLiteStore:
    """Thread-safe local SQLite store implementing the hardened PKB Core v2.0 Phase 3 contract."""

    def __init__(self, db_path: str | Path = ":memory:", *, read_only: bool = False):
        self.db_path = str(db_path)
        self.read_only = bool(read_only)
        self._is_memory = self.db_path == ":memory:"
        self._lock = threading.RLock()
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self._mem_conn: sqlite3.Connection | None = None

        if not self._is_memory and not self.read_only:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        init_conn = self._get_conn()
        if not self.read_only:
            with self._lock:
                init_conn.executescript(SQLITE_DDL)
                self._migrate_existing(init_conn)
                init_conn.execute("PRAGMA foreign_keys = ON")

    def _open_connection(self) -> sqlite3.Connection:
        if self._is_memory:
            c = sqlite3.connect(":memory:", check_same_thread=False, timeout=30.0, isolation_level=None)
        elif self.read_only:
            uri = Path(self.db_path).resolve().as_uri() + "?mode=ro"
            c = sqlite3.connect(uri, uri=True, check_same_thread=False, timeout=2.0, isolation_level=None)
        else:
            c = sqlite3.connect(self.db_path, check_same_thread=False, timeout=5.0, isolation_level=None)
        c.row_factory = sqlite3.Row
        if self.read_only:
            c.execute("PRAGMA query_only = ON")
            c.execute("PRAGMA busy_timeout = 20")
        else:
            c.execute("PRAGMA foreign_keys = ON")
            c.execute("PRAGMA busy_timeout = 5000")
            if not self._is_memory:
                c.execute("PRAGMA journal_mode = WAL")
        return c

    def _get_conn(self) -> sqlite3.Connection:
        if self._is_memory:
            if self._mem_conn is None:
                self._mem_conn = self._open_connection()
            return self._mem_conn
        c = getattr(self._local, "conn", None)
        if c is None:
            c = self._open_connection()
            self._local.conn = c
            with self._conns_lock:
                self._conns.append(c)
        return c

    @property
    def conn(self) -> sqlite3.Connection:
        return self._get_conn()

    def _migrate_existing(self, conn: sqlite3.Connection) -> None:
        """Idempotently add Phase 3 columns to pre-existing SQLite databases."""
        def _cols(table: str) -> set[str]:
            return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}

        cr_cols = _cols("claim_revision")
        for col, ddl in (
            ("creator_grant_id", "TEXT"),
            ("actor_principal", "TEXT"),
            ("operation_id", "TEXT"),
        ):
            if col not in cr_cols:
                conn.execute(f"ALTER TABLE claim_revision ADD COLUMN {col} {ddl}")

        ce_cols = _cols("claim_evidence")
        if "evidence_kind" not in ce_cols:
            conn.execute("ALTER TABLE claim_evidence ADD COLUMN evidence_kind TEXT NOT NULL DEFAULT 'source_document'")

        ac_cols = _cols("artifact_chunk")
        for col, ddl in (
            ("claim_scope", "TEXT"),
            ("claim_key", "TEXT"),
            ("claim_revision", "INTEGER"),
            ("projection_kind", "TEXT NOT NULL DEFAULT 'source'"),
        ):
            if col not in ac_cols:
                conn.execute(f"ALTER TABLE artifact_chunk ADD COLUMN {col} {ddl}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunk_claim_proj ON artifact_chunk (claim_scope, claim_key, status)"
        )

    @contextmanager
    def _read(self):
        if self._is_memory:
            with self._lock:
                yield self._get_conn()
        else:
            yield self._get_conn()

    @contextmanager
    def _write_tx(self):
        if self.read_only:
            raise PKBError("WRITE_DISABLED", "Store opened in read-only mode")
        with self._lock:
            conn = self._get_conn()
            last_err: Exception | None = None
            for attempt in range(8):
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    break
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if ("locked" in msg or "busy" in msg) and attempt < 7:
                        last_err = exc
                        time.sleep(0.015 * (attempt + 1))
                        continue
                    raise
            else:
                raise last_err  # type: ignore[misc]
            try:
                yield conn
                conn.execute("COMMIT")
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

    def _next_change_seq(self, conn: sqlite3.Connection) -> int:
        conn.execute("UPDATE change_seq_head SET last_seq = last_seq + 1 WHERE id = 1")
        return int(conn.execute("SELECT last_seq FROM change_seq_head WHERE id = 1").fetchone()[0])

    def _append_change(
        self,
        conn: sqlite3.Connection,
        *,
        tx_group: str,
        object_type: str,
        object_id: str,
        revision: int | None,
        operation: str,
        scope: str,
        project_id: str | None,
        visibility: str,
        is_deletion: bool = False,
        payload: dict | None = None,
        occurred_at: str | None = None,
    ) -> int:
        seq = self._next_change_seq(conn)
        conn.execute(
            """INSERT INTO change_log
               (seq, tx_group, object_type, object_id, revision, operation,
                scope, project_id, visibility, is_deletion, payload_json, occurred_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (seq, tx_group, object_type, object_id, revision, operation,
             scope, project_id, visibility, int(is_deletion),
             json.dumps(payload or {}, ensure_ascii=False), occurred_at or _utc_now()),
        )
        return seq

    def _record_audit(
        self,
        conn: sqlite3.Connection,
        caller: Caller,
        action: str,
        object_id: str | None,
        decision: str,
        *,
        revision: int | None = None,
        error_code: str | None = None,
    ) -> None:
        conn.execute(
            """INSERT INTO audit_event
               (ts, principal, client_id, grant_id, channel, action, object_id, decision, revision, error_code)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (_utc_now(), caller.principal, caller.client_id, caller.grant_id,
             caller.channel, action, object_id, decision, revision, error_code),
        )

    def close(self) -> None:
        if self._mem_conn is not None:
            with self._lock:
                try:
                    self._mem_conn.close()
                finally:
                    self._mem_conn = None
        with self._conns_lock:
            for c in self._conns:
                try:
                    c.close()
                except Exception:
                    pass
            self._conns.clear()

    # ------------------------------------------------------------------
    # 1. Sources & Batches
    # ------------------------------------------------------------------
    def register_source(
        self,
        caller: Caller,
        source_id: str,
        kind: str,
        label: str,
        default_scope: str,
        max_visibility: str = "personal",
        allow_cloud_llm: bool = False,
        owner_node: str = "local",
        config: dict | None = None,
    ) -> dict:
        caller.require_write(default_scope, max_visibility)
        source_id = require_nonempty(source_id, "source_id", 128)
        if kind not in VALID_SOURCE_KINDS:
            raise PKBError("INVALID_ARGUMENT", f"Invalid source kind: {kind}")
        now = _utc_now()
        with self._write_tx() as conn:
            conn.execute(
                """INSERT INTO source_registry
                   (source_id, kind, label, owner_node, default_scope, max_visibility,
                    allow_cloud_llm, enabled, config_json, cursor_json, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, '{}', ?, ?)
                   ON CONFLICT(source_id) DO UPDATE SET
                     label=excluded.label, max_visibility=excluded.max_visibility,
                     allow_cloud_llm=excluded.allow_cloud_llm, config_json=excluded.config_json,
                     updated_at=excluded.updated_at""",
                (source_id, kind, require_nonempty(label, "label", 240), owner_node, default_scope,
                 max_visibility, int(allow_cloud_llm), json.dumps(config or {}, ensure_ascii=False), now, now),
            )
        return {"source_id": source_id, "default_scope": default_scope}

    def start_batch(self, caller: Caller, batch_id: str, source_id: str, mode: str = "manual") -> dict:
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT default_scope, max_visibility FROM source_registry WHERE source_id=?",
                (source_id,),
            ).fetchone()
            if not row:
                raise PKBError("NOT_FOUND", f"Unknown source: {source_id}")
            caller.require_write(row["default_scope"], row["max_visibility"])
            now = _utc_now()
            conn.execute(
                """INSERT OR IGNORE INTO ingest_batch (batch_id, source_id, mode, status, started_at)
                   VALUES (?, ?, ?, 'running', ?)""",
                (batch_id, source_id, mode, now),
            )
        return {"batch_id": batch_id, "source_id": source_id, "status": "running"}

    def commit_batch(self, caller: Caller, batch_id: str, coverage_report: dict | None = None) -> dict:
        with self._write_tx() as conn:
            row = conn.execute(
                """SELECT b.batch_id, s.default_scope, s.max_visibility
                   FROM ingest_batch b JOIN source_registry s USING(source_id) WHERE b.batch_id=?""",
                (batch_id,),
            ).fetchone()
            if not row:
                raise PKBError("NOT_FOUND", f"Unknown batch: {batch_id}")
            caller.require_write(row["default_scope"], row["max_visibility"])
            conn.execute(
                "UPDATE ingest_batch SET status='committed', coverage_json=?, finished_at=? WHERE batch_id=?",
                (json.dumps(coverage_report or {}, ensure_ascii=False), _utc_now(), batch_id),
            )
        return {"batch_id": batch_id, "status": "committed"}

    def rollback_batch(self, caller: Caller, batch_id: str) -> dict:
        """Withdraw only contributions exclusive to batch_id; never delete shared artifacts/evidence."""
        with self._write_tx() as conn:
            row = conn.execute(
                """SELECT b.batch_id, b.status, s.default_scope, s.max_visibility
                   FROM ingest_batch b JOIN source_registry s USING(source_id) WHERE b.batch_id=?""",
                (batch_id,),
            ).fetchone()
            if not row:
                raise PKBError("NOT_FOUND", f"Unknown batch: {batch_id}")
            caller.require_write(row["default_scope"], row["max_visibility"])
            if not caller.is_owner_admin():
                # Project-restricted callers may NEVER roll back batches touching unauthorized projects
                members = conn.execute(
                    """SELECT DISTINCT a.scope, a.visibility, a.project_id
                       FROM ingest_batch_member m JOIN artifact a USING(artifact_id)
                       WHERE m.batch_id = ?""",
                    (batch_id,),
                ).fetchall()
                if not members:
                    raise PKBError("FORBIDDEN_SCOPE", "Batch rollback requires owner admin privileges")
                for m in members:
                    caller.require_write(m["scope"], m["visibility"], project_id=m["project_id"])

            if row["status"] == "rolled_back":
                return {
                    "batch_id": batch_id,
                    "status": "rolled_back",
                    "already_rolled_back": True,
                    "exclusive_artifacts_removed": 0,
                    "relations_withdrawn": 0,
                    "claims_withdrawn": 0,
                }

            now = _utc_now()
            exclusive_arts = [
                r["artifact_id"]
                for r in conn.execute(
                    """SELECT m.artifact_id FROM ingest_batch_member m
                       WHERE m.batch_id = ?
                         AND NOT EXISTS (
                           SELECT 1 FROM ingest_batch_member o
                           JOIN ingest_batch b ON b.batch_id = o.batch_id
                           WHERE o.artifact_id = m.artifact_id AND o.batch_id <> ?
                             AND b.status <> 'rolled_back'
                         )""",
                    (batch_id, batch_id),
                ).fetchall()
            ]
            for aid in exclusive_arts:
                conn.execute("UPDATE artifact SET deleted_at=? WHERE artifact_id=?", (now, aid))
                conn.execute("DELETE FROM extraction_checkpoint WHERE artifact_id=?", (aid,))
                chunks = [
                    r["chunk_id"]
                    for r in conn.execute("SELECT chunk_id FROM artifact_chunk WHERE artifact_id=?", (aid,)).fetchall()
                ]
                conn.execute("UPDATE artifact_chunk SET status='deleted', embedding_blob=NULL WHERE artifact_id=?", (aid,))
                for cid in chunks:
                    conn.execute("DELETE FROM artifact_chunk_fts WHERE chunk_id=?", (cid,))
                    conn.execute(
                        "UPDATE embed_outbox SET status='skipped_stale', updated_at=? WHERE chunk_id=? AND status='pending'",
                        (now, cid),
                    )

            rel_cur = conn.execute(
                "UPDATE relation SET status='withdrawn', known_until=? WHERE batch_id=? AND status='active'",
                (now, batch_id),
            )
            affected_claims = conn.execute(
                """SELECT cr.scope, cr.claim_key, cr.revision
                   FROM claim_revision cr JOIN claim c
                     ON (c.scope, c.claim_key, c.current_revision) = (cr.scope, cr.claim_key, cr.revision)
                   WHERE cr.batch_id = ? AND cr.status <> 'withdrawn'""",
                (batch_id,),
            ).fetchall()
            claims_rolled = 0
            for c in affected_claims:
                other_ev = conn.execute(
                    "SELECT 1 FROM claim_evidence WHERE scope=? AND claim_key=? AND revision=? AND (batch_id IS NULL OR batch_id<>?)",
                    (c["scope"], c["claim_key"], c["revision"], batch_id),
                ).fetchone()
                if other_ev:
                    continue
                conn.execute(
                    "UPDATE claim_revision SET status='withdrawn', known_until=? WHERE scope=? AND claim_key=? AND revision=?",
                    (now, c["scope"], c["claim_key"], c["revision"]),
                )
                self._invalidate_claim_projections(conn, c["scope"], c["claim_key"], target_status="withdrawn", now=now)
                claims_rolled += 1

            conn.execute("UPDATE ingest_batch SET status='rolled_back', finished_at=? WHERE batch_id=?", (now, batch_id))
            self._record_audit(conn, caller, "rollback_batch", batch_id, "allow")

        return {
            "batch_id": batch_id,
            "status": "rolled_back",
            "exclusive_artifacts_removed": len(exclusive_arts),
            "relations_withdrawn": rel_cur.rowcount,
            "claims_withdrawn": claims_rolled,
        }

    def list_batches(self, caller: Caller) -> list[dict]:
        with self._read() as conn:
            rows = conn.execute(
                """SELECT b.batch_id, b.source_id, b.mode, b.status, b.started_at, b.finished_at,
                          b.coverage_json, s.default_scope, s.max_visibility
                   FROM ingest_batch b JOIN source_registry s USING(source_id)
                   ORDER BY b.started_at DESC"""
            ).fetchall()
            out = []
            for r in rows:
                if not caller.can_read_scope(r["default_scope"]):
                    continue
                if VISIBILITY_RANK.get(r["max_visibility"], 99) > VISIBILITY_RANK[caller.max_visibility]:
                    continue
                if caller.allowed_projects is not None:
                    members = conn.execute(
                        """SELECT DISTINCT a.scope, a.visibility, a.project_id
                           FROM ingest_batch_member m JOIN artifact a USING(artifact_id)
                           WHERE m.batch_id = ?""",
                        (r["batch_id"],),
                    ).fetchall()
                    if not members:
                        continue
                    if not all(caller.can_read(m["scope"], m["visibility"], m["project_id"]) for m in members):
                        continue
                out.append({
                    "batch_id": r["batch_id"],
                    "source_id": r["source_id"],
                    "mode": r["mode"],
                    "status": r["status"],
                    "started_at": r["started_at"],
                    "finished_at": r["finished_at"],
                    "coverage": json.loads(r["coverage_json"] or "{}"),
                })
            return out

    # ------------------------------------------------------------------
    # 2. Artifacts, Chunks & Deletion Tombstones
    # ------------------------------------------------------------------
    def _invalidate_claim_projections(
        self,
        conn: sqlite3.Connection,
        scope: str,
        claim_key: str,
        *,
        target_status: str,
        now: str,
    ) -> None:
        old_chunks = [
            r["chunk_id"]
            for r in conn.execute(
                """SELECT chunk_id FROM artifact_chunk
                   WHERE claim_scope=? AND claim_key=? AND status='active'""",
                (scope, claim_key),
            ).fetchall()
        ]
        if not old_chunks:
            return
        conn.execute(
            """UPDATE artifact_chunk SET status=?
               WHERE claim_scope=? AND claim_key=? AND status='active'""",
            (target_status, scope, claim_key),
        )
        for cid in old_chunks:
            conn.execute("DELETE FROM artifact_chunk_fts WHERE chunk_id=?", (cid,))
            conn.execute(
                "UPDATE embed_outbox SET status='skipped_stale', updated_at=? WHERE chunk_id=? AND status='pending'",
                (now, cid),
            )

    def ingest_artifact(
        self,
        caller: Caller,
        *,
        source_id: str,
        native_event_id: str,
        body_text: str,
        scope: str,
        visibility: str = "project",
        project_id: str | None = None,
        native_revision: str = "1",
        origin_speaker: str = "document",
        occurred_at: str | None = None,
        raw_ref: str | None = None,
        batch_id: str | None = None,
        env: str = "default",
        status: str = "active",
        valid_from: str | None = None,
        valid_until: str | None = None,
        embedding: list[float] | None = None,
        embedding_model: str | None = None,
        chunk_ver: int = 1,
    ) -> dict:
        caller.require_write(scope, visibility, project_id=project_id)
        body_text = require_nonempty(body_text, "body_text", 200_000)
        artifact_id = "art-" + stable_key(source_id, native_event_id, native_revision)
        chunk_id = "chk-" + stable_key(artifact_id, "0")
        now = _utc_now()
        occ = normalize_iso(occurred_at) if occurred_at else now
        vf = normalize_iso(valid_from, default_neg_inf=True)
        vu = normalize_iso(valid_until)
        digest = sha256_text(body_text)

        with self._write_tx() as conn:
            tomb = conn.execute(
                "SELECT reason FROM deletion_tombstone WHERE source_id=? AND native_event_id=?",
                (source_id, native_event_id),
            ).fetchone()
            if tomb:
                raise PKBError("TOMBSTONED_EVENT", f"Refusing re-import of tombstoned event ({tomb['reason']})")

            # P0-09 privacy closure: NEVER allow re-ingest to silently keep a lower visibility
            # or cross-project overwrite an existing artifact!
            existing_art = conn.execute(
                "SELECT scope, project_id, visibility, deleted_at FROM artifact WHERE artifact_id=?",
                (artifact_id,),
            ).fetchone()
            if existing_art is not None:
                caller.require_write(existing_art["scope"], existing_art["visibility"], project_id=existing_art["project_id"])
                if existing_art["scope"] != scope or existing_art["project_id"] != project_id:
                    raise PKBError("FORBIDDEN_SCOPE", "Cannot overwrite existing artifact across scope/project boundary")
                if VISIBILITY_RANK[visibility] < VISIBILITY_RANK[existing_art["visibility"]]:
                    raise PKBError("FORBIDDEN_VISIBILITY", "Cannot downgrade existing artifact visibility")

            conn.execute(
                """INSERT INTO artifact
                   (artifact_id, source_id, native_event_id, native_revision, scope, project_id,
                    visibility, origin_speaker, occurred_at, recorded_at, content_sha256, raw_ref, body_text)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(artifact_id) DO UPDATE SET
                     visibility=excluded.visibility,
                     body_text=excluded.body_text,
                     content_sha256=excluded.content_sha256,
                     deleted_at=NULL,
                     recorded_at=excluded.recorded_at""",
                (artifact_id, source_id, native_event_id, native_revision, scope, project_id,
                 visibility, origin_speaker, occ, now, digest, raw_ref, body_text),
            )
            if batch_id:
                conn.execute(
                    "INSERT OR IGNORE INTO ingest_batch_member (batch_id, artifact_id) VALUES (?, ?)",
                    (batch_id, artifact_id),
                )
            blob = pack_vector(embedding) if embedding is not None else None
            dims = len(embedding) if embedding is not None else None
            conn.execute(
                """INSERT INTO artifact_chunk
                   (chunk_id, artifact_id, chunk_index, scope, project_id, visibility, env, status,
                    valid_from, valid_until, chunk_text, char_start, char_end,
                    embedding_model, embedding_dims, chunk_ver, embedding_blob, created_at)
                   VALUES (?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(chunk_id) DO UPDATE SET
                     visibility=excluded.visibility,
                     status=excluded.status,
                     chunk_text=excluded.chunk_text,
                     valid_from=excluded.valid_from, valid_until=excluded.valid_until,
                     embedding_model=COALESCE(excluded.embedding_model, artifact_chunk.embedding_model),
                     embedding_dims=COALESCE(excluded.embedding_dims, artifact_chunk.embedding_dims),
                     embedding_blob=COALESCE(excluded.embedding_blob, artifact_chunk.embedding_blob)""",
                (chunk_id, artifact_id, scope, project_id, visibility, env, status,
                 vf, vu, body_text, len(body_text), embedding_model, dims, chunk_ver, blob, now),
            )
            conn.execute("DELETE FROM artifact_chunk_fts WHERE chunk_id=?", (chunk_id,))
            if status == "active":
                conn.execute(
                    "INSERT INTO artifact_chunk_fts (chunk_id, tokens) VALUES (?, ?)",
                    (chunk_id, fts_tokenize(body_text)),
                )
        return {"artifact_id": artifact_id, "chunk_id": chunk_id}

    def is_artifact_extracted(self, artifact_id: str) -> bool:
        with self._read() as conn:
            return conn.execute(
                "SELECT 1 FROM extraction_checkpoint WHERE artifact_id=?",
                (artifact_id,),
            ).fetchone() is not None

    def mark_artifact_extracted(self, artifact_id: str, batch_id: str, extractor_ver: str) -> None:
        with self._write_tx() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO extraction_checkpoint
                   (artifact_id, batch_id, extractor_ver, extracted_at)
                   VALUES (?, ?, ?, ?)""",
                (artifact_id, batch_id, extractor_ver, _utc_now()),
            )

    def delete_artifact(self, caller: Caller, artifact_id: str, reason: str = "user_delete") -> dict:
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT source_id, native_event_id, scope, visibility, project_id FROM artifact WHERE artifact_id=?",
                (artifact_id,),
            ).fetchone()
            if not row:
                raise PKBError("NOT_FOUND", f"Unknown artifact: {artifact_id}")
            caller.require_write(row["scope"], row["visibility"], project_id=row["project_id"])
            now = _utc_now()
            del_id = "del-" + stable_key(artifact_id, now)
            conn.execute(
                """INSERT INTO deletion_job (deletion_id, object_type, object_id, reason, status, created_at, updated_at)
                   VALUES (?, 'artifact', ?, ?, 'blocked', ?, ?)""",
                (del_id, artifact_id, reason, now, now),
            )
            conn.execute(
                "INSERT OR REPLACE INTO deletion_tombstone (source_id, native_event_id, reason, deleted_at) VALUES (?, ?, ?, ?)",
                (row["source_id"], row["native_event_id"], reason, now),
            )
            conn.execute("UPDATE artifact SET deleted_at=? WHERE artifact_id=?", (now, artifact_id))
            chunks = [
                r["chunk_id"]
                for r in conn.execute("SELECT chunk_id FROM artifact_chunk WHERE artifact_id=?", (artifact_id,)).fetchall()
            ]
            conn.execute("UPDATE artifact_chunk SET status='deleted', embedding_blob=NULL WHERE artifact_id=?", (artifact_id,))
            for cid in chunks:
                conn.execute("DELETE FROM artifact_chunk_fts WHERE chunk_id=?", (cid,))
                conn.execute(
                    "UPDATE embed_outbox SET status='skipped_stale', updated_at=? WHERE chunk_id=? AND status='pending'",
                    (now, cid),
                )
            claims = conn.execute(
                "SELECT DISTINCT scope, claim_key, revision FROM claim_evidence WHERE root_artifact_id=?",
                (artifact_id,),
            ).fetchall()
            withdrawn_claims = 0
            for c in claims:
                other = conn.execute(
                    """SELECT 1 FROM claim_evidence e JOIN artifact a ON a.artifact_id=e.root_artifact_id
                       WHERE e.scope=? AND e.claim_key=? AND e.revision=?
                         AND e.root_artifact_id<>? AND a.deleted_at IS NULL""",
                    (c["scope"], c["claim_key"], c["revision"], artifact_id),
                ).fetchone()
                if not other:
                    conn.execute(
                        "UPDATE claim_revision SET status='withdrawn', known_until=? WHERE scope=? AND claim_key=? AND revision=?",
                        (now, c["scope"], c["claim_key"], c["revision"]),
                    )
                    self._invalidate_claim_projections(conn, c["scope"], c["claim_key"], target_status="withdrawn", now=now)
                    withdrawn_claims += 1
            conn.execute("UPDATE deletion_job SET status='completed', updated_at=? WHERE deletion_id=?", (now, del_id))
            seq = self._append_change(
                conn,
                tx_group=del_id,
                object_type="artifact",
                object_id=artifact_id,
                revision=None,
                operation="delete",
                scope=row["scope"],
                project_id=row["project_id"],
                visibility=row["visibility"],
                is_deletion=True,
                payload={"source_id": row["source_id"], "native_event_id": row["native_event_id"], "reason": reason},
                occurred_at=now,
            )
            self._record_audit(conn, caller, "delete_artifact", artifact_id, "allow")
        return {
            "artifact_id": artifact_id,
            "deleted": True,
            "deletion_id": del_id,
            "deletion_status": "completed",
            "commit_seq": seq,
            "claims_withdrawn": withdrawn_claims,
        }

    # ------------------------------------------------------------------
    # 3. Entities & Aliases
    # ------------------------------------------------------------------
    def upsert_entity(
        self,
        caller: Caller,
        entity_id: str,
        scope: str,
        entity_type: str,
        label: str,
        visibility: str = "project",
        aliases: list[str] | None = None,
        unique_aliases: bool = True,
        metadata: dict | None = None,
    ) -> dict:
        caller.require_write(scope, visibility)
        entity_id = require_nonempty(entity_id, "entity_id", 128)
        if entity_type not in VALID_ENTITY_TYPES:
            raise PKBError("INVALID_ARGUMENT", f"Invalid entity_type: {entity_type}")
        now = _utc_now()
        with self._write_tx() as conn:
            conn.execute(
                """INSERT INTO entity (entity_id, scope, entity_type, label, visibility, metadata_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(entity_id) DO UPDATE SET
                     label=excluded.label, entity_type=excluded.entity_type,
                     visibility=excluded.visibility, metadata_json=excluded.metadata_json""",
                (entity_id, scope, entity_type, require_nonempty(label, "label", 200),
                 visibility, json.dumps(metadata or {}, ensure_ascii=False), now),
            )
            all_aliases = [entity_id, label, *(aliases or [])]
            for a in dict.fromkeys(x.strip() for x in all_aliases if x and x.strip()):
                lk = a.casefold()
                if unique_aliases:
                    conflict = conn.execute(
                        "SELECT entity_id FROM entity_alias WHERE scope=? AND lookup_key=? AND is_unique=1",
                        (scope, lk),
                    ).fetchone()
                    if conflict and conflict["entity_id"] != entity_id:
                        raise PKBError("NAME_CONFLICT", f"Unique alias '{a}' already belongs to '{conflict['entity_id']}'")
                conn.execute(
                    """INSERT OR IGNORE INTO entity_alias (scope, alias, lookup_key, entity_id, is_unique)
                       VALUES (?, ?, ?, ?, ?)""",
                    (scope, a, lk, entity_id, int(unique_aliases)),
                )
        return {"entity_id": entity_id, "scope": scope, "entity_type": entity_type, "label": label}

    def _visible_entity_ids_for_caller(self, conn: sqlite3.Connection, caller: Caller) -> set[str]:
        """P0-03: Compute exact set of non-archived entity IDs visible to caller under scope, visibility, and project bounds."""
        allowed_scopes = sorted(caller.read_scopes)
        allowed_vis = list(caller.allowed_visibilities())
        if not allowed_scopes or not allowed_vis:
            return set()
        sc_ph = ",".join("?" for _ in allowed_scopes)
        vis_ph = ",".join("?" for _ in allowed_vis)

        # Base set of entities whose own scope & visibility are readable by caller
        readable_entities = {
            r[0]
            for r in conn.execute(
                f"SELECT entity_id FROM entity WHERE archived_at IS NULL AND scope IN ({sc_ph}) AND visibility IN ({vis_ph})",
                [*allowed_scopes, *allowed_vis],
            ).fetchall()
        }
        if caller.allowed_projects is None:
            return readable_entities

        now = _utc_now()
        # Start with caller's explicitly authorized project IDs (only if readable in entity table or exact project ID)
        candidates: set[str] = {p for p in caller.allowed_projects if p in readable_entities}
        # 1. Active claims authorized for caller -> subject_entity_id
        c_params: list = []
        c_auth = _sql_caller_clause(caller, "cr", c_params)
        for r in conn.execute(
            f"""SELECT DISTINCT cr.subject_entity_id FROM claim c
                JOIN claim_revision cr ON (cr.scope, cr.claim_key, cr.revision) = (c.scope, c.claim_key, c.current_revision)
                WHERE cr.subject_entity_id IS NOT NULL AND cr.status='active' AND ({c_auth})""",
            c_params,
        ).fetchall():
            if r[0] in readable_entities:
                candidates.add(r[0])
        # 2. Active, currently-valid relations whose OWN scope/visibility AND evidence chunk AND both endpoints are authorized!
        k_params: list = [*allowed_scopes, *allowed_vis, now, now]
        k_auth = _sql_caller_clause(caller, "chk", k_params)
        for r in conn.execute(
            f"""SELECT DISTINCT rel.src_entity_id, rel.dst_entity_id FROM relation rel
                JOIN artifact_chunk chk ON chk.chunk_id = rel.evidence_chunk_id
                JOIN artifact a ON a.artifact_id = chk.artifact_id
                WHERE rel.status='active'
                  AND rel.scope IN ({sc_ph})
                  AND rel.visibility IN ({vis_ph})
                  AND rel.valid_from <= ?
                  AND (rel.valid_until IS NULL OR rel.valid_until > ?)
                  AND a.deleted_at IS NULL
                  AND chk.status='active'
                  AND ({k_auth})""",
            k_params,
        ).fetchall():
            if r[0] in readable_entities and r[1] in readable_entities:
                candidates.add(r[0])
                candidates.add(r[1])
        return candidates

    def visible_entity_ids(self, caller: Caller) -> set[str]:
        """Public helper returning the exact set of entity IDs visible to caller."""
        with self._read() as conn:
            return self._visible_entity_ids_for_caller(conn, caller)

    def resolve_entities(self, caller: Caller, name_or_query: str, *, exact_only: bool = False) -> list[dict]:
        """Resolve entities visible to caller by exact alias or substring match (project-isolated)."""
        q = name_or_query.strip().casefold()
        if not q:
            return []
        allowed_vis = caller.allowed_visibilities()
        vis_ph = ",".join("?" for _ in allowed_vis)
        with self._read() as conn:
            visible_eids = (
                self._visible_entity_ids_for_caller(conn, caller)
                if caller.allowed_projects is not None
                else None
            )
            rows = conn.execute(
                f"""SELECT e.entity_id, e.scope, e.entity_type, e.label, e.visibility, a.alias, a.lookup_key
                    FROM entity_alias a JOIN entity e USING(entity_id)
                    WHERE e.archived_at IS NULL AND e.visibility IN ({vis_ph})""",
                allowed_vis,
            ).fetchall()
        matched: dict[str, dict] = {}
        for r in rows:
            if not caller.can_read_scope(r["scope"]):
                continue
            if visible_eids is not None and r["entity_id"] not in visible_eids:
                continue
            lk = r["lookup_key"]
            hit = (lk == q) if exact_only else (lk == q or (len(lk) >= 2 and lk in q))
            if hit:
                ent = matched.setdefault(r["entity_id"], {
                    "entity_id": r["entity_id"],
                    "scope": r["scope"],
                    "entity_type": r["entity_type"],
                    "label": r["label"],
                    "visibility": r["visibility"],
                    "matched_aliases": [],
                })
                if r["alias"] not in ent["matched_aliases"]:
                    ent["matched_aliases"].append(r["alias"])
        return list(matched.values())

    def get_entity_aliases(self, caller: Caller, entity_id: str) -> list[str]:
        with self._read() as conn:
            row = conn.execute("SELECT scope, visibility FROM entity WHERE entity_id=? AND archived_at IS NULL", (entity_id,)).fetchone()
            if not row or not caller.can_read_scope(row["scope"]) or VISIBILITY_RANK.get(row["visibility"], 99) > VISIBILITY_RANK[caller.max_visibility]:
                return []
            if caller.allowed_projects is not None and entity_id not in self._visible_entity_ids_for_caller(conn, caller):
                return []
            return [r["alias"] for r in conn.execute("SELECT alias FROM entity_alias WHERE entity_id=?", (entity_id,)).fetchall()]

    # ------------------------------------------------------------------
    # 4. Typed Relations
    # ------------------------------------------------------------------
    def upsert_relation(
        self,
        caller: Caller,
        *,
        scope: str,
        src_entity_id: str,
        rel_type: str,
        dst_entity_id: str,
        env: str = "prod",
        visibility: str = "project",
        status: str = "active",
        evidence_chunk_id: str | None = None,
        evidence_note: str = "",
        valid_from: str | None = None,
        valid_until: str | None = None,
        batch_id: str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        caller.require_write(scope, visibility)
        if rel_type not in VALID_REL_TYPES:
            raise PKBError("INVALID_ARGUMENT", f"Invalid rel_type: {rel_type}")
        relation_id = "rel-" + stable_key(scope, src_entity_id, rel_type, dst_entity_id, env)
        now = _utc_now()
        vf = normalize_iso(valid_from, default_neg_inf=True)
        vu = normalize_iso(valid_until)
        with self._write_tx() as conn:
            conn.execute(
                """INSERT INTO relation
                   (relation_id, scope, visibility, src_entity_id, rel_type, dst_entity_id, env,
                    status, valid_from, valid_until, known_from, evidence_chunk_id, evidence_note, batch_id, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(relation_id) DO UPDATE SET
                     status=excluded.status, valid_until=excluded.valid_until,
                     evidence_chunk_id=COALESCE(excluded.evidence_chunk_id, relation.evidence_chunk_id),
                     evidence_note=CASE WHEN excluded.evidence_note<>'' THEN excluded.evidence_note ELSE relation.evidence_note END""",
                (relation_id, scope, visibility, src_entity_id, rel_type, dst_entity_id, env,
                 status, vf, vu, now, evidence_chunk_id, evidence_note, batch_id,
                 json.dumps(metadata or {}, ensure_ascii=False)),
            )
        return {"relation_id": relation_id, "src": src_entity_id, "rel_type": rel_type, "dst": dst_entity_id}

    def get_relations(
        self,
        caller: Caller,
        entity_id: str,
        *,
        direction: str = "both",
        status: str = "active",
        valid_at: str | None = None,
    ) -> list[dict]:
        """Return typed edges visible to caller; endpoints, edge AND evidence chunk are visibility/project checked."""
        if direction not in ("in", "out", "both"):
            raise PKBError("INVALID_ARGUMENT", f"Invalid direction: {direction}")
        vat = normalize_iso(valid_at) if valid_at else _utc_now()
        clauses = []
        params: list = []
        if direction in ("out", "both"):
            clauses.append("r.src_entity_id = ?")
            params.append(entity_id)
        if direction in ("in", "both"):
            clauses.append("r.dst_entity_id = ?")
            params.append(entity_id)
        where_dir = "(" + " OR ".join(clauses) + ")"
        with self._read() as conn:
            rows = conn.execute(
                f"""SELECT r.*, se.scope AS src_scope, se.visibility AS src_vis, se.label AS src_label,
                           de.scope AS dst_scope, de.visibility AS dst_vis, de.label AS dst_label,
                           ec.scope AS ev_scope, ec.visibility AS ev_vis, ec.project_id AS ev_proj,
                           ec.status AS ev_status, ea.deleted_at AS ev_deleted
                    FROM relation r
                    JOIN entity se ON se.entity_id = r.src_entity_id
                    JOIN entity de ON de.entity_id = r.dst_entity_id
                    LEFT JOIN artifact_chunk ec ON ec.chunk_id = r.evidence_chunk_id
                    LEFT JOIN artifact ea ON ea.artifact_id = ec.artifact_id
                    WHERE {where_dir}
                      AND r.status = ?
                      AND se.archived_at IS NULL
                      AND de.archived_at IS NULL""",
                (*params, status),
            ).fetchall()
        out = []
        for r in rows:
            if not (
                caller.can_read_scope(r["scope"])
                and VISIBILITY_RANK.get(r["visibility"], 99) <= VISIBILITY_RANK[caller.max_visibility]
                and caller.can_read_scope(r["src_scope"])
                and VISIBILITY_RANK.get(r["src_vis"], 99) <= VISIBILITY_RANK[caller.max_visibility]
                and caller.can_read_scope(r["dst_scope"])
                and VISIBILITY_RANK.get(r["dst_vis"], 99) <= VISIBILITY_RANK[caller.max_visibility]
            ):
                continue
            # If the edge points to an evidence chunk, caller MUST be authorized to read that ACTIVE, non-deleted chunk/project!
            if r["evidence_chunk_id"] is not None:
                if r["ev_deleted"] is not None or r["ev_scope"] is None or r["ev_status"] != "active":
                    continue
                if not caller.can_read(r["ev_scope"], r["ev_vis"], r["ev_proj"]):
                    continue
            elif caller.allowed_projects is not None and not caller.allow_unassigned:
                # Unbound edge without evidence chunk hidden from project-restricted callers
                continue
            if not _ts_in_range(vat, r["valid_from"], r["valid_until"]):
                continue
            out.append({
                "relation_id": r["relation_id"],
                "scope": r["scope"],
                "src_entity_id": r["src_entity_id"],
                "src_label": r["src_label"],
                "rel_type": r["rel_type"],
                "dst_entity_id": r["dst_entity_id"],
                "dst_label": r["dst_label"],
                "env": r["env"],
                "status": r["status"],
                "evidence_chunk_id": r["evidence_chunk_id"],
                "evidence_note": r["evidence_note"],
            })
        return out

    # ------------------------------------------------------------------
    # 5. Bi-Temporal Claims & Provenance (Single-TX Atomic + Outbox)
    # ------------------------------------------------------------------
    def write_claim_revision(
        self,
        caller: Caller,
        *,
        scope: str,
        claim_key: str,
        expected_revision: int,
        tier: str,
        status: str,
        predicate: str,
        body: str | None,
        source_ref: str,
        visibility: str = "project",
        project_id: str | None = None,
        subject_entity_id: str | None = None,
        object_value: str | None = None,
        env: str = "default",
        origin_speaker: str = "user",
        extractor_ver: str = "manual",
        valid_from: str | None = None,
        valid_until: str | None = None,
        observed_on: str | None = None,
        batch_id: str | None = None,
        local_material_rev: int | None = None,
        evidences: list[dict] | None = None,
        idempotency_key: str | None = None,
        operation_id: str | None = None,
        index_projection: bool = False,
        embedding: list[float] | None = None,
        embedding_model: str | None = None,
        enqueue_embed_model: str | None = None,
        evidence_kind: str | None = None,
    ) -> dict:
        caller.require_write(scope, visibility, project_id=project_id)
        claim_key = require_nonempty(claim_key, "claim_key", 200)
        predicate = require_nonempty(predicate, "predicate", 120)
        source_ref = require_nonempty(source_ref, "source_ref", 400)
        if tier not in VALID_CLAIM_TIERS or status not in VALID_CLAIM_STATUSES:
            raise PKBError("INVALID_ARGUMENT", "Invalid claim tier or status")
        if status == "withdrawn":
            body = None
            object_value = None
        else:
            body = require_nonempty(body or "", "body", 20_000)
        if type(expected_revision) is not int or expected_revision < 0:
            raise PKBError("INVALID_ARGUMENT", "expected_revision must be >= 0")

        vf = normalize_iso(valid_from, default_neg_inf=True)
        vu = normalize_iso(valid_until)
        if vu is not None and vf != "-infinity" and vu <= vf:
            raise PKBError("INVALID_ARGUMENT", "valid_until must be > valid_from")

        ev_kind_default = evidence_kind or ("user_assertion" if origin_speaker == "user" else "agent_inference")
        if ev_kind_default not in VALID_EVIDENCE_KINDS:
            raise PKBError("INVALID_ARGUMENT", f"Invalid evidence_kind: {ev_kind_default}")

        req_hash = canonical_request_hash({
            "scope": scope, "claim_key": claim_key, "expected_revision": expected_revision,
            "tier": tier, "status": status, "visibility": visibility, "project_id": project_id,
            "subject_entity_id": subject_entity_id, "predicate": predicate, "object_value": object_value,
            "env": env, "body": body, "source_ref": source_ref, "valid_from": vf, "valid_until": vu,
            "observed_on": observed_on,
        })

        with self._write_tx() as conn:
            # 1. Explicit idempotency key lookup
            if idempotency_key:
                ik = require_nonempty(idempotency_key, "idempotency_key", 160)
                idem = conn.execute(
                    """SELECT request_hash, receipt_json FROM idempotency_record
                       WHERE principal=? AND grant_id=? AND operation='write_claim' AND idempotency_key=?""",
                    (caller.principal, caller.grant_id or "", ik),
                ).fetchone()
                if idem:
                    if idem["request_hash"] != req_hash:
                        raise PKBError("IDEMPOTENCY_CONFLICT", "Idempotency key reused with different parameters")
                    rec = json.loads(idem["receipt_json"])
                    rec["replayed"] = True
                    return rec

            # 2. Validate supplied evidence artifacts + strict visibility inheritance
            for ev in evidences or []:
                quote = require_nonempty(ev["verbatim_quote"], "verbatim_quote", 1000)
                art = conn.execute(
                    "SELECT body_text, deleted_at, scope, visibility, project_id FROM artifact WHERE artifact_id=?",
                    (ev["artifact_id"],),
                ).fetchone()
                if not art or art["deleted_at"] is not None:
                    raise PKBError("NOT_FOUND", f"Evidence artifact not found: {ev['artifact_id']}")
                if not caller.can_read(art["scope"], art["visibility"], art["project_id"]):
                    raise PKBError("FORBIDDEN_VISIBILITY", "Caller cannot reference unauthorized evidence artifact")
                if VISIBILITY_RANK[art["visibility"]] > VISIBILITY_RANK[visibility]:
                    raise PKBError(
                        "FORBIDDEN_VISIBILITY",
                        f"Cannot attach {art['visibility']} evidence to a {visibility} claim",
                    )
                if quote not in art["body_text"]:
                    raise PKBError("INVALID_ARGUMENT", "verbatim_quote is not an exact substring of artifact body_text")

            now = _utc_now()
            cur_row = conn.execute(
                "SELECT current_revision FROM claim WHERE scope=? AND claim_key=?",
                (scope, claim_key),
            ).fetchone()

            if cur_row is None:
                if expected_revision != 0:
                    raise PKBError("NOT_FOUND", f"Claim not found: {claim_key}")
                revision = 1
                conn.execute(
                    "INSERT INTO claim (scope, claim_key, current_revision) VALUES (?, ?, 1)",
                    (scope, claim_key),
                )
            else:
                current = cur_row["current_revision"]
                # Verify caller has write access to the EXISTING claim before modifying/replaying!
                existing_head = conn.execute(
                    "SELECT visibility, project_id FROM claim_revision WHERE scope=? AND claim_key=? AND revision=?",
                    (scope, claim_key, current),
                ).fetchone()
                if existing_head:
                    caller.require_write(scope, existing_head["visibility"], project_id=existing_head["project_id"])

                if current != expected_revision:
                    sup = None if expected_revision == 0 else expected_revision
                    dup = conn.execute(
                        """SELECT revision FROM claim_revision
                           WHERE scope=? AND claim_key=? AND supersedes IS ?
                             AND tier=? AND status=? AND visibility=? AND project_id IS ?
                             AND subject_entity_id IS ? AND predicate=?
                             AND object_value IS ? AND env=? AND body IS ? AND source_ref=?
                             AND valid_from=? AND valid_until IS ? AND observed_on IS ?""",
                        (scope, claim_key, sup, tier, status, visibility, project_id,
                         subject_entity_id, predicate, object_value, env, body, source_ref, vf, vu, observed_on),
                    ).fetchone()
                    if dup:
                        return {"claim_key": claim_key, "revision": dup["revision"], "replayed": True}
                    raise PKBError(
                        "REVISION_CONFLICT",
                        f"Claim '{claim_key}' is at revision {current}, expected {expected_revision}",
                        details={"expected_revision": expected_revision, "current_revision": current},
                    )

                revision = expected_revision + 1
                conn.execute(
                    """UPDATE claim_revision SET known_until=?
                       WHERE scope=? AND claim_key=? AND revision=? AND known_until IS NULL""",
                    (now, scope, claim_key, expected_revision),
                )
                conn.execute(
                    "UPDATE claim SET current_revision=? WHERE scope=? AND claim_key=?",
                    (revision, scope, claim_key),
                )

            # 3. Insert new revision
            op_id = operation_id or ("op-" + stable_key(scope, claim_key, str(revision), now))
            conn.execute(
                """INSERT INTO claim_revision
                   (scope, claim_key, revision, supersedes, tier, status, visibility, project_id,
                    subject_entity_id, predicate, object_value, env, body, source_ref, origin_speaker,
                    extractor_ver, valid_from, valid_until, known_from, observed_on, batch_id,
                    local_material_rev, creator_grant_id, actor_principal, operation_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (scope, claim_key, revision, None if expected_revision == 0 else expected_revision,
                 tier, status, visibility, project_id, subject_entity_id, predicate, object_value, env,
                 body, source_ref, origin_speaker, extractor_ver, vf, vu, now, observed_on, batch_id,
                 local_material_rev, caller.grant_id, caller.principal, op_id),
            )

            # 4. ALWAYS invalidate previous active claim projections in the SAME transaction!
            proj_invalid_status = "withdrawn" if status == "withdrawn" else "obsolete"
            self._invalidate_claim_projections(conn, scope, claim_key, target_status=proj_invalid_status, now=now)

            # 5. Bind supplied external evidences
            for ev in evidences or []:
                ek = ev.get("evidence_kind", "source_document")
                if ek not in VALID_EVIDENCE_KINDS:
                    raise PKBError("INVALID_ARGUMENT", f"Invalid evidence_kind: {ek}")
                conn.execute(
                    """INSERT OR IGNORE INTO claim_evidence
                       (scope, claim_key, revision, artifact_id, root_artifact_id, chunk_id, verbatim_quote, batch_id, evidence_kind)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (scope, claim_key, revision, ev["artifact_id"],
                     ev.get("root_artifact_id", ev["artifact_id"]),
                     ev.get("chunk_id"), ev["verbatim_quote"], batch_id, ek),
                )

            # 6. Atomic projection + manual evidence binding + embed_outbox inside SAME transaction
            index_status = "withdrawn" if status == "withdrawn" else "none"
            embed_status = "none"
            if index_projection and body and status == "active":
                conn.execute(
                    """INSERT OR IGNORE INTO source_registry
                       (source_id, kind, label, owner_node, default_scope, max_visibility,
                        allow_cloud_llm, enabled, config_json, cursor_json, created_at, updated_at)
                       VALUES ('manual-claims', 'manual', 'Manual Claims', 'local', ?, 'personal', 0, 1, '{}', '{}', ?, ?)""",
                    (scope, now, now),
                )
                art_id = "art-" + stable_key("manual-claims", f"{scope}:{claim_key}", str(revision))
                chk_id = "chk-" + stable_key(art_id, "0")
                digest = sha256_text(body)
                conn.execute(
                    """INSERT INTO artifact
                       (artifact_id, source_id, native_event_id, native_revision, scope, project_id,
                        visibility, origin_speaker, occurred_at, recorded_at, content_sha256, raw_ref, body_text)
                       VALUES (?, 'manual-claims', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(artifact_id) DO UPDATE SET
                         body_text=excluded.body_text, content_sha256=excluded.content_sha256, recorded_at=excluded.recorded_at""",
                    (art_id, f"{scope}:{claim_key}", str(revision), scope, project_id,
                     visibility, origin_speaker, now, now, digest, source_ref, body),
                )
                blob = pack_vector(embedding) if embedding is not None else None
                dims = len(embedding) if embedding is not None else None
                conn.execute(
                    """INSERT INTO artifact_chunk
                       (chunk_id, artifact_id, chunk_index, scope, project_id, visibility, env, status,
                        valid_from, valid_until, chunk_text, char_start, char_end,
                        embedding_model, embedding_dims, chunk_ver, embedding_blob, created_at,
                        claim_scope, claim_key, claim_revision, projection_kind)
                       VALUES (?, ?, 0, ?, ?, ?, ?, 'active', ?, ?, ?, 0, ?, ?, ?, 1, ?, ?, ?, ?, ?, 'claim_projection')
                       ON CONFLICT(chunk_id) DO UPDATE SET
                         status='active', chunk_text=excluded.chunk_text,
                         valid_from=excluded.valid_from, valid_until=excluded.valid_until,
                         embedding_model=COALESCE(excluded.embedding_model, artifact_chunk.embedding_model),
                         embedding_dims=COALESCE(excluded.embedding_dims, artifact_chunk.embedding_dims),
                         embedding_blob=COALESCE(excluded.embedding_blob, artifact_chunk.embedding_blob),
                         claim_scope=excluded.claim_scope, claim_key=excluded.claim_key,
                         claim_revision=excluded.claim_revision, projection_kind='claim_projection'""",
                    (chk_id, art_id, scope, project_id, visibility, env,
                     vf, vu, body, len(body), embedding_model, dims, blob, now,
                     scope, claim_key, revision),
                )
                conn.execute("DELETE FROM artifact_chunk_fts WHERE chunk_id=?", (chk_id,))
                conn.execute("INSERT INTO artifact_chunk_fts (chunk_id, tokens) VALUES (?, ?)", (chk_id, fts_tokenize(body)))
                index_status = "vector_ready" if embedding is not None else "lexical_ready"

                # Auto-bind manual artifact as verbatim evidence if no external evidence was supplied
                if not evidences:
                    quote = body[:1000]
                    conn.execute(
                        """INSERT OR IGNORE INTO claim_evidence
                           (scope, claim_key, revision, artifact_id, root_artifact_id, chunk_id, verbatim_quote, batch_id, evidence_kind)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (scope, claim_key, revision, art_id, art_id, chk_id, quote, batch_id, ev_kind_default),
                    )

                # Enqueue async vector generation when embedding was deferred/failed & cloud allowed
                if embedding is None and enqueue_embed_model and allow_cloud_processing(visibility):
                    conn.execute(
                        """INSERT INTO embed_outbox
                           (chunk_id, claim_scope, claim_key, claim_revision, embedding_model,
                            input_sha256, visibility, status, attempts, created_at, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)""",
                        (chk_id, scope, claim_key, revision, enqueue_embed_model, digest, visibility, now, now),
                    )
                    embed_status = "pending"
                elif embedding is not None:
                    embed_status = "ready"

            # 7. Commit-order change_log + audit + idempotency receipt
            chg_payload: dict = {"tier": tier, "status": status, "predicate": predicate, "source_ref": source_ref}
            if visibility != "local_secret" and status != "withdrawn":
                chg_payload["body"] = body
                chg_payload["object_value"] = object_value
                chg_payload["subject_entity_id"] = subject_entity_id
                chg_payload["observed_on"] = observed_on
                chg_payload["valid_from"] = vf
                chg_payload["valid_until"] = vu
            commit_seq = self._append_change(
                conn,
                tx_group=op_id,
                object_type="claim",
                object_id=f"{scope}:{claim_key}",
                revision=revision,
                operation="withdraw" if status == "withdrawn" else ("create" if revision == 1 else "revise"),
                scope=scope,
                project_id=project_id,
                visibility=visibility,
                is_deletion=(status == "withdrawn"),
                payload=chg_payload,
                occurred_at=now,
            )
            self._record_audit(conn, caller, "write_claim", f"{scope}:{claim_key}", "allow", revision=revision)

            receipt = {
                "status": "committed",
                "claim_key": claim_key,
                "revision": revision,
                "replayed": False,
                "commit_seq": commit_seq,
                "index_status": index_status,
                "embed_status": embed_status,
                "operation_id": op_id,
            }
            if idempotency_key:
                conn.execute(
                    """INSERT OR IGNORE INTO idempotency_record
                       (principal, grant_id, operation, idempotency_key, request_hash, receipt_json, created_at)
                       VALUES (?, ?, 'write_claim', ?, ?, ?, ?)""",
                    (caller.principal, caller.grant_id or "", idempotency_key.strip(), req_hash,
                     json.dumps(receipt, ensure_ascii=False), now),
                )
            return receipt

    def process_embed_outbox(self, embedder, *, limit: int = 20) -> dict:
        """Process pending embed_outbox rows with strict pre-writeback freshness & privacy verification."""
        if embedder is None:
            return {"processed": 0, "embedded": 0, "skipped_stale": 0, "failed": 0}
        with self._read() as conn:
            pending = conn.execute(
                """SELECT o.outbox_id, o.chunk_id, o.claim_scope, o.claim_key, o.claim_revision,
                          o.visibility, c.chunk_text, c.status AS chunk_status, a.deleted_at
                   FROM embed_outbox o
                   JOIN artifact_chunk c ON c.chunk_id = o.chunk_id
                   JOIN artifact a ON a.artifact_id = c.artifact_id
                   WHERE o.status = 'pending'
                   ORDER BY o.outbox_id ASC LIMIT ?""",
                (limit,),
            ).fetchall()

        embedded = 0
        skipped_stale = 0
        failed = 0
        for row in pending:
            oid = row["outbox_id"]
            now = _utc_now()
            # Pre-check privacy & staleness before even calling embedder
            if (
                row["chunk_status"] != "active"
                or row["deleted_at"] is not None
                or (getattr(embedder, "is_remote_cloud", False) and not allow_cloud_processing(row["visibility"]))
            ):
                with self._write_tx() as conn:
                    conn.execute("UPDATE embed_outbox SET status='skipped_stale', updated_at=? WHERE outbox_id=?", (now, oid))
                skipped_stale += 1
                continue

            # If bound to a claim revision, verify it is still the current active revision BEFORE calling embedder
            if row["claim_scope"] and row["claim_key"] and row["claim_revision"] is not None:
                with self._read() as conn:
                    head = conn.execute(
                        """SELECT c.current_revision, cr.status FROM claim c
                           JOIN claim_revision cr
                             ON (cr.scope, cr.claim_key, cr.revision) = (c.scope, c.claim_key, c.current_revision)
                           WHERE c.scope=? AND c.claim_key=?""",
                        (row["claim_scope"], row["claim_key"]),
                    ).fetchone()
                if not head or head["current_revision"] != row["claim_revision"] or head["status"] != "active":
                    with self._write_tx() as conn:
                        conn.execute("UPDATE embed_outbox SET status='skipped_stale', updated_at=? WHERE outbox_id=?", (now, oid))
                    skipped_stale += 1
                    continue

            try:
                vec = embedder.embed([row["chunk_text"]])[0]
            except Exception as exc:
                with self._write_tx() as conn:
                    conn.execute(
                        "UPDATE embed_outbox SET attempts=attempts+1, last_error=?, updated_at=? WHERE outbox_id=?",
                        (type(exc).__name__, now, oid),
                    )
                failed += 1
                continue

            # Re-verify INSIDE the write transaction before writing vector back (prevents slow-worker resurrection!)
            with self._write_tx() as conn:
                chk = conn.execute(
                    """SELECT c.status, c.visibility, a.deleted_at
                       FROM artifact_chunk c JOIN artifact a ON a.artifact_id=c.artifact_id
                       WHERE c.chunk_id=?""",
                    (row["chunk_id"],),
                ).fetchone()
                stale = (not chk) or chk["status"] != "active" or chk["deleted_at"] is not None
                if not stale and row["claim_scope"] and row["claim_key"] and row["claim_revision"] is not None:
                    head = conn.execute(
                        """SELECT c.current_revision, cr.status FROM claim c
                           JOIN claim_revision cr
                             ON (cr.scope, cr.claim_key, cr.revision) = (c.scope, c.claim_key, c.current_revision)
                           WHERE c.scope=? AND c.claim_key=?""",
                        (row["claim_scope"], row["claim_key"]),
                    ).fetchone()
                    if not head or head["current_revision"] != row["claim_revision"] or head["status"] != "active":
                        stale = True
                if stale:
                    conn.execute("UPDATE embed_outbox SET status='skipped_stale', updated_at=? WHERE outbox_id=?", (now, oid))
                    skipped_stale += 1
                else:
                    conn.execute(
                        """UPDATE artifact_chunk
                           SET embedding_model=?, embedding_dims=?, embedding_blob=?
                           WHERE chunk_id=? AND status='active'""",
                        (embedder.model_id, len(vec), pack_vector(vec), row["chunk_id"]),
                    )
                    conn.execute("UPDATE embed_outbox SET status='done', updated_at=? WHERE outbox_id=?", (now, oid))
                    embedded += 1

        return {"processed": len(pending), "embedded": embedded, "skipped_stale": skipped_stale, "failed": failed}

    def list_changes_since(self, caller: Caller, *, after_seq: int = 0, limit: int = 200) -> list[dict]:
        limit = max(1, min(int(limit), 500))
        params: list = [int(after_seq)]
        auth_sql = _sql_caller_clause(caller, "cl", params)
        params.append(limit)
        with self._read() as conn:
            rows = conn.execute(
                f"""SELECT seq, tx_group, object_type, object_id, revision, operation,
                           scope, project_id, visibility, is_deletion, payload_json, occurred_at
                    FROM change_log cl
                    WHERE cl.seq > ? AND ({auth_sql})
                    ORDER BY cl.seq ASC LIMIT ?""",
                params,
            ).fetchall()
        return [
            {
                "seq": r["seq"],
                "tx_group": r["tx_group"],
                "object_type": r["object_type"],
                "object_id": r["object_id"],
                "revision": r["revision"],
                "operation": r["operation"],
                "scope": r["scope"],
                "project_id": r["project_id"],
                "visibility": r["visibility"],
                "is_deletion": bool(r["is_deletion"]),
                "payload": json.loads(r["payload_json"] or "{}"),
                "occurred_at": r["occurred_at"],
            }
            for r in rows
        ]

    def get_claim_at(
        self,
        caller: Caller,
        scope: str,
        claim_key: str,
        *,
        valid_at: str | None = None,
        known_at: str | None = None,
        include_conflicted: bool = False,
    ) -> dict | None:
        caller.require_read(scope)
        vat = normalize_iso(valid_at) if valid_at else _utc_now()
        kat = normalize_iso(known_at) if known_at else _utc_now()
        with self._read() as conn:
            rows = conn.execute(
                """SELECT * FROM claim_revision
                   WHERE scope=? AND claim_key=? ORDER BY revision DESC""",
                (scope, claim_key),
            ).fetchall()
            for r in rows:
                if not caller.can_read(r["scope"], r["visibility"], r["project_id"]):
                    continue
                if not _ts_in_range(kat, r["known_from"], r["known_until"]):
                    continue
                if r["status"] == "withdrawn":
                    return None
                if r["status"] == "conflicted" and not include_conflicted:
                    return None
                if _ts_in_range(vat, r["valid_from"], r["valid_until"]):
                    return self._claim_dict(conn, r, caller)
        return None

    def get_claim_history(self, caller: Caller, scope: str, claim_key: str, limit: int = 50) -> list[dict]:
        caller.require_read(scope)
        limit = max(1, min(int(limit), 100))
        params: list = [scope, claim_key]
        auth_sql = _sql_caller_clause(caller, "cr", params)
        params.append(limit)
        with self._read() as conn:
            rows = conn.execute(
                f"""SELECT cr.* FROM claim_revision cr
                    WHERE cr.scope=? AND cr.claim_key=? AND ({auth_sql})
                    ORDER BY cr.revision DESC LIMIT ?""",
                params,
            ).fetchall()
            return [self._claim_dict(conn, r, caller) for r in rows]

    def list_active_claims(
        self,
        caller: Caller,
        *,
        scope: str | None = None,
        project_id: str | None = None,
        subject_entity_id: str | None = None,
        tier: str | None = None,
        status: str = "active",
        valid_at: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        limit = max(1, min(int(limit), 100))
        params: list = []
        auth_sql = _sql_caller_clause(caller, "cr", params)
        sql = f"""SELECT cr.* FROM claim c
                  JOIN claim_revision cr
                    ON (cr.scope, cr.claim_key, cr.revision) = (c.scope, c.claim_key, c.current_revision)
                  WHERE ({auth_sql})"""
        if status and status != "all":
            if status not in VALID_CLAIM_STATUSES:
                raise PKBError("INVALID_ARGUMENT", f"Invalid status: {status}")
            sql += " AND cr.status = ?"
            params.append(status)
        if status == "active":
            vat = normalize_iso(valid_at) if valid_at else _utc_now()
            sql += " AND (cr.valid_from = '-infinity' OR cr.valid_from <= ?) AND (cr.valid_until IS NULL OR cr.valid_until > ?)"
            params.extend([vat, vat])
        if scope:
            caller.require_read(scope)
            sql += " AND cr.scope = ?"
            params.append(scope)
        if project_id:
            if not caller.can_read_project(project_id):
                return []
            sql += " AND cr.project_id = ?"
            params.append(project_id)
        if subject_entity_id:
            sql += " AND cr.subject_entity_id = ?"
            params.append(subject_entity_id)
        if tier:
            if tier not in VALID_CLAIM_TIERS:
                raise PKBError("INVALID_ARGUMENT", f"Invalid tier: {tier}")
            sql += " AND cr.tier = ?"
            params.append(tier)
        sql += " ORDER BY cr.known_from DESC LIMIT ?"
        params.append(limit)
        with self._read() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._claim_dict(conn, r, caller) for r in rows]

    def _claim_dict(self, conn: sqlite3.Connection, r: sqlite3.Row, caller: Caller) -> dict:
        evs_raw = conn.execute(
            """SELECT e.artifact_id, e.root_artifact_id, e.chunk_id, e.verbatim_quote, e.evidence_kind,
                      a.scope AS a_scope, a.visibility AS a_vis, a.project_id AS a_proj, a.deleted_at AS a_del,
                      ra.scope AS ra_scope, ra.visibility AS ra_vis, ra.project_id AS ra_proj, ra.deleted_at AS ra_del
               FROM claim_evidence e
               JOIN artifact a ON a.artifact_id = e.artifact_id
               JOIN artifact ra ON ra.artifact_id = e.root_artifact_id
               WHERE e.scope=? AND e.claim_key=? AND e.revision=?""",
            (r["scope"], r["claim_key"], r["revision"]),
        ).fetchall()
        evs = []
        for e in evs_raw:
            if e["a_del"] is not None or e["ra_del"] is not None:
                continue
            if not caller.can_read(e["a_scope"], e["a_vis"], e["a_proj"]):
                continue
            if not caller.can_read(e["ra_scope"], e["ra_vis"], e["ra_proj"]):
                continue
            evs.append({
                "artifact_id": e["artifact_id"],
                "root_artifact_id": e["root_artifact_id"],
                "chunk_id": e["chunk_id"],
                "verbatim_quote": e["verbatim_quote"],
                "evidence_kind": e["evidence_kind"],
            })
        independent_roots = len({e["root_artifact_id"] for e in evs})
        keys = set(r.keys())
        return {
            "scope": r["scope"],
            "claim_key": r["claim_key"],
            "revision": r["revision"],
            "supersedes": r["supersedes"],
            "tier": r["tier"],
            "status": r["status"],
            "visibility": r["visibility"],
            "project_id": r["project_id"],
            "subject_entity_id": r["subject_entity_id"],
            "predicate": r["predicate"],
            "object_value": r["object_value"],
            "env": r["env"],
            "body": r["body"],
            "source_ref": r["source_ref"],
            "origin_speaker": r["origin_speaker"],
            "valid_from": r["valid_from"],
            "valid_until": r["valid_until"],
            "known_from": r["known_from"],
            "known_until": r["known_until"],
            "observed_on": r["observed_on"],
            "creator_grant_id": r["creator_grant_id"] if "creator_grant_id" in keys else None,
            "actor_principal": r["actor_principal"] if "actor_principal" in keys else None,
            "independent_root_count": independent_roots,
            "evidences": evs,
        }

    def get_claim_head(self, scope: str, claim_key: str) -> dict | None:
        """Internal metadata lookup for current head revision (including withdrawn) used for pre-checks & sync."""
        with self._read() as conn:
            r = conn.execute(
                """SELECT cr.scope, cr.claim_key, cr.revision, cr.tier, cr.status,
                          cr.visibility, cr.project_id, cr.predicate, cr.body, cr.creator_grant_id
                   FROM claim c JOIN claim_revision cr
                     ON (cr.scope, cr.claim_key, cr.revision) = (c.scope, c.claim_key, c.current_revision)
                   WHERE c.scope=? AND c.claim_key=?""",
                (scope, claim_key),
            ).fetchone()
        return dict(r) if r else None

    def max_change_seq(self) -> int:
        with self._read() as conn:
            r = conn.execute("SELECT last_seq FROM change_seq_head WHERE id=1").fetchone()
            return int(r["last_seq"]) if r else 0

    def compute_batch_rollback_impact(self, caller: Caller, batch_id: str) -> tuple[str, dict]:
        visible = self.list_batches(caller)
        if not any(b["batch_id"] == batch_id for b in visible):
            raise PKBError("NOT_FOUND", f"Unknown or inaccessible batch: {batch_id}")
        with self._read() as conn:
            b = conn.execute(
                "SELECT batch_id, source_id, status, started_at, finished_at FROM ingest_batch WHERE batch_id=?",
                (batch_id,),
            ).fetchone()
            if not b:
                raise PKBError("NOT_FOUND", f"Unknown batch: {batch_id}")
            if b["status"] != "committed":
                raise PKBError("INVALID_STATE", f"Batch {batch_id} is {b['status']}, not committed")
            excl = conn.execute(
                """SELECT COUNT(*) FROM ingest_batch_member m
                   WHERE m.batch_id=? AND NOT EXISTS (
                       SELECT 1 FROM ingest_batch_member o
                       JOIN ingest_batch ob ON ob.batch_id=o.batch_id
                       WHERE o.artifact_id=m.artifact_id AND o.batch_id<>? AND ob.status<>'rolled_back'
                   )""",
                (batch_id, batch_id),
            ).fetchone()[0]
            rels = conn.execute(
                "SELECT COUNT(*) FROM relation WHERE batch_id=? AND status='active'",
                (batch_id,),
            ).fetchone()[0]
            claims = conn.execute(
                """SELECT COUNT(*) FROM claim_revision cr
                   JOIN claim c ON (c.scope, c.claim_key, c.current_revision) = (cr.scope, cr.claim_key, cr.revision)
                   WHERE cr.batch_id=? AND cr.status<>'withdrawn'
                     AND NOT EXISTS (
                         SELECT 1 FROM claim_evidence ce
                         WHERE ce.scope=cr.scope AND ce.claim_key=cr.claim_key AND ce.revision=cr.revision
                           AND (ce.batch_id IS NULL OR ce.batch_id<>?)
                     )""",
                (batch_id, batch_id),
            ).fetchone()[0]
            expected_rev = f"{b['status']}:{b['finished_at'] or b['started_at']}:e{int(excl)}:r{int(rels)}:c{int(claims)}"
            return expected_rev, {
                "batch_id": batch_id,
                "source_id": b["source_id"],
                "exclusive_artifacts": int(excl),
                "relations_to_withdraw": int(rels),
                "claims_to_withdraw": int(claims),
            }

    def get_chunk_by_id(self, caller: Caller, chunk_id: str) -> dict | None:
        """Exact single-chunk authorized lookup (SQL-first authorization)."""
        params: list = [chunk_id]
        auth_sql = _sql_caller_clause(caller, "c", params)
        with self._read() as conn:
            r = conn.execute(
                f"""SELECT c.chunk_id, c.artifact_id, c.scope, c.project_id, c.visibility,
                           c.env, c.status, c.chunk_text, a.occurred_at, a.source_id, a.raw_ref
                    FROM artifact_chunk c JOIN artifact a USING(artifact_id)
                    WHERE c.chunk_id=? AND a.deleted_at IS NULL AND c.status='active'
                      AND ({auth_sql})""",
                params,
            ).fetchone()
        return dict(r) if r else None

    # ------------------------------------------------------------------
    # Search Primitives (SQL-First Pre-Filter + Vector / FTS5)
    # ------------------------------------------------------------------
    def fetch_filtered_chunks(
        self,
        caller: Caller,
        *,
        scopes: list[str] | None = None,
        project_id: str | None = None,
        valid_at: str | None = None,
        include_obsolete: bool = False,
        embedding_model: str | None = None,
    ) -> list[dict]:
        """SQL-first authorization & temporal pre-filter BEFORE any scoring."""
        vat = normalize_iso(valid_at) if valid_at else _utc_now()
        statuses = ("active", "obsolete") if include_obsolete else ("active",)
        st_ph = ",".join("?" for _ in statuses)

        params: list = []
        auth_sql = _sql_caller_clause(caller, "c", params)
        sql = f"""SELECT c.*, a.occurred_at, a.recorded_at, a.source_id, a.raw_ref, a.origin_speaker
                  FROM artifact_chunk c JOIN artifact a USING(artifact_id)
                  WHERE a.deleted_at IS NULL
                    AND ({auth_sql})
                    AND c.status IN ({st_ph})"""
        params.extend(statuses)
        if project_id:
            if not caller.can_read_project(project_id):
                return []
            sql += " AND c.project_id = ?"
            params.append(project_id)
        if scopes:
            for s in scopes:
                caller.require_read(s)
            sc_ph = ",".join("?" for _ in scopes)
            sql += f" AND c.scope IN ({sc_ph})"
            params.extend(scopes)

        with self._read() as conn:
            rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            if not include_obsolete and not _ts_in_range(vat, r["valid_from"], r["valid_until"]):
                continue
            vec = None
            if r["embedding_blob"] is not None:
                if embedding_model is None or r["embedding_model"] == embedding_model:
                    vec = unpack_vector(r["embedding_blob"])
            out.append({
                "chunk_id": r["chunk_id"],
                "artifact_id": r["artifact_id"],
                "scope": r["scope"],
                "project_id": r["project_id"],
                "visibility": r["visibility"],
                "env": r["env"],
                "status": r["status"],
                "chunk_text": r["chunk_text"],
                "occurred_at": r["occurred_at"],
                "recorded_at": r["recorded_at"],
                "source_id": r["source_id"],
                "raw_ref": r["raw_ref"],
                "embedding_model": r["embedding_model"],
                "embedding": vec,
            })
        return out

    def fts_search_chunks(self, caller: Caller, query: str, limit: int = 30, project_id: str | None = None) -> list[tuple[str, float]]:
        toks = list(dict.fromkeys(fts_tokenize(query).split()))[:14]
        if not toks:
            return []
        fts_q = " OR ".join(f'"{t}"' for t in toks)
        params: list = [fts_q]
        auth_sql = _sql_caller_clause(caller, "c", params)
        sql = f"""SELECT f.chunk_id, bm25(artifact_chunk_fts) AS rank_score
                  FROM artifact_chunk_fts f
                  JOIN artifact_chunk c ON c.chunk_id = f.chunk_id
                  JOIN artifact a ON a.artifact_id = c.artifact_id
                  WHERE artifact_chunk_fts MATCH ?
                    AND a.deleted_at IS NULL AND c.status = 'active'
                    AND ({auth_sql})"""
        if project_id:
            if not caller.can_read_project(project_id):
                return []
            sql += " AND c.project_id = ?"
            params.append(project_id)
        sql += " ORDER BY rank_score LIMIT ?"
        params.append(max(1, min(int(limit), 100)))
        with self._read() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [(r["chunk_id"], -float(r["rank_score"])) for r in rows]

    def stats(self, caller: Caller) -> dict:
        allowed_vis = caller.allowed_visibilities()
        scopes = tuple(sorted(caller.read_scopes))
        if not allowed_vis or not scopes:
            return {"entities": 0, "relations": 0, "active_claims": 0, "active_chunks": 0, "tombstones": 0}
        vis_ph = ",".join("?" for _ in allowed_vis)
        sc_ph = ",".join("?" for _ in scopes)

        c_params: list = []
        c_auth = _sql_caller_clause(caller, "cr", c_params)
        now = _utc_now()
        c_params.extend([now, now])

        k_params: list = []
        k_auth = _sql_caller_clause(caller, "c", k_params)

        with self._read() as conn:
            entities = conn.execute(
                f"SELECT count(*) FROM entity WHERE archived_at IS NULL AND scope IN ({sc_ph}) AND visibility IN ({vis_ph})",
                (*scopes, *allowed_vis),
            ).fetchone()[0]
            relations = conn.execute(
                f"SELECT count(*) FROM relation WHERE status='active' AND scope IN ({sc_ph}) AND visibility IN ({vis_ph})",
                (*scopes, *allowed_vis),
            ).fetchone()[0]
            active_claims = conn.execute(
                f"""SELECT count(*) FROM claim c JOIN claim_revision cr
                    ON (cr.scope, cr.claim_key, cr.revision) = (c.scope, c.claim_key, c.current_revision)
                    WHERE cr.status='active' AND ({c_auth})
                      AND (cr.valid_from = '-infinity' OR cr.valid_from <= ?)
                      AND (cr.valid_until IS NULL OR cr.valid_until > ?)""",
                c_params,
            ).fetchone()[0]
            active_chunks = conn.execute(
                f"""SELECT count(*) FROM artifact_chunk c JOIN artifact a USING(artifact_id)
                    WHERE a.deleted_at IS NULL AND c.status='active' AND ({k_auth})""",
                k_params,
            ).fetchone()[0]
            tombstones = (
                conn.execute("SELECT count(*) FROM deletion_tombstone").fetchone()[0]
                if caller.is_owner_admin()
                else 0
            )
        return {
            "entities": entities,
            "relations": relations,
            "active_claims": active_claims,
            "active_chunks": active_chunks,
            "tombstones": tombstones,
        }

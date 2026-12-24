"""Core domain models, access policies, and deterministic validators for local-memory-kb."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import re

VISIBILITY_RANK = {
    "public": 0,
    "project": 1,
    "personal": 2,
    "local_secret": 3,
}
VALID_VISIBILITIES = frozenset(VISIBILITY_RANK.keys())
VALID_SCOPES = frozenset({"ops", "dev", "personal", "finance", "shared"})
VALID_ENTITY_TYPES = frozenset({
    "project", "repo", "host", "service", "client", "device",
    "person", "subscription", "concept", "tool", "domain", "other",
})
VALID_REL_TYPES = frozenset({
    "deploys_to", "runs_on", "depends_on", "optional_depends_on",
    "dev_copy_on", "uses", "managed_by", "belongs_to",
    "hosted_at", "former_runs_on", "supersedes", "related_to",
})
VALID_CLAIM_TIERS = frozenset({"formal", "memory", "candidate", "insight"})
VALID_CLAIM_STATUSES = frozenset({"active", "superseded", "conflicted", "withdrawn"})
VALID_EVIDENCE_KINDS = frozenset({"user_assertion", "source_document", "agent_inference"})
VALID_SOURCE_KINDS = frozenset({
    "project_docs", "git_repo", "codex_history", "claude_code_history",
    "antigravity_history", "live_hook", "web_clip", "manual", "other",
})


class PKBError(Exception):
    """Structured domain error safe to expose across API/MCP/CLI."""

    def __init__(self, code: str, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass(frozen=True)
class Caller:
    """Immutable per-request authorization snapshot."""

    principal: str = "owner"
    read_scopes: frozenset[str] = field(default_factory=lambda: frozenset({"ops", "dev", "personal"}))
    write_scopes: frozenset[str] = field(default_factory=frozenset)
    max_visibility: str = "personal"
    allowed_projects: frozenset[str] | None = None
    client_id: str | None = None
    grant_id: str | None = None
    channel: str = "local"  # local | web_owner | cli
    actions: frozenset[str] | None = None
    policy_version: int = 1
    allow_unassigned: bool | None = None

    def __post_init__(self) -> None:
        if self.max_visibility not in VALID_VISIBILITIES:
            raise PKBError("INVALID_ARGUMENT", f"Invalid max_visibility: {self.max_visibility}")
        object.__setattr__(self, "read_scopes", frozenset(self.read_scopes))
        object.__setattr__(self, "write_scopes", frozenset(self.write_scopes))
        if self.allowed_projects is not None:
            object.__setattr__(self, "allowed_projects", frozenset(self.allowed_projects))
        if self.actions is not None:
            object.__setattr__(self, "actions", frozenset(self.actions))
        if self.allow_unassigned is None:
            object.__setattr__(self, "allow_unassigned", self.allowed_projects is None)

    def can_read_scope(self, scope: str) -> bool:
        return scope in self.read_scopes

    def can_write_scope(self, scope: str) -> bool:
        return scope in self.write_scopes

    def has_action(self, action: str) -> bool:
        if self.actions is None:
            return True
        return action in self.actions

    def is_owner_admin(self) -> bool:
        if self.allowed_projects is not None:
            return False
        if self.actions is not None and "admin" not in self.actions:
            return False
        return self.channel in ("local", "web_owner", "cli")

    def allowed_visibilities(self) -> tuple[str, ...]:
        ceiling = VISIBILITY_RANK[self.max_visibility]
        return tuple(v for v, rank in VISIBILITY_RANK.items() if rank <= ceiling)

    def can_read_project(self, project_id: str | None) -> bool:
        if self.allowed_projects is None:
            return True
        if project_id is None:
            return bool(self.allow_unassigned)
        return project_id in self.allowed_projects

    def can_read(self, scope: str, visibility: str, project_id: str | None = None) -> bool:
        if not self.can_read_scope(scope):
            return False
        if visibility not in VALID_VISIBILITIES:
            return False
        if VISIBILITY_RANK[visibility] > VISIBILITY_RANK[self.max_visibility]:
            return False
        if not self.can_read_project(project_id):
            return False
        return True

    def require_read(self, scope: str, visibility: str = "public", project_id: str | None = None) -> None:
        if not self.can_read_scope(scope):
            raise PKBError("FORBIDDEN_SCOPE", f"Read denied for scope '{scope}'")
        if VISIBILITY_RANK.get(visibility, 99) > VISIBILITY_RANK[self.max_visibility]:
            raise PKBError("FORBIDDEN_VISIBILITY", f"Visibility '{visibility}' exceeds caller ceiling")
        if project_id is not None and not self.can_read_project(project_id):
            raise PKBError("FORBIDDEN_SCOPE", f"Read denied for project '{project_id}'")

    def require_write(self, scope: str, visibility: str = "project", project_id: str | None = None) -> None:
        if not self.can_write_scope(scope):
            raise PKBError(
                "WRITE_DISABLED" if not self.write_scopes else "FORBIDDEN_SCOPE",
                f"Write denied for scope '{scope}'",
            )
        if visibility not in VALID_VISIBILITIES:
            raise PKBError("INVALID_ARGUMENT", f"Invalid visibility '{visibility}'")
        if VISIBILITY_RANK[visibility] > VISIBILITY_RANK[self.max_visibility]:
            raise PKBError("FORBIDDEN_VISIBILITY", f"Visibility '{visibility}' exceeds caller ceiling")
        if self.allowed_projects is not None:
            if project_id is None and not self.allow_unassigned:
                raise PKBError("FORBIDDEN_SCOPE", "Write denied for unassigned project")
            if project_id is not None and project_id not in self.allowed_projects:
                raise PKBError("FORBIDDEN_SCOPE", f"Write denied for project '{project_id}'")


def allow_cloud_processing(visibility: str) -> bool:
    """Hard privacy invariant: local_secret must NEVER be sent to remote cloud embedding/LLM endpoints."""
    return visibility in ("public", "project", "personal")


def now_local_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def normalize_iso(ts: str | datetime | None, *, default_neg_inf: bool = False) -> str | None:
    if ts is None:
        return "-infinity" if default_neg_inf else None
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            raise PKBError("INVALID_ARGUMENT", "Timestamp must be timezone-aware")
        return ts.astimezone(timezone.utc).isoformat(timespec="microseconds")
    if isinstance(ts, str):
        val = ts.strip()
        if val in ("-infinity", "infinity"):
            return val
        if val.endswith("Z"):
            val = val[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(val)
        except ValueError as exc:
            raise PKBError("INVALID_ARGUMENT", f"Invalid ISO timestamp: {ts}") from exc
        if dt.tzinfo is None:
            raise PKBError("INVALID_ARGUMENT", f"Timestamp missing timezone: {ts}")
        return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")
    raise PKBError("INVALID_ARGUMENT", "Unsupported timestamp type")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_request_hash(payload: dict) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256_text(encoded)


def stable_key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def require_nonempty(val: str, name: str, max_len: int = 4000) -> str:
    if not isinstance(val, str) or not val.strip() or len(val.strip()) > max_len:
        raise PKBError("INVALID_ARGUMENT", f"Invalid {name}")
    return val.strip()


def technical_anchors(text: str) -> set[str]:
    """Extract high-precision technical tokens (IDs, versions, filenames, hosts, code symbols)."""
    return set(re.findall(r"#?[A-Za-z0-9][A-Za-z0-9._/-]{2,}", text.casefold()))


def fts_tokenize(text: str) -> str:
    """Produce space-separated tokens combining technical identifiers and CJK bigrams for FTS5."""
    tokens: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9_.-]+|[\u3400-\u9fff]+", text.casefold()):
        if tok.isascii():
            if len(tok) >= 2:
                tokens.append(tok)
                for sub in re.split(r"[._-]+", tok):
                    if len(sub) >= 2 and sub != tok:
                        tokens.append(sub)
        else:
            if len(tok) == 1:
                tokens.append(tok)
            else:
                for i in range(len(tok) - 1):
                    tokens.append(tok[i : i + 2])
    return " ".join(tokens)

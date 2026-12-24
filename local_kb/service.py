"""Unified PKBService shared identically by HTTP API, stdio MCP, Hooks, and CLI."""
from __future__ import annotations

from pathlib import Path

from .embeddings import BaseEmbedder, CloudflareReranker
from .models import Caller, PKBError, allow_cloud_processing, stable_key
from .projects import ProjectRegistry, render_knowledge_view
from .retrieval import RetrievalEngine
from .storage_sqlite import SQLiteStore


class PKBService:
    def __init__(
        self,
        store: SQLiteStore,
        registry: ProjectRegistry | None = None,
        embedder: BaseEmbedder | None = None,
        reranker: CloudflareReranker | None = None,
    ):
        self.store = store
        self.registry = registry or ProjectRegistry()
        self.embedder = embedder
        self.retrieval = RetrievalEngine(store, embedder=embedder, reranker=reranker)

    def list_projects(self, caller: Caller) -> list[dict]:
        is_admin = caller.is_owner_admin()
        visible_eids = None if is_admin else self.store.visible_entity_ids(caller)
        out = []
        seen: set[str] = set()
        for p in self.registry.list_projects():
            if caller.can_read(p.scope, p.visibility, p.project_id):
                seen.add(p.project_id)
                rel_eids = (
                    list(p.related_entities)
                    if visible_eids is None
                    else [eid for eid in p.related_entities if eid in visible_eids]
                )
                out.append({
                    "project_id": p.project_id,
                    "name": p.name,
                    "scope": p.scope,
                    "visibility": p.visibility,
                    "entity_id": p.entity_id,
                    "roots": list(p.roots) if is_admin else [],
                    "historical_roots": list(p.historical_roots) if is_admin else [],
                    "related_entities": rel_eids,
                    "registered": True,
                })
        # Also surface auto-discovered projects that already have stored claims/artifacts
        with self.store._read() as conn:
            rows = conn.execute(
                """SELECT DISTINCT project_id, scope FROM artifact
                   WHERE project_id IS NOT NULL AND deleted_at IS NULL
                   UNION
                   SELECT DISTINCT project_id, scope FROM claim_revision
                   WHERE project_id IS NOT NULL AND status = 'active'"""
            ).fetchall()
        for row in rows:
            pid = row["project_id"]
            scope = row["scope"]
            if pid and pid not in seen and caller.can_read(scope, "project", pid):
                seen.add(pid)
                out.append({
                    "project_id": pid,
                    "name": pid,
                    "scope": scope,
                    "visibility": "project",
                    "entity_id": pid,
                    "roots": [],
                    "historical_roots": [],
                    "related_entities": [],
                    "registered": False,
                })
        return out

    def get_context(self, caller: Caller, cwd: str | None = None, project_id: str | None = None, query: str = "") -> dict:
        proj = None
        match_kind = "none"
        if project_id:
            proj = self.registry.get(project_id)
            match_kind = "explicit" if proj else "none"
        elif cwd:
            proj, match_kind = self.registry.resolve_cwd(cwd)

        if proj and not caller.can_read(proj.scope, proj.visibility, proj.project_id):
            raise PKBError("FORBIDDEN_SCOPE", f"Access denied to project '{proj.project_id}'")

        claims: list[dict] = []
        relations: list[dict] = []
        effective_pid = proj.project_id if proj else project_id
        if effective_pid:
            claims = self.store.list_active_claims(caller, project_id=effective_pid, limit=20)
            visible_eids = None if caller.is_owner_admin() else self.store.visible_entity_ids(caller)
            seen_rels: set[str] = set()
            eids = (proj.entity_id, *proj.related_entities) if proj else (effective_pid,)
            for eid in eids:
                if not eid:
                    continue
                if visible_eids is not None and eid not in visible_eids:
                    continue
                for rel in self.store.get_relations(caller, eid, direction="both", status="active"):
                    if rel["relation_id"] not in seen_rels:
                        seen_rels.add(rel["relation_id"])
                        relations.append(rel)

        search_res = None
        if query.strip():
            search_res = self.retrieval.search(caller, query, limit=5)

        return {
            "project": {
                "project_id": proj.project_id,
                "name": proj.name,
                "scope": proj.scope,
                "match_kind": match_kind,
                "entity_id": proj.entity_id,
            } if proj else (
                {
                    "project_id": project_id,
                    "name": project_id,
                    "scope": "dev",
                    "match_kind": "unregistered",
                    "entity_id": project_id,
                } if project_id else None
            ),
            "active_claims": claims,
            "relations": relations,
            "search": search_res,
        }

    def search(
        self,
        caller: Caller,
        query: str,
        *,
        limit: int = 5,
        scopes: list[str] | None = None,
        project_id: str | None = None,
        valid_at: str | None = None,
        known_at: str | None = None,
        include_obsolete: bool = False,
        allow_rerank: bool = False,
    ) -> dict:
        if not isinstance(query, str):
            raise PKBError("INVALID_ARGUMENT", "query must be a string")
        if type(limit) is not int or limit < 1 or limit > 20:
            raise PKBError("INVALID_ARGUMENT", "limit must be an integer between 1 and 20")
        return self.retrieval.search(
            caller,
            query,
            limit=limit,
            scopes=scopes,
            project_id=project_id,
            valid_at=valid_at,
            known_at=known_at,
            include_obsolete=include_obsolete,
            allow_rerank=allow_rerank,
        )

    def related(self, caller: Caller, entity: str, direction: str = "both") -> dict:
        if not isinstance(entity, str) or not entity.strip():
            raise PKBError("INVALID_ARGUMENT", "entity must be a non-empty string")
        if direction not in ("in", "out", "both"):
            raise PKBError("INVALID_ARGUMENT", "direction must be in, out, or both")
        ents = self.store.resolve_entities(caller, entity, exact_only=True)
        if not ents:
            ents = self.store.resolve_entities(caller, entity, exact_only=False)
        if not ents:
            return {"entity": None, "relations": []}
        target = ents[0]
        rels = self.store.get_relations(caller, target["entity_id"], direction=direction, status="active")
        return {"entity": target, "relations": rels}

    def impact(self, caller: Caller, entity: str) -> dict:
        if not isinstance(entity, str) or not entity.strip():
            raise PKBError("INVALID_ARGUMENT", "entity must be a non-empty string")
        return self.retrieval.impact_analysis(caller, entity)

    def get_claim(
        self,
        caller: Caller,
        scope: str,
        claim_key: str,
        *,
        valid_at: str | None = None,
        known_at: str | None = None,
        include_conflicted: bool = False,
    ) -> dict | None:
        return self.store.get_claim_at(
            caller, scope, claim_key, valid_at=valid_at, known_at=known_at, include_conflicted=include_conflicted
        )

    def get_history(self, caller: Caller, scope: str, claim_key: str, limit: int = 50) -> list[dict]:
        if type(limit) is not int or limit < 1 or limit > 100:
            raise PKBError("INVALID_ARGUMENT", "limit must be an integer between 1 and 100")
        return self.store.get_claim_history(caller, scope, claim_key, limit=limit)

    def list_claims(
        self,
        caller: Caller,
        *,
        scope: str | None = None,
        project_id: str | None = None,
        subject_entity_id: str | None = None,
        tier: str | None = None,
        status: str = "active",
        valid_at: str | None = None,
        limit: int = 50,
    ) -> list[dict]:
        if type(limit) is not int or limit < 1 or limit > 100:
            raise PKBError("INVALID_ARGUMENT", "limit must be an integer between 1 and 100")
        return self.store.list_active_claims(
            caller,
            scope=scope,
            project_id=project_id,
            subject_entity_id=subject_entity_id,
            tier=tier,
            status=status,
            valid_at=valid_at,
            limit=limit,
        )

    def write_claim(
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
        observed_on: str | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
        index_chunk: bool = True,
        idempotency_key: str | None = None,
        evidences: list[dict] | None = None,
        evidence_kind: str | None = None,
    ) -> dict:
        caller.require_write(scope, visibility, project_id=project_id)

        existing_head = (
            self.store.get_claim_head(scope, claim_key)
            if hasattr(self.store, "get_claim_head")
            else None
        )
        if existing_head is not None:
            caller.require_write(scope, existing_head["visibility"], project_id=existing_head["project_id"])
            if not allow_cloud_processing(existing_head["visibility"]) and visibility != "local_secret":
                raise PKBError("FORBIDDEN_VISIBILITY", "Cannot downgrade local_secret claim visibility")

        vec: list[float] | None = None
        emb_model: str | None = None
        enqueue_model: str | None = None
        if index_chunk and body and status == "active" and self.embedder is not None:
            is_cloud = bool(getattr(self.embedder, "is_remote_cloud", False))
            if is_cloud and not allow_cloud_processing(visibility):
                vec = None
                enqueue_model = None
            else:
                try:
                    vec = self.embedder.embed([body])[0]
                    emb_model = self.embedder.model_id
                except Exception:
                    vec = None
                    enqueue_model = self.embedder.model_id

        return self.store.write_claim_revision(
            caller,
            scope=scope,
            claim_key=claim_key,
            expected_revision=expected_revision,
            tier=tier,
            status=status,
            predicate=predicate,
            body=body,
            source_ref=source_ref,
            visibility=visibility,
            project_id=project_id,
            subject_entity_id=subject_entity_id,
            object_value=object_value,
            env=env,
            observed_on=observed_on,
            valid_from=valid_from,
            valid_until=valid_until,
            evidences=evidences,
            idempotency_key=idempotency_key,
            index_projection=index_chunk,
            embedding=vec,
            embedding_model=emb_model,
            enqueue_embed_model=enqueue_model,
            evidence_kind=evidence_kind,
        )

    def remember(
        self,
        caller: Caller,
        *,
        scope: str,
        subject: str,
        predicate: str,
        body: str,
        source_ref: str,
        visibility: str = "personal",
        project_id: str | None = None,
        expected_revision: int = 0,
        idempotency_key: str | None = None,
    ) -> dict:
        key_parts = [scope, project_id or "_", subject.casefold(), predicate.casefold()] if project_id else [
            scope, subject.casefold(), predicate.casefold()
        ]
        claim_key = "mem-" + stable_key(*key_parts)
        return self.write_claim(
            caller,
            scope=scope,
            claim_key=claim_key,
            expected_revision=expected_revision,
            tier="memory",
            status="active",
            predicate=predicate,
            body=body,
            source_ref=source_ref,
            visibility=visibility,
            project_id=project_id,
            idempotency_key=idempotency_key,
        )

    def revise_memory(
        self,
        caller: Caller,
        *,
        scope: str,
        claim_key: str,
        expected_revision: int,
        body: str,
        source_ref: str,
        idempotency_key: str | None = None,
    ) -> dict:
        cur = self.store.get_claim_at(caller, scope, claim_key)
        if not cur:
            raise PKBError("NOT_FOUND", f"Active memory claim not found: {claim_key}")
        if cur["tier"] != "memory" or cur["status"] != "active":
            raise PKBError("FORBIDDEN_SCOPE", "revise_memory is only permitted on active memory claims")
        if not caller.is_owner_admin():
            if not caller.grant_id or cur.get("creator_grant_id") != caller.grant_id:
                raise PKBError("FORBIDDEN_SCOPE", "revise_memory requires matching original creator grant")
        return self.write_claim(
            caller,
            scope=scope,
            claim_key=claim_key,
            expected_revision=expected_revision,
            tier="memory",
            status="active",
            predicate=cur["predicate"],
            body=body,
            source_ref=source_ref,
            visibility=cur["visibility"],
            project_id=cur["project_id"],
            subject_entity_id=cur["subject_entity_id"],
            env=cur["env"],
            idempotency_key=idempotency_key,
        )

    def process_embed_outbox(self, *, limit: int = 20) -> dict:
        if hasattr(self.store, "process_embed_outbox"):
            return self.store.process_embed_outbox(self.embedder, limit=limit)
        return {"processed": 0, "embedded": 0, "skipped_stale": 0, "failed": 0}

    def render_project_view(self, caller: Caller, project_id: str, out_dir: str | Path) -> list[str]:
        proj = self.registry.get(project_id)
        if not proj:
            raise PKBError("NOT_FOUND", f"Unknown project: {project_id}")
        ctx = self.get_context(caller, project_id=project_id)
        files = render_knowledge_view(out_dir, proj, ctx["active_claims"], ctx["relations"])
        return [str(f) for f in files]

    def stats(self, caller: Caller) -> dict:
        return self.store.stats(caller)

"""PKB Core v2.0 Retrieval Engine.
Implements the Phase 0 empirically validated 6-step pipeline:
  1. SQL-first scope/visibility pre-filtering
  2. Active-status & bi-temporal pre-filtering
  3. Exact ID / canonical entity fast path
  4. Primary multilingual dense vector recall + high-precision technical anchor boost
     (NO noisy 1:1 Chinese bigram BM25 dilution; FTS5 fallback when embeddings absent)
  5. Typed relation 2-hop expansion with source-entity stripping & clean Hop-2 target+action rewrite
  6. Structured-claim & clause-level evidence-completeness gate for unanswerable traps
"""
from __future__ import annotations

import re

from .embeddings import BaseEmbedder, CloudflareReranker, cosine_similarity
from .models import Caller, allow_cloud_processing, normalize_iso, technical_anchors
from .storage_sqlite import SQLiteStore

OPS_GRAPH_INTENT_RE = re.compile(
    r"部署|重载|生效|备份|回滚|重启|运维|承载|验收|目录|提权|管理|停机|影响|依赖|手册|命令|reload|restart|rollback",
    re.I,
)
HOP2_ACTION_RE = re.compile(
    r"重载|生效|备份|回滚|重启|验收|swap|oom|目录|reload|restart|提权|手册|命令|健康|health|端口|管理|运维|恢复",
    re.I,
)

# High-risk attribute questions where cross-clause false binding tricked rerankers (score > 0.91)
ATTRIBUTE_GATES = (
    ("host_count", re.compile(r"几台|多少台|机器数量|节点数|部署了几台"),
     re.compile(r"(?:\d+|[一二两三四五六七八九十]+)\s*(?:台|个节点|台机器)")),
    ("line_count", re.compile(r"多少行代码|代码行数|几行代码"),
     re.compile(r"\d+\s*(?:行代码|lines? of code|LOC)", re.I)),
    ("money_amount", re.compile(r"多少钱|多少美元|扣款金额|分摊多少|费用是多少"),
     re.compile(r"(?:\$|USD|人民币|元|美元)\s*\d+|\d+(?:\.\d+)?\s*(?:元|美元|刀|块|USD)")),
    ("rack_ticket", re.compile(r"机柜编号|工单号"),
     re.compile(r"(?:机柜|工单)\s*[#：:]?\s*[A-Za-z0-9-]+")),
    ("owner", re.compile(r"谁负责|负责人是谁|谁管理"),
     re.compile(r"(?:负责人|维护人|由.{1,16}负责|owner\s*[:=])", re.I)),
    ("release_date", re.compile(r"下一版.*几月几号|计划.*发布日期|什么时候发布"),
     re.compile(r"20\d{2}[-/年]\d{1,2}[-/月]\d{1,2}.*(?:发布|上线)")),
)

HARD_DEP_RELS = frozenset({"runs_on", "deploys_to", "depends_on", "hosted_at"})
SOFT_DEP_RELS = frozenset({"dev_copy_on", "optional_depends_on", "uses", "related_to"})


class RetrievalEngine:
    def __init__(
        self,
        store: SQLiteStore,
        embedder: BaseEmbedder | None = None,
        reranker: CloudflareReranker | None = None,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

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
        q = query.strip()
        if not q:
            return {"query": q, "evidence_status": "empty_query", "results": [], "graph_paths": [], "coverage_gaps": []}
        kat = normalize_iso(known_at) if known_at else None

        # 1 & 2. SQL-first authorized + temporal pre-filtered chunks
        emb_model = self.embedder.model_id if self.embedder else None
        chunks = self.store.fetch_filtered_chunks(
            caller,
            scopes=scopes,
            project_id=project_id,
            valid_at=valid_at,
            include_obsolete=include_obsolete,
            embedding_model=emb_model,
        )
        if kat is not None:
            def _chunk_known_ok(chunk: dict) -> bool:
                ts = chunk.get("recorded_at") or chunk.get("occurred_at")
                if not ts:
                    return True
                return normalize_iso(str(ts)) <= kat

            chunks = [c for c in chunks if _chunk_known_ok(c)]
        chunk_by_id = {c["chunk_id"]: c for c in chunks}

        # 3. Resolve visible entities mentioned in query & exact claim fast path
        matched_entities = self.store.resolve_entities(caller, q, exact_only=False)
        q_anchors = technical_anchors(q)

        # 4. Primary vector recall + high-precision technical anchor boost (or FTS5/pg_trgm fallback)
        #    Always merge lexical hits for unembedded / freshly committed chunks so async embedding
        #    outbox NEVER causes Turn-1 miss when older vectorized chunks exist!
        scored: dict[str, dict] = {}
        used_vector = False
        q_vec: list[float] | None = None
        if self.embedder and (
            (hasattr(self.store, "vector_search_chunks") and not include_obsolete)
            or any(c["embedding"] is not None for c in chunks)
        ):
            try:
                q_vec = self.embedder.embed([q])[0]
            except Exception:
                q_vec = None

        if q_vec is not None and self.embedder and hasattr(self.store, "vector_search_chunks") and not include_obsolete and kat is None:
            pg_hits = self.store.vector_search_chunks(
                caller,
                q_vec,
                self.embedder.model_id,
                scopes=scopes,
                project_id=project_id,
                valid_at=valid_at,
                limit=max(limit * 4, 32),
            )
            if pg_hits:
                used_vector = True
                for h in pg_hits:
                    cid = h["chunk_id"]
                    chunk_by_id.setdefault(cid, h)
                    sim = float(h["cosine_sim"])
                    overlap = len(q_anchors & technical_anchors(h["chunk_text"]))
                    boost = min(0.08, 0.03 * overlap)
                    scored[cid] = {
                        "chunk": chunk_by_id[cid],
                        "score": sim + boost,
                        "vector_score": round(sim, 5),
                        "anchor_hits": overlap,
                        "origin": "pgvector_hnsw",
                    }
        elif q_vec is not None and any(c["embedding"] is not None for c in chunks):
            used_vector = True
            for c in chunks:
                if c["embedding"] is None:
                    continue
                sim = cosine_similarity(q_vec, c["embedding"])
                overlap = len(q_anchors & technical_anchors(c["chunk_text"]))
                # Small high-precision boost ONLY for code/ID/version anchors
                boost = min(0.08, 0.03 * overlap)
                scored[c["chunk_id"]] = {
                    "chunk": c,
                    "score": sim + boost,
                    "vector_score": round(sim, 5),
                    "anchor_hits": overlap,
                    "origin": "vector",
                }

        # Always merge genuinely unembedded fresh lexical hits (or full FTS fallback when no vector hits).
        # Note: PostgresStore runs HNSW in SQL and omits raw vectors from fetch_filtered_chunks,
        # so check has_embedding + embedding_model match instead of treating all PG chunks as unembedded!
        def _chunk_has_active_embedding(c: dict) -> bool:
            if c.get("embedding") is not None:
                return True
            if emb_model and c.get("has_embedding") and c.get("embedding_model") == emb_model:
                return True
            return False

        unembedded_ids = {cid for cid, c in chunk_by_id.items() if not _chunk_has_active_embedding(c) and cid not in scored}
        if not scored or unembedded_ids:
            fts_hits = self.store.fts_search_chunks(caller, q, limit=max(limit * 4, 24), project_id=project_id)
            for cid, bm_score in fts_hits:
                if cid not in chunk_by_id:
                    continue
                if scored and cid not in unembedded_ids:
                    continue
                c = chunk_by_id[cid]
                overlap = len(q_anchors & technical_anchors(c["chunk_text"]))
                # Give fresh unembedded lexical/anchor matches competitive (but bounded) rank alongside vector hits
                lex_score = min(0.72, 0.42 + 0.05 * max(0.0, bm_score) + min(0.10, 0.03 * overlap)) if used_vector else (bm_score + 2.0 * overlap)
                scored[cid] = {
                    "chunk": c,
                    "score": lex_score,
                    "vector_score": None,
                    "anchor_hits": overlap,
                    "origin": "lexical_fresh" if used_vector else "fts5_fallback",
                }
            # Direct exact substring check for fresh unembedded chunks with exact technical anchors
            if q_anchors and unembedded_ids:
                for cid in unembedded_ids:
                    if cid in scored:
                        continue
                    c = chunk_by_id[cid]
                    overlap = len(q_anchors & technical_anchors(c["chunk_text"]))
                    if overlap > 0:
                        scored[cid] = {
                            "chunk": c,
                            "score": min(0.76, 0.55 + min(0.12, 0.04 * overlap)),
                            "vector_score": None,
                            "anchor_hits": overlap,
                            "origin": "exact_fresh",
                        }

        ranked_ids = [cid for cid, _ in sorted(scored.items(), key=lambda kv: -kv[1]["score"])]

        # Optional on-demand rerank ONLY for single-hop ambiguity (never sends local_secret to cloud reranker!)
        rerank_used = False
        if allow_rerank and self.reranker and len(ranked_ids) >= 2:
            top16 = ranked_ids[:16]
            cloud_safe_ids = [cid for cid in top16 if allow_cloud_processing(chunk_by_id[cid].get("visibility", "local_secret"))]
            if len(cloud_safe_ids) >= 2:
                rr = self.reranker.rerank(q, [chunk_by_id[cid]["chunk_text"] for cid in cloud_safe_ids])
                if rr is not None:
                    rerank_used = True
                    reordered = [cloud_safe_ids[idx] for idx, _ in rr]
                    local_only = [cid for cid in top16 if cid not in set(cloud_safe_ids)]
                    ranked_ids = reordered + local_only + ranked_ids[16:]

        # 5. Typed Relation 2-Hop Expansion with Clean Source-Entity Stripping
        graph_paths: list[dict] = []
        reserved_slots: list[tuple[str, str]] = []  # (slot_role, chunk_id)
        if matched_entities and OPS_GRAPH_INTENT_RE.search(q):
            act_words = [w.casefold() for w in HOP2_ACTION_RE.findall(q)]
            visited_ents = {e["entity_id"] for e in matched_entities}
            frontier = list(visited_ents)
            terminal_targets: list[str] = []

            for hop in range(1, 3):
                next_frontier: list[str] = []
                for eid in frontier:
                    rels = self.store.get_relations(caller, eid, direction="out", status="active", valid_at=valid_at)
                    for rel in rels:
                        # Follow vertical placement chain (deploys_to / runs_on / hosted_at);
                        # avoid lateral fan-out across generic depends_on network exits on Hop-2.
                        if rel["rel_type"] not in ("deploys_to", "runs_on", "hosted_at", "dev_copy_on"):
                            continue
                        dst = rel["dst_entity_id"]
                        # Verify evidence chunk visibility before exposing chunk_id or note
                        ev_cid = rel["evidence_chunk_id"]
                        if ev_cid and ev_cid not in chunk_by_id:
                            # Evidence chunk is outside caller's authorized scope/project/visibility:
                            # prune the entire edge to prevent cross-project leakage!
                            continue
                        graph_paths.append({
                            "hop": hop,
                            "src": rel["src_entity_id"],
                            "rel_type": rel["rel_type"],
                            "dst": dst,
                            "env": rel["env"],
                            "evidence_chunk_id": ev_cid,
                            "evidence_note": rel["evidence_note"],
                        })
                        if ev_cid and ev_cid in chunk_by_id:
                            if all(cid != ev_cid for _, cid in reserved_slots):
                                reserved_slots.append((f"graph_hop{hop}_edge", ev_cid))
                        if dst not in visited_ents:
                            visited_ents.add(dst)
                            next_frontier.append(dst)
                            terminal_targets.append(dst)
                frontier = next_frontier

            # Clean Hop-2 rewrite: query strictly by terminal target entity aliases + action words
            # (deliberately strips Hop-1 source entity so runbook docs aren't buried!)
            if terminal_targets and act_words:
                # Prioritize deepest terminal targets (e.g. host node over intermediate service)
                for target_eid in reversed(terminal_targets):
                    t_aliases = [a.casefold() for a in self.store.get_entity_aliases(caller, target_eid)]
                    if not t_aliases:
                        t_aliases = [target_eid.casefold()]
                    h2_scored: list[tuple[float, str]] = []
                    for cid, c in chunk_by_id.items():
                        if any(rcid == cid for _, rcid in reserved_slots):
                            continue
                        low = c["chunk_text"].casefold()
                        if not any(a in low for a in t_aliases):
                            continue
                        act_hits = sum(1 for w in set(act_words) if w in low)
                        if act_hits > 0:
                            base_sim = (scored.get(cid) or {}).get("vector_score") or 0.0
                            h2_scored.append((act_hits * 1.5 + base_sim, cid))
                    h2_scored.sort(reverse=True)
                    if h2_scored:
                        reserved_slots.append(("graph_hop2_runbook", h2_scored[0][1]))
                        break

        # Merge reserved graph slots (capped so primary vector hits still appear in top-K)
        final_entries: list[dict] = []
        seen_cids: set[str] = set()
        for slot_role, cid in reserved_slots[: max(2, limit - 2)]:
            if cid in seen_cids or cid not in chunk_by_id:
                continue
            seen_cids.add(cid)
            meta = scored.get(cid) or {"score": 1.0, "vector_score": None, "anchor_hits": 0}
            final_entries.append({
                "chunk_id": cid,
                "artifact_id": chunk_by_id[cid]["artifact_id"],
                "scope": chunk_by_id[cid]["scope"],
                "project_id": chunk_by_id[cid]["project_id"],
                "env": chunk_by_id[cid]["env"],
                "status": chunk_by_id[cid]["status"],
                "text": chunk_by_id[cid]["chunk_text"],
                "raw_ref": chunk_by_id[cid]["raw_ref"],
                "occurred_at": chunk_by_id[cid]["occurred_at"],
                "origin": slot_role,
                "vector_score": meta["vector_score"],
            })

        for cid in ranked_ids:
            if len(final_entries) >= limit:
                break
            if cid in seen_cids:
                continue
            seen_cids.add(cid)
            c = chunk_by_id[cid]
            meta = scored[cid]
            final_entries.append({
                "chunk_id": cid,
                "artifact_id": c["artifact_id"],
                "scope": c["scope"],
                "project_id": c["project_id"],
                "env": c["env"],
                "status": c["status"],
                "text": c["chunk_text"],
                "raw_ref": c["raw_ref"],
                "occurred_at": c["occurred_at"],
                "origin": meta["origin"],
                "vector_score": meta["vector_score"],
            })

        # Also fetch matching structured active claims for matched entities (honoring bi-temporal valid_at & known_at)
        related_claims: list[dict] = []
        for ent in matched_entities[:3]:
            ent_claims = self.store.list_active_claims(
                caller, subject_entity_id=ent["entity_id"], valid_at=valid_at, limit=8
            )
            if kat is not None:
                for ec in ent_claims:
                    hist_c = self.store.get_claim_at(caller, ec["scope"], ec["claim_key"], valid_at=valid_at, known_at=kat)
                    if hist_c is not None:
                        related_claims.append(hist_c)
            else:
                related_claims.extend(ent_claims)

        # 6. Clause-Level & Structured-Claim Evidence-Completeness Gate
        evidence_status, coverage_gaps = self._check_evidence_gate(q, matched_entities, final_entries, related_claims)

        return {
            "query": q,
            "semantic_mode": self.embedder.model_id if used_vector else "fts5_fallback",
            "rerank_used": rerank_used,
            "evidence_status": evidence_status,
            "coverage_gaps": coverage_gaps,
            "matched_entities": matched_entities,
            "graph_paths": graph_paths,
            "results": final_entries,
            "claims": related_claims[:8],
        }

    def _check_evidence_gate(
        self,
        query: str,
        matched_entities: list[dict],
        entries: list[dict],
        claims: list[dict],
    ) -> tuple[str, list[str]]:
        """Detect unanswerable attribute queries & cross-clause false-binding traps."""
        gaps: list[str] = []
        ent_aliases = [
            a.casefold()
            for e in matched_entities
            for a in (e["entity_id"], e["label"], *e["matched_aliases"])
        ]

        for gate_name, q_re, val_re in ATTRIBUTE_GATES:
            if not q_re.search(query):
                continue
            supported = False
            # Check structured claims first (exact subject binding!)
            for c in claims:
                if val_re.search((c.get("object_value") or "") + " " + (c.get("body") or "")):
                    supported = True
                    break
            # Check clause-level binding in top 3 retrieved texts (split by ；。; to defeat cross-clause traps!)
            if not supported:
                for entry in entries[:3]:
                    clauses = re.split(r"[。；;！!\n]+", entry["text"])
                    for clause in clauses:
                        cl = clause.casefold()
                        has_val = bool(val_re.search(clause))
                        has_ent = (not ent_aliases) or any(a in cl for a in ent_aliases)
                        if has_val and has_ent:
                            # Reject compound comma-clauses where another entity owns the value
                            sub_clauses = re.split(r"[，,]+", clause)
                            if len(sub_clauses) == 1:
                                supported = True
                                break
                            if any(val_re.search(sc) and ((not ent_aliases) or any(a in sc.casefold() for a in ent_aliases))
                                   for sc in sub_clauses):
                                supported = True
                                break
                    if supported:
                        break
            if not supported:
                gaps.append(f"missing_verified_attribute:{gate_name}")

        if gaps:
            return "insufficient_evidence", gaps
        if not entries and not claims:
            return "no_match", ["no_matching_authorized_evidence"]
        return "sufficient", []

    def impact_analysis(self, caller: Caller, entity_name_or_id: str) -> dict:
        """Trace incoming/outgoing impact of an entity, separating hard deps from dev copies & history."""
        ents = self.store.resolve_entities(caller, entity_name_or_id, exact_only=True)
        if not ents:
            ents = self.store.resolve_entities(caller, entity_name_or_id, exact_only=False)
        if not ents:
            return {"entity": None, "hard_dependents": [], "soft_or_dev_copies": [], "historical": [], "outgoing": []}

        target = ents[0]
        eid = target["entity_id"]
        incoming = self.store.get_relations(caller, eid, direction="in", status="active")
        outgoing = self.store.get_relations(caller, eid, direction="out", status="active")

        hard_deps, soft_deps, historical = [], [], []
        for r in incoming:
            if r["rel_type"] == "former_runs_on":
                historical.append(r)
            elif r["rel_type"] in HARD_DEP_RELS:
                hard_deps.append(r)
            else:
                soft_deps.append(r)

        return {
            "entity": target,
            "hard_dependents": hard_deps,
            "soft_or_dev_copies": soft_deps,
            "historical": historical,
            "outgoing": outgoing,
        }

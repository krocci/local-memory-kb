from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from local_kb.embeddings import LocalHashEmbedder
from local_kb.models import Caller, PKBError
from local_kb.projects import ProjectEntry, ProjectRegistry
from local_kb.service import PKBService
from local_kb.storage_sqlite import SQLiteStore


class CoreAndRetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteStore(":memory:")
        self.owner = Caller(
            principal="owner",
            read_scopes=frozenset({"ops", "dev", "personal"}),
            write_scopes=frozenset({"ops", "dev", "personal"}),
            max_visibility="local_secret",
        )
        self.embedder = LocalHashEmbedder(dims=128)
        self.registry = ProjectRegistry([
            ProjectEntry(
                project_id="billing-api",
                name="Billing API",
                scope="dev",
                entity_id="billing-api",
                roots=("D:/Work/billing-api",),
                related_entities=("node-prod-1",),
            )
        ])
        self.service = PKBService(self.store, registry=self.registry, embedder=self.embedder)

    def tearDown(self) -> None:
        self.store.close()

    def test_claim_revisions_optimistic_lock_and_privacy(self) -> None:
        r1 = self.service.write_claim(
            self.owner,
            scope="dev",
            claim_key="db-port",
            expected_revision=0,
            tier="formal",
            status="active",
            predicate="port",
            body="Billing API connects to PostgreSQL on port 5432.",
            source_ref="test/1",
            project_id="billing-api",
        )
        self.assertEqual(r1["revision"], 1)

        with self.assertRaises(PKBError) as cm:
            self.service.write_claim(
                self.owner,
                scope="dev",
                claim_key="db-port",
                expected_revision=0,
                tier="formal",
                status="active",
                predicate="port",
                body="Conflict write",
                source_ref="test/2",
                project_id="billing-api",
            )
        self.assertEqual(cm.exception.code, "REVISION_CONFLICT")

        r2 = self.service.write_claim(
            self.owner,
            scope="dev",
            claim_key="db-port",
            expected_revision=1,
            tier="formal",
            status="active",
            predicate="port",
            body="Billing API connects to PostgreSQL on port 5433.",
            source_ref="test/3",
            project_id="billing-api",
        )
        self.assertEqual(r2["revision"], 2)
        hist = self.service.get_history(self.owner, "dev", "db-port")
        self.assertEqual(len(hist), 2)
        self.assertEqual(hist[0]["revision"], 2)

        # local_secret isolation
        self.service.write_claim(
            self.owner,
            scope="personal",
            claim_key="secret-note",
            expected_revision=0,
            tier="memory",
            status="active",
            predicate="note",
            body="Private local secret note 998877",
            source_ref="test/secret",
            visibility="local_secret",
        )
        non_secret_caller = Caller(
            principal="reader",
            read_scopes=frozenset({"dev", "personal"}),
            write_scopes=frozenset(),
            max_visibility="personal",
        )
        self.assertIsNone(self.service.get_claim(non_secret_caller, "personal", "secret-note"))
        self.assertIsNotNone(self.service.get_claim(self.owner, "personal", "secret-note"))

    def test_two_hop_graph_impact_and_attribute_gate(self) -> None:
        self.store.upsert_entity(self.owner, "billing-api", "dev", "service", "Billing API", aliases=["billing", "计费服务"])
        self.store.upsert_entity(self.owner, "node-prod-1", "ops", "host", "Prod Node 1", aliases=["prod-1", "生产节点1"])
        self.store.upsert_entity(self.owner, "node-dev-1", "ops", "host", "Dev Node 1", aliases=["dev-1"])

        self.store.register_source(self.owner, "docs", "project_docs", "Docs", "ops", "project")
        art1 = self.store.ingest_artifact(
            self.owner,
            source_id="docs",
            native_event_id="doc-deploy",
            body_text="计费服务 billing-api 生产部署在 node-prod-1，执行 systemctl reload billing 生效。",
            scope="ops",
            visibility="project",
            project_id="billing-api",
            embedding=self.embedder.embed(["计费服务 billing-api 生产部署在 node-prod-1，执行 systemctl reload billing 生效。"])[0],
            embedding_model=self.embedder.model_id,
        )
        art2 = self.store.ingest_artifact(
            self.owner,
            source_id="docs",
            native_event_id="doc-node-ops",
            body_text="node-prod-1 生产节点1 运维手册：变更前运行 pg_dump 备份，异常时切换回滚目录。",
            scope="ops",
            visibility="project",
            project_id="billing-api",
            embedding=self.embedder.embed(["node-prod-1 生产节点1 运维手册：变更前运行 pg_dump 备份，异常时切换回滚目录。"])[0],
            embedding_model=self.embedder.model_id,
        )

        self.store.upsert_relation(
            self.owner, scope="dev", src_entity_id="billing-api", rel_type="runs_on", dst_entity_id="node-prod-1",
            env="prod", evidence_chunk_id=art1["chunk_id"], evidence_note="prod deployment",
        )
        self.store.upsert_relation(
            self.owner, scope="dev", src_entity_id="billing-api", rel_type="dev_copy_on", dst_entity_id="node-dev-1",
            env="dev", evidence_chunk_id=art2["chunk_id"], evidence_note="dev copy",
        )

        res = self.service.search(self.owner, "计费服务生产部署在哪个节点，怎么备份回滚？")
        self.assertEqual(res["evidence_status"], "sufficient")
        self.assertTrue(any(p["dst"] == "node-prod-1" for p in res["graph_paths"]))

        imp = self.service.impact(self.owner, "node-prod-1")
        self.assertEqual(len(imp["hard_dependents"]), 1)
        self.assertEqual(imp["hard_dependents"][0]["src_entity_id"], "billing-api")

        # Unanswerable attribute trap (rack_ticket missing)
        trap = self.service.search(self.owner, "node-prod-1 的机柜编号是多少？")
        self.assertEqual(trap["evidence_status"], "insufficient_evidence")
        self.assertIn("missing_verified_attribute:rack_ticket", trap["coverage_gaps"])

    def test_project_auto_discovery_git_and_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "MyAwesomeApp"
            sub_dir = repo_dir / "src" / "api"
            sub_dir.mkdir(parents=True)
            (repo_dir / ".git").mkdir()

            reg = ProjectRegistry(auto_discover=True)
            proj, kind = reg.resolve_cwd(sub_dir)
            self.assertIsNotNone(proj)
            assert proj is not None
            self.assertEqual(kind, "auto_git")
            self.assertEqual(proj.project_id, "myawesomeapp")

            plain_dir = Path(tmp) / "plain_tool"
            plain_dir.mkdir()
            proj2, kind2 = reg.resolve_cwd(plain_dir)
            self.assertIsNotNone(proj2)
            assert proj2 is not None
            self.assertEqual(kind2, "auto_dir")
            self.assertEqual(proj2.project_id, "plain_tool")

            # Home directory itself should not become a fake project
            proj_home, kind_home = reg.resolve_cwd(Path.home())
            self.assertIsNone(proj_home)
            self.assertEqual(kind_home, "none")


if __name__ == "__main__":
    unittest.main()

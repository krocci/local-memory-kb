from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from local_kb.backfill import backfill_claude_code_history, backfill_codex_history
from local_kb.embeddings import LocalHashEmbedder
from local_kb.models import Caller
from local_kb.projects import ProjectEntry, ProjectRegistry
from local_kb.storage_sqlite import SQLiteStore


class DualBackfillTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = SQLiteStore(":memory:")
        self.owner = Caller(
            principal="owner",
            read_scopes=frozenset({"ops", "dev", "personal"}),
            write_scopes=frozenset({"ops", "dev", "personal"}),
            max_visibility="local_secret",
        )
        self.embedder = LocalHashEmbedder(dims=64)

    def tearDown(self) -> None:
        self.store.close()

    def test_codex_backfill_guardian_filter_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / ".codex"
            sdir = cdir / "sessions"
            sdir.mkdir(parents=True)
            tid_ok = "11111111-1111-1111-1111-111111111111"
            tid_guard = "22222222-2222-2222-2222-222222222222"

            rollout_ok = sdir / f"rollout-2026-12-20T10-00-00-{tid_ok}.jsonl"
            lines = [
                json.dumps({"type": "session_meta", "payload": {"id": tid_ok, "cwd": "D:/Work/demo-app"}}),
                json.dumps({
                    "type": "response_item", "timestamp": "2026-12-20T10:01:00Z",
                    "payload": {"type": "message", "role": "user", "content": [{"text": "请记住项目 demo-app 使用 Postgres 17。"}]},
                }),
                json.dumps({
                    "type": "response_item", "timestamp": "2026-12-20T10:01:05Z",
                    "payload": {"type": "message", "role": "assistant", "content": [{"text": "好的，已记录 demo-app 使用 Postgres 17。"}]},
                }),
                json.dumps({
                    "type": "response_item", "timestamp": "2026-12-20T10:02:00Z",
                    "payload": {"type": "message", "role": "user", "content": [{"text": "这段不要记住，只是随便聊聊。"}]},
                }),
                json.dumps({
                    "type": "response_item", "timestamp": "2026-12-20T10:02:05Z",
                    "payload": {"type": "message", "role": "assistant", "content": [{"text": "明白，不会存入记忆。"}]},
                }),
                "{broken json line",
            ]
            rollout_ok.write_text("\n".join(lines) + "\n", encoding="utf-8")

            rollout_guard = sdir / f"rollout-2026-12-20T10-03-00-{tid_guard}.jsonl"
            rollout_guard.write_text(json.dumps({"type": "session_meta", "payload": {"id": tid_guard}}) + "\n", encoding="utf-8")

            con = sqlite3.connect(str(cdir / "state_5.sqlite"))
            con.execute("CREATE TABLE threads (id TEXT, rollout_path TEXT, created_at TEXT, updated_at TEXT, source TEXT, cwd TEXT)")
            con.execute("INSERT INTO threads VALUES (?, ?, '2026-12-20', '2026-12-20', 'vscode', 'D:/Work/demo-app')", (tid_ok, str(rollout_ok)))
            con.execute("INSERT INTO threads VALUES (?, ?, '2026-12-20', '2026-12-20', 'guardian', 'D:/Work/demo-app')", (tid_guard, str(rollout_guard)))
            con.commit()
            con.close()

            reg = ProjectRegistry([ProjectEntry(project_id="demo-app", name="Demo App", scope="dev", roots=("D:/Work/demo-app",))])
            cov = backfill_codex_history(
                self.store, self.owner, reg, cdir,
                batch_id="codex-b1", embedder=self.embedder,
            )
            self.assertEqual(cov["excluded_guardian"], 1)
            self.assertEqual(cov["artifacts_ingested"], 1)
            self.assertEqual(cov["turns_opt_out"], 1)
            self.assertTrue(any("malformed_json_lines" in w for w in cov["parse_warnings"]))

            rb = self.store.rollback_batch(self.owner, "codex-b1")
            self.assertEqual(rb["exclusive_artifacts_removed"], 1)

    def test_claude_code_backfill_sidechain_filter_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cl_dir = Path(tmp) / ".claude"
            pdir = cl_dir / "projects" / "d--work-web-portal"
            pdir.mkdir(parents=True)
            sess_file = pdir / "sess-abc-001.jsonl"
            entries = [
                {
                    "type": "user", "sessionId": "sess-abc-001", "cwd": "D:/Work/web-portal",
                    "timestamp": "2026-12-21T08:00:00Z", "isSidechain": False,
                    "message": {"role": "user", "content": "Web Portal 前端打包工具统一切换为 Vite 6。"},
                },
                {
                    "type": "assistant", "sessionId": "sess-abc-001", "cwd": "D:/Work/web-portal",
                    "timestamp": "2026-12-21T08:00:10Z", "isSidechain": False,
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "name": "Read", "input": {"path": "package.json"}},
                            {"type": "text", "text": "已确认切换到 Vite 6，并保留 pnpm scripts。"},
                        ],
                    },
                },
                {
                    "type": "user", "sessionId": "sess-abc-001", "cwd": "D:/Work/web-portal",
                    "timestamp": "2026-12-21T08:01:00Z", "isSidechain": True,
                    "message": {"role": "user", "content": "Sidechain noise should be skipped."},
                },
                {
                    "type": "user", "sessionId": "sess-abc-001", "cwd": "D:/Work/web-portal",
                    "timestamp": "2026-12-21T08:02:00Z", "isSidechain": False,
                    "message": {"role": "user", "content": "我的身份证号是 110101199001011234，不要上传云端。"},
                },
                {
                    "type": "assistant", "sessionId": "sess-abc-001", "cwd": "D:/Work/web-portal",
                    "timestamp": "2026-12-21T08:02:05Z", "isSidechain": False,
                    "message": {"role": "assistant", "content": "好的，仅保留本地。"},
                },
            ]
            sess_file.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")

            reg = ProjectRegistry(auto_discover=True)
            cov = backfill_claude_code_history(
                self.store, self.owner, reg, cl_dir,
                batch_id="claude-b1", embedder=self.embedder,
            )
            self.assertEqual(cov["threads_processed"], 1)
            self.assertEqual(cov["sidechains_skipped"], 1)
            self.assertEqual(cov["artifacts_ingested"], 2)
            self.assertEqual(cov["turns_local_only"], 1)
            self.assertEqual(cov["turns_cloud_ok"], 1)

            # Verify rollback cleanly deletes both artifacts
            rb = self.store.rollback_batch(self.owner, "claude-b1")
            self.assertEqual(rb["exclusive_artifacts_removed"], 2)


if __name__ == "__main__":
    unittest.main()

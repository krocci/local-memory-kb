from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from local_kb.models import Caller
from local_kb.redactor import screen_turn
from local_kb.service import PKBService
from local_kb.setup_clients import init_workspace
from local_kb.storage_sqlite import SQLiteStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_hook_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AllClientHooksTests(unittest.TestCase):
    def test_redactor_privacy_and_secret_scrubbing(self) -> None:
        scr_secret = screen_turn(
            "配置 api_key=sk-proj-1234567890abcdef 和代码\n```python\nprint('hi')\n```",
            "收到，已完成配置。",
        )
        self.assertEqual(scr_secret.route, "cloud_ok")
        self.assertIn("[REDACTED_", scr_secret.user_text)
        self.assertIn("[CODE_BLOCK lang=python lines=1]", scr_secret.user_text)
        self.assertNotIn("sk-proj-1234567890abcdef", scr_secret.user_text)

        scr_optout = screen_turn("本轮不要记住：随便测试一下", "好的")
        self.assertEqual(scr_optout.route, "opt_out")

        scr_pii = screen_turn("家庭住址：北京市朝阳区XX路", "已记录")
        self.assertEqual(scr_pii.route, "local_only")

    def test_claude_code_hook_recall_stop_flush_and_guard(self) -> None:
        mod = _load_hook_module("hooks/claude_code_hook.py", "claude_code_hook_mod")
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            init_workspace(config_path=cfg_path, embedder="local-hash")
            db_path = Path(tmp) / "data" / "kb.sqlite"

            # Seed one claim so recall triggers on technical anchor
            store = SQLiteStore(db_path)
            owner = Caller(
                principal="owner",
                read_scopes=frozenset({"dev", "ops", "personal"}),
                write_scopes=frozenset({"dev", "ops", "personal"}),
                max_visibility="local_secret",
            )
            svc = PKBService(store)
            svc.write_claim(
                owner, scope="dev", claim_key="redis-port", expected_revision=0,
                tier="formal", status="active", predicate="port",
                body="order-service uses redis-cache on port 6380",
                source_ref="seed", project_id="order-service",
            )
            store.close()

            spawned = []
            # 1. UserPromptSubmit triggers local recall
            res = mod.handle_claude_event(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "cc-sess-1",
                    "cwd": str(Path(tmp) / "order-service"),
                    "prompt": "查一下 order-service 的 redis-cache 端口",
                },
                config_path=str(cfg_path),
                spawn_flush_fn=lambda: spawned.append(1),
            )
            self.assertIsNotNone(res)
            ctx = res["hookSpecificOutput"]["additionalContext"]
            self.assertIn("6380", ctx)

            # 2. Stop reads transcript_path and stages ready=1
            transcript = Path(tmp) / "cc-sess-1.jsonl"
            transcript.write_text(
                "\n".join([
                    json.dumps({"type": "user", "message": {"role": "user", "content": "查一下 order-service 的 redis-cache 端口"}}),
                    json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "端口是 6380，位于本地缓存层。"}]}}),
                ]) + "\n",
                encoding="utf-8",
            )
            mod.handle_claude_event(
                {
                    "hook_event_name": "Stop",
                    "session_id": "cc-sess-1",
                    "cwd": str(Path(tmp) / "order-service"),
                    "transcript_path": str(transcript),
                },
                config_path=str(cfg_path),
                spawn_flush_fn=lambda: spawned.append(1),
            )
            self.assertGreaterEqual(len(spawned), 1)

            flushed = mod.flush_only(config_path=str(cfg_path))
            self.assertEqual(flushed, 1)

            # 3. PreToolUse guard
            g_read = mod.evaluate_claude_guard({"tool_name": "mcp__local_kb__search"})
            self.assertEqual(g_read["hookSpecificOutput"]["permissionDecision"], "allow")
            g_write = mod.evaluate_claude_guard({"tool_name": "mcp__local_kb__write_claim"})
            self.assertEqual(g_write["hookSpecificOutput"]["permissionDecision"], "ask")

    def test_antigravity_and_codex_hooks_end_to_end(self) -> None:
        agy_mod = _load_hook_module("hooks/antigravity_hook.py", "agy_hook_mod")
        codex_mod = _load_hook_module("hooks/codex_hook.py", "codex_hook_mod")
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            init_workspace(config_path=cfg_path, embedder="local-hash")

            # Antigravity PreInvocation -> Stop -> flush
            spawned = []
            out_pre = agy_mod.handle_event(
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "conv-1",
                    "invocationNum": 0,
                    "initialNumSteps": 0,
                    "cwd": str(Path(tmp) / "alpha-app"),
                    "lastUserInput": "<USER_REQUEST>我们给 alpha-app 约定用 pytest 跑测试</USER_REQUEST>",
                },
                config_path=str(cfg_path),
                spawn_flush_fn=lambda: spawned.append("agy"),
            )
            self.assertIsInstance(out_pre, dict)

            tr = Path(tmp) / "transcript.jsonl"
            tr.write_text(
                "\n".join([
                    json.dumps({"type": "USER_INPUT", "content": "我们给 alpha-app 约定用 pytest 跑测试"}),
                    json.dumps({"type": "PLANNER_RESPONSE", "source": "MODEL", "content": "好的，alpha-app 统一使用 pytest。"}),
                ]) + "\n",
                encoding="utf-8",
            )
            out_stop = agy_mod.handle_event(
                {
                    "hookEventName": "Stop",
                    "conversationId": "conv-1",
                    "cwd": str(Path(tmp) / "alpha-app"),
                    "terminationReason": "NO_TOOL_CALL",
                    "transcriptPath": str(tr),
                },
                config_path=str(cfg_path),
                spawn_flush_fn=lambda: spawned.append("agy"),
            )
            self.assertEqual(out_stop, {"decision": "allow"})
            self.assertEqual(agy_mod.flush_only(config_path=str(cfg_path)), 1)

            # Antigravity guard
            g_ask = agy_mod.evaluate_guard({"toolCall": {"name": "call_mcp_tool", "args": {"ServerName": "local_kb", "ToolName": "write_claim"}}})
            self.assertEqual(g_ask["decision"], "ask")
            g_allow = agy_mod.evaluate_guard({"toolCall": {"name": "call_mcp_tool", "args": {"ServerName": "local_kb", "ToolName": "remember"}}})
            self.assertEqual(g_allow["decision"], "allow")

            # Codex flush_only runs cleanly with zero pending rows
            self.assertEqual(codex_mod.flush_only(config_path=str(cfg_path)), 0)


if __name__ == "__main__":
    unittest.main()

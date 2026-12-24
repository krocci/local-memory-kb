from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from local_kb.api import make_http_server
from local_kb.cli import main as cli_main
from local_kb.embeddings import LocalHashEmbedder
from local_kb.mcp_server import PKBMCPServer
from local_kb.models import Caller
from local_kb.projects import ProjectRegistry
from local_kb.service import PKBService
from local_kb.setup_clients import generate_client_config
from local_kb.storage_sqlite import SQLiteStore


class MCPApiAndCLITests(unittest.TestCase):
    def test_mcp_server_tools_and_readonly_guard(self) -> None:
        store = SQLiteStore(":memory:")
        try:
            rw_caller = Caller(
                principal="owner",
                read_scopes=frozenset({"dev", "personal"}),
                write_scopes=frozenset({"dev", "personal"}),
                max_visibility="local_secret",
            )
            ro_caller = Caller(
                principal="reader",
                read_scopes=frozenset({"dev", "personal"}),
                write_scopes=frozenset(),
                max_visibility="personal",
            )
            svc = PKBService(store, registry=ProjectRegistry(), embedder=LocalHashEmbedder(64))
            mcp = PKBMCPServer(svc, rw_caller)

            init_resp = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}})
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "local-memory-kb")

            tools_resp = mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
            self.assertIn("remember", tool_names)
            self.assertIn("search", tool_names)
            self.assertEqual(len(tool_names), 10)

            rem = mcp.call_tool("remember", {
                "scope": "dev", "project_id": "web-ui", "subject": "Node版本",
                "predicate": "要求", "body": "web-ui 需要 Node.js 22 LTS",
            })
            self.assertFalse(rem["isError"])
            rem_data = json.loads(rem["content"][0]["text"])
            self.assertEqual(rem_data["revision"], 1)

            rev = mcp.call_tool("revise_memory", {
                "scope": "dev", "claim_key": rem_data["claim_key"],
                "expected_revision": 1, "body": "web-ui 升级到 Node.js 22.14 LTS",
            })
            self.assertFalse(rev["isError"])

            sr = mcp.call_tool("search", {"query": "Node.js 22"})
            self.assertFalse(sr["isError"])
            self.assertIn("22.14", sr["content"][0]["text"])

            # Read-only caller cannot write
            mcp_ro = PKBMCPServer(svc, ro_caller)
            denied = mcp_ro.call_tool("remember", {"scope": "dev", "subject": "x", "predicate": "y", "body": "z"})
            self.assertTrue(denied["isError"])
            self.assertIn("WRITE_DISABLED", denied["content"][0]["text"])
        finally:
            store.close()

    def test_http_api_and_strict_csp_web_ui(self) -> None:
        store = SQLiteStore(":memory:")
        caller = Caller(
            principal="owner",
            read_scopes=frozenset({"dev", "ops", "personal"}),
            write_scopes=frozenset({"dev", "ops", "personal"}),
            max_visibility="local_secret",
        )
        svc = PKBService(store, registry=ProjectRegistry(), embedder=LocalHashEmbedder(64))
        srv = make_http_server(svc, caller, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/") as resp:
                html = resp.read().decode("utf-8")
                self.assertIn("script-src 'self'", resp.headers.get("Content-Security-Policy", ""))
                self.assertIn('/assets/app.js', html)
                self.assertNotIn("<script>", html)  # Zero inline script for strict CSP!

            with urllib.request.urlopen(f"{base}/assets/app.js") as resp:
                js = resp.read().decode("utf-8")
                self.assertIn("submitRemember", js)

            with urllib.request.urlopen(f"{base}/assets/styles.css") as resp:
                css = resp.read().decode("utf-8")
                self.assertIn("--accent", css)

            # POST /v1/remember + POST /v1/search
            req = urllib.request.Request(
                f"{base}/v1/remember",
                data=json.dumps({
                    "scope": "dev", "project_id": "shop-api",
                    "subject": "部署端口", "predicate": "监听", "body": "shop-api 监听 8088 端口",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["revision"], 1)

            # Reject evil cross-origin POST
            bad_req = urllib.request.Request(
                f"{base}/v1/search",
                data=json.dumps({"query": "8088"}).encode("utf-8"),
                headers={"Content-Type": "application/json", "Origin": "https://evil.example.com"},
            )
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(bad_req)
            self.assertEqual(cm.exception.code, 403)
        finally:
            srv.shutdown()
            srv.server_close()
            store.close()

    def test_cli_init_doctor_and_setup_client(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            rc = cli_main(["--config", str(cfg_path), "init", "--embedder", "ollama", "--ollama-model", "bge-m3"])
            self.assertEqual(rc, 0)
            self.assertTrue(cfg_path.is_file())
            self.assertTrue((Path(tmp) / "data" / "kb.sqlite").is_file())

            rc2 = cli_main(["--config", str(cfg_path), "doctor"])
            self.assertEqual(rc2, 0)

            for client in ("codex", "claude-code", "antigravity"):
                gen = generate_client_config(client, config_path=cfg_path)
                self.assertEqual(gen["client"], client)
                self.assertIn("hooks_json", gen)


if __name__ == "__main__":
    unittest.main()

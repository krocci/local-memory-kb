from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch
import urllib.error

from local_kb.embeddings import CloudflareEmbedder, LocalHashEmbedder, OllamaEmbedder, OpenAICompatibleEmbedder
from local_kb.extractor import OpenAICompatibleExtractor, apply_extracted_claim_replay_safe, validate_extracted_claims
from local_kb.models import Caller
from local_kb.storage_sqlite import SQLiteStore


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class EmbeddersAndExtractorTests(unittest.TestCase):
    def test_local_hash_and_loopback_flags(self) -> None:
        h = LocalHashEmbedder(dims=64)
        vecs = h.embed(["hello world", "你好世界"])
        self.assertEqual(len(vecs), 2)
        self.assertEqual(len(vecs[0]), 64)
        self.assertFalse(h.is_remote_cloud)

        local_oai = OpenAICompatibleEmbedder(base_url="http://127.0.0.1:8000/v1", model="bge-m3")
        self.assertFalse(local_oai.is_remote_cloud)

        remote_oai = OpenAICompatibleEmbedder(api_key="test-key", base_url="https://api.example.com/v1", model="embed-v1")
        self.assertTrue(remote_oai.is_remote_cloud)

    def test_openai_compatible_embedder_mocked(self) -> None:
        emb = OpenAICompatibleEmbedder(api_key="k", base_url="https://api.example.com/v1", model="embed-small", dims=3)
        fake_resp = _FakeHTTPResponse({
            "data": [
                {"index": 1, "embedding": [0.0, 1.0, 0.0]},
                {"index": 0, "embedding": [1.0, 0.0, 0.0]},
            ]
        })
        with patch("urllib.request.urlopen", return_value=fake_resp) as m:
            vecs = emb.embed(["first", "second"])
            self.assertEqual(vecs, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            req = m.call_args[0][0]
            self.assertEqual(req.full_url, "https://api.example.com/v1/embeddings")

    def test_ollama_embedder_batch_and_legacy_fallback(self) -> None:
        emb = OllamaEmbedder(base_url="http://127.0.0.1:11434", model="bge-m3")
        self.assertFalse(emb.is_remote_cloud)

        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse({"embeddings": [[0.1, 0.2], [0.3, 0.4]]})):
            vecs = emb.embed(["a", "b"])
            self.assertEqual(vecs, [[0.1, 0.2], [0.3, 0.4]])
            self.assertEqual(emb.dims, 2)

        # Fallback to /api/embeddings when /api/embed returns 404
        err_404 = urllib.error.HTTPError("http://127.0.0.1:11434/api/embed", 404, "Not Found", {}, io.BytesIO(b""))
        with patch(
            "urllib.request.urlopen",
            side_effect=[err_404, _FakeHTTPResponse({"embedding": [0.5, 0.6]})],
        ):
            vecs2 = emb.embed(["only-one"])
            self.assertEqual(vecs2, [[0.5, 0.6]])

    def test_cloudflare_embedder_mocked(self) -> None:
        emb = CloudflareEmbedder(account_id="acc123", api_token="tok456")
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse({"result": {"data": [[0.2, 0.8]]}})):
            vecs = emb.embed(["hello"])
            self.assertEqual(vecs, [[0.2, 0.8]])

    def test_extractor_strict_to_json_object_fallback_and_replay_safety(self) -> None:
        ext = OpenAICompatibleExtractor(
            base_url="http://127.0.0.1:11434/v1",
            primary_model="qwen2.5:7b",
            pace_seconds=0.0,
        )
        self.assertFalse(ext.is_remote_cloud)

        err_400 = urllib.error.HTTPError("http://127.0.0.1:11434/v1/chat/completions", 400, "Bad Request", {}, io.BytesIO(b""))
        ok_reply = _FakeHTTPResponse({
            "model": "qwen2.5:7b",
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "results": [{
                            "turn_id": 1,
                            "claims": [{
                                "tier": "decision",
                                "origin": "user",
                                "subject": "缓存层",
                                "predicate": "选型",
                                "object": "改用 Redis 7",
                                "env": "prod",
                                "action": "add",
                                "target_id": -1,
                                "verbatim_evidence": "我们决定生产缓存层改用 Redis 7",
                            }],
                        }]
                    })
                }
            }],
        })
        turn = {
            "turn_id": 1,
            "user": "我们决定生产缓存层改用 Redis 7。",
            "assistant": "好的，已记录。",
        }
        with patch("urllib.request.urlopen", side_effect=[err_400, ok_reply]):
            res = ext.extract_batch([turn])
        self.assertEqual(len(res["by_turn"][1]), 1)
        valid = validate_extracted_claims(turn, res["by_turn"][1])
        self.assertEqual(len(valid), 1)

        # Replay safety: newer claim cannot be overwritten by an older turn
        store = SQLiteStore(":memory:")
        try:
            owner = Caller(
                principal="owner",
                read_scopes=frozenset({"dev"}),
                write_scopes=frozenset({"dev"}),
                max_visibility="local_secret",
            )
            store.register_source(owner, "hist", "codex_history", "Hist", "dev", "personal")
            art_new = store.ingest_artifact(owner, source_id="hist", native_event_id="ev-new", body_text="我们决定生产缓存层改用 Redis 7。", scope="dev", visibility="personal")
            art_old = store.ingest_artifact(owner, source_id="hist", native_event_id="ev-old", body_text="以前使用旧版 Memcached。", scope="dev", visibility="personal")

            w_new = apply_extracted_claim_replay_safe(
                store, owner,
                scope="dev", project_id="demo", visibility="personal",
                artifact_id=art_new["artifact_id"], chunk_id=art_new["chunk_id"],
                occurred_at="2026-12-20T10:00:00Z", source_ref="s/new",
                extractor_ver="test", batch_id=None, claim=valid[0],
            )
            self.assertEqual(w_new["revision"], 1)

            older_claim = dict(valid[0], object="旧版 Memcached", verbatim_evidence="旧版 Memcached")
            w_old = apply_extracted_claim_replay_safe(
                store, owner,
                scope="dev", project_id="demo", visibility="personal",
                artifact_id=art_old["artifact_id"], chunk_id=art_old["chunk_id"],
                occurred_at="2026-12-10T10:00:00Z", source_ref="s/old",
                extractor_ver="test", batch_id=None, claim=older_claim,
            )
            self.assertTrue(w_old["replayed"])
            self.assertEqual(w_old["outcome"], "skipped_older_than_current")
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()

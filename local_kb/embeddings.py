"""Pluggable zero-dependency embedding & reranking adapters with strict model-space tagging.
Supports:
  - LocalHashEmbedder (zero-network deterministic fallback)
  - OpenAICompatibleEmbedder (OpenAI official, SiliconFlow, proxies, local vLLM/LM Studio)
  - OllamaEmbedder (100% local offline embeddings via Ollama /api/embed or /api/embeddings)
  - CloudflareEmbedder & CloudflareReranker (Workers AI @cf/baai/bge-m3)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import urllib.error
from urllib.parse import urlparse
import urllib.request


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def pack_vector(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> list[float]:
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob))


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class BaseEmbedder:
    model_id: str = "none"
    dims: int = 0
    is_remote_cloud: bool = False

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class LocalHashEmbedder(BaseEmbedder):
    """Deterministic zero-network embedder for offline fallback and unit tests."""

    is_remote_cloud: bool = False

    def __init__(self, dims: int = 256):
        self.model_id = f"local-hash-{dims}"
        self.dims = dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dims
            tokens = re.findall(r"[A-Za-z0-9_.-]{2,}|[\u3400-\u9fff]{1,2}", text.casefold())
            for chunk in re.findall(r"[\u3400-\u9fff]+", text):
                for i in range(len(chunk) - 1):
                    tokens.append(chunk[i : i + 2])
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dims
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class OpenAICompatibleEmbedder(BaseEmbedder):
    """OpenAI-compatible /v1/embeddings adapter (works with OpenAI, SiliconFlow, proxies, or local servers)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "text-embedding-3-small",
        dims: int = 1536,
        timeout: float = 15.0,
    ):
        resolved_base = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if resolved_base.endswith("/embeddings"):
            self._endpoint = resolved_base
        else:
            self._endpoint = f"{resolved_base}/embeddings"
        self.is_remote_cloud = not _is_loopback_url(self._endpoint)
        self._raw_model = model
        self.model_id = f"openai:{model}"
        self.dims = dims
        self._timeout = timeout
        key = (api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
        if not key and self.is_remote_cloud:
            raise ValueError("API key is required for remote OpenAI-compatible embeddings (set OPENAI_API_KEY or config)")
        self._api_key = key

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        body = json.dumps({"model": self._raw_model, "input": texts}, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(self._endpoint, data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        vectors = [item["embedding"] for item in sorted(payload["data"], key=lambda x: x["index"])]
        if vectors:
            self.dims = len(vectors[0])
        return vectors


class OllamaEmbedder(BaseEmbedder):
    """Local Ollama embedding adapter (supports batch /api/embed with fallback to legacy /api/embeddings)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str = "bge-m3",
        timeout: float = 30.0,
    ):
        raw_base = (base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip().rstrip("/")
        if not raw_base.startswith(("http://", "https://")):
            raw_base = "http://" + raw_base
        self._base_url = raw_base
        self._raw_model = model
        self.model_id = f"ollama:{model}"
        self.dims = 0
        self._timeout = timeout
        self.is_remote_cloud = not _is_loopback_url(self._base_url)

    def _embed_legacy_single(self, text: str) -> list[float]:
        body = json.dumps({"model": self._raw_model, "prompt": text}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/api/embeddings",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload["embedding"]

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        body = json.dumps({"model": self._raw_model, "input": texts}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/api/embed",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            vectors = payload.get("embeddings")
            if isinstance(vectors, list) and len(vectors) == len(texts):
                if vectors:
                    self.dims = len(vectors[0])
                return vectors
        except urllib.error.HTTPError as exc:
            if exc.code not in (404, 405):
                raise
        vectors = [self._embed_legacy_single(t) for t in texts]
        if vectors:
            self.dims = len(vectors[0])
        return vectors


class CloudflareEmbedder(BaseEmbedder):
    """Cloudflare Workers AI @cf/baai/bge-m3 adapter (1024 dims)."""

    is_remote_cloud: bool = True

    def __init__(
        self,
        account_id: str | None = None,
        api_token: str | None = None,
        model: str = "@cf/baai/bge-m3",
        dims: int = 1024,
        timeout: float = 15.0,
    ):
        self.model_id = f"cloudflare:{model}"
        self._raw_model = model
        self.dims = dims
        self._timeout = timeout
        self._account_id = (account_id or os.environ.get("CF_ACCOUNT_ID", "")).strip()
        self._api_token = (api_token or os.environ.get("CF_API_TOKEN", "")).strip()
        if not self._account_id or not self._api_token:
            raise ValueError("CF_ACCOUNT_ID and CF_API_TOKEN are required for CloudflareEmbedder")

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"https://api.cloudflare.com/client/v4/accounts/{self._account_id}/ai/run/{self._raw_model}"
        body = json.dumps({"text": texts}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_token}"},
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        vectors = payload["result"]["data"]
        if vectors:
            self.dims = len(vectors[0])
        return vectors


class CloudflareReranker:
    """Optional on-demand reranker for ambiguous top-K candidates with timeout fallback."""

    def __init__(self, account_id: str, api_token: str, model: str = "@cf/baai/bge-reranker-base", timeout: float = 2.0):
        self._url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
        self._token = api_token
        self._timeout = timeout

    def rerank(self, query: str, texts: list[str]) -> list[tuple[int, float]] | None:
        if not texts:
            return []
        body = json.dumps({"query": query, "contexts": [{"text": t} for t in texts]}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self._url,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._token}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            rows = payload["result"]["response"]
            return sorted([(int(r["id"]), float(r["score"])) for r in rows], key=lambda x: -x[1])
        except Exception:
            return None

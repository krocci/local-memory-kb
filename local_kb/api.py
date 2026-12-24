"""Zero-dependency hardened local HTTP REST API (/v1) + strict-CSP Web Review Console."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
from typing import Callable, Mapping
from urllib.parse import parse_qs, urlparse

from . import __version__
from .models import Caller, PKBError
from .service import PKBService
from .web_ui import WEB_UI_CSS, WEB_UI_HTML, WEB_UI_JS

STATUS_BY_ERROR = {
    "INVALID_ARGUMENT": 400,
    "UNAUTHORIZED": 401,
    "FORBIDDEN_SCOPE": 403,
    "FORBIDDEN_VISIBILITY": 403,
    "FORBIDDEN_ORIGIN": 403,
    "WRITE_DISABLED": 403,
    "NOT_FOUND": 404,
    "NAME_CONFLICT": 409,
    "REVISION_CONFLICT": 409,
    "IDEMPOTENCY_CONFLICT": 409,
    "TOMBSTONED_EVENT": 409,
    "PAYLOAD_TOO_LARGE": 413,
    "UNSUPPORTED_MEDIA_TYPE": 415,
}

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "connect-src 'self'; img-src 'self' data:; object-src 'none'; "
        "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    ),
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "private, no-store",
}


def _parse_int_param(qs: dict, name: str, default: int, *, minimum: int = 1, maximum: int = 100) -> int:
    raw_list = qs.get(name)
    if not raw_list:
        return default
    raw = str(raw_list[0]).strip()
    try:
        val = int(raw)
    except ValueError:
        raise PKBError("INVALID_ARGUMENT", f"Invalid integer parameter: {name}") from None
    if val < minimum or val > maximum:
        raise PKBError("INVALID_ARGUMENT", f"Parameter '{name}' must be between {minimum} and {maximum}")
    return val


def make_http_server(
    service: PKBService,
    caller: Caller | None = None,
    host: str = "127.0.0.1",
    port: int = 18910,
    bearer_token: str | None = None,
    auth_resolver: Callable[[Mapping[str, str]], Caller | None] | None = None,
    allowed_origins: frozenset[str] | None = None,
) -> ThreadingHTTPServer:
    """Create a hardened ThreadingHTTPServer bound locally by default."""

    class HardenedHTTPServer(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True
        request_queue_size = 32

    class Handler(BaseHTTPRequestHandler):
        timeout = 10.0

        def log_message(self, fmt: str, *args) -> None:
            return

        def _write_security_headers(self) -> None:
            for k, v in SECURITY_HEADERS.items():
                self.send_header(k, v)

        def _send_bytes(self, status: int, content_type: str, raw: bytes) -> None:
            self.send_response(status)
            self._write_security_headers()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def _resolve_caller(self) -> Caller | None:
            if auth_resolver is not None:
                return auth_resolver(self.headers)
            if bearer_token:
                if self.headers.get("Authorization", "") != f"Bearer {bearer_token}":
                    return None
                return caller
            return caller

        def _check_origin(self) -> None:
            origin = self.headers.get("Origin")
            if not origin:
                return
            host_hdr = self.headers.get("Host", "")
            allowed = set(allowed_origins or ())
            if host_hdr:
                allowed.add(f"http://{host_hdr}")
                allowed.add(f"https://{host_hdr}")
            if origin not in allowed:
                raise PKBError("FORBIDDEN_ORIGIN", "Cross-origin request rejected")

        def _read_json(self) -> dict:
            ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ct != "application/json":
                raise PKBError("UNSUPPORTED_MEDIA_TYPE", "Content-Type must be application/json")
            raw_len = self.headers.get("Content-Length", "0").strip()
            try:
                length = int(raw_len)
            except ValueError:
                raise PKBError("INVALID_ARGUMENT", "Invalid Content-Length header") from None
            if length <= 0:
                raise PKBError("INVALID_ARGUMENT", "Empty request body")
            if length > 2 * 1024 * 1024:
                raise PKBError("PAYLOAD_TOO_LARGE", "Request body exceeds 2 MiB limit")
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except ValueError as exc:
                raise PKBError("INVALID_ARGUMENT", "Invalid JSON body") from exc
            if not isinstance(body, dict):
                raise PKBError("INVALID_ARGUMENT", "JSON object required")
            return body

        def do_OPTIONS(self) -> None:
            try:
                self._check_origin()
                self.send_response(204)
                self._write_security_headers()
                self.send_header("Allow", "GET, POST, OPTIONS")
                self.send_header("Content-Length", "0")
                self.end_headers()
            except PKBError as exc:
                self._send_json(STATUS_BY_ERROR.get(exc.code, 403), {"code": exc.code, "message": exc.message})

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            req_caller = self._resolve_caller()
            if req_caller is None:
                self._send_json(401, {"code": "UNAUTHORIZED", "message": "Authentication required"})
                return

            if parsed.path in ("/", "/ui"):
                self._send_bytes(200, "text/html; charset=utf-8", WEB_UI_HTML.encode("utf-8"))
                return
            if parsed.path == "/assets/styles.css":
                self._send_bytes(200, "text/css; charset=utf-8", WEB_UI_CSS.encode("utf-8"))
                return
            if parsed.path == "/assets/app.js":
                self._send_bytes(200, "application/javascript; charset=utf-8", WEB_UI_JS.encode("utf-8"))
                return

            qs = parse_qs(parsed.query)
            try:
                if parsed.path == "/v1/health":
                    self._send_json(200, {"status": "ok", "version": __version__})
                elif parsed.path == "/v1/stats":
                    self._send_json(200, service.stats(req_caller))
                elif parsed.path == "/v1/projects":
                    self._send_json(200, {"projects": service.list_projects(req_caller)})
                elif parsed.path == "/v1/context":
                    cwd = (qs.get("cwd") or [None])[0]
                    project_id = (qs.get("project_id") or [None])[0]
                    q = (qs.get("q") or [""])[0]
                    self._send_json(200, service.get_context(req_caller, cwd=cwd, project_id=project_id, query=q))
                elif parsed.path == "/v1/search":
                    q = (qs.get("q") or [""])[0]
                    limit = _parse_int_param(qs, "limit", 5, minimum=1, maximum=20)
                    project_id = (qs.get("project_id") or [None])[0]
                    valid_at = (qs.get("valid_at") or [None])[0]
                    self._send_json(200, service.search(req_caller, q, limit=limit, project_id=project_id, valid_at=valid_at))
                elif parsed.path == "/v1/related":
                    entity = (qs.get("entity") or [""])[0]
                    direction = (qs.get("direction") or ["both"])[0]
                    self._send_json(200, service.related(req_caller, entity, direction=direction))
                elif parsed.path == "/v1/impact":
                    entity = (qs.get("entity") or [""])[0]
                    self._send_json(200, service.impact(req_caller, entity))
                elif parsed.path == "/v1/claim":
                    scope = (qs.get("scope") or [""])[0]
                    key = (qs.get("key") or [""])[0]
                    valid_at = (qs.get("valid_at") or [None])[0]
                    known_at = (qs.get("known_at") or [None])[0]
                    self._send_json(200, {"claim": service.get_claim(req_caller, scope, key, valid_at=valid_at, known_at=known_at)})
                elif parsed.path == "/v1/claims/list":
                    scope = (qs.get("scope") or [None])[0]
                    tier = (qs.get("tier") or [None])[0]
                    project_id = (qs.get("project_id") or [None])[0]
                    status = (qs.get("status") or ["active"])[0]
                    limit = _parse_int_param(qs, "limit", 50, minimum=1, maximum=100)
                    self._send_json(200, {"claims": service.list_claims(
                        req_caller, scope=scope, tier=tier, project_id=project_id, status=status, limit=limit
                    )})
                elif parsed.path == "/v1/history":
                    scope = (qs.get("scope") or [""])[0]
                    key = (qs.get("key") or [""])[0]
                    limit = _parse_int_param(qs, "limit", 50, minimum=1, maximum=100)
                    self._send_json(200, {"revisions": service.get_history(req_caller, scope, key, limit=limit)})
                elif parsed.path == "/v1/batches":
                    self._send_json(200, {"batches": service.store.list_batches(req_caller)})
                else:
                    self._send_json(404, {"code": "NOT_FOUND", "message": "Unknown endpoint"})
            except PKBError as exc:
                self._send_json(STATUS_BY_ERROR.get(exc.code, 400), {"code": exc.code, "message": exc.message, "details": exc.details})
            except Exception as exc:
                sys.stderr.write(f"[local-kb-api GET {parsed.path}] {type(exc).__name__}\n")
                self._send_json(500, {"code": "INTERNAL_ERROR", "message": "Internal service error"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            req_caller = self._resolve_caller()
            if req_caller is None:
                self._send_json(401, {"code": "UNAUTHORIZED", "message": "Authentication required"})
                return

            try:
                self._check_origin()
                body = self._read_json()
                server_source_ref = (
                    f"http/{req_caller.principal}/{req_caller.grant_id}"
                    if req_caller.grant_id
                    else f"http/{req_caller.principal}"
                )
                if parsed.path == "/v1/search":
                    q = body.get("query", "")
                    limit = body.get("limit", 5)
                    if not isinstance(q, str):
                        raise PKBError("INVALID_ARGUMENT", "query must be a string")
                    if type(limit) is not int or limit < 1 or limit > 20:
                        raise PKBError("INVALID_ARGUMENT", "limit must be an integer between 1 and 20")
                    self._send_json(200, service.search(
                        req_caller,
                        q,
                        limit=limit,
                        scopes=body.get("scopes"),
                        project_id=body.get("project_id"),
                        valid_at=body.get("valid_at"),
                        include_obsolete=bool(body.get("include_obsolete", False)),
                    ))
                elif parsed.path == "/v1/claims":
                    allowed_keys = {
                        "scope", "claim_key", "expected_revision", "tier", "status", "predicate",
                        "body", "visibility", "project_id", "subject_entity_id", "object_value",
                        "env", "observed_on", "valid_from", "valid_until", "idempotency_key",
                        "source_ref", "index_chunk",
                    }
                    unknown = [k for k in body if k not in allowed_keys]
                    if unknown:
                        raise PKBError("INVALID_ARGUMENT", f"Unsupported parameter(s): {', '.join(sorted(unknown))}")
                    for req_k in ("scope", "claim_key", "expected_revision", "tier", "status", "predicate"):
                        if req_k not in body:
                            raise PKBError("INVALID_ARGUMENT", f"Missing required parameter: {req_k}")
                    args = {k: body[k] for k in body if k != "source_ref"}
                    args.setdefault("body", None)
                    args["source_ref"] = server_source_ref
                    self._send_json(200, service.write_claim(req_caller, **args))
                elif parsed.path == "/v1/remember":
                    allowed_keys = {
                        "scope", "subject", "predicate", "body", "visibility",
                        "project_id", "expected_revision", "idempotency_key", "source_ref",
                    }
                    unknown = [k for k in body if k not in allowed_keys]
                    if unknown:
                        raise PKBError("INVALID_ARGUMENT", f"Unsupported parameter(s): {', '.join(sorted(unknown))}")
                    for req_k in ("scope", "subject", "predicate", "body"):
                        if req_k not in body:
                            raise PKBError("INVALID_ARGUMENT", f"Missing required parameter: {req_k}")
                    args = {k: body[k] for k in body if k != "source_ref"}
                    args["source_ref"] = server_source_ref
                    self._send_json(200, service.remember(req_caller, **args))
                elif parsed.path == "/v1/batches/rollback":
                    bid = body.get("batch_id", "")
                    if not isinstance(bid, str) or not bid.strip():
                        raise PKBError("INVALID_ARGUMENT", "batch_id is required")
                    self._send_json(200, service.store.rollback_batch(req_caller, bid.strip()))
                else:
                    self._send_json(404, {"code": "NOT_FOUND", "message": "Unknown endpoint"})
            except PKBError as exc:
                self._send_json(STATUS_BY_ERROR.get(exc.code, 400), {"code": exc.code, "message": exc.message, "details": exc.details})
            except Exception as exc:
                sys.stderr.write(f"[local-kb-api POST {parsed.path}] {type(exc).__name__}\n")
                self._send_json(500, {"code": "INTERNAL_ERROR", "message": "Internal service error"})

    return HardenedHTTPServer((host, port), Handler)

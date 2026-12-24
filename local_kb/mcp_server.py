"""Unified stdio MCP JSON-RPC 2.0 server with strict JSON Schema validation."""
from __future__ import annotations

import json
import sys

from . import __version__
from .models import Caller, PKBError
from .service import PKBService

PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")


def _tool(name: str, description: str, properties: dict, required: list[str], *, write: bool = False) -> dict:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": not write, "destructiveHint": False},
    }


TOOLS = {
    entry["name"]: entry
    for entry in (
        _tool("get_context", "Resolve project from cwd or project_id and return active claims, relations, and optional search.",
              {"cwd": {"type": "string"}, "project_id": {"type": "string"}, "query": {"type": "string"}}, []),
        _tool("search", "Cross-project hybrid + typed-graph 2-hop search with SQL pre-filtering and evidence gating.",
              {"query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 20},
               "project_id": {"type": "string"}, "valid_at": {"type": "string"}}, ["query"]),
        _tool("related", "Inspect active typed relations for an entity by ID or alias.",
              {"entity": {"type": "string"}, "direction": {"type": "string", "enum": ["in", "out", "both"]}}, ["entity"]),
        _tool("impact", "Analyze downtime/change impact on an entity, separating hard dependencies from dev copies and history.",
              {"entity": {"type": "string"}}, ["entity"]),
        _tool("get_claim", "Fetch a versioned claim at optional valid_at and known_at bi-temporal timestamps.",
              {"scope": {"type": "string"}, "claim_key": {"type": "string"},
               "valid_at": {"type": "string"}, "known_at": {"type": "string"}}, ["scope", "claim_key"]),
        _tool("get_history", "List all revisions of a claim in descending order, including withdrawals.",
              {"scope": {"type": "string"}, "claim_key": {"type": "string"},
               "limit": {"type": "integer", "minimum": 1, "maximum": 100}}, ["scope", "claim_key"]),
        _tool("list_projects", "List registered and auto-discovered projects visible to the current caller.", {}, []),
        _tool("write_claim", "Create or revise a versioned claim with expected_revision optimistic lock.",
              {"scope": {"type": "string"}, "claim_key": {"type": "string"},
               "expected_revision": {"type": "integer", "minimum": 0},
               "tier": {"type": "string", "enum": ["formal", "memory", "candidate", "insight"]},
               "status": {"type": "string", "enum": ["active", "superseded", "conflicted", "withdrawn"]},
               "predicate": {"type": "string"}, "body": {"type": "string"},
               "visibility": {"type": "string", "enum": ["public", "project", "personal", "local_secret"]},
               "project_id": {"type": "string"}, "subject_entity_id": {"type": "string"},
               "object_value": {"type": "string"}, "env": {"type": "string"},
               "observed_on": {"type": "string"}, "idempotency_key": {"type": "string"}},
              ["scope", "claim_key", "expected_revision", "tier", "status", "predicate"], write=True),
        _tool("remember", "Record an explicit personal or project memory immediately.",
              {"scope": {"type": "string"}, "subject": {"type": "string"},
               "predicate": {"type": "string"}, "body": {"type": "string"},
               "visibility": {"type": "string", "enum": ["public", "project", "personal", "local_secret"]},
               "project_id": {"type": "string"}, "expected_revision": {"type": "integer", "minimum": 0},
               "idempotency_key": {"type": "string"}},
              ["scope", "subject", "predicate", "body"], write=True),
        _tool("revise_memory", "Revise an active memory claim with optimistic locking.",
              {"scope": {"type": "string"}, "claim_key": {"type": "string"},
               "expected_revision": {"type": "integer", "minimum": 1},
               "body": {"type": "string"}, "idempotency_key": {"type": "string"}},
              ["scope", "claim_key", "expected_revision", "body"], write=True),
    )
}


def validate_tool_args(schema: dict, args: object) -> dict:
    """Strictly validate MCP tool arguments against inputSchema."""
    if not isinstance(args, dict):
        raise PKBError("INVALID_ARGUMENT", "Tool arguments must be a JSON object")
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    for req in required:
        if req not in args or args[req] is None:
            raise PKBError("INVALID_ARGUMENT", f"Missing required parameter: {req}")
    if schema.get("additionalProperties") is False:
        unknown = [k for k in args if k not in props]
        if unknown:
            raise PKBError("INVALID_ARGUMENT", f"Unsupported parameter(s): {', '.join(sorted(unknown))}")
    cleaned: dict = {}
    for key, val in args.items():
        if val is None:
            continue
        spec = props.get(key) or {}
        t = spec.get("type")
        if t == "string":
            if not isinstance(val, str):
                raise PKBError("INVALID_ARGUMENT", f"Parameter '{key}' must be a string")
            if "minLength" in spec and len(val) < spec["minLength"]:
                raise PKBError("INVALID_ARGUMENT", f"Parameter '{key}' length must be >= {spec['minLength']}")
            if "maxLength" in spec and len(val) > spec["maxLength"]:
                raise PKBError("INVALID_ARGUMENT", f"Parameter '{key}' length must be <= {spec['maxLength']}")
        elif t == "integer":
            if type(val) is not int:
                raise PKBError("INVALID_ARGUMENT", f"Parameter '{key}' must be an integer")
            if "minimum" in spec and val < spec["minimum"]:
                raise PKBError("INVALID_ARGUMENT", f"Parameter '{key}' must be >= {spec['minimum']}")
            if "maximum" in spec and val > spec["maximum"]:
                raise PKBError("INVALID_ARGUMENT", f"Parameter '{key}' must be <= {spec['maximum']}")
        elif t == "boolean":
            if type(val) is not bool:
                raise PKBError("INVALID_ARGUMENT", f"Parameter '{key}' must be a boolean")
        if "enum" in spec and val not in spec["enum"]:
            raise PKBError("INVALID_ARGUMENT", f"Parameter '{key}' must be one of {spec['enum']}")
        cleaned[key] = val
    return cleaned


class PKBMCPServer:
    def __init__(self, service: PKBService, caller: Caller, *, source_ref: str = "mcp/local"):
        self.service = service
        self.caller = caller
        self.source_ref = source_ref

    @staticmethod
    def _result(payload: dict, *, error: bool = False) -> dict:
        return {
            "isError": error,
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        }

    def _effective_source_ref(self) -> str:
        if self.caller.grant_id:
            return f"mcp/{self.caller.principal}/{self.caller.grant_id}"
        return self.source_ref

    def call_tool(self, name: str, args: object) -> dict:
        if not isinstance(name, str) or name not in TOOLS:
            return self._result({"code": "INVALID_ARGUMENT", "message": f"Unknown tool: {name}"}, error=True)
        entry = TOOLS[name]
        is_write = not entry["annotations"]["readOnlyHint"]
        if is_write and not self.caller.write_scopes:
            return self._result({"code": "WRITE_DISABLED", "message": "Knowledge writes are disabled"}, error=True)
        try:
            clean = validate_tool_args(entry["inputSchema"], args)
            if name == "get_context":
                return self._result(self.service.get_context(self.caller, **clean))
            if name == "search":
                return self._result(self.service.search(self.caller, **clean))
            if name == "related":
                return self._result(self.service.related(self.caller, **clean))
            if name == "impact":
                return self._result(self.service.impact(self.caller, **clean))
            if name == "get_claim":
                return self._result({"claim": self.service.get_claim(self.caller, **clean)})
            if name == "get_history":
                return self._result({"revisions": self.service.get_history(self.caller, **clean)})
            if name == "list_projects":
                return self._result({"projects": self.service.list_projects(self.caller)})
            if name == "write_claim":
                if clean.get("status") != "withdrawn" and "body" not in clean:
                    raise PKBError("INVALID_ARGUMENT", "Parameter 'body' is required unless status='withdrawn'")
                clean.setdefault("body", None)
                return self._result(self.service.write_claim(self.caller, source_ref=self._effective_source_ref(), **clean))
            if name == "remember":
                return self._result(self.service.remember(self.caller, source_ref=self._effective_source_ref(), **clean))
            if name == "revise_memory":
                return self._result(self.service.revise_memory(self.caller, source_ref=self._effective_source_ref(), **clean))
            return self._result({"code": "INVALID_ARGUMENT", "message": "Unsupported tool"}, error=True)
        except PKBError as exc:
            return self._result({"code": exc.code, "message": exc.message, "details": exc.details}, error=True)
        except Exception:
            return self._result({"code": "SERVICE_UNAVAILABLE", "message": "Knowledge service error"}, error=True)

    def _handle_single(self, message: object) -> dict | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        if "id" not in message:
            return None
        req_id = message["id"]
        method = message.get("method")
        raw_params = message.get("params")
        if raw_params is None:
            params: dict = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params: object required"}}

        if method == "initialize":
            ver = params.get("protocolVersion", PROTOCOL_VERSIONS[-1])
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": ver if ver in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[-1],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "local-memory-kb", "version": __version__},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            tools = [t for t in TOOLS.values() if self.caller.write_scopes or t["annotations"]["readOnlyHint"]]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
        if method == "tools/call":
            if "name" not in params:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Missing tool name"}}
            return {"jsonrpc": "2.0", "id": req_id, "result": self.call_tool(params.get("name"), params.get("arguments") or {})}
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Method not found"}}

    def handle(self, message: object) -> dict | list[dict] | None:
        if isinstance(message, list):
            if not message:
                return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Empty batch"}}
            replies = [r for r in (self._handle_single(m) for m in message) if r is not None]
            return replies if replies else None
        return self._handle_single(message)

    def serve_stdio(self, stdin=None, stdout=None) -> None:
        in_stream = stdin or sys.stdin.buffer
        out_stream = stdout or sys.stdout
        for line in in_stream:
            try:
                msg = json.loads(line.decode("utf-8"))
            except ValueError:
                reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            else:
                reply = self.handle(msg)
            if reply is not None:
                print(json.dumps(reply, ensure_ascii=False), file=out_stream, flush=True)

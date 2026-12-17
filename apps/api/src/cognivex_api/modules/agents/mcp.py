"""A minimal Model Context Protocol (MCP) server over HTTP + JSON-RPC 2.0.

MCP standardises how AI applications (hosts/clients) discover and call external capabilities
(servers): tools, resources and prompts. Instead of writing an integration per model vendor,
Cognivex exposes its tools once and any MCP client can use them.

Implemented subset (spec revision 2025-06-18), JSON response mode of Streamable HTTP:
* `initialize` -> protocol version, capabilities, server info
* `notifications/initialized` -> no response (notifications have no `id`)
* `tools/list` -> name, description, JSON-Schema `inputSchema`
* `tools/call` -> `content: [{type: "text", text}]`, `isError` for tool failures
JSON-RPC errors: -32700 parse, -32600 invalid request, -32601 unknown method, -32602 bad params.

Security: authenticated by the same API key as the REST API (tenant + role); only READ-ONLY
tools are exposed. Side-effecting tools stay behind the agent's human-approval flow, because an
MCP client may be driven by a model that has read untrusted content.
"""

import json
from typing import Any

from sqlalchemy.orm import Session

from cognivex_api.core.security import Principal
from cognivex_api.modules.agents.tools import SPECIALISTS, validate_args
from cognivex_api.modules.rag.service import IndexCache

PROTOCOL_VERSION = "2025-06-18"
READ_ONLY = {
    name: t for tools in SPECIALISTS.values() for name, t in tools.items() if not t.side_effect
}


def _error(id_: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def handle(
    payload: Any, session: Session, principal: Principal, rag: IndexCache
) -> dict[str, Any] | None:
    if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0" or "method" not in payload:
        return _error(
            payload.get("id") if isinstance(payload, dict) else None, -32600, "invalid request"
        )
    method, id_, params = payload["method"], payload.get("id"), payload.get("params") or {}
    if "id" not in payload:  # notification: never answered
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": id_,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "cognivex", "version": "0.1.0"},
                "instructions": "Read-only Cognivex analytics and knowledge tools for your tenant.",
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": id_, "result": {}}
    if method == "tools/list":
        tools = [
            {"name": n, "description": t.spec.description, "inputSchema": t.spec.parameters}
            for n, t in READ_ONLY.items()
            if principal.role.rank >= t.min_role.rank
        ]
        return {"jsonrpc": "2.0", "id": id_, "result": {"tools": tools}}
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        tool = READ_ONLY.get(name) if isinstance(name, str) else None
        if tool is None or principal.role.rank < tool.min_role.rank:
            return _error(id_, -32602, f"unknown tool: {name}")
        if not isinstance(args, dict):
            return _error(id_, -32602, "arguments must be an object")
        try:
            args = validate_args(tool.spec, args)
            out = (
                tool.fn(session, principal, args, rag)
                if name == "search_knowledge"
                else tool.fn(session, principal, args)
            )
            return {
                "jsonrpc": "2.0",
                "id": id_,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, default=str)}],
                    "isError": False,
                },
            }
        except ValueError as exc:  # tool-level failure: reported to the model, not a protocol error
            return {
                "jsonrpc": "2.0",
                "id": id_,
                "result": {"content": [{"type": "text", "text": str(exc)}], "isError": True},
            }
    return _error(id_, -32601, f"method not found: {method}")

"""A minimal MCP server over stdio, standard library only (lesson 23).

The other half of the protocol: read JSON-RPC requests from stdin, write
responses to stdout, one per line. Anything else must go to stderr, or it
corrupts the protocol stream.

Try it with the agent: put this in ~/.hermes-lite/mcp.json
    {"mcpServers": {"demo": {"command": "python3", "args": ["/full/path/to/examples/mcp_demo_server.py"]}}}
"""

import json
import sys
from datetime import datetime, timezone

TOOLS = [
    {
        "name": "add",
        "description": "Add two numbers.",
        "inputSchema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]},
    },
    {
        "name": "word_count",
        "description": "Count words, lines and characters in a text.",
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    },
    {
        "name": "utc_now",
        "description": "Current UTC date and time in ISO 8601.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def call(name, args):
    if name == "add":
        return str(args["a"] + args["b"])
    if name == "word_count":
        t = args["text"]
        return json.dumps({"words": len(t.split()), "lines": len(t.splitlines()), "chars": len(t)})
    if name == "utc_now":
        return datetime.now(timezone.utc).isoformat(timespec="seconds")
    raise ValueError(f"unknown tool {name}")


def respond(req_id, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": req_id}
    msg["error" if error else "result"] = error or result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    method, req_id, params = req.get("method"), req.get("id"), req.get("params") or {}
    if req_id is None:
        continue  # notifications (e.g. notifications/initialized) get no response
    if method == "initialize":
        respond(req_id, {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                         "capabilities": {"tools": {}}, "serverInfo": {"name": "demo", "version": "1.0"}})
    elif method == "tools/list":
        respond(req_id, {"tools": TOOLS})
    elif method == "tools/call":
        try:
            text = call(params["name"], params.get("arguments") or {})
            respond(req_id, {"content": [{"type": "text", "text": text}], "isError": False})
        except Exception as exc:  # tool errors are results with isError, not protocol errors
            respond(req_id, {"content": [{"type": "text", "text": str(exc)}], "isError": True})
    elif method == "ping":
        respond(req_id, {})
    else:
        respond(req_id, error={"code": -32601, "message": f"Method not found: {method}"})

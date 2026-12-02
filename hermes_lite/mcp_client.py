"""Model Context Protocol client, from scratch (lesson 23).

MCP is the open standard for plugging tools into AI apps: write a tool server
once, and any MCP client (Claude, Cursor, Hermes, this agent) can use it. It's
JSON-RPC 2.0 over a transport. We implement the **stdio** transport: launch
the server as a subprocess and exchange one JSON message per line.

    client                                   server (subprocess)
      ── initialize {protocolVersion, capabilities, clientInfo} ──►
      ◄─ result {protocolVersion, capabilities, serverInfo} ──────
      ── notifications/initialized (no id = notification) ───────►
      ── tools/list ─────────────────────────────────────────────►
      ◄─ {tools: [{name, description, inputSchema}]} ────────────
      ── tools/call {name, arguments} ───────────────────────────►
      ◄─ {content: [{type: "text", text: ...}], isError} ────────

Requests carry an ``id``; responses echo it. Because the server may also
send US requests (e.g. ping) and notifications at any time, a reader thread
routes every incoming line: responses wake the waiting caller, requests get
answered.

Each MCP tool is registered in our registry as ``mcp__<server>__<tool>``: the
agent loop doesn't know or care that it's remote. Its output is treated as
untrusted (lesson 22).

Config (same shape as Claude Desktop and Hermes), ``<home>/mcp.json``:
    {"mcpServers": {"demo": {"command": "python3", "args": ["examples/mcp_demo_server.py"]}}}
"""

from __future__ import annotations

import itertools
import json
import os
import queue
import subprocess
import threading
from pathlib import Path

from hermes_lite.tools.registry import ToolContext, registry

PROTOCOL_VERSION = "2025-06-18"


class MCPError(Exception):
    pass


class MCPClient:
    def __init__(self, name: str, command: str, args: list[str] | None = None, env: dict | None = None, cwd: str | None = None, timeout: float = 30.0):
        self.name, self.timeout = name, timeout
        self.proc = subprocess.Popen(
            [command, *(args or [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # servers log to stderr; don't let it fill a pipe and block
            text=True,
            bufsize=1,
            env={**os.environ, **(env or {})},
            cwd=cwd,
        )
        self._ids = itertools.count(1)
        self._pending: dict[int, queue.Queue] = {}
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read_loop, daemon=True, name=f"mcp-{name}")
        self._reader.start()
        self.server_info: dict = {}
        self.tools: list[dict] = []

    # ---- transport ------------------------------------------------------------------
    def _send(self, message: dict) -> None:
        with self._lock:
            if self.proc.stdin is None or self.proc.poll() is not None:
                raise MCPError(f"MCP server {self.name!r} is not running")
            self.proc.stdin.write(json.dumps(message) + "\n")
            self.proc.stdin.flush()

    def _read_loop(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue  # not protocol traffic
            if "id" in msg and ("result" in msg or "error" in msg):  # a response to one of our requests
                waiter = self._pending.pop(msg["id"], None)
                if waiter:
                    waiter.put(msg)
            elif "id" in msg and "method" in msg:  # the server is asking us something
                if msg["method"] == "ping":
                    self._send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
                else:
                    self._send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "Method not found"}})
            # else: a notification (e.g. notifications/tools/list_changed); ignored in this minimal client
        for waiter in list(self._pending.values()):  # server exited: unblock everyone waiting
            waiter.put({"error": {"code": -32000, "message": "server exited"}})

    def request(self, method: str, params: dict | None = None) -> dict:
        req_id = next(self._ids)
        waiter: queue.Queue = queue.Queue(maxsize=1)
        self._pending[req_id] = waiter
        self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
        try:
            msg = waiter.get(timeout=self.timeout)
        except queue.Empty:
            self._pending.pop(req_id, None)
            raise MCPError(f"{self.name}: {method} timed out after {self.timeout}s") from None
        if "error" in msg:
            raise MCPError(f"{self.name}: {method} failed: {msg['error'].get('message')}")
        return msg["result"]

    def notify(self, method: str, params: dict | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    # ---- protocol ---------------------------------------------------------------------
    def initialize(self) -> MCPClient:
        result = self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "hermes-lite", "version": "0.1.0"},
        })
        self.server_info = result.get("serverInfo", {})
        self.notify("notifications/initialized")
        tools, cursor = [], None
        while True:  # tools/list is paginated
            page = self.request("tools/list", {"cursor": cursor} if cursor else {})
            tools.extend(page.get("tools", []))
            cursor = page.get("nextCursor")
            if not cursor:
                break
        self.tools = tools
        return self

    def call_tool(self, name: str, arguments: dict) -> str:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        parts = []
        for item in result.get("content", []):
            if item.get("type") == "text":
                parts.append(item["text"])
            else:
                parts.append(f"[{item.get('type')} content omitted]")
        if result.get("structuredContent") is not None and not parts:
            parts.append(json.dumps(result["structuredContent"]))
        text = "\n".join(parts)
        if result.get("isError"):
            return json.dumps({"error": text or "tool reported an error"})
        return text

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()  # stdio shutdown: close stdin, then wait, then terminate
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.terminate()


def register_mcp_tools(client: MCPClient) -> list[str]:
    """Expose every tool of an initialized MCP server through our registry."""
    names = []
    for tool in client.tools:
        full = f"mcp__{client.name}__{tool['name']}"
        schema = tool.get("inputSchema") or {"type": "object", "properties": {}}

        def handler(ctx: ToolContext, _tool=tool["name"], **arguments) -> str:
            return client.call_tool(_tool, arguments)

        registry.unregister(full)  # reconnecting replaces old registrations
        registry.register(full, "mcp", f"[MCP server {client.name}] {tool.get('description', '')}", schema, handler)
        names.append(full)
    return names


def load_mcp_servers(home: Path) -> list[MCPClient]:
    """Start every server listed in <home>/mcp.json. A broken server is skipped, not fatal."""
    config = home / "mcp.json"
    if not config.is_file():
        return []
    clients = []
    for name, spec in (json.loads(config.read_text()).get("mcpServers") or {}).items():
        try:
            client = MCPClient(name, spec["command"], spec.get("args"), spec.get("env"), spec.get("cwd")).initialize()
            register_mcp_tools(client)
            clients.append(client)
        except Exception as exc:  # noqa: BLE001
            print(f"[mcp] could not start server {name!r}: {exc}")
    return clients

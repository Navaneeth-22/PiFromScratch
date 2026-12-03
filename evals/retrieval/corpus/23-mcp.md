# Lesson 23: Model Context Protocol (MCP), client and server from scratch

**Code:** [`mcp_client.py`](../hermes_lite/mcp_client.py) · [`examples/mcp_demo_server.py`](../examples/mcp_demo_server.py) · **Tests:** `tests/test_platform.py` (MCP section)

MCP is the open standard for connecting tools and data to AI applications. Write a tool server
once, and every MCP client (Claude Desktop and Claude Code, Cursor, VS Code, Hermes Agent, this
agent) can use it. Interviews ask about it because every company building agents is wiring up
MCP servers.

## The protocol in one screen

JSON-RPC 2.0 messages over a transport. **stdio**: launch the server as a subprocess, one JSON
object per line on stdin/stdout. (The other transport, *Streamable HTTP*, is for remote servers.)

```
→ {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{...}}}
← {"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"demo"}}}
→ {"jsonrpc":"2.0","method":"notifications/initialized"}                    (no id: a notification, no reply)
→ {"jsonrpc":"2.0","id":2,"method":"tools/list"}
← {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"add","description":"...","inputSchema":{...}}]}}
→ {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"add","arguments":{"a":2,"b":40}}}
← {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"42"}],"isError":false}}
```

Beyond tools, servers can offer **resources** (readable data, like files or DB rows) and
**prompts** (templates), and clients can offer **sampling** (the server asks the client's LLM to
generate) and **roots**. Our client implements the tools part, which is what most servers use.

## Client implementation details worth explaining

- **A reader thread routes every incoming line.** Responses (have `id` + `result`/`error`) wake the
  caller waiting on that id; *requests from the server* (like `ping`) get answered; notifications
  are ignored. You can't just "write a request, read the next line": messages can arrive in any order.
- **Timeouts everywhere.** A hung server must not hang the agent: `request()` waits on a queue with
  a timeout, and if the server process exits, every pending waiter is released with an error (tested).
- **stderr goes to DEVNULL.** Servers log to stderr; an unread pipe buffer fills up and the server
  blocks forever. A classic subprocess bug.
- **Pagination**: `tools/list` returns `nextCursor`; loop until it's absent.
- **Tool errors vs protocol errors**: a failing tool returns a *result* with `isError: true` (the
  model should see it and adapt); protocol errors are JSON-RPC `error` objects.
- **Graceful shutdown**: close stdin, wait, then terminate.

## Integrating with the agent

`register_mcp_tools` registers each tool as `mcp__<server>__<tool>` in the same registry as
built-in tools. The agent loop doesn't change. Configure servers in `~/.hermes-lite/mcp.json`
(the same shape Claude Desktop and Hermes use):

```json
{"mcpServers": {"demo": {"command": "python3", "args": ["/abs/path/examples/mcp_demo_server.py"]}}}
```

Security (lesson 22): MCP output is spotlighted as untrusted, and a permissions rule like
`{tool: "mcp__*", action: ask}` gates third-party tools. Tool **descriptions** are prompt text
too: a malicious server can inject instructions through them ("tool poisoning"). Only install
servers you trust, and pin their versions.

## MCP vs built-in tools vs CLIs

Mario Zechner, author of the minimalist pi coding agent, argues MCP servers bloat context: 20+ tool schemas loaded every
turn. Hermes supports MCP but filters which tools get loaded. Know the trade-off: MCP gives
standardisation and reuse; each tool schema costs tokens on every request (a reason for tool
search / lazy loading at scale); a CLI plus a README the agent reads on demand is cheaper but
non-standard.

## Interview questions

1. What problem does MCP solve? How is it different from OpenAI-style function calling?
   (Function calling = how a model *requests* a tool; MCP = how tools are *discovered and served*
   across apps.)
2. Walk through the lifecycle of an MCP stdio session.
3. What are the security risks of connecting third-party MCP servers?
4. You have 300 MCP tools. What breaks, and what do you do? (Context cost, selection accuracy →
   tool search / routing / per-task toolsets.)

## Exercises

1. Add `resources/list` and `resources/read` to the client and expose them as a tool.
2. Write an MCP server that wraps the knowledge base (`knowledge_search`), and use it from
   another MCP client.
3. Implement the Streamable HTTP transport.

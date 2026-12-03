# Lesson 24: Serving an agent: HTTP API, streaming, concurrency

**Code:** [`server.py`](../hermes_lite/server.py) · **Tests:** `tests/test_platform.py` (server section)

```bash
uv sync --extra server
HERMES_SERVER_TOKEN=change-me uv run hermes-lite serve --port 8000

SID=$(curl -s -X POST localhost:8000/v1/sessions -H 'Authorization: Bearer change-me' | jq -r .session_id)
curl -N -X POST localhost:8000/v1/sessions/$SID/messages \
     -H 'Authorization: Bearer change-me' -H 'Content-Type: application/json' \
     -d '{"content": "what files are here?"}'
```

```
event: tool_start
data: {"tool": "terminal", "arguments": "{\"command\": \"ls\"}"}

event: text
data: {"delta": "There are three files"}

event: done
data: {"answer": "There are three files: ...", "session_id": "...", "trace_id": "..."}
```

## API design

| Endpoint | Purpose |
|---|---|
| `POST /v1/sessions` | create a session |
| `POST /v1/sessions/{id}/messages` | run one turn, streamed as SSE |
| `GET /v1/sessions/{id}/messages` | conversation history |
| `GET /health` | liveness for load balancers |

**Why SSE?** One-way server→client streaming over plain HTTP. It's what OpenAI and Anthropic use,
it passes through most proxies and load balancers, the browser `EventSource` API supports it, and
it's simpler than WebSockets, which you need only for true bidirectional traffic (voice,
interrupts mid-stream).

## The sync/async bridge

The agent loop is synchronous and slow (seconds to minutes per turn). FastAPI is async. Running
the turn on the event loop would block every other request. So each turn runs in a **worker
thread**, and agent callbacks push events into an `asyncio.Queue` via
`loop.call_soon_threadsafe(...)`, because asyncio objects aren't thread-safe. The SSE generator
awaits the queue. This bridge pattern appears in any service wrapping blocking SDKs.

## Concurrency control

- **Per-session lock → 409 Conflict.** Two simultaneous turns in one session would interleave
  messages and corrupt the history (and its tool-call pairing). One turn at a time per session.
- **Global semaphore → 429 + Retry-After.** Each turn holds a thread, memory and provider rate
  limit for a long time. Without a cap, a spike creates unbounded threads and a 429 storm upstream.
  Shed load early, with a retry hint (and the client side of lesson 15 handles it).
- **Auth** with `hmac.compare_digest` (constant-time comparison, so no timing side channel), and
  `serve` refuses to bind a public interface without a token.

## Stateless servers, stateful sessions

Agents live in an in-memory **LRU cache**; on a miss, the session is rebuilt from the database
(tested by clearing the cache mid-conversation). That means:

```
           ┌─► replica 1 ─┐
LB ────────┼─► replica 2 ─┼──► shared DB (sessions, messages)  +  shared memory/skills store
           └─► replica 3 ─┘    (Postgres in production; SQLite here)
```

Any replica can serve any session, so you scale horizontally and deploy without losing
conversations. What would still need work for real production:

- SQLite → Postgres (concurrent writers across machines); per-session locks → a distributed lock
  or queue (Redis), so two replicas can't run the same session at once.
- Long turns → a job queue (Celery, RQ, or a durable workflow engine like Temporal), with the
  HTTP request only subscribing to events. That survives client disconnects and server restarts.
- Per-user workspaces and memory (multi-tenancy). Our demo shares one workspace and one memory
  store across sessions, which is fine for one user and wrong for many.
- Human approvals over HTTP: park the turn and expose `POST /approvals/{id}`. We deny instead.
- Rate limits and token budgets per API key.

## Interview questions

1. Design the backend for a ChatGPT-style product. How do you stream, store and scale conversations?
2. SSE vs WebSockets vs long polling for LLM streaming?
3. What happens if the client disconnects mid-turn? If the server restarts?
4. How do you prevent one user from exhausting your provider quota?
5. How do you run blocking code from an async web framework?

## Exercises

1. Add an OpenAI-compatible `POST /v1/chat/completions` endpoint, so any OpenAI SDK can talk to
   your agent.
2. Add per-token-budget rate limiting per API key (reuse `TokenBucket` from lesson 15).
3. Move turns onto a background job queue and make `/messages` reconnectable with `Last-Event-ID`.

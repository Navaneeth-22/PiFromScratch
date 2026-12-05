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

event: tool_end
data: {"tool": "terminal", "result": "{\"exit_code\": 0, \"output\": \"README.md\\nmain.py\\nutils.py\"}"}

event: text
data: {"delta": "There are three files"}

event: done
data: {"answer": "There are three files: ...", "session_id": "...", "trace_id": "..."}
```

So far Hermes Lite has been a program one person runs in a terminal. A product is different: a web
app, a Slack bot or a mobile client talks to your agent over the network, many users at once, each
turn taking anywhere from two seconds to several minutes, while servers restart and clients drop
their connections.

This lesson wraps the agent in a 212-line HTTP service. The code is short, but every line answers a
question that comes up in "design a ChatGPT-style backend" interviews: how do you stream tokens?
How do you run slow blocking code inside an async server? What happens when the same user sends two
messages at once, or a thousand users arrive in a spike? Where does the conversation live, so any
server can continue it?

## What you'll learn

- The API shape for a conversational agent, and why turns are streamed rather than returned.
- Server-Sent Events: the wire format, and why it beats WebSockets for this job.
- The sync/async bridge: running a blocking agent turn from FastAPI without freezing the server.
- Two concurrency limits (per-session lock, global semaphore) and the status codes they map to.
- Stateless servers with stateful sessions: the LRU cache backed by the database.
- Auth, client disconnects, failures mid-turn, and what's still missing for real production.

## 1. The API

| Endpoint | Purpose | Notes |
|---|---|---|
| `POST /v1/sessions` | create a session | returns `{"session_id": ...}` |
| `POST /v1/sessions/{id}/messages` | run one turn | streamed as SSE |
| `GET /v1/sessions/{id}/messages` | conversation history | user and assistant messages only |
| `GET /health` | liveness | for load balancers; no auth |

Design choices worth defending:

- **Sessions are explicit resources.** The client creates a session once and sends messages to it.
  The server holds the history, so clients don't resend the whole conversation each turn (as they do
  with stateless chat-completion APIs). That's essential for an agent: the history contains tool calls
  and results the client never saw.
- **`/v1/` prefix.** You will change the API. Versioning from day one lets old clients keep working.
- **History filters to `user` and `assistant`.** Tool results can be huge and contain file contents;
  the system prompt is private. The test checks a turn that called `write_file` returns roles
  `["user", "assistant", "assistant"]`: the user message, the assistant message carrying the tool call,
  and the final answer.

### Why stream?

An agent turn can take a minute: several LLM calls, each with tool calls in between. A
request/response API would show a spinner for that whole minute, and many proxies and load balancers
time out idle connections after 30-60 seconds. Streaming fixes both: the user sees progress (tool
calls as they start, text as it's generated) and the connection carries data the whole time.

The event types map one-to-one onto the agent callbacks from lesson 5:

| Event | Callback | Payload |
|---|---|---|
| `text` | `on_text` | `{"delta": "..."}`, a fragment of the answer |
| `reasoning` | `on_reasoning` | a fragment of reasoning (models that expose it) |
| `tool_start` | `on_tool_start` | tool name and arguments (truncated to 2,000 chars) |
| `tool_end` | `on_tool_end` | tool name and result (unwrapped, truncated) |
| `notice` | `on_notice` | e.g. "Compressed context: 40 -> 12 messages", a budget stop, review results |
| `done` | end of turn | final answer, session id, trace id |
| `error` | exception | error message |

The `done` event carries the **trace id** (lesson 16): when a user reports a bad answer, support can
jump straight to the trace of that exact turn.

`tool_end` sends `unwrap(r)`: the `<untrusted_data>` wrapper (lesson 22) is for the model, not the
UI.

## 2. Server-Sent Events

SSE is one long HTTP response with `Content-Type: text/event-stream`. The server writes blocks of
`field: value` lines, each block ending with a blank line:

```python
def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
```

The client parses blocks as they arrive. The browser has a built-in `EventSource` API, and every
HTTP library can read a streamed body. The test's parser is four lines: split on blank lines, split
each line on `": "`.

### SSE vs WebSockets vs long polling

| | SSE | WebSockets | Long polling |
|---|---|---|---|
| Direction | server → client | both | server → client (simulated) |
| Protocol | plain HTTP | upgrade to a separate protocol | plain HTTP |
| Proxies, load balancers, auth middleware | work as for any HTTP request | need explicit support | work |
| Reconnect | built into `EventSource` (`Last-Event-ID`) | do it yourself | inherent |
| Fits | token streaming, progress events | voice, collaborative editing, interrupts mid-stream | legacy clients |

An LLM turn is "client sends one message, server streams many events back", which is exactly SSE's
shape. OpenAI's and Anthropic's APIs both stream this way. Choose WebSockets only when the client
must send data *during* the stream: audio, or "stop" buttons that need sub-second effect (though a
separate `POST /cancel` usually works fine).

Two practical details: the response sets `Cache-Control: no-cache` so intermediaries don't hold
events back, and some reverse proxies buffer responses by default (nginx needs
`X-Accel-Buffering: no` or `proxy_buffering off`), which turns a stream into one late blob. If
streaming works locally and not in production, check buffering first.

## 3. The sync/async bridge

FastAPI runs on an **asyncio event loop**: one thread juggles thousands of connections, switching
between them whenever one `await`s. That only works if nothing blocks the thread. The agent loop is
the opposite of non-blocking: synchronous HTTP calls to the provider, subprocesses, file I/O, for up
to minutes. Call `agent.run_conversation()` directly in an `async def` handler and *every* request
on that server freezes until the turn ends, health checks included.

The fix is the standard bridge pattern: run the blocking work in a thread, and pass results back
through a thread-safe handoff.

```python
loop = asyncio.get_running_loop()
events: asyncio.Queue = asyncio.Queue()

def emit(event: str, data: dict) -> None:  # called from the worker thread
    loop.call_soon_threadsafe(events.put_nowait, (event, data))

agent.callbacks = AgentCallbacks(
    on_text=lambda d: emit("text", {"delta": d}),
    on_tool_start=lambda n, a: emit("tool_start", {"tool": n, "arguments": a[:2000]}),
    ...
    approve=lambda command, reason: False,  # nobody to ask over HTTP: deny risky calls
)

def work() -> None:
    try:
        answer = agent.run_conversation(body.content)
        emit("done", {"answer": answer, "session_id": session_id, "trace_id": agent.last_trace_id})
    except Exception as exc:
        agent.repair_history()
        emit("error", {"error": f"{type(exc).__name__}: {exc}"})
    finally:
        state.slots.release()
        lock.release()
        emit("_end", {})

threading.Thread(target=work, daemon=True, name=f"turn-{session_id}").start()

async def stream():
    while True:
        event, data = await events.get()
        if event == "_end":
            break
        yield sse(event, data)
```

The flow:

```
worker thread                         event loop thread
─────────────                         ─────────────────
agent calls on_text("Hel")
  emit → call_soon_threadsafe ──────► events.put_nowait(("text", ...))
                                      stream() wakes from await events.get()
                                      yields "event: text\ndata: ..." → socket
agent calls on_tool_start(...)
  emit ─────────────────────────────► ...
finally: emit("_end") ──────────────► stream() breaks, response ends
```

Why `call_soon_threadsafe` instead of calling `events.put_nowait` directly from the worker?
**asyncio objects aren't thread-safe.** `asyncio.Queue` assumes only the event loop's thread touches
it. Called from another thread, `put_nowait` may modify the queue without waking the coroutine
waiting in `get()`, so events sit there until something else happens to wake the loop. Worse, it's a
data race. `call_soon_threadsafe` schedules the call to run *on the loop's thread* and wakes the loop.
This bridge appears in every async service that wraps a blocking SDK.

`_end` is a sentinel, a private event type the stream uses to know the worker is finished. It's sent
in `finally`, so the stream ends even if the turn crashed.

One thread per turn is fine at the scale the semaphore allows (4 by default). At thousands of
concurrent turns you'd want an async agent loop instead (lesson 37), because threads cost memory
(each has its own stack) and the OS schedules them less efficiently than an event loop handles tasks.

## 4. Concurrency control

Two different limits protect two different things.

### Per-session lock → 409 Conflict

```python
lock = state.session_lock(session_id)
if not lock.acquire(blocking=False):
    raise HTTPException(409, "This session is already processing a message")
```

Suppose a user double-clicks Send, or two browser tabs share a session. Two turns would run on the
same agent at once, both appending to `agent.messages`:

```
turn A: user "fix the bug"      turn B: user "also add tests"
turn A: assistant tool_call t1
                                turn B: assistant tool_call t2
turn A: tool result t1
                                turn B: tool result t2
```

The history now interleaves two conversations, and depending on timing the provider rejects it
outright (a tool call not immediately followed by its result), which poisons the session for every
future turn. So one turn per session at a time. `acquire(blocking=False)` means the second request
fails fast with 409 rather than waiting: waiting would hold an HTTP connection open for minutes, and
the client usually wants to know so it can disable the Send button.

### Global semaphore → 429 Too Many Requests

```python
if not state.slots.acquire(blocking=False):
    lock.release()
    raise HTTPException(429, "Server is at capacity; retry shortly", headers={"Retry-After": "5"})
```

Each running turn holds a thread, the agent's memory, and a share of the provider's rate limit, for
a long time. Without a cap, a traffic spike creates unbounded threads, exhausts memory, and fires so
many provider requests that the provider starts returning 429s to *every* turn, so nobody gets
served. That's congestion collapse.

A **bounded semaphore** (`HERMES_MAX_CONCURRENT`, default 4) caps running turns. Over the cap, the
server **sheds load** immediately with 429 and a `Retry-After` hint. Rejecting quickly is kinder than
accepting work you can't finish: the client's retry logic (lesson 15) backs off, and a load balancer
can send the retry to a less busy replica.

Note the order and the cleanup: the session lock is taken first, and if the semaphore is full, the
lock is released before returning. Forgetting that release would lock the session forever after one
429. The test exercises both paths by holding the lock (expect 409) and then holding the only slot
(expect 429 with `retry-after: 5`).

How big should the cap be? Little's law (lesson 36): concurrent turns = arrival rate × turn duration.
At 0.5 turns per second and 20 seconds per turn, you need 10 slots. Too low and you reject traffic
you could serve; too high and you exceed the provider's rate limit or the machine's memory.

### A subtle detail: who releases the lock

The lock is acquired in the request handler (on the event loop thread) and released in `work()`'s
`finally` (on the worker thread). A plain `threading.Lock` allows that; an `RLock` wouldn't, because
it must be released by the thread that acquired it. The release lives in `finally` so a crashed turn
can never leave a session locked.

## 5. Stateless servers, stateful sessions

```python
def get_agent(self, session_id, user="default"):
    t = self.tenant(user)
    key = (user, session_id)                    # cache keys include the user
    with self.guard:
        cached = self.agents.get(key)
        if cached is not None:
            self.agents.move_to_end(key)
    # A cached agent is only valid if nobody else extended the session meanwhile.
    if cached is not None and t.sessions.count_messages(session_id) == cached.db_message_count:
        return cached
    if not t.sessions.exists(session_id):
        raise HTTPException(404, "Unknown session")   # also what another user's session looks like
    agent = self.new_agent(AgentCallbacks(), resume=session_id, user=user)  # miss or stale: rebuild
    self.remember(agent, user)
    return agent
```

The in-memory `agents` dict is only a **cache**. The source of truth is the session database (lesson
8), which already stores every message as the agent runs. On a cache miss, `resume()` rebuilds the
agent from stored messages. The cache is an LRU (`OrderedDict` + `move_to_end` + `popitem(last=False)`),
capped at 64 agents, so memory stays bounded however many sessions exist.

`test_server_resumes_evicted_sessions_from_the_database` proves it: one turn, then
`state.agents.clear()` (simulating eviction, a restart, or a request landing on a different
replica), then a second turn. The request sent to the model contains both user messages, "one" and
"two", so the history came from the database.

### A stale cache is a correctness bug, not a performance one

The first version returned any cached agent without checking it. Picture two replicas: replica 1 serves
turn 1 and caches the agent; the next request lands on replica 2, which rebuilds from the database and runs
turn 2; turn 3 goes back to replica 1, whose cached copy has never seen turn 2. It sends the model a history
missing a whole turn, then *appends* turn 3 to the database after it. The conversation forks silently.

The fix is cheap: the agent counts the messages it has written (`db_message_count`, incremented in `_append`
and set from the database on `resume`), and `get_agent` compares it with `count_messages(session_id)`, one
indexed `COUNT(*)`. Equal means nobody else touched the session; different means rebuild. This is optimistic
concurrency with a version number, the same idea as an ETag or a row version column.
`test_server_rebuilds_a_cached_agent_when_the_session_moved_on` appends a message behind the cache's back and
checks the next turn sees it. It doesn't remove the need for a per-session lock across replicas (two turns can
still run at once, below); it makes sure a replica never acts on an out-of-date view.

That property is what lets you scale horizontally:

```
           ┌─► replica 1 ─┐
LB ────────┼─► replica 2 ─┼──► shared DB (sessions, messages)  +  shared memory/skills store
           └─► replica 3 ─┘    (Postgres in production; SQLite here)
```

Any replica can serve any session. You can deploy by replacing replicas one at a time, autoscale on
load, and lose a machine without losing conversations. The cache just makes the common case fast.

But notice what the *per-session lock* does now: it's a `threading.Lock` in one process. Two
replicas could both run a turn on the same session. With multiple replicas you need a distributed
lock (a Redis lock with expiry, or a row lock in Postgres), or **sticky routing** that sends each
session to one replica (a hash of the session id at the load balancer).

## 6. Auth, disconnects and failures

**Auth.** A bearer token compared with `hmac.compare_digest`:

```python
supplied = (authorization or "").removeprefix("Bearer ").strip()
if not hmac.compare_digest(supplied, state.token):  # constant-time: no timing side channel
    raise HTTPException(401, "Invalid or missing bearer token")
```

**Users, not just a password.** With one shared token, everyone who has it shares one workspace, one memory
and one session list: user A can list, read and resume user B's sessions, and whatever A tells the agent to
"remember" is injected into B's system prompt. That's a data leak and a cross-user prompt-injection channel.
So the server also takes per-user tokens:

```bash
HERMES_SERVER_TOKENS="tok-a:alice,tok-b:bob" uv run hermes-lite serve
```

`auth` maps the token to a user (comparing every candidate with `compare_digest`), and every endpoint takes
`user: str = Depends(auth)`. `tenant(user)` gives each user their own home (`home/users/<user>`: sessions
database, memory, skills) and workspace (`workspace/<user>`), and the agent cache and session locks are keyed
by `(user, session_id)`. Asking for another user's session returns **404, not 403**: a 403 would confirm the
id exists. User names are validated against a strict pattern because they become directory names (a user
called `../alice` must not be possible). With only `HERMES_SERVER_TOKEN` set, the server runs in single-user
mode with the original layout. `test_server_users_cannot_see_each_others_sessions_or_memory` covers it.

This is *data* isolation. The agent's terminal still runs as the same OS user for everyone, so a determined
user can `cat ../bob/...` through the shell. Real multi-tenancy needs a sandbox per user (lesson 58).

A normal `==` on strings returns as soon as a character differs, so a wrong token with the right
first character takes slightly longer to reject than one with a wrong first character. With enough
measurements an attacker can recover the token one character at a time. `compare_digest` takes the
same time regardless of where the strings differ. And `serve()` refuses to bind anything but
localhost without a token: an agent API with terminal access on a public interface is a remote shell
for anyone who finds it.

**Approvals.** `approve=lambda command, reason: False`. In the CLI, a risky call (lesson 22) asks the
user. Over HTTP there's nobody to ask mid-stream, so risky calls are denied and the model is told so.
A real product would park the turn, emit an `approval_required` event, and resume when the client
calls `POST /approvals/{id}`.

**Client disconnects.** If the client goes away, the `stream()` generator is cancelled and nothing
more is written to the socket. The worker thread *keeps running* and finishes the turn, so the
history in the database stays consistent (no half-finished tool-call pairs). When the client
reconnects, `GET /messages` shows the completed turn. The cost: work continues for a user who left,
which you might bound with a cancellation flag.

**Failures mid-turn.** If the agent raises (the provider is down after all retries, say),
`repair_history()` fills in a result for any tool call left unanswered, so the next turn's request
is valid, and the client gets an `error` event instead of a hung stream.

## 7. What production would add

This server is honest about its limits. Each gap is a standard interview follow-up:

| Gap | Production answer |
|---|---|
| SQLite on one machine | Postgres (concurrent writers across replicas) |
| per-process session locks | distributed lock (Redis, Postgres advisory lock) or sticky routing |
| turns tied to an HTTP request | a durable job queue (lesson 39): the request enqueues the turn and subscribes to its events; survives restarts and disconnects |
| reconnecting loses missed events | number events (`id:` field), store them, replay from `Last-Event-ID` |
| per-user data, one shared OS user | per-user sandboxes (lesson 58) so the terminal can't reach another tenant's files |
| approvals denied | approval events + an approve endpoint |
| one global concurrency cap | per-key rate limits and token budgets (lesson 38) so one customer can't starve the rest |
| static per-user tokens in an env var | hashed API keys in a database, rotation, OAuth with scopes |

## Common mistakes

- **Blocking the event loop** by calling the agent inside `async def`. Every request freezes.
- **Touching asyncio objects from a thread** without `call_soon_threadsafe`.
- **No per-session serialization.** Concurrent turns corrupt history.
- **Unbounded concurrency.** A spike becomes memory exhaustion and a provider 429 storm.
- **Waiting instead of rejecting** when at capacity. Queued requests hold connections and time out anyway.
- **State only in process memory.** A restart loses every conversation, and you can't add replicas.
- **`==` for secrets.** Use constant-time comparison.
- **Response buffering in a proxy.** The stream arrives as one blob at the end.

## Key takeaways

- Stream agent turns with SSE: one-way, plain HTTP, built-in reconnect, proxy-friendly.
- Run blocking turns in worker threads; hand events to the loop with `call_soon_threadsafe`.
- One turn per session (409), a bounded number of turns overall (429 + Retry-After): fail fast.
- Keep state in the database and use memory as a cache; then any replica can serve any session.
- Know the production gaps: distributed locks, durable job queues, replayable events, multi-tenancy.

## Interview questions

1. **Design the backend for a ChatGPT-style product. How do you stream, store and scale conversations?**
   Sessions as resources; SSE for turns; messages persisted as they happen; stateless replicas behind a
   load balancer with a shared database and a cache; per-session serialization; bounded concurrency;
   long turns on a job queue.
2. **SSE vs WebSockets vs long polling for LLM streaming?** SSE fits one request, many events back,
   over plain HTTP with built-in reconnect. WebSockets for genuinely bidirectional streams (voice).
   Long polling only for legacy constraints.
3. **How do you run blocking code from an async web framework?** A thread pool or worker thread, with
   results handed back via a thread-safe mechanism (`call_soon_threadsafe`, `run_in_executor`); never
   block the event loop.
4. **What happens if the client disconnects mid-turn? If the server restarts?** Disconnect: streaming
   stops, the turn finishes, history stays consistent. Restart: in-flight turns are lost (fix: durable
   job queue); completed history survives in the database.
5. **Two requests arrive for the same session at once. What do you do?** Serialize per session; reject
   the second with 409 (or queue it explicitly). Across replicas, a distributed lock or sticky routing.
6. **How do you prevent one user from exhausting your provider quota?** Per-key rate limits and token
   budgets, fair queuing across tenants, and a global concurrency cap with load shedding.

## Exercises

1. Add an OpenAI-compatible `POST /v1/chat/completions` endpoint so any OpenAI SDK can talk to your agent.
   What do you do with the `messages` the client sends, given the server already has history?
2. Add per-key token-bucket rate limiting (reuse `TokenBucket` from lesson 15) and return 429 with an
   accurate `Retry-After`.
3. Number SSE events with `id:` lines, keep the last 1,000 events per session, and support reconnects
   with `Last-Event-ID`.
4. Implement parked approvals: emit `approval_required`, block the worker on an event, and add
   `POST /v1/approvals/{id}` that resolves it (with a timeout that denies).
5. Add `POST /v1/sessions/{id}/cancel` that stops a running turn at the next iteration.
6. Load-test the server with the fake LLM set to a 2-second delay and `HERMES_MAX_CONCURRENT=4`. At
   what request rate do 429s start? Does it match Little's law?

Next: [Lesson 25: Fine-tuning](25-fine-tuning.md)

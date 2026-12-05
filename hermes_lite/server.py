"""Serving the agent over HTTP (lesson 24).

    uv sync --extra server
    HERMES_SERVER_TOKEN=change-me uv run hermes-lite serve --port 8000

    curl -s -X POST localhost:8000/v1/sessions -H 'Authorization: Bearer change-me'
    curl -N -X POST localhost:8000/v1/sessions/<id>/messages \\
         -H 'Authorization: Bearer change-me' -H 'Content-Type: application/json' \\
         -d '{"content": "list the files here"}'

Streaming uses **Server-Sent Events** (SSE): one long HTTP response where the
server writes ``event: <type>\\ndata: <json>\\n\\n`` blocks as things happen.
It's what OpenAI/Anthropic use for streaming, works through most proxies, and
needs no websocket. Event types: text, reasoning, tool_start, tool_end,
notice, done, error. GET /demo serves a small browser UI over the API (lesson 55).

Engineering points (the interview part):
* **The agent is synchronous; the server is async.** Each turn runs in a
  worker thread; callbacks push events onto an asyncio queue with
  ``loop.call_soon_threadsafe`` (asyncio objects aren't thread-safe), and the
  SSE generator drains it.
* **One turn per session at a time** (per-session lock -> 409). Two
  concurrent turns would interleave messages and corrupt the history.
* **Bounded concurrency** (global semaphore -> 429 when full). An LLM turn
  can take minutes; without a cap, a traffic spike means unbounded threads,
  memory, and a provider rate-limit storm.
* **State lives in the database, not the process.** Agents are an in-memory
  LRU cache; a session missing from the cache is resumed from SessionDB. A
  cached agent is checked against the database before use (message count),
  so a session extended elsewhere is rebuilt instead of continuing from a
  stale copy. With a shared database (Postgres in real deployments) any
  replica can serve any session; per-session locks must then be distributed
  too (lesson 42).
* **Users are isolated.** With ``HERMES_SERVER_TOKENS`` each token maps to a
  user with its own memory, skills, sessions and workspace. Another user's
  session id is simply "unknown" (404), and session_search can't cross users.
* **No interactive approvals over HTTP**: risky tool calls are denied. A
  real product would park the turn and expose an approve/deny endpoint.
* **Client disconnects**: if the client goes away we stop streaming; the turn
  itself finishes in the background so the history stays consistent.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from hermes_lite.agent import AgentCallbacks, AIAgent
from hermes_lite.config import Config
from hermes_lite.memory import MemoryStore
from hermes_lite.security import unwrap
from hermes_lite.sessions import SessionDB
from hermes_lite.skills import SkillStore


class MessageIn(BaseModel):
    content: str


USER_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass
class Tenant:
    """Everything one user owns. Users never share memory, skills, sessions or files: one user's
    agent must not read another's memories or find their conversations through session_search."""

    user: str
    home: Path
    workspace: Path
    sessions: SessionDB
    memory: MemoryStore
    skills: SkillStore


@dataclass
class ServerState:
    cfg: Config
    workspace: Path
    token: str | None
    max_concurrent: int = 4
    cache_size: int = 64
    users: dict[str, str] | None = None  # token -> user id. Set it to serve several users, each isolated.
    tenants: dict[str, Tenant] = field(default_factory=dict)
    agents: OrderedDict = field(default_factory=OrderedDict)  # (user, session_id) -> AIAgent (LRU)
    locks: dict = field(default_factory=dict)  # (user, session_id) -> threading.Lock
    slots: threading.BoundedSemaphore = field(init=False)
    guard: threading.Lock = field(default_factory=threading.Lock)
    agent_kwargs: dict = field(default_factory=dict)  # extra AIAgent kwargs (tests inject a fake LLM)

    def __post_init__(self) -> None:
        self.slots = threading.BoundedSemaphore(self.max_concurrent)
        if not self.users:  # single-user mode: the classic layout, straight under HERMES_HOME
            default = self.tenant("default")
            self.sessions, self.memory, self.skills = default.sessions, default.memory, default.skills

    # ---- users -------------------------------------------------------------------------
    def user_for(self, supplied: str | None) -> str | None:
        """Map a bearer token to a user id (constant-time comparisons). None means unauthorised."""
        supplied = (supplied or "").removeprefix("Bearer ").strip()
        if self.users:
            match = None
            for token, user in self.users.items():  # check every token, so timing doesn't reveal which matched
                if hmac.compare_digest(supplied, token):
                    match = user
            return match
        if self.token is None or hmac.compare_digest(supplied, self.token):
            return "default"
        return None

    def tenant(self, user: str) -> Tenant:
        if not USER_ID.match(user):
            raise HTTPException(400, "Invalid user id")  # also blocks path traversal via the id
        with self.guard:
            if user in self.tenants:
                return self.tenants[user]
            if self.users:  # multi-user: one home and one workspace per user
                home, workspace = self.cfg.home / "users" / user, self.workspace / user
            else:
                home, workspace = self.cfg.home, self.workspace
            workspace.mkdir(parents=True, exist_ok=True)
            t = Tenant(user, home, workspace, SessionDB(home / "state.db"), MemoryStore(home), SkillStore(home))
            self.tenants[user] = t
            return t

    # ---- agents --------------------------------------------------------------------------
    def new_agent(self, callbacks: AgentCallbacks, resume: str | None = None, user: str = "default") -> AIAgent:
        t = self.tenant(user)
        agent = AIAgent(
            self.cfg, memory=t.memory, skills=t.skills, sessions=t.sessions, cwd=t.workspace,
            callbacks=callbacks, session_source="api", **self.agent_kwargs,
        )
        if resume:
            agent.resume(resume)
        return agent

    def get_agent(self, session_id: str, user: str = "default") -> AIAgent:
        t = self.tenant(user)
        key = (user, session_id)
        with self.guard:
            cached = self.agents.get(key)
            if cached is not None:
                self.agents.move_to_end(key)
        # A cached agent is only valid if nobody else extended the session meanwhile (another
        # replica, or a concurrent cache miss that built a second copy). The database is the
        # source of truth: if it holds more messages than this agent wrote, rebuild from it.
        if cached is not None and t.sessions.count_messages(session_id) == cached.db_message_count:
            return cached
        if not t.sessions.exists(session_id):
            raise HTTPException(404, "Unknown session")  # also what another user's session id looks like
        agent = self.new_agent(AgentCallbacks(), resume=session_id, user=user)  # miss or stale: rebuild
        self.remember(agent, user)
        return agent

    def remember(self, agent: AIAgent, user: str = "default") -> None:
        with self.guard:
            key = (user, agent.session_id)
            self.agents[key] = agent
            self.agents.move_to_end(key)
            while len(self.agents) > self.cache_size:
                self.agents.popitem(last=False)  # evict least recently used; it can be resumed later

    def session_lock(self, session_id: str, user: str = "default") -> threading.Lock:
        with self.guard:
            return self.locks.setdefault((user, session_id), threading.Lock())


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(state: ServerState) -> FastAPI:
    app = FastAPI(title="Hermes Lite API", version="0.1.0")

    def auth(authorization: str | None = Header(default=None)) -> str:
        user = state.user_for(authorization)
        if user is None:
            raise HTTPException(401, "Invalid or missing bearer token")
        return user

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": state.cfg.model, "active_sessions": len(state.agents)}

    @app.get("/demo", response_class=HTMLResponse)
    def demo() -> str:
        """A one-file demo UI over this API (lesson 84). It holds no data; the API calls it makes need the token."""
        return (Path(__file__).parent / "fde" / "demo.html").read_text(encoding="utf-8")

    @app.post("/v1/sessions")
    def create_session(user: str = Depends(auth)) -> dict:
        agent = state.new_agent(AgentCallbacks(), user=user)
        state.remember(agent, user)
        return {"session_id": agent.session_id}

    @app.get("/v1/sessions/{session_id}/messages")
    def history(session_id: str, user: str = Depends(auth)) -> dict:
        messages = state.tenant(user).sessions.load_messages(session_id)
        if not messages:
            raise HTTPException(404, "Unknown or empty session")
        return {"session_id": session_id, "messages": [m for m in messages if m["role"] in ("user", "assistant")]}

    @app.post("/v1/sessions/{session_id}/messages")
    async def send_message(session_id: str, body: MessageIn, user: str = Depends(auth)) -> StreamingResponse:
        agent = state.get_agent(session_id, user)
        lock = state.session_lock(session_id, user)
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "This session is already processing a message")
        if not state.slots.acquire(blocking=False):
            lock.release()
            raise HTTPException(429, "Server is at capacity; retry shortly", headers={"Retry-After": "5"})

        loop = asyncio.get_running_loop()
        events: asyncio.Queue = asyncio.Queue()

        def emit(event: str, data: dict) -> None:  # called from the worker thread
            loop.call_soon_threadsafe(events.put_nowait, (event, data))

        agent.callbacks = AgentCallbacks(
            on_text=lambda d: emit("text", {"delta": d}),
            on_reasoning=lambda d: emit("reasoning", {"delta": d}),
            on_tool_start=lambda n, a: emit("tool_start", {"tool": n, "arguments": a[:2000]}),
            on_tool_end=lambda n, a, r: emit("tool_end", {"tool": n, "result": unwrap(r)[:2000]}),  # wrapper is for the model
            on_notice=lambda m: emit("notice", {"message": m}),
            approve=lambda command, reason: False,  # nobody to ask over HTTP: deny risky calls
        )
        agent.ctx.approve = agent.callbacks.approve

        def work() -> None:
            try:
                answer = agent.run_conversation(body.content)
                emit("done", {"answer": answer, "session_id": session_id, "trace_id": agent.last_trace_id})
            except Exception as exc:  # noqa: BLE001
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

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    return app


def serve(cfg: Config, host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    # Several users: HERMES_SERVER_TOKENS="token1:alice,token2:bob". Each gets an isolated home and workspace.
    users = dict(
        pair.rsplit(":", 1) for pair in filter(None, (p.strip() for p in os.environ.get("HERMES_SERVER_TOKENS", "").split(",")))
    ) or None
    state = ServerState(
        cfg,
        workspace=Path(os.environ.get("HERMES_WORKSPACE", ".")).resolve(),
        token=os.environ.get("HERMES_SERVER_TOKEN"),
        max_concurrent=int(os.environ.get("HERMES_MAX_CONCURRENT", "4")),
        users=users,
    )
    if state.token is None and not users and host not in ("127.0.0.1", "localhost"):
        raise SystemExit("Refusing to listen on a public interface without HERMES_SERVER_TOKEN.")
    uvicorn.run(create_app(state), host=host, port=port)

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
  LRU cache; a session missing from the cache is resumed from SessionDB. With
  a shared database (Postgres in real deployments) any replica can serve any
  session, so the service scales horizontally.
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


@dataclass
class ServerState:
    cfg: Config
    workspace: Path
    token: str | None
    max_concurrent: int = 4
    cache_size: int = 64
    sessions: SessionDB = field(init=False)
    memory: MemoryStore = field(init=False)
    skills: SkillStore = field(init=False)
    agents: OrderedDict = field(default_factory=OrderedDict)  # session_id -> AIAgent (LRU)
    locks: dict = field(default_factory=dict)  # session_id -> threading.Lock
    slots: threading.BoundedSemaphore = field(init=False)
    guard: threading.Lock = field(default_factory=threading.Lock)
    agent_kwargs: dict = field(default_factory=dict)  # extra AIAgent kwargs (tests inject a fake LLM)

    def __post_init__(self) -> None:
        self.sessions = SessionDB(self.cfg.home / "state.db")
        self.memory = MemoryStore(self.cfg.home)
        self.skills = SkillStore(self.cfg.home)
        self.slots = threading.BoundedSemaphore(self.max_concurrent)

    def new_agent(self, callbacks: AgentCallbacks, resume: str | None = None) -> AIAgent:
        agent = AIAgent(
            self.cfg, memory=self.memory, skills=self.skills, sessions=self.sessions, cwd=self.workspace,
            callbacks=callbacks, session_source="api", **self.agent_kwargs,
        )
        if resume:
            agent.resume(resume)
        return agent

    def get_agent(self, session_id: str) -> AIAgent:
        with self.guard:
            if session_id in self.agents:
                self.agents.move_to_end(session_id)
                return self.agents[session_id]
        if not self.sessions.exists(session_id):
            raise HTTPException(404, "Unknown session")
        agent = self.new_agent(AgentCallbacks(), resume=session_id)  # cache miss: rebuild from the database
        self.remember(agent)
        return agent

    def remember(self, agent: AIAgent) -> None:
        with self.guard:
            self.agents[agent.session_id] = agent
            self.agents.move_to_end(agent.session_id)
            while len(self.agents) > self.cache_size:
                self.agents.popitem(last=False)  # evict least recently used; it can be resumed later

    def session_lock(self, session_id: str) -> threading.Lock:
        with self.guard:
            return self.locks.setdefault(session_id, threading.Lock())


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(state: ServerState) -> FastAPI:
    app = FastAPI(title="Hermes Lite API", version="0.1.0")

    def auth(authorization: str | None = Header(default=None)) -> None:
        if state.token is None:
            return
        supplied = (authorization or "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied, state.token):  # constant-time: no timing side channel
            raise HTTPException(401, "Invalid or missing bearer token")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": state.cfg.model, "active_sessions": len(state.agents)}

    @app.get("/demo", response_class=HTMLResponse)
    def demo() -> str:
        """A one-file demo UI over this API (lesson 55). It holds no data; the API calls it makes need the token."""
        return (Path(__file__).parent / "fde" / "demo.html").read_text(encoding="utf-8")

    @app.post("/v1/sessions", dependencies=[Depends(auth)])
    def create_session() -> dict:
        agent = state.new_agent(AgentCallbacks())
        state.remember(agent)
        return {"session_id": agent.session_id}

    @app.get("/v1/sessions/{session_id}/messages", dependencies=[Depends(auth)])
    def history(session_id: str) -> dict:
        messages = state.sessions.load_messages(session_id)
        if not messages:
            raise HTTPException(404, "Unknown or empty session")
        return {"session_id": session_id, "messages": [m for m in messages if m["role"] in ("user", "assistant")]}

    @app.post("/v1/sessions/{session_id}/messages", dependencies=[Depends(auth)])
    async def send_message(session_id: str, body: MessageIn) -> StreamingResponse:
        agent = state.get_agent(session_id)
        lock = state.session_lock(session_id)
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

    state = ServerState(
        cfg,
        workspace=Path(os.environ.get("HERMES_WORKSPACE", ".")).resolve(),
        token=os.environ.get("HERMES_SERVER_TOKEN"),
        max_concurrent=int(os.environ.get("HERMES_MAX_CONCURRENT", "4")),
    )
    if state.token is None and host not in ("127.0.0.1", "localhost"):
        raise SystemExit("Refusing to listen on a public interface without HERMES_SERVER_TOKEN.")
    uvicorn.run(create_app(state), host=host, port=port)

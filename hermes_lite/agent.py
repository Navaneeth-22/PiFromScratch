"""AIAgent: the agent loop (lesson 5), wired to everything else.

Lesson 3's loop, grown up. ``run_conversation`` is the same idea as Hermes's
``AIAgent.run_conversation()``:

    append user message
    repeat (up to max_iterations):
        compress the context if it's getting full              (lesson 10)
        call the model with the tool schemas
        append its reply
        no tool calls?  -> that's the answer, stop
        run each tool call, append each result   (read-only batches run in parallel, lesson 42)
        over the run budget?  -> stop and report (lesson 42)
    after the turn: maybe start the background review          (lesson 9)

Everything the agent appends also goes to the session database (lesson 8).
UI concerns (printing, approval prompts) arrive as callbacks, so the same
class drives the CLI, the tests, the review fork and subagents.
"""

from __future__ import annotations

import contextvars
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from openai import OpenAI

from hermes_lite import tools as _tools  # noqa: F401  (importing registers every tool)
from hermes_lite.compression import ContextCompressor
from hermes_lite.config import Config, make_client
from hermes_lite.llm import Completion
from hermes_lite.memory import MemoryStore
from hermes_lite.prompt_builder import build_system_prompt
from hermes_lite.resilience import ResilientLLM
from hermes_lite.review import review_in_background, run_review, should_review
from hermes_lite.security import PermissionPolicy, is_untrusted, redact, spotlight
from hermes_lite.sessions import SessionDB
from hermes_lite.skills import SkillStore
from hermes_lite.tools.registry import ToolContext, registry
from hermes_lite.tracing import get_tracer

DEFAULT_TOOLSETS = ["terminal", "file", "memory", "skills", "session_search", "knowledge", "delegation"]

# Tools that only READ. When the model asks for several of these in one reply, they can run
# at the same time: no ordering between them matters. Anything that writes (files, memory,
# the terminal) runs one by one, in the order the model asked (lesson 42).
PARALLEL_SAFE_TOOLS = frozenset(
    {"read_file", "search_files", "knowledge_search", "session_search", "skill_view", "skills_list", "repo_map", "sql_query", "sql_schema"}
)
MAX_TOOL_WORKERS = 8


@dataclass
class RunBudget:
    """Hard limits for one user turn. An agent in a loop can burn money fast: cap it (lesson 42).
    None means unlimited."""

    max_tokens: int | None = None  # prompt + completion tokens summed over every model call
    max_tool_calls: int | None = None
    max_seconds: float | None = None

    def exceeded(self, tokens: int, tool_calls: int, elapsed: float) -> str | None:
        if self.max_tokens is not None and tokens >= self.max_tokens:
            return f"token budget ({tokens:,} of {self.max_tokens:,} tokens used)"
        if self.max_tool_calls is not None and tool_calls >= self.max_tool_calls:
            return f"tool-call budget ({tool_calls} of {self.max_tool_calls} calls used)"
        if self.max_seconds is not None and elapsed >= self.max_seconds:
            return f"time budget ({elapsed:.0f}s of {self.max_seconds:.0f}s used)"
        return None


class BudgetMeter:
    """Usage counted against a RunBudget. One meter per user turn, SHARED with every subagent the
    turn spawns, so delegating work can't escape the parent's budget (lesson 42). Thread-safe,
    because subagents run in parallel."""

    def __init__(self) -> None:
        self.tokens = 0
        self.tool_calls = 0
        self.started = time.monotonic()
        self._lock = threading.Lock()

    def add(self, tokens: int = 0, tool_calls: int = 0) -> None:
        with self._lock:
            self.tokens += tokens
            self.tool_calls += tool_calls

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def check(self, budget: RunBudget) -> str | None:
        with self._lock:
            return budget.exceeded(self.tokens, self.tool_calls, self.elapsed())


def _noop(*_args, **_kwargs) -> None:
    return None


def _interrupted_result(call_id: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": '{"error": "Interrupted by the user before this tool ran."}'}


@dataclass
class AgentCallbacks:
    on_text: Callable[[str], None] = _noop  # streamed answer text
    on_reasoning: Callable[[str], None] = _noop  # streamed "thinking" text, if the model exposes it
    on_tool_start: Callable[[str, str], None] = _noop  # (tool name, JSON arguments)
    on_tool_end: Callable[[str, str, str], None] = _noop  # (tool name, JSON arguments, result)
    on_notice: Callable[[str], None] = _noop  # side messages: compression, memory saved, ...
    approve: Callable[[str, str], bool] = field(default=lambda command, reason: False)  # dangerous commands


class AIAgent:
    def __init__(
        self,
        cfg: Config,
        client: OpenAI | None = None,
        llm: ResilientLLM | None = None,
        toolsets: list[str] | None = None,
        allowed_tools: list[str] | None = None,
        memory: MemoryStore | None = None,
        skills: SkillStore | None = None,
        sessions: SessionDB | None = None,
        knowledge=None,
        policy: PermissionPolicy | None = None,
        callbacks: AgentCallbacks | None = None,
        cwd: Path | None = None,
        system_prompt: str | None = None,
        session_source: str = "cli",
        parent_session_id: str | None = None,
        enable_review: bool = True,
        background_review: bool = True,
        stream: bool | None = None,
        budget: RunBudget | None = None,
        shared_meter: BudgetMeter | None = None,
        parallel_tools: bool = True,
    ) -> None:
        self.cfg = cfg
        self.budget = budget or RunBudget()
        self._shared_meter = shared_meter  # set for subagents: usage counts against the parent's turn
        self.meter = shared_meter or BudgetMeter()
        self.parallel_tools = parallel_tools
        self.client = client or make_client(cfg, max_retries=0)
        # All model calls go through ResilientLLM: retries, fallback providers, tracing (lessons 15-16).
        self.llm = llm or ResilientLLM.from_config(cfg, self.client)
        self.toolsets = list(toolsets or DEFAULT_TOOLSETS)
        if knowledge is None or knowledge.count() == 0:
            # Don't advertise a tool that can only return "empty": it wastes calls and prompt tokens.
            self.toolsets = [t for t in self.toolsets if t != "knowledge"]
        self.memory, self.skills, self.sessions = memory, skills, sessions
        self.callbacks = callbacks or AgentCallbacks()
        self.stream = cfg.stream if stream is None else stream
        self.enable_review = enable_review
        self.policy = policy or PermissionPolicy.from_config(cfg.home, cfg.permissions)
        self.background_review = background_review

        # Tool schemas the model sees, and the names it is allowed to run.
        self.tool_defs = registry.definitions(self.toolsets)
        self.allowed_tools = allowed_tools or [t["function"]["name"] for t in self.tool_defs]

        self.session_id = sessions.create_session(cfg.model, session_source, parent_session_id) if sessions else None
        self.ctx = ToolContext(
            cwd=(cwd or Path.cwd()).resolve(),
            config=cfg,
            memory=memory,
            skills=skills,
            sessions=sessions,
            session_id=self.session_id,
            knowledge=knowledge,
            approve=self.callbacks.approve,
            agent_factory=self.spawn_child,
        )

        # Built once, frozen for the whole session (see prompt_builder.py for why).
        self.system_prompt = system_prompt or build_system_prompt(
            cfg.home, self.ctx.cwd, self.allowed_tools, memory, skills, security=cfg.spotlight
        )
        self.messages: list[dict] = [{"role": "system", "content": self.system_prompt}]
        self.compressor = ContextCompressor(self.llm, cfg.context_limit)
        self.turns = 0
        self.last_prompt_tokens: int | None = None
        self.review_thread: threading.Thread | None = None
        self.last_trace_id: str | None = None
        self.tokens_this_turn = 0
        self.stop_reason: str | None = None  # why the last turn ended early, if it did
        self.db_message_count = 0  # messages this agent has stored for its session (or loaded on resume)

    # ---- conversation state -------------------------------------------------
    def _append(self, message: dict) -> None:
        self.messages.append(message)
        if self.sessions and self.session_id:
            self.sessions.append_message(self.session_id, message)
            self.db_message_count += 1  # lets a server notice when its cached copy of a session is stale

    def resume(self, session_id: str) -> int:
        """Continue a stored session: fresh system prompt (new memory snapshot) + the old messages."""
        if not self.sessions:
            raise RuntimeError("No session database")
        stored = self.sessions.load_messages(session_id)
        self.db_message_count = len(stored)
        history = [m for m in stored if m["role"] != "system"]
        self.session_id = self.ctx.session_id = session_id
        self.messages = [{"role": "system", "content": self.system_prompt}, *history]
        self.repair_history()
        return len(history)

    def repair_history(self) -> None:
        """Make sure every tool call has a result.

        If the user hits Ctrl+C between the model asking for tools and the tools
        finishing, the history ends with unanswered tool calls, and the provider
        rejects the next request. Fill the gaps with an 'interrupted' result.
        """
        # Rebuild the list in one pass. (Inserting into the list while iterating over a copy of it
        # shifts every later index, which put results BEFORE the call they answer once two turns
        # had been interrupted: an invalid history.) Missing results go right after the results
        # that do exist for the same assistant message, in the order the model made the calls.
        answered = {m.get("tool_call_id") for m in self.messages if m["role"] == "tool"}
        repaired: list[dict] = []
        missing: list[str] = []
        for m in self.messages:
            if m["role"] != "tool" and missing:
                repaired.extend(_interrupted_result(call_id) for call_id in missing)
                missing = []
            repaired.append(m)
            for tc in m.get("tool_calls") or []:
                if tc["id"] not in answered:
                    missing.append(tc["id"])
                    answered.add(tc["id"])
        repaired.extend(_interrupted_result(call_id) for call_id in missing)
        self.messages = repaired

    # ---- the loop -----------------------------------------------------------
    def _call_model(self, with_tools: bool = True) -> Completion:
        kwargs: dict = {}
        if getattr(self.cfg, "reasoning_effort", ""):  # only send it when asked: many servers reject unknown params
            from hermes_lite.reasoning import reasoning_params

            kwargs["extra"] = reasoning_params("openai", self.cfg.reasoning_effort)
        return self.llm.complete(
            self.messages,
            tools=self.tool_defs if with_tools else None,
            stream=self.stream,
            on_text=self.callbacks.on_text,
            on_reasoning=self.callbacks.on_reasoning,
            **kwargs,
        )

    def run_conversation(self, user_message: str) -> str:
        with get_tracer().span("agent.turn", session_id=self.session_id, turn=self.turns + 1, model=self.cfg.model) as span:
            final = self._run_turn(user_message)
            span.set(iterations=self._iterations, tool_calls=self._tool_calls_this_turn, answer_chars=len(final or ""))
            self.last_trace_id = span.trace_id
        self._after_turn(self._tool_calls_this_turn)
        return final

    def _run_turn(self, user_message: str) -> str:
        self._append({"role": "user", "content": user_message})
        self._iterations = self._tool_calls_this_turn = self.tokens_this_turn = 0
        self.meter = self._shared_meter or BudgetMeter()  # a top-level agent starts a fresh meter per turn
        self.stop_reason = None
        final = ""

        tracer = get_tracer()
        for _ in range(self.cfg.max_iterations):
            self._iterations += 1
            if self.compressor.should_compress(self.messages, self.last_prompt_tokens):
                before = len(self.messages)
                with tracer.span("context.compress", messages_before=before) as cspan:
                    self.messages = self.compressor.compress(self.messages)
                    cspan.set(messages_after=len(self.messages))
                if len(self.messages) < before:
                    self.callbacks.on_notice(f"🗜  Compressed context: {before} -> {len(self.messages)} messages")

            completion = self._call_model()
            self.last_prompt_tokens = completion.prompt_tokens
            used = (completion.prompt_tokens or 0) + (completion.completion_tokens or 0)
            self.tokens_this_turn += used
            self.meter.add(tokens=used)
            self._append(completion.to_message())

            if not completion.tool_calls:
                final = completion.content
                break

            self._run_tools(completion.tool_calls)

            over = self.meter.check(self.budget)
            if over:
                self.stop_reason = over
                self.callbacks.on_notice(f"⏹  Stopped: {over}")
                final = self._wrap_up(f"You have used up this turn's {over}.")
                break
        else:
            self.stop_reason = f"iteration limit ({self.cfg.max_iterations})"
            final = self._wrap_up("You have reached the tool-call limit for this turn.")

        self.turns += 1
        return final

    def _wrap_up(self, why: str) -> str:
        """Out of iterations or budget: ask for a status report instead of stopping mid-thought."""
        self._append(
            {"role": "user", "content": f"[{why} Stop using tools. Summarize what you did, what works, and what remains.]"}
        )
        completion = self._call_model(with_tools=False)
        self._append(completion.to_message())
        return completion.content

    def _run_tools(self, tool_calls: list[dict]) -> None:
        """Run one reply's tool calls. Results are appended in the order the model asked for them."""
        calls = [(c["id"], c["function"]["name"], c["function"]["arguments"]) for c in tool_calls]
        parallel = (
            self.parallel_tools and len(calls) > 1 and all(name in PARALLEL_SAFE_TOOLS for _, name, _ in calls)
        )
        if parallel:
            # Each worker thread gets a copy of the current context, so its tool span
            # nests under this turn's trace (contextvars don't cross threads on their own).
            with ThreadPoolExecutor(max_workers=min(MAX_TOOL_WORKERS, len(calls))) as pool:
                futures = [
                    pool.submit(contextvars.copy_context().run, self._one_tool, name, args) for _, name, args in calls
                ]
                results = [f.result() for f in futures]
        else:
            results = [self._one_tool(name, args) for _, name, args in calls]
        for (call_id, _, _), result in zip(calls, results, strict=True):
            self._append({"role": "tool", "tool_call_id": call_id, "content": result})
            self._tool_calls_this_turn += 1
            self.meter.add(tool_calls=1)

    def _one_tool(self, name: str, args: str) -> str:
        self.callbacks.on_tool_start(name, args)
        with get_tracer().span(f"tool.{name}", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name}) as tspan:
            result = self._execute_tool(name, args)
            is_error = result.startswith('{"error"') or '"success": false' in result
            tspan.set(args_chars=len(args), result_chars=len(result), is_error=is_error)
            if is_error:
                tspan.status = "error"
        self.callbacks.on_tool_end(name, args, result)
        return result

    def _execute_tool(self, name: str, args: str) -> str:
        """Policy check -> dispatch -> redact -> spotlight (lesson 22). Enforced here, outside the model."""
        action, reason = self.policy.check(name, args, self.ctx.cwd)
        if action == "deny":
            return f'{{"error": "Permission denied: {reason}"}}'
        if action == "ask" and not self.callbacks.approve(f"{name} {args[:300]}", reason):
            return f'{{"error": "The user did not approve this call ({reason}). Do not retry it; ask the user how to proceed."}}'
        result = redact(registry.dispatch(name, args, self.ctx, allowed=self.allowed_tools))
        if self.cfg.spotlight and is_untrusted(name) and not result.startswith('{"error"'):
            result = spotlight(name, result)
        return result

    def _after_turn(self, tool_calls_this_turn: int) -> None:
        if not (self.enable_review and (self.memory or self.skills)):
            return
        if not should_review(self.turns, tool_calls_this_turn):
            return
        if self.background_review:
            self.review_thread = review_in_background(self)
        else:
            for notice in run_review(self):
                self.callbacks.on_notice(notice)

    # ---- subagents (lesson 11) ------------------------------------------------
    def spawn_child(self, toolsets: list[str] | None = None, callbacks: AgentCallbacks | None = None) -> AIAgent:
        """A fresh agent with its own empty context, for delegate_task."""
        child_toolsets = [t for t in (toolsets or ["terminal", "file"]) if t != "delegation"]  # no recursion
        return AIAgent(
            replace(self.cfg, max_iterations=min(self.cfg.max_iterations, 30)),
            client=self.client,
            llm=self.llm,
            policy=self.policy,
            toolsets=child_toolsets,
            memory=self.memory,
            skills=self.skills,
            sessions=self.sessions,
            knowledge=self.ctx.knowledge,
            callbacks=callbacks or AgentCallbacks(approve=self.callbacks.approve),
            cwd=self.ctx.cwd,
            session_source="subagent",
            parent_session_id=self.session_id,
            enable_review=False,
            stream=False,
            budget=self.budget,  # same limits...
            shared_meter=self.meter,  # ...and the same counter: children spend the parent's budget
        )

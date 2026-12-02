"""AIAgent: the agent loop (lesson 5), wired to everything else.

Lesson 3's loop, grown up. ``run_conversation`` is the same idea as Hermes's
``AIAgent.run_conversation()``:

    append user message
    repeat (up to max_iterations):
        compress the context if it's getting full              (lesson 10)
        call the model with the tool schemas
        append its reply
        no tool calls?  -> that's the answer, stop
        run each tool call, append each result
    after the turn: maybe start the background review          (lesson 9)

Everything the agent appends also goes to the session database (lesson 8).
UI concerns (printing, approval prompts) arrive as callbacks, so the same
class drives the CLI, the tests, the review fork and subagents.
"""

from __future__ import annotations

import threading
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


def _noop(*_args, **_kwargs) -> None:
    return None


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
    ) -> None:
        self.cfg = cfg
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

    # ---- conversation state -------------------------------------------------
    def _append(self, message: dict) -> None:
        self.messages.append(message)
        if self.sessions and self.session_id:
            self.sessions.append_message(self.session_id, message)

    def resume(self, session_id: str) -> int:
        """Continue a stored session: fresh system prompt (new memory snapshot) + the old messages."""
        if not self.sessions:
            raise RuntimeError("No session database")
        history = [m for m in self.sessions.load_messages(session_id) if m["role"] != "system"]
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
        answered = {m.get("tool_call_id") for m in self.messages if m["role"] == "tool"}
        for i, m in enumerate(list(self.messages)):
            for tc in m.get("tool_calls") or []:
                if tc["id"] not in answered:
                    self.messages.insert(
                        i + 1, {"role": "tool", "tool_call_id": tc["id"], "content": '{"error": "Interrupted by the user before this tool ran."}'}
                    )
                    answered.add(tc["id"])

    # ---- the loop -----------------------------------------------------------
    def _call_model(self, with_tools: bool = True) -> Completion:
        return self.llm.complete(
            self.messages,
            tools=self.tool_defs if with_tools else None,
            stream=self.stream,
            on_text=self.callbacks.on_text,
            on_reasoning=self.callbacks.on_reasoning,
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
        self._iterations = self._tool_calls_this_turn = 0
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
            self._append(completion.to_message())

            if not completion.tool_calls:
                final = completion.content
                break

            for call in completion.tool_calls:
                name, args = call["function"]["name"], call["function"]["arguments"]
                self.callbacks.on_tool_start(name, args)
                with tracer.span(f"tool.{name}", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name}) as tspan:
                    result = self._execute_tool(name, args)
                    is_error = result.startswith('{"error"') or '"success": false' in result
                    tspan.set(args_chars=len(args), result_chars=len(result), is_error=is_error)
                    if is_error:
                        tspan.status = "error"
                self.callbacks.on_tool_end(name, args, result)
                self._append({"role": "tool", "tool_call_id": call["id"], "content": result})
                self._tool_calls_this_turn += 1
        else:
            # Out of iterations: ask for a status report instead of stopping mid-thought.
            self._append(
                {"role": "user", "content": "[You have reached the tool-call limit for this turn. Stop using tools. "
                 "Summarize what you did, what works, and what remains.]"}
            )
            completion = self._call_model(with_tools=False)
            self._append(completion.to_message())
            final = completion.content

        self.turns += 1
        return final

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
        )

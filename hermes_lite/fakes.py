"""In-process stand-in models for demos and tests (Part 9).

The workflow and multi-agent code talks to "a model" through one method,
``complete(messages, tools=None) -> Completion``: the same method
``ResilientLLM`` has, so real code and demos share every line except the model.

``FunctionModel`` wraps a plain Python function that decides the reply from
the messages. Demos use it to make a design's behaviour reproducible and
measurable (how many calls, how many tokens, which agent answered) without an
API key. Swap in ``ResilientLLM.from_config(cfg)`` and the same code runs on a
real model.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

from hermes_lite.llm import Completion, estimate_tokens

Reply = Completion | str | dict


def tool_call(name: str, **arguments) -> dict:
    """An OpenAI-format tool call, for building scripted replies."""
    return {"id": f"call_{uuid.uuid4().hex[:10]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


@dataclass
class FunctionModel:
    """A model whose reply is computed by ``fn(messages, tools)``.

    fn may return a Completion, a plain string (the answer) or a dict
    ``{"tool_calls": [tool_call(...), ...], "content": "..."}``. Every call is
    counted, with a rough token estimate (chars / 4), so designs can be compared
    on cost.
    """

    fn: Callable[[list[dict], list[dict] | None], Reply]
    delay: float = 0.0  # seconds per call, to make latency measurable
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    log: list[dict] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def complete(self, messages: list[dict], tools: list[dict] | None = None, **_kwargs) -> Completion:
        if self.delay:
            time.sleep(self.delay)
        reply = self.fn(messages, tools)
        if isinstance(reply, str):
            out = Completion(content=reply, finish_reason="stop")
        elif isinstance(reply, dict):
            out = Completion(content=reply.get("content", ""), tool_calls=list(reply.get("tool_calls", [])),
                             finish_reason="tool_calls" if reply.get("tool_calls") else "stop")
        else:
            out = reply
        p = estimate_tokens(messages)
        c = max(1, len(out.content or "") // 4) + 20 * len(out.tool_calls)
        out.prompt_tokens, out.completion_tokens = p, c
        with self._lock:
            self.calls += 1
            self.prompt_tokens += p
            self.completion_tokens += c
            self.log.append({"system": next((m["content"][:60] for m in messages if m["role"] == "system"), ""),
                             "messages": len(messages)})
        return out

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def last_user(messages: list[dict]) -> str:
    """The most recent user message's text: what most scripted models react to."""
    return next((m.get("content") or "" for m in reversed(messages) if m["role"] == "user"), "")


def system_text(messages: list[dict]) -> str:
    return next((m.get("content") or "" for m in messages if m["role"] == "system"), "")

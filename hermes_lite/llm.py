"""One model call, with or without streaming (lesson 5).

Streaming text is easy: print each delta. Streaming *tool calls* is the
fiddly part: a tool call's name and JSON arguments arrive in fragments spread
over many chunks, keyed by an ``index``. We glue the fragments back together
until the stream ends. This file hides that so the agent loop only ever sees
a complete assistant message.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Callable

import openai
from openai import OpenAI

TextCallback = Callable[[str], None]
_NO_STREAM_USAGE: set[str] = set()  # base URLs that rejected stream_options


@dataclass
class Completion:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    reasoning: str = ""  # "thinking" text some models expose (gpt-oss, qwen3, deepseek...)
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    def to_message(self) -> dict:
        """The assistant message to append to the conversation."""
        if not self.tool_calls:
            return {"role": "assistant", "content": self.content}
        # With tool calls, content may be null (the model went straight to the tools).
        return {"role": "assistant", "content": self.content or None, "tool_calls": self.tool_calls}


def _extra(obj, *names: str) -> str:
    """Read a non-standard field (e.g. 'reasoning') that a provider bolted onto the response."""
    for name in names:
        value = getattr(obj, name, None)
        if value is None and getattr(obj, "model_extra", None):
            value = obj.model_extra.get(name)
        if isinstance(value, str) and value:
            return value
    return ""


def complete(
    client: OpenAI,
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    stream: bool = True,
    on_text: TextCallback | None = None,
    on_reasoning: TextCallback | None = None,
    extra: dict | None = None,
) -> Completion:
    kwargs: dict = {"model": model, "messages": messages, **(extra or {})}  # extra: e.g. reasoning params
    if tools:
        kwargs["tools"] = tools

    if not stream:
        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        msg = choice.message
        result = Completion(
            content=msg.content or "",
            reasoning=_extra(msg, "reasoning", "reasoning_content"),
            finish_reason=choice.finish_reason,
            tool_calls=[
                {
                    "id": tc.id or f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                }
                for tc in (msg.tool_calls or [])
            ],
        )
        if response.usage:
            result.prompt_tokens = response.usage.prompt_tokens
            result.completion_tokens = response.usage.completion_tokens
        if on_reasoning and result.reasoning:
            on_reasoning(result.reasoning)
        if on_text and result.content:
            on_text(result.content)
        return result

    # ---- streaming --------------------------------------------------------
    # Ask for a final usage chunk (token counts); remember servers that reject the option.
    base = str(client.base_url)
    if base not in _NO_STREAM_USAGE:
        kwargs["stream_options"] = {"include_usage": True}
    try:
        chunks = client.chat.completions.create(**kwargs, stream=True)
    except openai.BadRequestError as exc:
        if "stream_options" not in kwargs or "stream" not in str(exc).lower():
            raise
        _NO_STREAM_USAGE.add(base)
        kwargs.pop("stream_options")
        chunks = client.chat.completions.create(**kwargs, stream=True)

    result = Completion()
    partial_calls: dict[int, dict] = {}  # index -> {"id", "name", "arguments"}
    for chunk in chunks:
        if getattr(chunk, "usage", None):
            result.prompt_tokens = chunk.usage.prompt_tokens
            result.completion_tokens = chunk.usage.completion_tokens
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        delta = choice.delta
        if choice.finish_reason:
            result.finish_reason = choice.finish_reason

        thinking = _extra(delta, "reasoning", "reasoning_content")
        if thinking:
            result.reasoning += thinking
            if on_reasoning:
                on_reasoning(thinking)
        if delta.content:
            result.content += delta.content
            if on_text:
                on_text(delta.content)

        for tc in delta.tool_calls or []:
            slot = partial_calls.setdefault(tc.index if tc.index is not None else len(partial_calls), {"id": "", "name": "", "arguments": ""})
            if tc.id:
                slot["id"] = tc.id
            if tc.function:
                if tc.function.name:
                    slot["name"] += tc.function.name
                if tc.function.arguments:
                    slot["arguments"] += tc.function.arguments

    result.tool_calls = [
        {
            "id": slot["id"] or f"call_{uuid.uuid4().hex[:12]}",  # some local servers omit ids
            "type": "function",
            "function": {"name": slot["name"], "arguments": slot["arguments"] or "{}"},
        }
        for _, slot in sorted(partial_calls.items())
        if slot["name"]
    ]
    return result


def estimate_tokens(messages: list[dict]) -> int:
    """Rough token count (~4 characters per token). Good enough to decide when to compress."""
    chars = 0
    for m in messages:
        chars += len(str(m.get("content") or ""))
        for tc in m.get("tool_calls") or []:
            chars += len(tc["function"]["name"]) + len(tc["function"]["arguments"])
    return chars // 4 + 4 * len(messages)

"""Translate the agent's conversation between provider wire formats (lesson 61).

Hermes Lite speaks OpenAI Chat Completions, the de facto lingua franca that most providers and
open servers accept. But the providers' NATIVE APIs differ in ways that break agents if you
translate carelessly, and their native features (prompt caching controls, extended thinking,
server-side tools, stored conversation state) are only available there. Knowing the differences
is everyday work on an AI team.

| | OpenAI Chat Completions | Anthropic Messages | OpenAI Responses |
|---|---|---|---|
| system prompt | a `system` message | top-level `system` field | `instructions` field (or a system/developer item) |
| tool call | `tool_calls` on the assistant message | a `tool_use` content block | a `function_call` item |
| tool result | a `tool` message per call | `tool_result` blocks inside a USER message | a `function_call_output` item |
| tool schema | `{"type": "function", "function": {name, description, parameters}}` | `{name, description, input_schema}` | `{"type": "function", name, description, parameters}` |
| arguments | a JSON *string* | a JSON *object* | a JSON *string* |
| roles | any order | must alternate user/assistant, starting with user | a flat list of items |
| conversation state | you resend everything | you resend everything | optionally server-side (`previous_response_id`) |

The functions below do the translation both ways and enforce each format's invariants, so the
tests can check round trips and the classic failure: several tool results that must become ONE
user message with several `tool_result` blocks for Anthropic, or the request is rejected.
"""

from __future__ import annotations

import json
from typing import Any


def _args_obj(arguments: str) -> dict:
    try:
        value = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {"_raw": arguments}  # keep malformed arguments visible instead of dropping them
    return value if isinstance(value, dict) else {"_value": value}


# ---- Anthropic Messages ---------------------------------------------------------------------


def tools_to_anthropic(tools: list[dict]) -> list[dict]:
    return [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
             "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}}} for t in tools]


def to_anthropic(messages: list[dict], tools: list[dict] | None = None, cache_system: bool = False) -> dict:
    """OpenAI chat messages -> Anthropic Messages request body (without model/max_tokens).

    - system messages are lifted to the top-level `system` field (joined if several);
    - assistant tool_calls become `tool_use` blocks with parsed JSON input;
    - consecutive `tool` messages become ONE user message of `tool_result` blocks;
    - consecutive same-role messages are merged so roles alternate;
    - cache_system=True marks the system prompt with a cache breakpoint (`cache_control`), which is
      how you opt in to prompt caching on that API."""
    system = "\n\n".join(str(m["content"]) for m in messages if m["role"] == "system" and m.get("content"))
    out: list[dict] = []

    def push(role: str, blocks: list[dict]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)  # merge: the API requires alternating roles
        else:
            out.append({"role": role, "content": blocks})

    for m in messages:
        role = m["role"]
        if role == "system":
            continue
        if role == "user":
            push("user", [{"type": "text", "text": str(m.get("content") or "")}])
        elif role == "assistant":
            blocks: list[dict] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": str(m["content"])})
            for tc in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"],
                               "input": _args_obj(tc["function"]["arguments"])})
            push("assistant", blocks or [{"type": "text", "text": ""}])
        elif role == "tool":
            push("user", [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": str(m.get("content") or "")}])
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "(conversation continues)"}]})

    body: dict[str, Any] = {"messages": out}
    if system:
        body["system"] = [{"type": "text", "text": system, **({"cache_control": {"type": "ephemeral"}} if cache_system else {})}]
    if tools:
        body["tools"] = tools_to_anthropic(tools)
    return body


def from_anthropic_response(resp: dict) -> dict:
    """Anthropic response body -> an OpenAI-style assistant message (+ usage), what the loop appends."""
    text, calls, thinking = [], [], []
    for block in resp.get("content", []):
        if block["type"] == "text":
            text.append(block["text"])
        elif block["type"] == "tool_use":
            calls.append({"id": block["id"], "type": "function",
                          "function": {"name": block["name"], "arguments": json.dumps(block.get("input", {}))}})
        elif block["type"] == "thinking":
            thinking.append(block.get("thinking", ""))
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(text) or None}
    if calls:
        msg["tool_calls"] = calls
    usage = resp.get("usage", {})
    return {
        "message": msg,
        "reasoning": "\n".join(thinking),
        "finish_reason": {"end_turn": "stop", "tool_use": "tool_calls", "max_tokens": "length"}.get(resp.get("stop_reason", ""), resp.get("stop_reason")),
        # Anthropic reports cached and uncached input separately; OpenAI-style prompt_tokens is their sum.
        "prompt_tokens": usage.get("input_tokens", 0) + usage.get("cache_read_input_tokens", 0) + usage.get("cache_creation_input_tokens", 0),
        "cached_tokens": usage.get("cache_read_input_tokens", 0),
        "completion_tokens": usage.get("output_tokens", 0),
    }


# ---- OpenAI Responses -----------------------------------------------------------------------


def to_responses(messages: list[dict], tools: list[dict] | None = None) -> dict:
    """OpenAI chat messages -> Responses API request body (items instead of messages)."""
    instructions = "\n\n".join(str(m["content"]) for m in messages if m["role"] == "system" and m.get("content"))
    items: list[dict] = []
    for m in messages:
        if m["role"] in ("user", "assistant") and m.get("content"):
            items.append({"role": m["role"], "content": str(m["content"])})
        for tc in m.get("tool_calls") or []:
            items.append({"type": "function_call", "call_id": tc["id"], "name": tc["function"]["name"],
                          "arguments": tc["function"]["arguments"]})
        if m["role"] == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": str(m.get("content") or "")})
    body: dict[str, Any] = {"input": items}
    if instructions:
        body["instructions"] = instructions
    if tools:
        body["tools"] = [{"type": "function", "name": t["function"]["name"], "description": t["function"].get("description", ""),
                          "parameters": t["function"].get("parameters") or {"type": "object", "properties": {}}} for t in tools]
    return body


# ---- invariants -----------------------------------------------------------------------------


def check_anthropic(body: dict) -> list[str]:
    """Problems the Anthropic API would reject. Empty list = looks valid."""
    problems = []
    msgs = body.get("messages", [])
    if msgs and msgs[0]["role"] != "user":
        problems.append("first message must be from the user")
    for a, b in zip(msgs, msgs[1:], strict=False):
        if a["role"] == b["role"]:
            problems.append(f"two {a['role']} messages in a row")
    pending: set[str] = set()
    for m in msgs:
        ids = {b["id"] for b in m["content"] if b["type"] == "tool_use"}
        results = {b["tool_use_id"] for b in m["content"] if b["type"] == "tool_result"}
        if m["role"] == "user" and pending - results:
            problems.append(f"tool_use without a tool_result in the next user message: {sorted(pending - results)}")
        pending = ids if m["role"] == "assistant" else set()
    return problems

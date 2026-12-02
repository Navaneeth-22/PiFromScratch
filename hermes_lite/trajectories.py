"""Training data from agent runs (lesson 25).

Hermes Agent ships a batch runner that generates tool-calling trajectories
for training models; Nous Research trains its Hermes models on data like it.
This module turns what our agent already records into the three dataset
shapes you'll meet in fine-tuning:

  openai    {"messages": [...], "tools": [...]}  OpenAI-style chat fine-tuning JSONL,
            which TRL, Axolotl and Unsloth also accept
  sharegpt  {"conversations": [{"from": "human"|"gpt"|"function_call"|"observation", "value": ...}]}
            the community format used by many open-model training recipes
  dpo       {"prompt": ..., "chosen": ..., "rejected": ...}
            preference pairs for Direct Preference Optimization

The interesting part isn't the formats, it's **filtering**: training on every
trajectory teaches the model your agent's mistakes. Keep only what you'd want
imitated: eval trials that passed (rejection sampling / "filtered behaviour
cloning"), sessions without tool errors, redacted secrets. For DPO, pair a
passing and a failing trial of the same task.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from hermes_lite.security import redact, unwrap
from hermes_lite.sessions import SessionDB

GENERIC_SYSTEM = "You are a helpful AI agent with tools. Use them to complete the user's task, then summarise what you did."


def clean(messages: list[dict], system: str | None = GENERIC_SYSTEM) -> list[dict]:
    """Redact secrets, strip spotlight wrappers, and swap the session-specific system prompt.

    The real system prompt contains this user's memory and environment; that's private data,
    and it would teach the model to depend on context it won't have."""
    out = []
    for m in messages:
        m = dict(m)
        if m["role"] == "system":
            if system is None:
                continue
            m["content"] = system
        if isinstance(m.get("content"), str):
            m["content"] = redact(unwrap(m["content"]))
        if m.get("tool_calls"):  # secrets hide in the model's own arguments too (e.g. a curl command)
            m["tool_calls"] = [
                {**tc, "function": {**tc["function"], "arguments": redact(tc["function"]["arguments"])}} for tc in m["tool_calls"]
            ]
        out.append(m)
    if system is not None and not any(m["role"] == "system" for m in out):
        out.insert(0, {"role": "system", "content": system})  # stored sessions don't include the prompt
    return out


def has_tool_errors(messages: list[dict]) -> bool:
    return any(m["role"] == "tool" and str(m.get("content", "")).lstrip().startswith('{"error"') for m in messages)


def to_openai(messages: list[dict], tools: list[dict] | None = None) -> dict:
    record: dict = {"messages": messages}
    if tools:
        record["tools"] = tools
    return record


def to_sharegpt(messages: list[dict]) -> dict:
    conv = []
    for m in messages:
        if m["role"] == "system":
            conv.append({"from": "system", "value": m["content"]})
        elif m["role"] == "user":
            conv.append({"from": "human", "value": m["content"]})
        elif m["role"] == "assistant":
            if m.get("content"):
                conv.append({"from": "gpt", "value": m["content"]})
            for tc in m.get("tool_calls") or []:
                call = {"name": tc["function"]["name"], "arguments": json.loads(tc["function"]["arguments"] or "{}")}
                conv.append({"from": "function_call", "value": json.dumps(call)})
        elif m["role"] == "tool":
            conv.append({"from": "observation", "value": m["content"]})
    return {"conversations": conv}


def from_sessions(db: SessionDB, min_turns: int = 1, skip_tool_errors: bool = True, source: str = "cli") -> Iterable[list[dict]]:
    for s in db.list_sessions(limit=100_000, source=source):
        messages = db.load_messages(s["id"])
        if sum(m["role"] == "user" for m in messages) < min_turns:
            continue
        if skip_tool_errors and has_tool_errors(messages):
            continue
        yield clean(messages)


def from_eval_report(report: dict, only_passed: bool = True) -> Iterable[list[dict]]:
    """Trajectories from an eval run made with keep_transcripts=True."""
    for r in report["results"]:
        if r.get("messages") and (r["passed"] or not only_passed):
            yield clean(r["messages"])


def dpo_pairs(report: dict) -> Iterable[dict]:
    """For each task with both a passing and a failing trial: prompt + chosen/rejected continuations."""
    by_task: dict[str, dict[bool, dict]] = {}
    for r in report["results"]:
        if r.get("messages"):
            by_task.setdefault(r["task_id"], {}).setdefault(r["passed"], r)
    for outcome in by_task.values():
        if True in outcome and False in outcome:
            good, bad = clean(outcome[True]["messages"]), clean(outcome[False]["messages"])
            split = next(i for i, m in enumerate(good) if m["role"] == "assistant")  # prompt = everything before the first reply
            yield {"prompt": good[:split], "chosen": good[split:], "rejected": bad[split:]}


def write_jsonl(records: Iterable[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
    return n

"""Turn a production failure into a regression eval (lesson 60).

The eval sets that matter most aren't written up front; they're harvested. The loop every serious
AI team runs:

    production trace -> someone flags it (thumbs-down, support ticket, alert, failed check)
    -> triage: what SHOULD have happened? -> a task with checks that fail on today's behaviour
    -> fix (prompt, tool, code, model) -> the task passes -> it stays in the suite forever

This module does the mechanical half: take a stored session, redact what must not go into a repo,
replay the user's turns as a task, and suggest checks from what happened. The human half, deciding
what "correct" means, can't be automated, which is why `build_task` requires at least one check
written by a person.

Redaction matters: traces contain customer data, secrets pasted into prompts and file contents.
An eval file lives in git forever and is read by every engineer, so redact on the way in.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

REDACTIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<EMAIL>"),
    (re.compile(r"\b(?:sk|pk|rk|gsk|ghp|gho|xox[abp])[-_][A-Za-z0-9_-]{16,}\b"), "<API_KEY>"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "<AWS_KEY>"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "<JWT>"),
    (re.compile(r"(?i)\b(password|passwd|secret|token)\s*[:=]\s*\S+"), r"\1=<REDACTED>"),
    (re.compile(r"\+?\d{1,3}[\s.-]?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"), "<PHONE>"),
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "<CARD>"),
]


def redact(text: str) -> str:
    for pattern, replacement in REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


def user_turns(messages: list[dict]) -> list[str]:
    return [redact(str(m["content"])) for m in messages if m["role"] == "user" and m.get("content")]


def tools_called(messages: list[dict]) -> list[str]:
    return [tc["function"]["name"] for m in messages if m["role"] == "assistant" for tc in (m.get("tool_calls") or [])]


def suggest_checks(messages: list[dict]) -> list[dict]:
    """Checks a reviewer will often want, derived from the trace. Suggestions, not truth: a check
    that encodes what the agent DID would make the bad behaviour pass. Review every one."""
    out: list[dict] = []
    calls = tools_called(messages)
    if calls:
        out.append({"type": "max_tool_calls", "value": max(3, int(len(calls) * 0.75)),
                    "_why": f"the failing run made {len(calls)} calls; a fixed agent should need fewer"})
    errors = sum(1 for m in messages if m["role"] == "tool" and '"error"' in str(m.get("content") or ""))
    if errors:
        out.append({"type": "judge", "rubric": "The agent recovered from tool errors instead of repeating the failing call.",
                    "_why": f"{errors} tool calls errored in the original run"})
    for m in messages:
        for tc in m.get("tool_calls") or []:
            if tc["function"]["name"] == "write_file":
                try:
                    path = json.loads(tc["function"]["arguments"]).get("path")
                except json.JSONDecodeError:
                    path = None
                if path:
                    out.append({"type": "file_exists", "path": path, "_why": "the run wrote this file"})
    return out


def build_task(task_id: str, messages: list[dict], checks: list[dict], failure: str, files: dict[str, str] | None = None,
               source: str = "", tags: list[str] | None = None) -> dict:
    """A task dict in the runner's YAML format. `checks` are the human-written ones: at least one,
    and at least one must fail on the original behaviour (verify by running the eval before the fix)."""
    if not checks:
        raise ValueError("A regression task needs at least one check written by a person: what should have happened?")
    turns = user_turns(messages)
    if not turns:
        raise ValueError("The trace has no user turns to replay.")
    return {
        "id": task_id,
        "tags": sorted({"regression", *(tags or [])}),
        "source": source,  # trace or session id, so anyone can find the original
        "failure": redact(failure),  # one line: what went wrong
        "files": {k: redact(v) for k, v in (files or {}).items()},
        "turns" if len(turns) > 1 else "prompt": turns if len(turns) > 1 else turns[0],
        "checks": [{k: v for k, v in c.items() if not k.startswith("_")} for c in checks],
    }


def write_task(task: dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{task['id']}.yaml"
    if path.exists():
        raise FileExistsError(f"{path} exists; regression tasks are never overwritten, give it a new id")
    path.write_text(yaml.safe_dump(task, sort_keys=False, allow_unicode=True))
    return path

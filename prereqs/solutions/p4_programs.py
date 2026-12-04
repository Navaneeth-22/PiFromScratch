"""Prerequisite P4: Python for real programs: classes, dataclasses, errors, files and JSON. Reference solutions.

Check your own version with: uv run pytest prereqs/tests/test_p4_programs.py
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROLES = {"system", "user", "assistant", "tool"}


@dataclass
class Message:
    role: str
    content: str

    def __post_init__(self) -> None:
        """Raise ValueError if role is not one of ROLES."""
        if self.role not in ROLES:
            raise ValueError(f"unknown role {self.role!r}")

    def to_dict(self) -> dict[str, str]:
        """{'role': ..., 'content': ...}"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        """Build a Message from a dict; raise ValueError if 'role' or 'content' is missing."""
        try:
            return cls(data["role"], data["content"])
        except KeyError as e:
            raise ValueError(f"missing field {e.args[0]!r}") from e


@dataclass
class Conversation:
    messages: list[Message] = field(default_factory=list)

    def add(self, role: str, content: str) -> Message:
        """Append a new message and return it."""
        m = Message(role, content)
        self.messages.append(m)
        return m

    def last(self, n: int) -> list[Message]:
        """The last n messages (all of them if there are fewer; none if n <= 0)."""
        return self.messages[-n:] if n > 0 else []

    def estimate_tokens(self) -> int:
        """Rough token count: total characters of all contents divided by 4, rounded up."""
        chars = sum(len(m.content) for m in self.messages)
        return -(-chars // 4)

    def save(self, path: Path) -> None:
        """Write the messages to `path` as a JSON list of dicts, creating parent directories."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps([m.to_dict() for m in self.messages], indent=2))

    @classmethod
    def load(cls, path: Path) -> Conversation:
        """Read a conversation written by save()."""
        return cls([Message.from_dict(d) for d in json.loads(path.read_text())])


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON Lines file (one JSON object per line), skipping blank lines.
    On a bad line raise ValueError mentioning the 1-based line number, e.g. 'line 3: ...'."""
    rows = []
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"line {i}: {e.msg}") from e
    return rows


def env_int(name: str, default: int) -> int:
    """Read an integer setting from the environment: the default if unset or empty,
    ValueError naming the variable if it isn't a valid integer."""
    raw = os.environ.get(name, "")
    if not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


class BudgetExceeded(Exception):
    """Raised when a TokenBudget would go over its limit."""


class TokenBudget:
    """Track tokens spent against a limit."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.spent = 0

    def spend(self, tokens: int) -> int:
        """Add tokens and return what remains; raise BudgetExceeded (and spend nothing) if it would exceed the limit."""
        if self.spent + tokens > self.limit:
            raise BudgetExceeded(f"{self.spent} + {tokens} > {self.limit}")
        self.spent += tokens
        return self.limit - self.spent

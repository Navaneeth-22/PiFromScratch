"""Prerequisite P4: Python for real programs: classes, dataclasses, errors, files and JSON.

Exercises: replace every `raise NotImplementedError` with your code, then run the checks.
Stuck? The reference solution is in prereqs/solutions/ (try for 10 minutes first).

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
        raise NotImplementedError("your code here")

    def to_dict(self) -> dict[str, str]:
        """{'role': ..., 'content': ...}"""
        raise NotImplementedError("your code here")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        """Build a Message from a dict; raise ValueError if 'role' or 'content' is missing."""
        raise NotImplementedError("your code here")


@dataclass
class Conversation:
    messages: list[Message] = field(default_factory=list)

    def add(self, role: str, content: str) -> Message:
        """Append a new message and return it."""
        raise NotImplementedError("your code here")

    def last(self, n: int) -> list[Message]:
        """The last n messages (all of them if there are fewer; none if n <= 0)."""
        raise NotImplementedError("your code here")

    def estimate_tokens(self) -> int:
        """Rough token count: total characters of all contents divided by 4, rounded up."""
        raise NotImplementedError("your code here")

    def save(self, path: Path) -> None:
        """Write the messages to `path` as a JSON list of dicts, creating parent directories."""
        raise NotImplementedError("your code here")

    @classmethod
    def load(cls, path: Path) -> Conversation:
        """Read a conversation written by save()."""
        raise NotImplementedError("your code here")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON Lines file (one JSON object per line), skipping blank lines.
    On a bad line raise ValueError mentioning the 1-based line number, e.g. 'line 3: ...'."""
    raise NotImplementedError("your code here")


def env_int(name: str, default: int) -> int:
    """Read an integer setting from the environment: the default if unset or empty,
    ValueError naming the variable if it isn't a valid integer."""
    raise NotImplementedError("your code here")


class BudgetExceeded(Exception):
    """Raised when a TokenBudget would go over its limit."""


class TokenBudget:
    """Track tokens spent against a limit."""

    def __init__(self, limit: int) -> None:
        raise NotImplementedError("your code here")

    def spend(self, tokens: int) -> int:
        """Add tokens and return what remains; raise BudgetExceeded (and spend nothing) if it would exceed the limit."""
        raise NotImplementedError("your code here")

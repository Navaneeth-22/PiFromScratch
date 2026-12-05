"""Prerequisite P3: Python core: functions and data structures.

Exercises: replace every `raise NotImplementedError` with your code, then run the checks.
Stuck? The reference solution is in prereqs/solutions/ (try for 10 minutes first).

Check your own version with: uv run pytest prereqs/tests/test_p3_python.py
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from typing import Any


def word_counts(text: str) -> dict[str, int]:
    """Count lowercase words (runs of letters, digits and apostrophes). 'The the THE' -> {'the': 3}."""
    raise NotImplementedError("your code here")


def top_k(counts: dict[str, int], k: int) -> list[tuple[str, int]]:
    """The k (word, count) pairs with the highest counts; ties broken alphabetically by word."""
    raise NotImplementedError("your code here")


def chunk(items: list[Any], size: int) -> list[list[Any]]:
    """Split items into consecutive lists of `size` (the last may be shorter). Raise ValueError if size < 1."""
    raise NotImplementedError("your code here")


def merge_settings(*layers: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """Merge dictionaries left to right (later wins), then apply keyword overrides. Don't modify the inputs."""
    raise NotImplementedError("your code here")


def group_by(items: Iterable[Any], key: Callable[[Any], Any]) -> dict[Any, list[Any]]:
    """Group items into lists by key(item), keeping each group in input order."""
    raise NotImplementedError("your code here")


def add_tag(tag: str, tags: list[str] | None = None) -> list[str]:
    """Return a list with `tag` appended. With no list given, start a NEW empty list each call
    (the classic mutable-default-argument bug: never write tags=[] as a default)."""
    raise NotImplementedError("your code here")


def format_transcript(messages: list[dict[str, str]], width: int = 40) -> str:
    """One line per chat message: 'role: content', content cut to `width` characters with '...' when longer.
    Skip messages whose role is 'system'."""
    raise NotImplementedError("your code here")


def invert(mapping: dict[str, str]) -> dict[str, list[str]]:
    """Swap keys and values; values that appear more than once collect all their keys, sorted."""
    raise NotImplementedError("your code here")


def pairwise_diffs(values: list[float]) -> list[float]:
    """Differences between neighbours: [1, 4, 9] -> [3, 5]. Use zip, not indexes."""
    raise NotImplementedError("your code here")

"""Prerequisite P3: Python core: functions and data structures. Reference solutions.

Check your own version with: uv run pytest prereqs/tests/test_p3_python.py
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from typing import Any


def word_counts(text: str) -> dict[str, int]:
    """Count lowercase words (runs of letters, digits and apostrophes). 'The the THE' -> {'the': 3}."""
    return dict(Counter(re.findall(r"[a-z0-9']+", text.lower())))


def top_k(counts: dict[str, int], k: int) -> list[tuple[str, int]]:
    """The k (word, count) pairs with the highest counts; ties broken alphabetically by word."""
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def chunk(items: list[Any], size: int) -> list[list[Any]]:
    """Split items into consecutive lists of `size` (the last may be shorter). Raise ValueError if size < 1."""
    if size < 1:
        raise ValueError("size must be at least 1")
    return [items[i:i + size] for i in range(0, len(items), size)]


def merge_settings(*layers: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """Merge dictionaries left to right (later wins), then apply keyword overrides. Don't modify the inputs."""
    merged: dict[str, Any] = {}
    for layer in layers:
        merged.update(layer)
    merged.update(overrides)
    return merged


def group_by(items: Iterable[Any], key: Callable[[Any], Any]) -> dict[Any, list[Any]]:
    """Group items into lists by key(item), keeping each group in input order."""
    groups: defaultdict[Any, list[Any]] = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return dict(groups)


def add_tag(tag: str, tags: list[str] | None = None) -> list[str]:
    """Return a list with `tag` appended. With no list given, start a NEW empty list each call
    (the classic mutable-default-argument bug: never write tags=[] as a default)."""
    tags = [] if tags is None else tags
    tags.append(tag)
    return tags


def format_transcript(messages: list[dict[str, str]], width: int = 40) -> str:
    """One line per chat message: 'role: content', content cut to `width` characters with '...' when longer.
    Skip messages whose role is 'system'."""
    lines = []
    for m in messages:
        if m["role"] == "system":
            continue
        content = m["content"] if len(m["content"]) <= width else m["content"][:width] + "..."
        lines.append(f"{m['role']}: {content}")
    return "\n".join(lines)


def invert(mapping: dict[str, str]) -> dict[str, list[str]]:
    """Swap keys and values; values that appear more than once collect all their keys, sorted."""
    out: dict[str, list[str]] = {}
    for k, v in mapping.items():
        out.setdefault(v, []).append(k)
    return {v: sorted(ks) for v, ks in out.items()}


def pairwise_diffs(values: list[float]) -> list[float]:
    """Differences between neighbours: [1, 4, 9] -> [3, 5]. Use zip, not indexes."""
    return [b - a for a, b in zip(values, values[1:], strict=False)]

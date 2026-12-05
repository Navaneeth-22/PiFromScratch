"""Prerequisite P6: tooling, testing and debugging. Reference solutions.

Part A: write tests. `check_slugify(slugify)` must pass for a correct slugify and fail (raise AssertionError)
for each of several subtly broken versions the checker tries.
Part B: fix bugs. `median` and `parse_duration` in the exercise file contain bugs; read the failing tests and
tracebacks to find them.

Check your own version with: uv run pytest prereqs/tests/test_p6_testing.py
"""

from __future__ import annotations

import re
from collections.abc import Callable


def slugify(title: str) -> str:
    """The behaviour to test: lowercase, runs of non-alphanumeric characters become one '-',
    no leading or trailing '-', at most 50 characters (and no trailing '-' after cutting)."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug[:50].rstrip("-")


def check_slugify(slugify: Callable[[str], str]) -> None:
    """Part A: assert everything slugify promises. Cover every rule in its docstring, including edge cases."""
    assert slugify("Hello World") == "hello-world"
    assert slugify("Hello,   World!!") == "hello-world"  # runs collapse to one dash
    assert slugify("  --Hello--  ") == "hello"  # no leading or trailing dashes
    assert slugify("Agent 2.0 Launch") == "agent-2-0-launch"  # digits kept
    assert slugify("") == ""
    long = slugify("word " * 30)
    assert len(long) <= 50 and not long.endswith("-")
    assert slugify("a" * 60) == "a" * 50


def median(values: list[float]) -> float:
    """Part B: the median of a non-empty list, without modifying the list. ValueError on an empty list."""
    if not values:
        raise ValueError("median of empty list")
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def parse_duration(text: str) -> int:
    """Part B: '1h30m', '45s', '2m5s', '1h' -> seconds. ValueError for anything else (including '')."""
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", text.strip())
    if not text.strip() or not m:
        raise ValueError(f"bad duration {text!r}")
    h, mins, s = (int(g) if g else 0 for g in m.groups())
    return h * 3600 + mins * 60 + s

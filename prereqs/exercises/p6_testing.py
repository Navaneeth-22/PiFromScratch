"""Prerequisite P6: tooling, testing and debugging.

Part A: write tests. Fill in `check_slugify(slugify)` with assert statements covering every rule in slugify's
docstring. The checker runs your function against a correct slugify (it must pass) and against six subtly broken
versions (each must fail with an AssertionError). `slugify` below is correct: use it to try your asserts.

Part B: fix bugs. `median` and `parse_duration` below are buggy. Run the checks, read each failure and its
traceback, and fix the code. Don't change the tests.

Check your work with: uv run pytest prereqs/tests/test_p6_testing.py
Stuck? The reference solution is in prereqs/solutions/ (try for 10 minutes first).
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
    # Add more asserts: one bug-catching assert per rule in the docstring.


def median(values: list[float]) -> float:
    """Part B: the median of a non-empty list, without modifying the list. ValueError on an empty list."""
    values.sort()
    return values[len(values) // 2]


def parse_duration(text: str) -> int:
    """Part B: '1h30m', '45s', '2m5s', '1h' -> seconds. ValueError for anything else (including '')."""
    total = 0
    for amount, unit in re.findall(r"(\d+)([hms])", text):
        total += int(amount) * {"h": 360, "m": 60, "s": 1}[unit]
    return total

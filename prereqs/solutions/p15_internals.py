"""Prerequisite P15: Python internals, performance and interview classics: references and mutability,
the data model (dunder methods), hashing, copying, complexity, memory and exception groups.
Reference solutions.

Check your own version with: uv run pytest prereqs/tests/test_p15_internals.py
"""

from __future__ import annotations

import copy
import heapq
import math
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator
from typing import Any


def append_item(item: Any, items: list[Any] | None = None) -> list[Any]:
    """Append item to items and return the list. Called without `items`, return a NEW one-element list
    every time. (The classic bug: `items=[]` as a default is created once and shared by every call.)"""
    if items is None:
        items = []
    items.append(item)
    return items


def deep_merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Merge config dicts recursively: keys in b win, nested dicts merge. Return a new dict; neither input
    nor any nested dict/list inside them may be modified or shared with the result (deep copies)."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Vector:
    """A small immutable vector that behaves like a built-in: Vector(1, 2) + Vector(3, 4) == Vector(4, 6);
    v * 2 and 2 * v scale; abs(v) is the Euclidean length; len(v), iteration, v[i]; repr is "Vector(1, 2)";
    equal vectors hash equally (usable in sets and as dict keys); comparing with a non-Vector returns
    NotImplemented (so == is False, not an error)."""

    __slots__ = ("_xs",)

    def __init__(self, *xs: float) -> None:
        self._xs = tuple(xs)

    def __repr__(self) -> str:
        return f"Vector({', '.join(repr(x) for x in self._xs)})"

    def __len__(self) -> int:
        return len(self._xs)

    def __iter__(self) -> Iterator[float]:
        return iter(self._xs)

    def __getitem__(self, i: int) -> float:
        return self._xs[i]

    def __add__(self, other: object) -> Vector:
        if not isinstance(other, Vector):
            return NotImplemented
        if len(other) != len(self):
            raise ValueError("dimension mismatch")
        return Vector(*(a + b for a, b in zip(self, other, strict=True)))

    def __mul__(self, k: object) -> Vector:
        if not isinstance(k, (int, float)):
            return NotImplemented
        return Vector(*(x * k for x in self._xs))

    __rmul__ = __mul__

    def __abs__(self) -> float:
        return math.sqrt(sum(x * x for x in self._xs))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vector):
            return NotImplemented
        return self._xs == other._xs

    def __hash__(self) -> int:
        return hash(self._xs)


class LRUCache:
    """The interview classic: get and put in O(1). get(key) returns the value or -1 and marks the key
    most recently used; put beyond capacity evicts the least recently used key. (OrderedDict, or a dict
    plus a doubly linked list.)"""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._d: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any) -> Any:
        """Value or -1."""
        if key not in self._d:
            return -1
        self._d.move_to_end(key)
        return self._d[key]

    def put(self, key: Any, value: Any) -> None:
        """Insert or update, evicting the LRU key if needed."""
        self._d[key] = value
        self._d.move_to_end(key)
        if len(self._d) > self.capacity:
            self._d.popitem(last=False)


def top_k_frequent(words: list[str], k: int) -> list[str]:
    """The k most frequent words, most frequent first, ties broken alphabetically. O(n log k) with a heap
    (heapq.nsmallest with key (-count, word)) or Counter."""
    counts = Counter(words)
    return heapq.nsmallest(k, counts, key=lambda w: (-counts[w], w))


def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:
    """Indices (i, j), i < j, of the first pair (by j) summing to target, in ONE pass with a dict of
    value -> index (O(n), not the O(n^2) double loop). None if there's no pair."""
    seen: dict[int, int] = {}
    for j, x in enumerate(nums):
        if target - x in seen:
            return seen[target - x], j
        seen.setdefault(x, j)
    return None


def run_all(fns: list[Callable[[], Any]]) -> list[Any]:
    """Call every function even if some fail. All succeed -> list of results. Otherwise raise
    ExceptionGroup("some calls failed", [every exception, in call order]). Callers can then use
    `except* TimeoutError:` to handle each kind separately (Python 3.11+)."""
    results, errors = [], []
    for fn in fns:
        try:
            results.append(fn())
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    if errors:
        raise ExceptionGroup("some calls failed", errors)
    return results


def split_errors(fns: list[Callable[[], Any]]) -> dict[str, int]:
    """Call run_all(fns) and count failures by kind using except*: {"timeouts": n_TimeoutError,
    "others": n_other_exceptions}; zeros when everything succeeds."""
    counts = {"timeouts": 0, "others": 0}
    try:
        run_all(fns)
    except* TimeoutError as group:
        counts["timeouts"] = len(group.exceptions)
    except* Exception as group:
        counts["others"] = len(group.exceptions)
    return counts


class Node:
    """A tree node for a document outline. Implements __eq__ and __hash__ CONSISTENTLY on (title,
    children-as-tuple) so equal subtrees dedupe in a set; mutating a node that's already in a set is the
    caller's bug. Also __iter__ yields the titles depth-first, pre-order (this node first)."""

    __slots__ = ("title", "children")

    def __init__(self, title: str, children: list[Node] | None = None) -> None:
        self.title = title
        self.children = list(children or [])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Node):
            return NotImplemented
        return self.title == other.title and self.children == other.children

    def __hash__(self) -> int:
        return hash((self.title, tuple(self.children)))

    def __iter__(self) -> Iterator[str]:
        yield self.title
        for c in self.children:
            yield from c

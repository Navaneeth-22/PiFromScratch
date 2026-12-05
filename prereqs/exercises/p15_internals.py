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
    raise NotImplementedError("your code here")


def deep_merge(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Merge config dicts recursively: keys in b win, nested dicts merge. Return a new dict; neither input
    nor any nested dict/list inside them may be modified or shared with the result (deep copies)."""
    raise NotImplementedError("your code here")


class Vector:
    """A small immutable vector that behaves like a built-in: Vector(1, 2) + Vector(3, 4) == Vector(4, 6);
    v * 2 and 2 * v scale; abs(v) is the Euclidean length; len(v), iteration, v[i]; repr is "Vector(1, 2)";
    equal vectors hash equally (usable in sets and as dict keys); comparing with a non-Vector returns
    NotImplemented (so == is False, not an error)."""

    __slots__ = ("_xs",)

    def __init__(self, *xs: float) -> None:
        raise NotImplementedError("your code here")

    def __repr__(self) -> str:
        raise NotImplementedError("your code here")

    def __len__(self) -> int:
        raise NotImplementedError("your code here")

    def __iter__(self) -> Iterator[float]:
        raise NotImplementedError("your code here")

    def __getitem__(self, i: int) -> float:
        raise NotImplementedError("your code here")

    def __add__(self, other: object) -> Vector:
        raise NotImplementedError("your code here")

    def __mul__(self, k: object) -> Vector:
        raise NotImplementedError("your code here")

    __rmul__ = __mul__

    def __abs__(self) -> float:
        raise NotImplementedError("your code here")

    def __eq__(self, other: object) -> bool:
        raise NotImplementedError("your code here")

    def __hash__(self) -> int:
        raise NotImplementedError("your code here")


class LRUCache:
    """The interview classic: get and put in O(1). get(key) returns the value or -1 and marks the key
    most recently used; put beyond capacity evicts the least recently used key. (OrderedDict, or a dict
    plus a doubly linked list.)"""

    def __init__(self, capacity: int) -> None:
        raise NotImplementedError("your code here")

    def get(self, key: Any) -> Any:
        """Value or -1."""
        raise NotImplementedError("your code here")

    def put(self, key: Any, value: Any) -> None:
        """Insert or update, evicting the LRU key if needed."""
        raise NotImplementedError("your code here")


def top_k_frequent(words: list[str], k: int) -> list[str]:
    """The k most frequent words, most frequent first, ties broken alphabetically. O(n log k) with a heap
    (heapq.nsmallest with key (-count, word)) or Counter."""
    raise NotImplementedError("your code here")


def two_sum(nums: list[int], target: int) -> tuple[int, int] | None:
    """Indices (i, j), i < j, of the first pair (by j) summing to target, in ONE pass with a dict of
    value -> index (O(n), not the O(n^2) double loop). None if there's no pair."""
    raise NotImplementedError("your code here")


def run_all(fns: list[Callable[[], Any]]) -> list[Any]:
    """Call every function even if some fail. All succeed -> list of results. Otherwise raise
    ExceptionGroup("some calls failed", [every exception, in call order]). Callers can then use
    `except* TimeoutError:` to handle each kind separately (Python 3.11+)."""
    raise NotImplementedError("your code here")


def split_errors(fns: list[Callable[[], Any]]) -> dict[str, int]:
    """Call run_all(fns) and count failures by kind using except*: {"timeouts": n_TimeoutError,
    "others": n_other_exceptions}; zeros when everything succeeds."""
    raise NotImplementedError("your code here")


class Node:
    """A tree node for a document outline. Implements __eq__ and __hash__ CONSISTENTLY on (title,
    children-as-tuple) so equal subtrees dedupe in a set; mutating a node that's already in a set is the
    caller's bug. Also __iter__ yields the titles depth-first, pre-order (this node first)."""

    __slots__ = ("title", "children")

    def __init__(self, title: str, children: list[Node] | None = None) -> None:
        raise NotImplementedError("your code here")

    def __eq__(self, other: object) -> bool:
        raise NotImplementedError("your code here")

    def __hash__(self) -> int:
        raise NotImplementedError("your code here")

    def __iter__(self) -> Iterator[str]:
        raise NotImplementedError("your code here")

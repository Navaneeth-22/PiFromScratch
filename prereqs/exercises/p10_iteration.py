"""Prerequisite P10: iteration in depth: the iterator protocol, generators, send/close, yield from,
pipelines, itertools and async generators.

Exercises: replace every `raise NotImplementedError` with your code, then run the checks.
Stuck? The reference solution is in prereqs/solutions/ (try for 10 minutes first).

Check your own version with: uv run pytest prereqs/tests/test_p10_iteration.py
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import AsyncIterator, Callable, Generator, Iterable, Iterator
from typing import Any


class Countdown:
    """An ITERABLE (not an iterator): `for x in Countdown(3)` yields 3, 2, 1, and can be looped over again
    and again, because every call to __iter__ returns a fresh iterator."""

    def __init__(self, start: int) -> None:
        raise NotImplementedError("your code here")

    def __iter__(self) -> Iterator[int]:
        raise NotImplementedError("your code here")


class Fib:
    """An ITERATOR written by hand, without `yield`: __next__ returns 0, 1, 1, 2, 3, 5, ... and raises
    StopIteration once the next number would exceed `limit`. __iter__ returns self."""

    def __init__(self, limit: int) -> None:
        raise NotImplementedError("your code here")

    def __iter__(self) -> Fib:
        raise NotImplementedError("your code here")

    def __next__(self) -> int:
        raise NotImplementedError("your code here")


def sliding_window(items: Iterable[Any], n: int) -> Iterator[tuple[Any, ...]]:
    """Lazily yield every run of n consecutive items as a tuple: (1,2,3), (2,3,4), ... Works on endless input.
    Fewer than n items in total -> yields nothing."""
    raise NotImplementedError("your code here")


def running_mean() -> Generator[float | None, float, None]:
    """A coroutine-style generator. Prime it with next() (which yields None), then each .send(x) returns the
    mean of every value sent so far."""
    raise NotImplementedError("your code here")


def flatten(nested: Iterable[Any]) -> Iterator[Any]:
    """Yield the leaves of arbitrarily nested lists/tuples, left to right, using `yield from`.
    Strings and bytes are leaves, not sequences to descend into."""
    raise NotImplementedError("your code here")


def stream_with_stats(tokens: Iterable[str], stats: dict[str, Any]) -> Iterator[str]:
    """Pass tokens through unchanged. When the stream ends, OR the consumer stops early (break, or the
    generator is closed or garbage collected), record stats['tokens'] = how many were yielded and
    stats['complete'] = whether the input ran out. (Hint: try/finally around the loop.)"""
    raise NotImplementedError("your code here")


def delegate_and_total(parts: list[list[int]]) -> Generator[int, None, int]:
    """Yield every number of every part (delegating to a sub-generator per part with `yield from`) and
    RETURN the grand total. The sub-generator returns its part's sum; `yield from` evaluates to it."""

    raise NotImplementedError("your code here")


def take_within_budget(items: Iterable[Any], budget: float, cost: Callable[[Any], float]) -> Iterator[Any]:
    """Yield items while their cumulative cost stays <= budget; stop at the first item that would exceed it.
    Lazy: never reads past that item. (Like packing retrieved chunks into a context window.)"""
    raise NotImplementedError("your code here")


def group_runs(records: Iterable[dict[str, Any]], key: str) -> dict[Any, list[dict[str, Any]]]:
    """Group records by records[key] into {value: [records...]}, keeping input order within each group,
    for input in ANY order. (itertools.groupby only groups ADJACENT equal keys: sort first, stably.)"""
    raise NotImplementedError("your code here")


async def first_n(stream: AsyncIterator[Any], n: int) -> list[Any]:
    """Collect up to n items from an async iterator (async for), then stop and close it (aclose) so the
    producer can clean up. Returns the items."""
    raise NotImplementedError("your code here")

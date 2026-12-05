"""Prerequisite P10: iteration in depth: the iterator protocol, generators, send/close, yield from,
pipelines, itertools and async generators. Reference solutions.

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
        self.start = start

    def __iter__(self) -> Iterator[int]:
        n = self.start
        while n > 0:
            yield n
            n -= 1


class Fib:
    """An ITERATOR written by hand, without `yield`: __next__ returns 0, 1, 1, 2, 3, 5, ... and raises
    StopIteration once the next number would exceed `limit`. __iter__ returns self."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.a, self.b = 0, 1

    def __iter__(self) -> Fib:
        return self

    def __next__(self) -> int:
        if self.a > self.limit:
            raise StopIteration
        value = self.a
        self.a, self.b = self.b, self.a + self.b
        return value


def sliding_window(items: Iterable[Any], n: int) -> Iterator[tuple[Any, ...]]:
    """Lazily yield every run of n consecutive items as a tuple: (1,2,3), (2,3,4), ... Works on endless input.
    Fewer than n items in total -> yields nothing."""
    window: deque[Any] = deque(maxlen=n)
    for item in items:
        window.append(item)
        if len(window) == n:
            yield tuple(window)


def running_mean() -> Generator[float | None, float, None]:
    """A coroutine-style generator. Prime it with next() (which yields None), then each .send(x) returns the
    mean of every value sent so far."""
    total, count = 0.0, 0
    mean: float | None = None
    while True:
        x = yield mean
        total += x
        count += 1
        mean = total / count


def flatten(nested: Iterable[Any]) -> Iterator[Any]:
    """Yield the leaves of arbitrarily nested lists/tuples, left to right, using `yield from`.
    Strings and bytes are leaves, not sequences to descend into."""
    for item in nested:
        if isinstance(item, (list, tuple)):
            yield from flatten(item)
        else:
            yield item


def stream_with_stats(tokens: Iterable[str], stats: dict[str, Any]) -> Iterator[str]:
    """Pass tokens through unchanged. When the stream ends, OR the consumer stops early (break, or the
    generator is closed or garbage collected), record stats['tokens'] = how many were yielded and
    stats['complete'] = whether the input ran out. (Hint: try/finally around the loop.)"""
    count, complete = 0, False
    try:
        for token in tokens:
            count += 1
            yield token
        complete = True
    finally:
        stats["tokens"] = count
        stats["complete"] = complete


def delegate_and_total(parts: list[list[int]]) -> Generator[int, None, int]:
    """Yield every number of every part (delegating to a sub-generator per part with `yield from`) and
    RETURN the grand total. The sub-generator returns its part's sum; `yield from` evaluates to it."""

    def part_gen(part: list[int]) -> Generator[int, None, int]:
        for x in part:
            yield x
        return sum(part)

    total = 0
    for part in parts:
        total += yield from part_gen(part)
    return total


def take_within_budget(items: Iterable[Any], budget: float, cost: Callable[[Any], float]) -> Iterator[Any]:
    """Yield items while their cumulative cost stays <= budget; stop at the first item that would exceed it.
    Lazy: never reads past that item. (Like packing retrieved chunks into a context window.)"""
    spent = 0.0
    for item in items:
        spent += cost(item)
        if spent > budget:
            return
        yield item


def group_runs(records: Iterable[dict[str, Any]], key: str) -> dict[Any, list[dict[str, Any]]]:
    """Group records by records[key] into {value: [records...]}, keeping input order within each group,
    for input in ANY order. (itertools.groupby only groups ADJACENT equal keys: sort first, stably.)"""
    ordered = sorted(records, key=lambda r: r[key])
    return {k: list(g) for k, g in itertools.groupby(ordered, key=lambda r: r[key])}


async def first_n(stream: AsyncIterator[Any], n: int) -> list[Any]:
    """Collect up to n items from an async iterator (async for), then stop and close it (aclose) so the
    producer can clean up. Returns the items."""
    out: list[Any] = []
    try:
        async for item in stream:
            out.append(item)
            if len(out) >= n:
                break
    finally:
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            await aclose()
    return out

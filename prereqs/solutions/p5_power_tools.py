"""Prerequisite P5: Python power tools: generators, closures, decorators, context managers, regex.
Reference solutions.

Check your own version with: uv run pytest prereqs/tests/test_p5_power_tools.py
"""

from __future__ import annotations

import functools
import re
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any


def batches(items: Iterable[Any], size: int) -> Iterator[list[Any]]:
    """Generator: yield lists of up to `size` items, reading `items` lazily (it may be endless)."""
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def make_counter(start: int = 0) -> Callable[[], int]:
    """Closure: return a function that returns start+1, start+2, ... on successive calls."""
    count = start

    def next_value() -> int:
        nonlocal count
        count += 1
        return count

    return next_value


def retry(times: int, exceptions: tuple[type[BaseException], ...] = (Exception,), delay: float = 0.0) -> Callable:
    """Decorator factory: call the function up to `times` times while it raises one of `exceptions`,
    sleeping `delay` seconds between attempts; re-raise the last error. Keep the function's name (functools.wraps)."""
    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == times:
                        raise
                    time.sleep(delay)
            raise AssertionError("unreachable")
        return wrapper
    return decorator


@contextmanager
def timed(record: list[float]) -> Iterator[None]:
    """Context manager: append the elapsed seconds of the with-block to `record`, even if the block raises."""
    start = time.perf_counter()
    try:
        yield
    finally:
        record.append(time.perf_counter() - start)


def extract_code_blocks(markdown: str) -> list[str]:
    """Return the contents of every fenced code block (three backticks, optional language), without the fences."""
    return [m.strip("\n") for m in re.findall(r"```[^\n]*\n(.*?)```", markdown, flags=re.S)]


def parse_key_values(text: str) -> dict[str, str]:
    """Parse 'key=value' pairs separated by spaces; values may be double-quoted to contain spaces.
    'model=llama temp=0.2 name="my agent"' -> {'model': 'llama', 'temp': '0.2', 'name': 'my agent'}"""
    pairs = {}
    for m in re.finditer(r'(\w+)=(?:"([^"]*)"|(\S+))', text):
        key, quoted, plain = m.groups()
        pairs[key] = quoted if quoted is not None else plain
    return pairs


def redact_emails(text: str) -> str:
    """Replace every email address with [EMAIL]."""
    return re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[EMAIL]", text)


def memoize(fn: Callable) -> Callable:
    """Decorator: cache results by positional arguments and expose the cache size as wrapper.cache_size()."""
    cache: dict[tuple, Any] = {}

    @functools.wraps(fn)
    def wrapper(*args: Any) -> Any:
        if args not in cache:
            cache[args] = fn(*args)
        return cache[args]

    wrapper.cache_size = lambda: len(cache)  # type: ignore[attr-defined]
    return wrapper

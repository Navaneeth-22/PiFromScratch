"""Prerequisite P12: asyncio in depth: tasks, TaskGroup, cancellation, timeouts, semaphores, queues,
hedged requests and merging streams.

Exercises: replace every `raise NotImplementedError` with your code, then run the checks.
Stuck? The reference solution is in prereqs/solutions/ (try for 10 minutes first).

Check your own version with: uv run pytest prereqs/tests/test_p12_asyncio.py
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable
from typing import Any


async def gather_with_timeout(coros: list[Coroutine[Any, Any, Any]], timeout: float) -> list[Any]:
    """Run all coroutines concurrently. Return their results IN INPUT ORDER, with None in place of any that
    didn't finish within `timeout` seconds (those must be cancelled, not left running). An exception
    from a coroutine propagates."""

    raise NotImplementedError("your code here")


async def first_success(attempts: list[Callable[[], Awaitable[Any]]]) -> Any:
    """Hedged requests: start every attempt at once (each is a zero-argument async function), return the
    FIRST result that doesn't raise, and cancel the rest. If every attempt raises, raise the exception
    of the last one to fail."""
    raise NotImplementedError("your code here")


async def bounded_map(fn: Callable[[Any], Awaitable[Any]], items: Iterable[Any], limit: int) -> list[Any]:
    """Apply async `fn` to every item with at most `limit` calls in flight at once (asyncio.Semaphore).
    Results in input order. Use asyncio.TaskGroup so that if one call fails, the others are cancelled and
    the error propagates (as an ExceptionGroup)."""
    raise NotImplementedError("your code here")


async def worker_pool(items: list[Any], handler: Callable[[Any], Awaitable[Any]], workers: int,
                      maxsize: int = 0) -> list[Any]:
    """Producer/consumer with asyncio.Queue(maxsize): one producer puts (index, item) pairs, `workers`
    consumer tasks take them and run `handler`. Return results in input order. Shut workers down cleanly
    (a sentinel per worker, or queue.join() and then cancel). A bounded queue gives backpressure: the
    producer waits when consumers fall behind."""
    raise NotImplementedError("your code here")


async def retry_async(fn: Callable[[], Awaitable[Any]], attempts: int, base_delay: float,
                      retry_on: tuple[type[BaseException], ...] = (Exception,),
                      sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep) -> Any:
    """Call `fn` up to `attempts` times while it raises one of `retry_on`, awaiting
    sleep(base_delay * 2**k) before retry k+1 (k = 0, 1, ...). Re-raise the last error.
    asyncio.CancelledError must NEVER be swallowed or retried: let it propagate at once."""
    raise NotImplementedError("your code here")


async def guarded(coro: Coroutine[Any, Any, Any], cleanup: Callable[[], Awaitable[Any]]) -> Any:
    """Await `coro`; whether it returns, raises or is CANCELLED, await cleanup() afterwards. Cancellation
    must still propagate to the caller after cleanup (don't swallow CancelledError)."""
    raise NotImplementedError("your code here")


async def merge_streams(*streams: AsyncIterator[Any]) -> AsyncIterator[Any]:
    """Async generator: yield items from several async iterators AS THEY ARRIVE (not one stream after
    another), finishing when all are exhausted. If the consumer stops early, cancel the readers."""
    raise NotImplementedError("your code here")


async def run_blocking(fn: Callable[..., Any], *args: Any) -> Any:
    """Run a BLOCKING function (file IO, a sync SDK, CPU work that releases the GIL) without freezing the
    event loop: asyncio.to_thread."""
    raise NotImplementedError("your code here")

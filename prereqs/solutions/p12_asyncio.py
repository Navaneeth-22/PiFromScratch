"""Prerequisite P12: asyncio in depth: tasks, TaskGroup, cancellation, timeouts, semaphores, queues,
hedged requests and merging streams. Reference solutions.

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

    async def one(c: Coroutine[Any, Any, Any]) -> Any:
        try:
            async with asyncio.timeout(timeout):
                return await c
        except TimeoutError:
            return None

    return list(await asyncio.gather(*(one(c) for c in coros)))


async def first_success(attempts: list[Callable[[], Awaitable[Any]]]) -> Any:
    """Hedged requests: start every attempt at once (each is a zero-argument async function), return the
    FIRST result that doesn't raise, and cancel the rest. If every attempt raises, raise the exception
    of the last one to fail."""
    tasks = [asyncio.create_task(a()) for a in attempts]
    last_error: BaseException | None = None
    try:
        for next_done in asyncio.as_completed(tasks):
            try:
                return await next_done
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        assert last_error is not None
        raise last_error
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def bounded_map(fn: Callable[[Any], Awaitable[Any]], items: Iterable[Any], limit: int) -> list[Any]:
    """Apply async `fn` to every item with at most `limit` calls in flight at once (asyncio.Semaphore).
    Results in input order. Use asyncio.TaskGroup so that if one call fails, the others are cancelled and
    the error propagates (as an ExceptionGroup)."""
    sem = asyncio.Semaphore(limit)

    async def one(x: Any) -> Any:
        async with sem:
            return await fn(x)

    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(one(x)) for x in items]
    return [t.result() for t in tasks]


async def worker_pool(items: list[Any], handler: Callable[[Any], Awaitable[Any]], workers: int,
                      maxsize: int = 0) -> list[Any]:
    """Producer/consumer with asyncio.Queue(maxsize): one producer puts (index, item) pairs, `workers`
    consumer tasks take them and run `handler`. Return results in input order. Shut workers down cleanly
    (a sentinel per worker, or queue.join() and then cancel). A bounded queue gives backpressure: the
    producer waits when consumers fall behind."""
    queue: asyncio.Queue[tuple[int, Any] | None] = asyncio.Queue(maxsize)
    results: list[Any] = [None] * len(items)

    async def consumer() -> None:
        while True:
            job = await queue.get()
            try:
                if job is None:
                    return
                i, item = job
                results[i] = await handler(item)
            finally:
                queue.task_done()

    async def producer() -> None:
        for i, item in enumerate(items):
            await queue.put((i, item))
        for _ in range(workers):
            await queue.put(None)

    async with asyncio.TaskGroup() as tg:
        for _ in range(workers):
            tg.create_task(consumer())
        tg.create_task(producer())
    return results


async def retry_async(fn: Callable[[], Awaitable[Any]], attempts: int, base_delay: float,
                      retry_on: tuple[type[BaseException], ...] = (Exception,),
                      sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep) -> Any:
    """Call `fn` up to `attempts` times while it raises one of `retry_on`, awaiting
    sleep(base_delay * 2**k) before retry k+1 (k = 0, 1, ...). Re-raise the last error.
    asyncio.CancelledError must NEVER be swallowed or retried: let it propagate at once."""
    for k in range(attempts):
        try:
            return await fn()
        except asyncio.CancelledError:
            raise
        except retry_on:
            if k == attempts - 1:
                raise
            await sleep(base_delay * 2**k)
    raise RuntimeError("attempts must be >= 1")


async def guarded(coro: Coroutine[Any, Any, Any], cleanup: Callable[[], Awaitable[Any]]) -> Any:
    """Await `coro`; whether it returns, raises or is CANCELLED, await cleanup() afterwards. Cancellation
    must still propagate to the caller after cleanup (don't swallow CancelledError)."""
    try:
        return await coro
    finally:
        await cleanup()


async def merge_streams(*streams: AsyncIterator[Any]) -> AsyncIterator[Any]:
    """Async generator: yield items from several async iterators AS THEY ARRIVE (not one stream after
    another), finishing when all are exhausted. If the consumer stops early, cancel the readers."""
    queue: asyncio.Queue[tuple[bool, Any]] = asyncio.Queue()
    done = object()

    async def pump(stream: AsyncIterator[Any]) -> None:
        async for item in stream:
            await queue.put((True, item))
        await queue.put((False, done))

    tasks = [asyncio.create_task(pump(s)) for s in streams]
    remaining = len(tasks)
    try:
        while remaining:
            is_item, value = await queue.get()
            if is_item:
                yield value
            else:
                remaining -= 1
    finally:
        for t in tasks:
            t.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(*tasks, return_exceptions=True)


async def run_blocking(fn: Callable[..., Any], *args: Any) -> Any:
    """Run a BLOCKING function (file IO, a sync SDK, CPU work that releases the GIL) without freezing the
    event loop: asyncio.to_thread."""
    return await asyncio.to_thread(fn, *args)

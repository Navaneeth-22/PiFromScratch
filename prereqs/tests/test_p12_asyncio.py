"""Checks for prerequisite P12: asyncio in depth. Run: uv run pytest prereqs/tests/test_p12_asyncio.py"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from conftest import load

m = load("p12_asyncio")


def run(coro):
    return asyncio.run(coro)


def test_gather_with_timeout_cancels_slow_ones():
    cancelled = []

    async def job(x, delay):
        try:
            await asyncio.sleep(delay)
            return x
        except asyncio.CancelledError:
            cancelled.append(x)
            raise

    async def main():
        t0 = time.perf_counter()
        out = await m.gather_with_timeout([job("a", 0.01), job("b", 1.0), job("c", 0.02)], timeout=0.1)
        return out, time.perf_counter() - t0

    out, elapsed = run(main())
    assert out == ["a", None, "c"] and elapsed < 0.5 and cancelled == ["b"]


def test_first_success_is_hedged():
    cancelled = []

    async def fail():
        await asyncio.sleep(0.01)
        raise ConnectionError("down")

    async def fast():
        await asyncio.sleep(0.03)
        return "fast"

    async def slow():
        try:
            await asyncio.sleep(1)
            return "slow"
        except asyncio.CancelledError:
            cancelled.append("slow")
            raise

    assert run(m.first_success([fail, slow, fast])) == "fast"
    assert cancelled == ["slow"]

    async def bad1():
        raise ValueError("1")

    async def bad2():
        await asyncio.sleep(0.01)
        raise KeyError("2")

    with pytest.raises(KeyError):
        run(m.first_success([bad1, bad2]))


def test_bounded_map_limits_concurrency():
    state = {"now": 0, "max": 0}

    async def work(x):
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        await asyncio.sleep(0.01)
        state["now"] -= 1
        return x * x

    assert run(m.bounded_map(work, range(10), limit=3)) == [x * x for x in range(10)]
    assert state["max"] == 3

    async def boom(x):
        if x == 2:
            raise ValueError("bad item")
        await asyncio.sleep(0.05)
        return x

    with pytest.raises(ExceptionGroup):
        run(m.bounded_map(boom, range(4), limit=4))


def test_worker_pool_keeps_order_and_finishes():
    seen = []

    async def handler(x):
        await asyncio.sleep(0.001 * (5 - x % 5))
        seen.append(x)
        return x + 100

    out = run(m.worker_pool(list(range(12)), handler, workers=3, maxsize=2))
    assert out == [x + 100 for x in range(12)] and sorted(seen) == list(range(12))
    assert run(m.worker_pool([], handler, workers=2)) == []


def test_retry_async_backoff_and_cancellation():
    slept, calls = [], []

    async def fake_sleep(s):
        slept.append(s)

    async def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError
        return "ok"

    assert run(m.retry_async(flaky, 4, 0.5, (TimeoutError,), sleep=fake_sleep)) == "ok"
    assert slept == [0.5, 1.0]

    tries = []

    async def cancelled():
        tries.append(1)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        run(m.retry_async(cancelled, 5, 0.0, (BaseException,), sleep=fake_sleep))
    assert tries == [1]


def test_guarded_cleans_up_on_cancel():
    cleaned = []

    async def cleanup():
        cleaned.append(True)

    async def main():
        task = asyncio.create_task(m.guarded(asyncio.sleep(10), cleanup))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    run(main())
    assert cleaned == [True]
    assert run(m.guarded(asyncio.sleep(0, result=7), cleanup)) == 7 and len(cleaned) == 2


def test_merge_streams_interleaves():
    async def ticker(name, delay, n):
        for i in range(n):
            await asyncio.sleep(delay)
            yield f"{name}{i}"

    async def main():
        return [x async for x in m.merge_streams(ticker("slow", 0.03, 2), ticker("fast", 0.01, 3))]

    out = run(main())
    assert sorted(out) == ["fast0", "fast1", "fast2", "slow0", "slow1"]
    assert out.index("fast0") < out.index("slow0")  # as they arrive, not stream by stream


def test_run_blocking_keeps_the_loop_responsive():
    def blocking():
        time.sleep(0.2)
        return threading.current_thread().name

    async def main():
        ticks = 0

        async def ticker():
            nonlocal ticks
            for _ in range(10):
                await asyncio.sleep(0.01)
                ticks += 1

        name, _ = await asyncio.gather(m.run_blocking(blocking), ticker())
        return name, ticks

    name, ticks = run(main())
    assert name != threading.main_thread().name and ticks == 10

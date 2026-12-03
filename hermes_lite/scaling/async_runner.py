"""Async LLM calls at scale (lesson 37).

An LLM call spends almost all its time WAITING for the provider. Waiting is
cheap with asyncio: one thread can hold thousands of in-flight requests.
Threads work too, but each costs ~8 MB of stack and OS scheduling; at 10,000
concurrent calls asyncio wins clearly.

But "as concurrent as possible" is wrong too. Unbounded concurrency:
  * blows through provider rate limits (a 429 storm),
  * exhausts sockets, file descriptors and memory,
  * makes every request slower once the provider queues them.

So production code has three controls, all here:
  1. a concurrency limit   asyncio.Semaphore: at most N requests in flight
  2. a rate limit          a token bucket shared by all tasks (RPM/TPM)
  3. deadlines             each request gives up after its time budget, and the
                           whole batch can be cancelled cleanly

``run_batch`` processes thousands of prompts with those controls, retries
transient errors with jittered backoff, preserves input order, and reports
throughput. It's the core of every offline pipeline: evals, data labelling,
embedding a corpus, generating training data.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import openai

from hermes_lite.resilience import is_retryable, retry_after_seconds


class AsyncTokenBucket:
    """Token bucket for asyncio: `await bucket.acquire(n)` waits without blocking the event loop."""

    def __init__(self, rate_per_s: float, capacity: float | None = None, clock: Callable[[], float] = time.monotonic):
        self.rate, self.capacity, self.clock = rate_per_s, capacity or max(1.0, rate_per_s), clock
        self.tokens, self.last = self.capacity, clock()
        self._lock = asyncio.Lock()

    async def acquire(self, n: float = 1.0) -> None:
        if n > self.capacity:
            raise ValueError(f"asked for {n} tokens but the bucket holds at most {self.capacity}")
        async with self._lock:  # one waiter at a time keeps it fair (FIFO-ish) and correct
            while True:
                now = self.clock()
                self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
                self.last = now
                if self.tokens >= n:
                    self.tokens -= n
                    return
                await asyncio.sleep((n - self.tokens) / self.rate)


@dataclass
class BatchResult:
    index: int
    output: str | None = None
    error: str | None = None
    attempts: int = 0
    latency_s: float = 0.0


@dataclass
class BatchReport:
    results: list[BatchResult]
    wall_s: float
    max_in_flight: int
    errors: int = field(init=False)

    def __post_init__(self) -> None:
        self.errors = sum(r.error is not None for r in self.results)

    @property
    def throughput(self) -> float:
        return len(self.results) / self.wall_s if self.wall_s else 0.0


async def run_batch(
    items: list[str],
    call: Callable[[str], Awaitable[str]],
    concurrency: int = 16,
    rpm: float | None = None,
    max_attempts: int = 4,
    timeout_s: float = 120.0,
    on_result: Callable[[BatchResult], None] | None = None,
) -> BatchReport:
    """Run `call(item)` for every item with bounded concurrency, rate limiting, retries and deadlines."""
    sem = asyncio.Semaphore(concurrency)
    bucket = AsyncTokenBucket(rpm / 60, capacity=max(1.0, rpm / 60)) if rpm else None
    in_flight = 0
    peak = 0

    async def one(i: int, item: str) -> BatchResult:
        nonlocal in_flight, peak
        res = BatchResult(index=i)
        started = time.monotonic()
        delay = 0.0
        for attempt in range(max_attempts):
            res.attempts = attempt + 1
            if bucket:
                await bucket.acquire()
            async with sem:  # the limit covers only the time we actually hold a request open
                in_flight += 1
                peak = max(peak, in_flight)
                try:
                    res.output = await asyncio.wait_for(call(item), timeout_s)
                    res.error = None
                    break
                except Exception as exc:  # noqa: BLE001 - classify below
                    res.error = f"{type(exc).__name__}: {exc}"[:300]
                    retryable = isinstance(exc, asyncio.TimeoutError) or is_retryable(exc)
                    if not retryable or attempt == max_attempts - 1:
                        break
                    delay = retry_after_seconds(exc) or random.uniform(0, min(20.0, 0.5 * 2**attempt))
                finally:
                    in_flight -= 1
            await asyncio.sleep(delay)  # back off OUTSIDE the semaphore, so others can use the slot
        res.latency_s = time.monotonic() - started
        if on_result:
            on_result(res)
        return res

    t0 = time.monotonic()
    results = await asyncio.gather(*(one(i, it) for i, it in enumerate(items)))
    return BatchReport(results=list(results), wall_s=time.monotonic() - t0, max_in_flight=peak)


def openai_caller(client: openai.AsyncOpenAI, model: str, system: str | None = None) -> Callable[[str], Awaitable[str]]:
    """A `call` for run_batch: one chat completion per item."""

    async def call(prompt: str) -> str:
        messages: list[Any] = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        resp = await client.chat.completions.create(model=model, messages=messages)
        return resp.choices[0].message.content or ""

    return call

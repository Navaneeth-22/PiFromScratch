"""Prerequisite P13: concurrency and parallelism: threads, locks, queues, processes, the GIL and
contextvars.

Exercises: replace every `raise NotImplementedError` with your code, then run the checks.
Stuck? The reference solution is in prereqs/solutions/ (try for 10 minutes first).

Check your own version with: uv run pytest prereqs/tests/test_p13_concurrency.py
"""

from __future__ import annotations

import contextvars
import queue
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any


def parallel_map(fn: Callable[[Any], Any], items: Iterable[Any], workers: int) -> list[Any]:
    """Run fn over items on a thread pool of `workers` threads; results in input order. An exception in
    any call propagates."""
    raise NotImplementedError("your code here")


class SafeCounter:
    """A counter that many threads can increment at once without losing updates. `n += 1` is a
    read-modify-write: two threads can read the same value. Guard it with a threading.Lock."""

    def __init__(self) -> None:
        raise NotImplementedError("your code here")

    def increment(self, by: int = 1) -> None:
        """Add `by` atomically."""
        raise NotImplementedError("your code here")

    @property
    def value(self) -> int:
        """The current count."""
        raise NotImplementedError("your code here")


class ThreadSafeLRU:
    """A least-recently-used cache safe to share between threads (an embedding cache, say). get() of a
    present key marks it most recently used; put() beyond `capacity` evicts the least recently used.
    Every method holds one lock for its whole read-modify-write."""

    def __init__(self, capacity: int) -> None:
        raise NotImplementedError("your code here")

    def get(self, key: Any, default: Any = None) -> Any:
        """Return the value for key (marking it most recently used), or default."""
        raise NotImplementedError("your code here")

    def put(self, key: Any, value: Any) -> None:
        """Insert or update; evict the least recently used entry if over capacity."""
        raise NotImplementedError("your code here")

    def get_or_compute(self, key: Any, compute: Callable[[], Any]) -> Any:
        """Return the cached value, or compute, store and return it. compute() must run at most once per
        key even when many threads ask for the same missing key at the same moment."""
        raise NotImplementedError("your code here")


_STOP = object()


def producer_consumer(items: Iterable[Any], work: Callable[[Any], Any], n_workers: int) -> list[Any]:
    """Thread version of a worker pool with queue.Queue: the caller's thread produces (index, item),
    `n_workers` threads consume and call work(item); stop each worker with a sentinel. Results in input
    order. If work() raises, re-raise that exception in the caller after all threads have finished."""
    raise NotImplementedError("your code here")


def cpu_parallel(fn: Callable[[Any], Any], items: list[Any], workers: int) -> list[Any]:
    """CPU-bound work in parallel on a ProcessPoolExecutor (threads don't speed up pure-Python CPU work
    because of the GIL). fn and items must be picklable: a module-level function, not a lambda."""
    raise NotImplementedError("your code here")


def run_with_context(fn: Callable[..., Any], *args: Any) -> Callable[[], Any]:
    """Capture the CURRENT contextvars context now and return a zero-argument function that runs
    fn(*args) inside that copy, so a worker thread sees the caller's ContextVar values (trace ids, request
    ids). New threads start with an empty context otherwise."""
    raise NotImplementedError("your code here")


class Once:
    """Run an expensive initialiser exactly once, even when many threads call get() at the same moment
    (loading a model, opening a client). Uses double-checked locking with threading.Lock."""

    def __init__(self, init: Callable[[], Any]) -> None:
        raise NotImplementedError("your code here")

    def get(self) -> Any:
        """Return the initialised value, initialising on first use."""
        raise NotImplementedError("your code here")

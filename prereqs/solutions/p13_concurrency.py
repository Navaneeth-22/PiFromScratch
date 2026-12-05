"""Prerequisite P13: concurrency and parallelism: threads, locks, queues, processes, the GIL and
contextvars. Reference solutions.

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
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


class SafeCounter:
    """A counter that many threads can increment at once without losing updates. `n += 1` is a
    read-modify-write: two threads can read the same value. Guard it with a threading.Lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = 0

    def increment(self, by: int = 1) -> None:
        """Add `by` atomically."""
        with self._lock:
            self._value += by

    @property
    def value(self) -> int:
        """The current count."""
        with self._lock:
            return self._value


class ThreadSafeLRU:
    """A least-recently-used cache safe to share between threads (an embedding cache, say). get() of a
    present key marks it most recently used; put() beyond `capacity` evicts the least recently used.
    Every method holds one lock for its whole read-modify-write."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._data: OrderedDict[Any, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any, default: Any = None) -> Any:
        """Return the value for key (marking it most recently used), or default."""
        with self._lock:
            if key not in self._data:
                return default
            self._data.move_to_end(key)
            return self._data[key]

    def put(self, key: Any, value: Any) -> None:
        """Insert or update; evict the least recently used entry if over capacity."""
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.capacity:
                self._data.popitem(last=False)

    def get_or_compute(self, key: Any, compute: Callable[[], Any]) -> Any:
        """Return the cached value, or compute, store and return it. compute() must run at most once per
        key even when many threads ask for the same missing key at the same moment."""
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
            value = compute()  # held under the lock: simple and correct; per-key locks scale better
            self._data[key] = value
            while len(self._data) > self.capacity:
                self._data.popitem(last=False)
            return value


_STOP = object()


def producer_consumer(items: Iterable[Any], work: Callable[[Any], Any], n_workers: int) -> list[Any]:
    """Thread version of a worker pool with queue.Queue: the caller's thread produces (index, item),
    `n_workers` threads consume and call work(item); stop each worker with a sentinel. Results in input
    order. If work() raises, re-raise that exception in the caller after all threads have finished."""
    q: queue.Queue[Any] = queue.Queue()
    results: dict[int, Any] = {}
    errors: list[BaseException] = []
    lock = threading.Lock()

    def consumer() -> None:
        while True:
            job = q.get()
            if job is _STOP:
                return
            i, item = job
            try:
                value = work(item)
                with lock:
                    results[i] = value
            except BaseException as exc:  # noqa: BLE001 - handed to the caller
                with lock:
                    errors.append(exc)

    threads = [threading.Thread(target=consumer) for _ in range(n_workers)]
    for t in threads:
        t.start()
    count = 0
    for i, item in enumerate(items):
        q.put((i, item))
        count += 1
    for _ in threads:
        q.put(_STOP)
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return [results[i] for i in range(count)]


def cpu_parallel(fn: Callable[[Any], Any], items: list[Any], workers: int) -> list[Any]:
    """CPU-bound work in parallel on a ProcessPoolExecutor (threads don't speed up pure-Python CPU work
    because of the GIL). fn and items must be picklable: a module-level function, not a lambda."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def run_with_context(fn: Callable[..., Any], *args: Any) -> Callable[[], Any]:
    """Capture the CURRENT contextvars context now and return a zero-argument function that runs
    fn(*args) inside that copy, so a worker thread sees the caller's ContextVar values (trace ids, request
    ids). New threads start with an empty context otherwise."""
    ctx = contextvars.copy_context()
    return lambda: ctx.run(fn, *args)


class Once:
    """Run an expensive initialiser exactly once, even when many threads call get() at the same moment
    (loading a model, opening a client). Uses double-checked locking with threading.Lock."""

    def __init__(self, init: Callable[[], Any]) -> None:
        self._init = init
        self._lock = threading.Lock()
        self._done = False
        self._value: Any = None

    def get(self) -> Any:
        """Return the initialised value, initialising on first use."""
        if not self._done:
            with self._lock:
                if not self._done:
                    self._value = self._init()
                    self._done = True
        return self._value

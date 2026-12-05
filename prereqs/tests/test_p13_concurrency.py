"""Checks for prerequisite P13: concurrency and parallelism. Run: uv run pytest prereqs/tests/test_p13_concurrency.py"""

from __future__ import annotations

import contextvars
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import load

m = load("p13_concurrency")


def test_parallel_map_overlaps_waiting():
    def slow(x):
        time.sleep(0.1)
        return x * 2

    t0 = time.perf_counter()
    assert m.parallel_map(slow, range(8), workers=8) == [x * 2 for x in range(8)]
    assert time.perf_counter() - t0 < 0.5  # 8 x 0.1 s of waiting overlapped

    def boom(x):
        raise ValueError(x)

    with pytest.raises(ValueError):
        m.parallel_map(boom, [1], workers=2)


def test_safe_counter_loses_no_updates():
    c = m.SafeCounter()

    def bump():
        for _ in range(5000):
            c.increment()

    threads = [threading.Thread(target=bump) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert c.value == 40_000
    assert hasattr(c, "_lock") or any(isinstance(v, type(threading.Lock())) for v in vars(c).values())


def test_lru_eviction_order():
    lru = m.ThreadSafeLRU(2)
    lru.put("a", 1)
    lru.put("b", 2)
    assert lru.get("a") == 1  # a is now most recent
    lru.put("c", 3)  # evicts b
    assert lru.get("b") is None and lru.get("a") == 1 and lru.get("c") == 3
    assert lru.get("zzz", "default") == "default"


def test_lru_get_or_compute_runs_once():
    lru = m.ThreadSafeLRU(10)
    calls = []

    def compute():
        calls.append(1)
        time.sleep(0.05)
        return "vec"

    with ThreadPoolExecutor(16) as pool:
        out = list(pool.map(lambda _: lru.get_or_compute("k", compute), range(16)))
    assert out == ["vec"] * 16 and len(calls) == 1


def test_producer_consumer():
    def work(x):
        time.sleep(0.001 * (x % 3))
        return x * x

    assert m.producer_consumer(range(20), work, n_workers=4) == [x * x for x in range(20)]
    assert m.producer_consumer([], work, n_workers=2) == []
    before = threading.active_count()

    def bad(x):
        if x == 3:
            raise KeyError("boom")
        return x

    with pytest.raises(KeyError):
        m.producer_consumer(range(6), bad, n_workers=3)
    assert threading.active_count() == before  # every worker was stopped and joined


def test_cpu_parallel_uses_processes():
    assert m.cpu_parallel(math.factorial, [5, 6, 7], workers=2) == [120, 720, 5040]


def test_run_with_context_carries_contextvars():
    request_id = contextvars.ContextVar("request_id", default="none")
    request_id.set("req-42")

    def read():
        return request_id.get()

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(read).result() == "none"  # a plain thread doesn't inherit it
        assert pool.submit(m.run_with_context(read)).result() == "req-42"


def test_once_initialises_once():
    calls = []

    def load_model():
        calls.append(1)
        time.sleep(0.05)
        return "model"

    once = m.Once(load_model)
    with ThreadPoolExecutor(12) as pool:
        assert set(pool.map(lambda _: once.get(), range(12))) == {"model"}
    assert len(calls) == 1

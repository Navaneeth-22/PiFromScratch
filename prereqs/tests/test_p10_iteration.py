"""Checks for prerequisite P10: iteration in depth. Run: uv run pytest prereqs/tests/test_p10_iteration.py"""

from __future__ import annotations

import asyncio
import gc
import itertools

from conftest import load

m = load("p10_iteration")


def test_countdown_is_reiterable():
    c = m.Countdown(3)
    assert list(c) == [3, 2, 1]
    assert list(c) == [3, 2, 1]  # an iterable gives a fresh iterator every time
    assert list(m.Countdown(0)) == []
    it1, it2 = iter(c), iter(c)
    assert next(it1) == 3 and next(it2) == 3 and next(it1) == 2


def test_fib_is_a_one_shot_iterator():
    f = m.Fib(10)
    assert iter(f) is f
    assert list(f) == [0, 1, 1, 2, 3, 5, 8]
    assert list(f) == []  # exhausted: iterators are one-shot
    assert "__next__" in type(f).__dict__


def test_sliding_window():
    assert list(m.sliding_window([1, 2, 3, 4], 3)) == [(1, 2, 3), (2, 3, 4)]
    assert list(m.sliding_window([1, 2], 3)) == []
    endless = m.sliding_window(itertools.count(), 2)
    assert next(endless) == (0, 1) and next(endless) == (1, 2)


def test_running_mean_uses_send():
    g = m.running_mean()
    assert next(g) is None
    assert g.send(10) == 10
    assert g.send(20) == 15
    assert g.send(0) == 10


def test_flatten():
    assert list(m.flatten([1, [2, [3, (4, 5)]], "ab", [[]], 6])) == [1, 2, 3, 4, 5, "ab", 6]
    assert list(m.flatten([])) == []


def test_stream_with_stats_records_on_early_stop():
    stats: dict = {}
    assert list(m.stream_with_stats(["a", "b"], stats)) == ["a", "b"]
    assert stats == {"tokens": 2, "complete": True}

    stats = {}
    for tok in m.stream_with_stats(iter(["a", "b", "c", "d"]), stats):
        if tok == "b":
            break
    gc.collect()  # the abandoned generator is closed -> its finally runs
    assert stats == {"tokens": 2, "complete": False}

    stats = {}
    g = m.stream_with_stats(["x", "y", "z"], stats)
    next(g), next(g)
    g.close()
    assert stats == {"tokens": 2, "complete": False}


def test_delegate_and_total_returns_value():
    g = m.delegate_and_total([[1, 2], [3], []])
    seen = []
    try:
        while True:
            seen.append(next(g))
    except StopIteration as done:
        assert done.value == 6
    assert seen == [1, 2, 3]


def test_take_within_budget_is_lazy():
    assert list(m.take_within_budget(["aa", "bbb", "c", "dddd"], 6, len)) == ["aa", "bbb", "c"]
    assert list(m.take_within_budget(["aaaa"], 3, len)) == []
    read = []

    def source():
        for i in itertools.count():
            read.append(i)
            yield i

    assert list(m.take_within_budget(source(), 3, lambda x: 1)) == [0, 1, 2]
    assert read == [0, 1, 2, 3]  # stopped at the first item over budget


def test_group_runs_handles_unsorted_input():
    rows = [{"k": "b", "i": 1}, {"k": "a", "i": 2}, {"k": "b", "i": 3}]
    g = m.group_runs(rows, "k")
    assert g == {"a": [{"k": "a", "i": 2}], "b": [{"k": "b", "i": 1}, {"k": "b", "i": 3}]}


def test_first_n_closes_the_async_stream():
    closed = []

    async def tokens():
        try:
            for i in itertools.count():
                await asyncio.sleep(0)
                yield i
        finally:
            closed.append(True)

    assert asyncio.run(m.first_n(tokens(), 3)) == [0, 1, 2]
    assert closed == [True]

    async def short():
        yield "only"

    assert asyncio.run(m.first_n(short(), 5)) == ["only"]

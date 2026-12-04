"""Checks for prerequisite P5: Python power tools. Run: uv run pytest prereqs/tests/test_p5_power_tools.py"""

from __future__ import annotations

import itertools
import time

import pytest
from conftest import load

m = load("p5_power_tools")


def test_batches_is_lazy():
    assert list(m.batches([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]
    assert list(m.batches([], 3)) == []
    endless = m.batches(itertools.count(), 3)  # must not try to read everything first
    assert next(endless) == [0, 1, 2] and next(endless) == [3, 4, 5]


def test_make_counter_keeps_separate_state():
    a, b = m.make_counter(), m.make_counter(10)
    assert [a(), a(), b(), a()] == [1, 2, 11, 3]


def test_retry():
    calls = []

    @m.retry(3, exceptions=(ConnectionError,))
    def flaky():
        """Fails twice."""
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("down")
        return "up"

    assert flaky() == "up" and len(calls) == 3
    assert flaky.__name__ == "flaky" and flaky.__doc__ == "Fails twice."

    @m.retry(2, exceptions=(ConnectionError,))
    def always_down():
        calls.append(1)
        raise ConnectionError("still down")

    calls.clear()
    with pytest.raises(ConnectionError):
        always_down()
    assert len(calls) == 2

    @m.retry(5, exceptions=(ConnectionError,))
    def wrong_kind():
        calls.append(1)
        raise KeyError("not retried")

    calls.clear()
    with pytest.raises(KeyError):
        wrong_kind()
    assert len(calls) == 1


def test_timed_records_even_on_error():
    record = []
    with m.timed(record):
        time.sleep(0.05)
    with pytest.raises(RuntimeError):
        with m.timed(record):
            raise RuntimeError
    assert len(record) == 2 and record[0] >= 0.04


def test_extract_code_blocks():
    md = "Text\n```python\nprint(1)\n```\nmore\n```\nSELECT 1;\nSELECT 2;\n```\n"
    assert m.extract_code_blocks(md) == ["print(1)", "SELECT 1;\nSELECT 2;"]
    assert m.extract_code_blocks("no code") == []


def test_parse_key_values():
    assert m.parse_key_values('model=llama temp=0.2 name="my agent"') == {"model": "llama", "temp": "0.2", "name": "my agent"}
    assert m.parse_key_values("") == {}


def test_redact_emails():
    assert m.redact_emails("Mail ana.k+news@mail.example.com or bob@x.io today") == "Mail [EMAIL] or [EMAIL] today"


def test_memoize():
    calls = []

    @m.memoize
    def slow_square(x):
        calls.append(x)
        return x * x

    assert [slow_square(3), slow_square(3), slow_square(4)] == [9, 9, 16]
    assert calls == [3, 4] and slow_square.cache_size() == 2 and slow_square.__name__ == "slow_square"

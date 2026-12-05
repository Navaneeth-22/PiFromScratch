"""Checks for prerequisite P15: Python internals and interview classics. Run: uv run pytest prereqs/tests/test_p15_internals.py"""

from __future__ import annotations

import pytest
from conftest import load

m = load("p15_internals")


def test_append_item_has_no_shared_default():
    assert m.append_item(1) == [1]
    assert m.append_item(2) == [2]
    mine = [0]
    assert m.append_item(1, mine) is mine and mine == [0, 1]


def test_deep_merge_copies():
    a = {"model": {"name": "x", "params": {"t": 0.2}}, "tags": ["a"]}
    b = {"model": {"params": {"top_p": 0.9}}, "retries": 3}
    out = m.deep_merge(a, b)
    assert out == {"model": {"name": "x", "params": {"t": 0.2, "top_p": 0.9}}, "tags": ["a"], "retries": 3}
    out["tags"].append("b")
    out["model"]["params"]["t"] = 1.0
    assert a == {"model": {"name": "x", "params": {"t": 0.2}}, "tags": ["a"]}
    assert b == {"model": {"params": {"top_p": 0.9}}, "retries": 3}


def test_vector_data_model():
    v, w = m.Vector(1, 2), m.Vector(3, 4)
    assert v + w == m.Vector(4, 6) and v * 2 == m.Vector(2, 4) and 2 * v == m.Vector(2, 4)
    assert abs(w) == 5.0 and len(v) == 2 and list(v) == [1, 2] and v[1] == 2
    assert repr(v) == "Vector(1, 2)"
    assert len({m.Vector(1, 2), m.Vector(1, 2), w}) == 2 and {v: "x"}[m.Vector(1, 2)] == "x"
    assert (v == (1, 2)) is False
    with pytest.raises(TypeError):
        v + 1


def test_lru_cache():
    c = m.LRUCache(2)
    c.put(1, 1)
    c.put(2, 2)
    assert c.get(1) == 1
    c.put(3, 3)
    assert c.get(2) == -1
    c.put(4, 4)
    assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
    c.put(3, 30)
    assert c.get(3) == 30


def test_top_k_frequent():
    words = ["rag", "agent", "rag", "eval", "agent", "rag", "llm", "eval"]
    assert m.top_k_frequent(words, 2) == ["rag", "agent"]
    assert m.top_k_frequent(words, 3) == ["rag", "agent", "eval"]


def test_two_sum():
    assert m.two_sum([2, 7, 11, 15], 9) == (0, 1)
    assert m.two_sum([3, 2, 4], 6) == (1, 2)
    assert m.two_sum([3, 3], 6) == (0, 1)
    assert m.two_sum([1, 2], 7) is None


def test_run_all_and_exception_groups():
    assert m.run_all([lambda: 1, lambda: 2]) == [1, 2]
    called = []

    def ok():
        called.append("ok")
        return 1

    def t():
        raise TimeoutError("slow")

    def v():
        raise ValueError("bad")

    with pytest.raises(ExceptionGroup) as info:
        m.run_all([t, ok, v])
    assert called == ["ok"]
    assert [type(e) for e in info.value.exceptions] == [TimeoutError, ValueError]
    assert m.split_errors([t, t, v, ok]) == {"timeouts": 2, "others": 1}
    assert m.split_errors([ok]) == {"timeouts": 0, "others": 0}


def test_node_hash_eq_iter():
    a = m.Node("A", [m.Node("B"), m.Node("C", [m.Node("D")])])
    b = m.Node("A", [m.Node("B"), m.Node("C", [m.Node("D")])])
    assert a == b and len({a, b}) == 1
    assert list(a) == ["A", "B", "C", "D"]
    assert not hasattr(a, "__dict__")

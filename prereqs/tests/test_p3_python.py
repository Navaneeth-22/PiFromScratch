"""Checks for prerequisite P3: Python core. Run: uv run pytest prereqs/tests/test_p3_python.py"""

from __future__ import annotations

import pytest
from conftest import load

m = load("p3_python")


def test_word_counts():
    assert m.word_counts("The the THE cat, isn't it? It is.") == {"the": 3, "cat": 1, "isn't": 1, "it": 2, "is": 1}
    assert m.word_counts("") == {}


def test_top_k_breaks_ties_alphabetically():
    assert m.top_k({"b": 2, "a": 2, "c": 5, "d": 1}, 3) == [("c", 5), ("a", 2), ("b", 2)]
    assert m.top_k({"x": 1}, 5) == [("x", 1)]


def test_chunk():
    assert m.chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert m.chunk([], 3) == []
    with pytest.raises(ValueError):
        m.chunk([1], 0)


def test_merge_settings_does_not_mutate():
    base, user = {"model": "a", "temp": 0.7}, {"temp": 0.2}
    assert m.merge_settings(base, user, model="b", max_tokens=100) == {"model": "b", "temp": 0.2, "max_tokens": 100}
    assert base == {"model": "a", "temp": 0.7} and user == {"temp": 0.2}
    assert m.merge_settings() == {}


def test_group_by():
    words = ["apple", "bob", "avocado", "cat", "banana"]
    assert m.group_by(words, lambda w: w[0]) == {"a": ["apple", "avocado"], "b": ["bob", "banana"], "c": ["cat"]}


def test_add_tag_has_no_shared_default():
    assert m.add_tag("x") == ["x"]
    assert m.add_tag("y") == ["y"]  # a mutable default would give ["x", "y"]
    mine = ["a"]
    assert m.add_tag("b", mine) == ["a", "b"] and mine == ["a", "b"]


def test_format_transcript():
    msgs = [{"role": "system", "content": "secret rules"}, {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "x" * 50}]
    assert m.format_transcript(msgs, width=10) == "user: hi\nassistant: " + "x" * 10 + "..."


def test_invert():
    assert m.invert({"a": "1", "b": "2", "c": "1"}) == {"1": ["a", "c"], "2": ["b"]}


def test_pairwise_diffs():
    assert m.pairwise_diffs([1, 4, 9, 16]) == [3, 5, 7]
    assert m.pairwise_diffs([5]) == []

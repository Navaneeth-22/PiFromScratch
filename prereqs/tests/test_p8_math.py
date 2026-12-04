"""Checks for prerequisite P8: maths and numpy. Run: uv run pytest prereqs/tests/test_p8_math.py"""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import load

m = load("p8_math")


def test_cosine():
    assert m.cosine(np.array([1.0, 0]), np.array([0, 2.0])) == 0.0
    assert abs(m.cosine(np.array([1.0, 1]), np.array([2.0, 2])) - 1) < 1e-12
    assert abs(m.cosine(np.array([1.0, 0]), np.array([-1.0, 0])) + 1) < 1e-12
    assert m.cosine(np.zeros(3), np.ones(3)) == 0.0


def test_normalize_rows():
    out = m.normalize_rows(np.array([[3.0, 4.0], [0.0, 0.0], [0.0, 2.0]]))
    assert np.allclose(out, [[0.6, 0.8], [0, 0], [0, 1]])


def test_top_k_similar():
    docs = np.array([[1.0, 0, 0], [0.9, 0.1, 0], [0, 1.0, 0], [0, 0, 5.0]])
    assert m.top_k_similar(np.array([1.0, 0.05, 0]), docs, 2) == [0, 1]
    assert m.top_k_similar(np.array([0, 0, 1.0]), docs, 1) == [3]  # length doesn't matter, direction does


def test_softmax():
    p = m.softmax(np.array([1.0, 2.0, 3.0]))
    assert abs(p.sum() - 1) < 1e-12 and p.argmax() == 2
    assert np.allclose(m.softmax(np.array([1000.0, 1001.0])), m.softmax(np.array([0.0, 1.0])))  # no overflow
    sharp, flat = m.softmax(np.array([1.0, 2.0]), 0.1), m.softmax(np.array([1.0, 2.0]), 10)
    assert sharp[1] > 0.99 and abs(flat[1] - 0.5) < 0.05


def test_logprob_and_perplexity():
    assert abs(m.sequence_logprob([0.5, 0.5]) - 2 * math.log(0.5)) < 1e-12
    assert abs(m.perplexity([0.25, 0.25, 0.25]) - 4) < 1e-9
    assert abs(m.perplexity([1.0, 1.0]) - 1) < 1e-12


def test_attention_scores_shapes():
    q, k = np.ones((2, 4)), np.ones((3, 4))
    s = m.attention_scores(q, k)
    assert s.shape == (2, 3) and np.allclose(s, 2.0)  # dot product 4, divided by sqrt(4)
    with pytest.raises(ValueError):
        m.attention_scores(np.ones((2, 4)), np.ones((3, 5)))


def test_latency_summary():
    s = m.latency_summary(list(range(1, 101)))
    assert s == {"mean": 50.5, "p50": 50.5, "p95": pytest.approx(95.05), "max": 100.0}


def test_mean_ci95():
    mean, lo, hi = m.mean_ci95([1.0, 2.0, 3.0, 4.0, 5.0])
    se = np.std([1, 2, 3, 4, 5], ddof=1) / math.sqrt(5)
    assert mean == 3.0 and abs(lo - (3 - 1.96 * se)) < 1e-12 and abs(hi - (3 + 1.96 * se)) < 1e-12

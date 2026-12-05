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


def _toy_data(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.normal(size=(n, 2)), np.ones(n)])  # last column is a bias feature
    y = (X @ np.array([2.0, -1.0, 0.5]) + rng.normal(0, 0.3, n) > 0).astype(float)
    return X, y


def test_sigmoid():
    assert m.sigmoid(np.array([0.0]))[0] == 0.5
    s = m.sigmoid(np.array([-50.0, -2.0, 2.0, 50.0]))
    assert np.all((s >= 0) & (s <= 1)) and abs(s[1] + s[2] - 1) < 1e-12  # symmetric: sigmoid(-z) = 1 - sigmoid(z)


def test_logreg_loss():
    X, y = _toy_data()
    assert abs(m.logreg_loss(np.zeros(3), X, y) - math.log(2)) < 1e-12  # p = 0.5 everywhere
    assert m.logreg_loss(np.array([2.0, -1.0, 0.5]), X, y) < 0.4
    assert math.isfinite(m.logreg_loss(np.array([1000.0, 0, 0]), X, y))  # clipping keeps it finite


def test_logreg_grad_matches_numerical_gradient():
    X, y = _toy_data()
    w = np.array([0.3, -0.2, 0.1])
    num = m.numerical_gradient(lambda v: m.logreg_loss(v, X, y), w)
    assert np.allclose(m.logreg_grad(w, X, y), num, atol=1e-6)


def test_numerical_gradient():
    w = np.array([1.0, -2.0, 3.0])
    g = m.numerical_gradient(lambda v: float((v ** 2).sum()), w)
    assert np.allclose(g, 2 * w, atol=1e-6)
    assert np.array_equal(w, [1.0, -2.0, 3.0])  # the caller's array is untouched


def test_gradient_descent():
    w0 = np.array([5.0])
    w = m.gradient_descent(lambda v: 2 * (v - 3), w0, lr=0.1, steps=200)  # minimise (w - 3)^2
    assert abs(w[0] - 3) < 1e-6 and w0[0] == 5.0
    X, y = _toy_data()
    w = m.gradient_descent(lambda v: m.logreg_grad(v, X, y), np.zeros(3), lr=0.5, steps=500)
    assert m.logreg_loss(w, X, y) < 0.3 and np.mean((m.sigmoid(X @ w) > 0.5) == y) > 0.9


def test_bootstrap_ci():
    vals = list(np.random.default_rng(1).normal(10, 2, 400))
    lo, hi = m.bootstrap_ci(vals)
    assert lo < np.mean(vals) < hi
    _, flo, fhi = m.mean_ci95(vals)
    assert abs((hi - lo) - (fhi - flo)) < 0.1 * (fhi - flo)  # close to the formula interval for a mean
    assert m.bootstrap_ci(vals, seed=3) == m.bootstrap_ci(vals, seed=3)
    assert m.bootstrap_ci([4.0] * 20) == (4.0, 4.0)

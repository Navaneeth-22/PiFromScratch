"""Prerequisite P8: the maths and numpy the course uses. Reference solutions.

Check your own version with: uv run pytest prereqs/tests/test_p8_math.py
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity: dot product divided by the product of the lengths. 0.0 if either vector is all zeros."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def normalize_rows(m: np.ndarray) -> np.ndarray:
    """Scale every row to length 1 (leave all-zero rows as zeros). Use broadcasting, not a loop."""
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def top_k_similar(query: np.ndarray, matrix: np.ndarray, k: int) -> list[int]:
    """Row indices of the k rows of `matrix` most cosine-similar to `query`, most similar first."""
    sims = normalize_rows(matrix) @ (query / (np.linalg.norm(query) or 1))
    return [int(i) for i in np.argsort(-sims, kind="stable")[:k]]


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Probabilities from scores: exp(x / T) normalised to sum to 1. Subtract the max first, so large logits
    don't overflow."""
    z = np.asarray(logits, float) / temperature
    e = np.exp(z - z.max())
    return e / e.sum()


def sequence_logprob(token_probs: list[float]) -> float:
    """Log-probability of a whole sequence: the sum of the logs of each token's probability."""
    return float(sum(math.log(p) for p in token_probs))


def perplexity(token_probs: list[float]) -> float:
    """exp of the negative mean log-probability: 'how many choices the model was effectively unsure between'."""
    return math.exp(-sequence_logprob(token_probs) / len(token_probs))


def attention_scores(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Scaled dot-product scores: q (n x d) times k transposed (d x m), divided by sqrt(d): an n x m matrix.
    Raise ValueError if the inner dimensions don't match."""
    if q.shape[1] != k.shape[1]:
        raise ValueError(f"shapes {q.shape} and {k.shape} don't match")
    return q @ k.T / math.sqrt(q.shape[1])


def latency_summary(ms: list[float]) -> dict[str, float]:
    """{'mean', 'p50', 'p95', 'max'} of a list of latencies (numpy percentiles, default interpolation)."""
    a = np.asarray(ms, float)
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "max": float(a.max())}


def mean_ci95(values: list[float]) -> tuple[float, float, float]:
    """(mean, low, high): the mean plus or minus 1.96 standard errors, where the standard error is the sample
    standard deviation (ddof=1) divided by sqrt(n)."""
    a = np.asarray(values, float)
    se = a.std(ddof=1) / math.sqrt(len(a))
    return float(a.mean()), float(a.mean() - 1.96 * se), float(a.mean() + 1.96 * se)


# ---- 7. Gradients and gradient descent ----------------------------------------------------------------
def sigmoid(z: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-z)), elementwise: squashes any number into (0, 1). Clip z to [-500, 500] first so
    exp can't overflow."""
    return 1 / (1 + np.exp(-np.clip(np.asarray(z, float), -500, 500)))


def logreg_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood of labels y (0 or 1) under p = sigmoid(X @ w). Clip p to [1e-12, 1 - 1e-12]
    so log never sees 0."""
    p = np.clip(sigmoid(X @ w), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logreg_grad(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gradient of logreg_loss with respect to w: X transposed times (p - y), divided by the number of rows."""
    return X.T @ (sigmoid(X @ w) - y) / len(y)


def numerical_gradient(f: Callable[[np.ndarray], float], w: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Central-difference estimate of the gradient of f at w: for each coordinate i,
    (f(w + h e_i) - f(w - h e_i)) / (2h). Don't modify the caller's w."""
    g = np.zeros(len(w))
    for i in range(len(w)):
        step = np.zeros(len(w))
        step[i] = h
        g[i] = (f(w + step) - f(w - step)) / (2 * h)
    return g


def gradient_descent(grad: Callable[[np.ndarray], np.ndarray], w0: np.ndarray, lr: float,
                     steps: int) -> np.ndarray:
    """Repeat w <- w - lr * grad(w) `steps` times, starting from a copy of w0, and return the final w."""
    w = np.array(w0, float)
    for _ in range(steps):
        w = w - lr * grad(w)
    return w


# ---- 8. Distributions and sampling --------------------------------------------------------------------
def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval for the mean: n_boot times, draw len(values) values with replacement (using
    np.random.default_rng(seed).choice) and take the mean; return the 2.5th and 97.5th percentiles of those means."""
    rng = np.random.default_rng(seed)
    a = np.asarray(values, float)
    means = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n_boot)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)

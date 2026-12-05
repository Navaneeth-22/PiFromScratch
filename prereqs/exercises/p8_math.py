"""Prerequisite P8: the maths and numpy the course uses.

Exercises: replace every `raise NotImplementedError` with your code, then run the checks.
Stuck? The reference solution is in prereqs/solutions/ (try for 10 minutes first).

Check your own version with: uv run pytest prereqs/tests/test_p8_math.py
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity: dot product divided by the product of the lengths. 0.0 if either vector is all zeros."""
    raise NotImplementedError("your code here")


def normalize_rows(m: np.ndarray) -> np.ndarray:
    """Scale every row to length 1 (leave all-zero rows as zeros). Use broadcasting, not a loop."""
    raise NotImplementedError("your code here")


def top_k_similar(query: np.ndarray, matrix: np.ndarray, k: int) -> list[int]:
    """Row indices of the k rows of `matrix` most cosine-similar to `query`, most similar first."""
    raise NotImplementedError("your code here")


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Probabilities from scores: exp(x / T) normalised to sum to 1. Subtract the max first, so large logits
    don't overflow."""
    raise NotImplementedError("your code here")


def sequence_logprob(token_probs: list[float]) -> float:
    """Log-probability of a whole sequence: the sum of the logs of each token's probability."""
    raise NotImplementedError("your code here")


def perplexity(token_probs: list[float]) -> float:
    """exp of the negative mean log-probability: 'how many choices the model was effectively unsure between'."""
    raise NotImplementedError("your code here")


def attention_scores(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Scaled dot-product scores: q (n x d) times k transposed (d x m), divided by sqrt(d): an n x m matrix.
    Raise ValueError if the inner dimensions don't match."""
    raise NotImplementedError("your code here")


def latency_summary(ms: list[float]) -> dict[str, float]:
    """{'mean', 'p50', 'p95', 'max'} of a list of latencies (numpy percentiles, default interpolation)."""
    raise NotImplementedError("your code here")


def mean_ci95(values: list[float]) -> tuple[float, float, float]:
    """(mean, low, high): the mean plus or minus 1.96 standard errors, where the standard error is the sample
    standard deviation (ddof=1) divided by sqrt(n)."""
    raise NotImplementedError("your code here")


# ---- 7. Gradients and gradient descent ----------------------------------------------------------------
def sigmoid(z: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-z)), elementwise: squashes any number into (0, 1). Clip z to [-500, 500] first so
    exp can't overflow."""
    raise NotImplementedError("your code here")


def logreg_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood of labels y (0 or 1) under p = sigmoid(X @ w). Clip p to [1e-12, 1 - 1e-12]
    so log never sees 0."""
    raise NotImplementedError("your code here")


def logreg_grad(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gradient of logreg_loss with respect to w: X transposed times (p - y), divided by the number of rows."""
    raise NotImplementedError("your code here")


def numerical_gradient(f: Callable[[np.ndarray], float], w: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Central-difference estimate of the gradient of f at w: for each coordinate i,
    (f(w + h e_i) - f(w - h e_i)) / (2h). Don't modify the caller's w."""
    raise NotImplementedError("your code here")


def gradient_descent(grad: Callable[[np.ndarray], np.ndarray], w0: np.ndarray, lr: float,
                     steps: int) -> np.ndarray:
    """Repeat w <- w - lr * grad(w) `steps` times, starting from a copy of w0, and return the final w."""
    raise NotImplementedError("your code here")


# ---- 8. Distributions and sampling --------------------------------------------------------------------
def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval for the mean: n_boot times, draw len(values) values with replacement (using
    np.random.default_rng(seed).choice) and take the mean; return the 2.5th and 97.5th percentiles of those means."""
    raise NotImplementedError("your code here")

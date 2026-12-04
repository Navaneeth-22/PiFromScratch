"""Prerequisite P8: the maths and numpy the course uses. Reference solutions.

Check your own version with: uv run pytest prereqs/tests/test_p8_math.py
"""

from __future__ import annotations

import math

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

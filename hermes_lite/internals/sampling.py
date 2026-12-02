"""Decoding: turning logits into the next token (lesson 13).

The model outputs a score (logit) for every token in its vocabulary. Decoding
picks one. The knobs every API exposes:

  temperature   divide logits by T before softmax. T<1 sharpens (more
                deterministic), T>1 flattens (more random). T->0 is greedy.
  top_k         keep only the k most likely tokens.
  top_p         keep the smallest set of tokens whose probability adds up to
                p ("nucleus sampling"); adapts to how confident the model is.

Interview gotcha: temperature 0 is *not* a determinism guarantee from an API.
Batched GPU inference changes floating-point summation order, so near-ties
can flip between runs. If you need reproducibility, cache outputs.

Run:  uv run python -m hermes_lite.internals.sampling
"""

from __future__ import annotations

import numpy as np


def probs_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0:  # greedy: all mass on the argmax
        p = np.zeros_like(logits, dtype=float)
        p[np.argmax(logits)] = 1.0
        return p
    z = logits / temperature
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def top_k_filter(p: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or k >= len(p):
        return p
    cutoff = np.sort(p)[-k]
    q = np.where(p >= cutoff, p, 0.0)
    return q / q.sum()


def top_p_filter(p: np.ndarray, top_p: float) -> np.ndarray:
    if top_p >= 1.0:
        return p
    order = np.argsort(p)[::-1]
    cumulative = np.cumsum(p[order])
    # Keep tokens until the cumulative mass reaches top_p (always keep at least one).
    keep_n = int(np.searchsorted(cumulative, top_p) + 1)
    q = np.zeros_like(p)
    q[order[:keep_n]] = p[order[:keep_n]]
    return q / q.sum()


def sample(logits: np.ndarray, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0, rng: np.random.Generator | None = None) -> int:
    rng = rng or np.random.default_rng()
    p = probs_from_logits(np.asarray(logits, dtype=float), temperature)
    p = top_p_filter(top_k_filter(p, top_k), top_p)
    return int(rng.choice(len(p), p=p))


def entropy(p: np.ndarray) -> float:
    """Uncertainty in bits. Useful as a cheap confidence signal (with logprobs from the API)."""
    p = p[p > 0]
    return max(0.0, float(-(p * np.log2(p)).sum()))


if __name__ == "__main__":
    vocab = ["Paris", "London", "Lyon", "pizza", "the", "banana"]
    logits = np.array([6.0, 3.5, 3.0, 0.5, 0.2, -1.0])
    rng = np.random.default_rng(0)
    for t in (0.0, 0.5, 1.0, 2.0):
        p = probs_from_logits(logits, t)
        draws = [vocab[sample(logits, t, rng=rng)] for _ in range(1000)]
        share = {w: draws.count(w) / 10 for w in vocab if draws.count(w)}
        print(f"T={t:<4} entropy={entropy(p):.2f} bits  samples(%)={share}")
    print("top_p=0.9 keeps:", [vocab[i] for i, x in enumerate(top_p_filter(probs_from_logits(logits), 0.9)) if x > 0])

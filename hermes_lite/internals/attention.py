"""Attention and the KV cache, in numpy (lesson 13).

You won't train models as an AI engineer, but you will be asked how they work,
and the KV cache explains real engineering facts:

* why the *first* token is slow (prefill: process the whole prompt) and later
  tokens stream at a steady rate (decode: one token at a time),
* why long contexts cost memory on the server (the cache grows with length),
* why prompt caching exists (reuse the K/V of a prefix you've already processed).

Scaled dot-product attention:  softmax(Q Kᵀ / √d + mask) V
  Q (queries)  "what is each position looking for"
  K (keys)     "what does each position contain"
  V (values)   "what does each position pass on if attended to"
A causal mask stops position i from looking at positions > i, so the model
can only use the past to predict the next token.

Run:  uv run python -m hermes_lite.internals.attention
"""

from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)  # subtract max for numerical stability
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(n_q: int, n_k: int) -> np.ndarray:
    """-inf above the diagonal. With a cache, the n_q queries are the LAST n_q positions."""
    offset = n_k - n_q
    q_pos = np.arange(n_q)[:, None] + offset
    k_pos = np.arange(n_k)[None, :]
    return np.where(k_pos > q_pos, -np.inf, 0.0)


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """q: (..., n_q, d)  k, v: (..., n_k, d). Returns (output, attention weights)."""
    d = q.shape[-1]
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(d)  # (..., n_q, n_k)
    if causal:
        scores = scores + causal_mask(q.shape[-2], k.shape[-2])
    weights = softmax(scores)
    return weights @ v, weights


class MultiHeadAttention:
    """One attention layer with h heads. Each head attends independently in a d/h-dim subspace."""

    def __init__(self, d_model: int, n_heads: int, seed: int = 0) -> None:
        assert d_model % n_heads == 0
        rng = np.random.default_rng(seed)
        self.h, self.d_head = n_heads, d_model // n_heads
        scale = 1 / np.sqrt(d_model)
        self.wq, self.wk, self.wv, self.wo = (rng.normal(0, scale, (d_model, d_model)) for _ in range(4))
        self.flops = 0  # multiply-adds spent in attention scores, to compare cached vs uncached

    def _split(self, x: np.ndarray) -> np.ndarray:  # (n, d_model) -> (h, n, d_head)
        return x.reshape(x.shape[0], self.h, self.d_head).transpose(1, 0, 2)

    def __call__(self, x: np.ndarray, cache: dict | None = None) -> np.ndarray:
        """x: (n_new, d_model). With a cache, only the NEW positions are projected; old K/V are reused."""
        q, k, v = self._split(x @ self.wq), self._split(x @ self.wk), self._split(x @ self.wv)
        if cache is not None:
            if "k" in cache:
                k = np.concatenate([cache["k"], k], axis=1)
                v = np.concatenate([cache["v"], v], axis=1)
            cache["k"], cache["v"] = k, v
        self.flops += self.h * q.shape[1] * k.shape[1] * self.d_head
        out, _ = attention(q, k, v, causal=True)
        out = out.transpose(1, 0, 2).reshape(x.shape[0], -1)
        return out @ self.wo


def kv_cache_bytes(n_layers: int, n_kv_heads: int, d_head: int, seq_len: int, bytes_per_value: int = 2) -> int:
    """Server memory for one sequence's KV cache: 2 (K and V) x layers x heads x d_head x tokens x bytes.

    Example: Llama-3-8B (32 layers, 8 KV heads via grouped-query attention, d_head 128, fp16)
    at 8k tokens = 2*32*8*128*8192*2 bytes = 1 GiB per concurrent request. That's why
    long context is expensive to serve and why GQA/MQA (fewer KV heads) exist.
    """
    return 2 * n_layers * n_kv_heads * d_head * seq_len * bytes_per_value


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    d_model, n_tokens = 64, 32
    x = rng.normal(size=(n_tokens, d_model))

    # Without a cache: every decode step recomputes attention over the full prefix.
    mha = MultiHeadAttention(d_model, n_heads=4)
    no_cache_out = [mha(x[: t + 1])[-1] for t in range(n_tokens)]
    flops_without = mha.flops

    # With a cache: prefill 1 token, then feed one new token per step.
    mha.flops = 0
    cache: dict = {}
    cached_out = [mha(x[t : t + 1], cache)[-1] for t in range(n_tokens)]
    flops_with = mha.flops

    assert np.allclose(no_cache_out, cached_out), "cached decoding must give identical outputs"
    print(f"identical outputs: True; attention-score work without cache {flops_without:,} vs with cache {flops_with:,} "
          f"({flops_without / flops_with:.1f}x less)")
    gib = kv_cache_bytes(32, 8, 128, 8192) / 2**30
    print(f"Llama-3-8B-style KV cache at 8k tokens: {gib:.2f} GiB per sequence")

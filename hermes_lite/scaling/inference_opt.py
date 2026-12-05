"""Three inference-server optimisations, each small enough to read in one sitting (lesson 41 §8).

Lesson 41's simulator covers continuous batching and paged KV. Production servers (vLLM, SGLang,
TensorRT-LLM) add three more that matter enormously for AGENT traffic:

1. **Prefix caching.** An agent re-sends the same system prompt + tool schemas + conversation on
   every step, and only appends a little. If the server keeps the KV blocks of a prefix it has
   already computed, the next request only prefills the new tokens. vLLM identifies a block by
   hashing (hash of the previous block, this block's tokens), so equal prefixes map to equal
   block ids no matter which request produced them. `PrefixCache` implements exactly that with
   LRU eviction. This is the server-side half of the prompt caching you pay less for at the API
   (lesson 13), and it's why "never edit the start of the prompt" is a performance rule.

2. **Chunked prefill.** A 30k-token prompt takes a long, compute-bound prefill. If the server
   runs it as one step, every user who is mid-generation gets NO token until it finishes: their
   inter-token latency spikes from ~20 ms to seconds. Chunked prefill splits the prompt into
   chunks and mixes one chunk into each decode step, so decodes keep flowing and the long prompt
   finishes a little later. `chunked_prefill_timeline` measures both sides of that trade.

3. **Speculative decoding.** Decode is memory bound (lesson 41): verifying k tokens in one
   forward pass costs about the same as generating one. A cheap draft model proposes k tokens;
   the big model checks them all at once and keeps the longest accepted run, plus one token of
   its own. The acceptance rule (`speculative_step`) is rejection sampling, which makes the
   output distribution EXACTLY the big model's, not an approximation. That property is the
   classic interview question, so the test checks it empirically.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# ---- 1. prefix caching ----------------------------------------------------------------------


def block_hashes(tokens: Sequence[int], block: int = 16) -> list[str]:
    """Chained hashes of the FULL blocks of `tokens`. Block i's id depends on every token before
    it, so two prompts share block ids exactly as far as they share a prefix. A partial final
    block isn't cached (it will still change as the sequence grows)."""
    out, parent = [], ""
    for i in range(0, len(tokens) - len(tokens) % block, block):
        h = hashlib.sha256((parent + "|" + ",".join(map(str, tokens[i : i + block]))).encode()).hexdigest()[:16]
        out.append(h)
        parent = h
    return out


class PrefixCache:
    """KV blocks kept after their request finishes, reusable by any later request with the same
    prefix. Capacity in blocks; least recently used blocks are evicted first."""

    def __init__(self, capacity_blocks: int, block: int = 16) -> None:
        self.capacity, self.block = capacity_blocks, block
        self.blocks: OrderedDict[str, None] = OrderedDict()
        self.hit_tokens = self.miss_tokens = 0

    def lookup_and_insert(self, tokens: Sequence[int]) -> int:
        """Process one request's prompt: return how many prompt tokens were already cached
        (no prefill needed), then cache this prompt's blocks."""
        hashes = block_hashes(tokens, self.block)
        cached = 0
        for h in hashes:  # the hit must be a PREFIX: stop at the first missing block
            if h not in self.blocks:
                break
            cached += 1
        for h in hashes:
            self.blocks[h] = None
            self.blocks.move_to_end(h)
        while len(self.blocks) > self.capacity:
            self.blocks.popitem(last=False)
        hit = cached * self.block
        self.hit_tokens += hit
        self.miss_tokens += len(tokens) - hit
        return hit

    @property
    def hit_rate(self) -> float:
        total = self.hit_tokens + self.miss_tokens
        return self.hit_tokens / total if total else 0.0


def agent_traffic(sessions: int = 20, steps: int = 15, system_tokens: int = 3000, step_tokens: int = 400,
                  seed: int = 0, edit_system_prompt: bool = False) -> list[list[int]]:
    """Prompts an agent fleet would send, interleaved across sessions.

    Every session shares one system prompt (+ tool schemas); each step re-sends the whole
    conversation and appends ~step_tokens (a tool result and the model's reply).
    `edit_system_prompt=True` puts the current time at the top of the system prompt on every
    request, the classic cache-killing mistake: every prompt then diverges at token 0."""
    rng = np.random.default_rng(seed)
    system = list(rng.integers(0, 50_000, system_tokens))
    convs = []
    for _ in range(sessions):
        convs.append(system + list(rng.integers(0, 50_000, 50)))  # the user's first message
    prompts: list[list[int]] = []
    for _ in range(steps):
        for s in range(sessions):
            clock = [10**6 + len(prompts)] if edit_system_prompt else []  # "Current time: ..." first
            prompts.append(clock + convs[s])
            convs[s] += list(rng.integers(0, 50_000, step_tokens))
    return prompts


def prefix_cache_report(prompts: list[list[int]], capacity_blocks: int, block: int = 16) -> dict:
    cache = PrefixCache(capacity_blocks, block)
    for p in prompts:
        cache.lookup_and_insert(p)
    total = cache.hit_tokens + cache.miss_tokens
    return {"prompt_tokens": total, "prefilled": cache.miss_tokens, "hit_rate": round(cache.hit_rate, 3)}


# ---- 2. chunked prefill ---------------------------------------------------------------------


@dataclass
class ChunkedResult:
    chunk: int | None
    long_prompt_ttft_ms: float
    max_inter_token_ms: float  # worst gap between tokens for the users already decoding
    mean_inter_token_ms: float


def chunked_prefill_timeline(long_prompt: int = 32_000, decoding_users: int = 32, chunk: int | None = None,
                             step_fixed_ms: float = 20.0, per_seq_ms: float = 0.25,
                             prefill_per_token_ms: float = 0.02, horizon_steps: int = 200) -> ChunkedResult:
    """A long prompt arrives at t=0 while `decoding_users` sequences are generating.

    chunk=None: the prompt is prefilled in one step; nobody decodes meanwhile.
    chunk=C: each step does C prefill tokens AND one decode token for every running user.
    (Same cost model as inference_sim: fixed weight read per step + per-sequence + per-prefill-token.)"""
    t, remaining, ttft = 0.0, long_prompt, None
    gaps: list[float] = []
    last_token = 0.0
    for _ in range(horizon_steps):
        if remaining > 0 and chunk is None:
            t += step_fixed_ms + remaining * prefill_per_token_ms  # one giant prefill step, no decode
            remaining, ttft = 0, t
            continue
        do = min(remaining, chunk) if (remaining > 0 and chunk) else 0
        t += step_fixed_ms + per_seq_ms * decoding_users + do * prefill_per_token_ms
        remaining -= do
        if do and remaining == 0:
            ttft = t
        gaps.append(t - last_token)
        last_token = t
    return ChunkedResult(chunk, ttft or float("inf"), max(gaps), float(np.mean(gaps)))


# ---- 3. speculative decoding ----------------------------------------------------------------


def expected_tokens_per_step(alpha: float, k: int) -> float:
    """Expected tokens produced per big-model forward pass with draft length k, if each drafted
    token is accepted independently with probability alpha: 1 + alpha + ... + alpha^k
    = (1 - alpha^(k+1)) / (1 - alpha). (+1 because the big model always contributes a token.)"""
    if alpha >= 1.0:
        return k + 1.0
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def speculative_speedup(alpha: float, k: int, draft_cost: float) -> float:
    """Wall-clock speedup vs plain decoding. One round costs k draft steps (each `draft_cost` of a
    big-model step) + one big-model verification step. More drafting isn't free: past some k the
    extra draft steps cost more than the rarely accepted tokens they add."""
    return expected_tokens_per_step(alpha, k) / (1 + k * draft_cost)


def best_draft_length(alpha: float, draft_cost: float, k_max: int = 16) -> int:
    return max(range(1, k_max + 1), key=lambda k: speculative_speedup(alpha, k, draft_cost))


def speculative_step(p: np.ndarray, q: np.ndarray, rng: np.random.Generator) -> tuple[int, bool]:
    """One position of speculative sampling. p: target (big model) distribution; q: draft.

    Draft samples x ~ q. Accept with probability min(1, p[x]/q[x]). On rejection, sample from the
    residual max(0, p - q), renormalised. The result is distributed exactly as p:
      P(x) = q(x) min(1, p(x)/q(x)) + P(reject) * residual(x) = min(q, p)(x) + max(0, p - q)(x) = p(x).
    Returns (token, accepted)."""
    x = int(rng.choice(len(q), p=q))
    if rng.random() < min(1.0, p[x] / q[x]):
        return x, True
    residual = np.maximum(p - q, 0.0)
    return int(rng.choice(len(p), p=residual / residual.sum())), False


def acceptance_rate(p: np.ndarray, q: np.ndarray) -> float:
    """Exact per-token acceptance probability: sum_x min(p(x), q(x)) = 1 - total variation distance.
    A draft that agrees with the target more often gets accepted more; that's all alpha is."""
    return float(np.minimum(p, q).sum())

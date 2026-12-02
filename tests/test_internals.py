"""Lesson 13: LLM internals."""

import numpy as np

from hermes_lite.internals.attention import (
    MultiHeadAttention,
    attention,
    causal_mask,
    kv_cache_bytes,
)
from hermes_lite.internals.bpe import BPETokenizer
from hermes_lite.internals.costs import Pricing, agent_run_cost, request_cost
from hermes_lite.internals.sampling import (
    entropy,
    probs_from_logits,
    sample,
    top_k_filter,
    top_p_filter,
)


def test_bpe_round_trips_any_text_and_compresses_seen_text():
    tok = BPETokenizer()
    corpus = "the quick brown fox jumps over the lazy dog " * 50
    tok.train(corpus, vocab_size=300)
    for text in ["the quick brown fox", "unseen wörds ✓ 123", ""]:
        assert tok.decode(tok.encode(text)) == text
    seen = "the quick brown fox"
    assert len(tok.encode(seen)) < len(seen.encode())  # merges make frequent text shorter
    assert " quick" in tok.tokens(seen)


def test_causal_mask_blocks_the_future():
    m = causal_mask(3, 3)
    assert np.isneginf(m[0, 1]) and m[1, 0] == 0 and m[2, 2] == 0
    q = k = v = np.random.default_rng(0).normal(size=(4, 8))
    _, weights = attention(q, k, v)
    assert np.allclose(np.triu(weights, 1), 0) and np.allclose(weights.sum(-1), 1)


def test_kv_cache_gives_identical_outputs_with_less_work():
    x = np.random.default_rng(1).normal(size=(10, 16))
    mha = MultiHeadAttention(16, 2)
    full = [mha(x[: t + 1])[-1] for t in range(10)]
    work_full, mha.flops = mha.flops, 0
    cache: dict = {}
    cached = [mha(x[t : t + 1], cache)[-1] for t in range(10)]
    assert np.allclose(full, cached) and mha.flops < work_full
    assert kv_cache_bytes(32, 8, 128, 8192) == 2**30


def test_sampling_knobs():
    logits = np.array([5.0, 3.0, 1.0, 0.0])
    assert probs_from_logits(logits, 0)[0] == 1.0  # temperature 0 = greedy
    assert entropy(probs_from_logits(logits, 2.0)) > entropy(probs_from_logits(logits, 0.5))
    assert np.count_nonzero(top_k_filter(probs_from_logits(logits), 2)) == 2
    kept = top_p_filter(probs_from_logits(logits), 0.5)
    assert np.count_nonzero(kept) == 1 and np.isclose(kept.sum(), 1)
    rng = np.random.default_rng(0)
    assert all(sample(logits, 1.0, top_k=1, rng=rng) == 0 for _ in range(20))


def test_costs_and_quadratic_agent_loops():
    p = Pricing(3.0, 15.0, 0.3)
    assert request_cost(p, 1_000_000, 0) == 3.0
    assert request_cost(p, 1_000_000, 0, cached_tokens=1_000_000) == 0.3
    short, long = agent_run_cost(p, 10, cache=False), agent_run_cost(p, 40, cache=False)
    assert long["input_tokens"] > 8 * short["input_tokens"]  # 4x the steps, >8x the tokens
    assert agent_run_cost(p, 40)["cost_usd"] < long["cost_usd"]


def test_bm25_ranks_rare_terms_and_saturates_tf():
    from hermes_lite.internals.bm25 import BM25

    docs = ["the cat sat on the mat", "the dog chased the cat", "ERR_CONFIG_404 means the config file is missing",
            "the the the the the the the the cat"]
    bm = BM25(docs)
    assert bm.search("ERR_CONFIG_404")[0][0] == 2  # a rare, exact term wins
    assert bm.idf["err_config_404"] > bm.idf["the"]
    assert bm.search("unrelated words") == []
    assert bm.search("cat")[0][0] != 3  # repeating filler words doesn't buy rank

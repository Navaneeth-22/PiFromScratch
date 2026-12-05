"""Reference solutions for docs/interview/dsa-for-ai-engineers.md, with the edge cases interviewers probe."""

from __future__ import annotations

import asyncio
import random

import pytest

from hermes_lite.internals import dsa


def test_top_k_stream_and_ties():
    items = [("a", 0.1), ("b", 0.9), ("c", 0.5), ("d", 0.9), ("e", 0.7)]
    assert dsa.top_k_stream(items, 3) == [("b", 0.9), ("d", 0.9), ("e", 0.7)]  # earlier of the tied wins
    assert dsa.top_k_stream(items, 0) == [] and dsa.top_k_stream([], 3) == []
    assert len(dsa.top_k_stream(items, 10)) == 5
    big = [(str(i), random.Random(i).random()) for i in range(5000)]
    assert dsa.top_k_stream(big, 5) == sorted(big, key=lambda x: -x[1])[:5]


def test_merge_ranked_dedups_and_respects_k():
    shard1 = [("x", 0.9), ("y", 0.5)]
    shard2 = [("z", 0.8), ("x", 0.7), ("w", 0.1)]
    assert dsa.merge_ranked([shard1, shard2, []], 3) == [("x", 0.9), ("z", 0.8), ("y", 0.5)]
    assert dsa.merge_ranked([], 3) == []


def test_beam_search_finds_the_better_sequence_greedy_misses():
    probs = {(): {"a": -0.5, "b": -0.7}, ("a",): {"x": -2.0, "</s>": -2.5}, ("b",): {"</s>": -0.1}}
    best = dsa.beam_search(lambda p: probs.get(p, {"</s>": 0.0}), width=2, max_len=3)
    assert best[0][0] == ("b", "</s>")  # greedy would take "a" first and end worse
    assert best[0][1] == pytest.approx(-0.8)


def test_sliding_window_limiter_has_no_boundary_burst():
    lim = dsa.SlidingWindowLimiter(limit=3, window=10)  # integer seconds: no float rounding at the edges
    assert [lim.allow(t) for t in (0, 1, 2, 3)] == [True, True, True, False]
    assert not lim.allow(9) and lim.allow(10)  # the t=0 event expires exactly at t=10
    assert not lim.allow(10.5)  # 1 and 2 are still inside (0.5, 10.5]; a fixed [10, 20) window would allow it
    assert lim.allow(11) and lim.allow(12) and not lim.allow(12.5)


def test_reservoir_sample_is_uniform():
    counts = [0] * 10
    for seed in range(4000):
        for x in dsa.reservoir_sample(range(10), 3, random.Random(seed)):
            counts[x] += 1
    assert all(abs(c / 4000 - 0.3) < 0.03 for c in counts)
    assert dsa.reservoir_sample(range(2), 5, random.Random(0)) == [0, 1]


def test_edit_distance_wer_and_rouge_l():
    assert dsa.edit_distance("kitten", "sitting") == 3 and dsa.edit_distance("", "abc") == 3
    assert dsa.word_error_rate("the cat sat on the mat", "the cat sat on mat") == pytest.approx(1 / 6)
    assert dsa.word_error_rate("", "") == 0.0 and dsa.word_error_rate("a b", "c d e f") == 2.0  # WER can exceed 1
    assert dsa.rouge_l("the cat sat on the mat", "the cat on the mat") == pytest.approx(2 * 1 * (5 / 6) / (1 + 5 / 6))
    assert dsa.rouge_l("a b", "c d") == 0.0 and dsa.rouge_l("", "x") == 0.0


def test_knapsack_packing_beats_greedy():
    chunks = [("small", 10, 6.0), ("big1", 50, 25.0), ("big2", 50, 25.0)]
    greedy_ids, greedy = dsa.pack_context_greedy(chunks, 100)
    best_ids, best = dsa.pack_context(chunks, 100)
    assert greedy_ids == ["small", "big1"] and greedy == 31.0  # best ratio first, then big2 no longer fits
    assert sorted(best_ids) == ["big1", "big2"] and best == 50.0
    assert dsa.pack_context([("x", 5, 1.0)], 4) == ([], 0.0)


def test_parallel_levels_and_cycles():
    deps = {"answer": {"search", "sql"}, "search": {"plan"}, "sql": {"plan"}, "plan": set()}
    assert dsa.parallel_levels(deps) == [["plan"], ["search", "sql"], ["answer"]]
    with pytest.raises(ValueError, match="cycle"):
        dsa.parallel_levels({"a": {"b"}, "b": {"a"}, "c": set()})


def test_hash_ring_moves_few_keys_when_a_node_leaves():
    ring = dsa.HashRing(["s1", "s2", "s3", "s4"])
    keys = [f"session-{i}" for i in range(2000)]
    before = {k: ring.get(k) for k in keys}
    load = {n: sum(v == n for v in before.values()) for n in ("s1", "s2", "s3", "s4")}
    assert all(300 < c < 700 for c in load.values())  # roughly balanced
    ring.remove("s4")
    moved = sum(before[k] != ring.get(k) for k in keys)
    assert moved == load["s4"]  # only s4's keys moved; mod-N hashing would move ~75%
    with pytest.raises(LookupError):
        dsa.HashRing([]).get("x")


def test_stop_sequences_split_across_chunks():
    f = dsa.StopSequenceFilter(["<|end|>", "\nUser:"])
    out = "".join(f.feed(c) for c in ["Hello <", "|en", "d|> ignored"]) + f.flush()
    assert out == "Hello "
    g = dsa.StopSequenceFilter(["<|end|>"])
    assert g.feed("a <") == "a " and g.feed("b") == "<b"  # held back, then released when it can't match
    assert g.flush() == ""
    h = dsa.StopSequenceFilter(["STOP"])
    assert h.feed("no stop here") + h.flush() == "no stop here"


@pytest.mark.parametrize(("prefix", "expected"), [
    ('{"path": "src/ma', {"path": "src/ma"}),
    ('{"a": 1, "b": [1, 2', {"a": 1, "b": [1, 2]}),
    ('{"a": 1, ', {"a": 1}),
    ('{"a": 1, "b"', {"a": 1}),
    ('{"a": "x\\', {"a": "x"}),
    ('[{"k": "v"}, {"k"', [{"k": "v"}, {}]),
    ('{"s": "a}b', {"s": "a}b"}),  # brackets inside strings don't count
])
def test_complete_partial_json(prefix, expected):
    assert dsa.complete_partial_json(prefix) == expected


def test_complete_partial_json_rejects_garbage():
    with pytest.raises(ValueError):
        dsa.complete_partial_json('{"a": 1]')


def test_merge_spans():
    assert dsa.merge_spans([(5, 8), (0, 3), (3, 4), (7, 10)]) == [(0, 4), (5, 10)]
    assert dsa.merge_spans([]) == []


def test_minhash_estimates_jaccard():
    a = dsa.shingles("the quick brown fox jumps over the lazy dog near the river bank today", 3)
    b = dsa.shingles("the quick brown fox jumps over the lazy cat near the river bank today", 3)
    c = dsa.shingles("completely different text about gpu memory bandwidth and batching", 3)
    true_ab = dsa.jaccard(a, b)
    est_ab = dsa.minhash_similarity(dsa.minhash(a, 256), dsa.minhash(b, 256))
    assert abs(est_ab - true_ab) < 0.1
    assert dsa.minhash_similarity(dsa.minhash(a), dsa.minhash(c)) < 0.1


def test_max_feasible_binary_search():
    calls = []

    def ok(batch):
        calls.append(batch)
        return 20 + 0.25 * batch <= 50  # p95 step time under the SLO

    assert dsa.max_feasible(ok, 1, 1024) == 120 and len(calls) <= 12
    assert dsa.max_feasible(lambda x: False, 1, 10) is None


def test_bounded_gather_limits_concurrency_and_keeps_order():
    running, peak = 0, 0

    def job(i):
        async def run():
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01 * (5 - i % 5))
            running -= 1
            return i
        return run

    assert asyncio.run(dsa.bounded_gather([job(i) for i in range(12)], 3)) == list(range(12))
    assert peak == 3


def test_singleflight_coalesces_concurrent_calls():
    sf = dsa.SingleFlight()

    async def slow():
        await asyncio.sleep(0.02)
        return "answer"

    async def main():
        return await asyncio.gather(*(sf.do("same prompt", slow) for _ in range(10)), sf.do("other", slow))

    results = asyncio.run(main())
    assert results == ["answer"] * 11 and sf.calls == 2

    async def boom():
        raise RuntimeError("provider down")

    async def failing():
        return await asyncio.gather(sf.do("k", boom), sf.do("k", boom), return_exceptions=True)

    errs = asyncio.run(failing())
    assert all(isinstance(e, RuntimeError) for e in errs) and not sf.inflight

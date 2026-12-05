"""Reproduce the numbers quoted in the lessons that have no demo of their own.

    uv run python -m hermes_lite.devtools.lesson_demos 41      # everything lesson 41 quotes
    uv run python -m hermes_lite.devtools.lesson_demos         # list the lessons covered

Each function calls the course code exactly as the lesson describes and prints the results. The lesson's
`<!-- result: lesson41 | ... -->` blocks are checked against this output by tests/test_lesson_numbers.py, so
when the code changes, the lesson has to change with it. Everything here is seeded and runs in seconds.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable

import numpy as np

LESSONS: dict[str, Callable[[], None]] = {}


def lesson(name: str) -> Callable[[Callable[[], None]], Callable[[], None]]:
    def register(fn: Callable[[], None]) -> Callable[[], None]:
        LESSONS[name] = fn
        return fn
    return register


def section(title: str) -> None:
    print(f"\n== {title}")


# ---- lesson 41: self-hosted inference ---------------------------------------------------------------


@lesson("41")
def lesson41() -> None:
    from hermes_lite.scaling import gpu_math as gm
    from hermes_lite.scaling import inference_opt as opt
    from hermes_lite.scaling import inference_sim as sim

    m8, h100 = gm.MODELS["8b"], gm.GPUS["h100"]
    section("hermes-lite gpu --model 8b --gpu h100")
    e = gm.estimate(m8, h100)
    print(gm.format_estimate(m8, h100, e, 4096, 2048))
    bw, flops = h100.bandwidth_gbs * 0.7, h100.bf16_tflops * 0.4
    print(f"usable {0.9 * 80:.0f} GB; weight read {m8.weight_bytes / (bw * 1e9) * 1e3:.1f} ms; "
          f"compute {2 * 8e9 / (flops * 1e12) * 1e3:.2f} ms; ratio {(m8.weight_bytes / bw / 1e9) / (2 * 8e9 / flops / 1e12):.0f}x")
    print(f"step_time(1) {1e3 / e.decode_tps_single:.2f} ms; ridge {flops:.1f} TFLOPS / {bw:,.0f} GB/s "
          f"= {flops * 1e12 / (bw * 1e9):.0f} FLOPs per byte")
    print(f"KV read per sequence {2048 * m8.kv_bytes_per_token / 1e6:.0f} MB; at batch 104 "
          f"{104 * 2048 * m8.kv_bytes_per_token / 1e9:.1f} GB")

    section("throughput_curve, 8B on one H100 at 4k context")
    for b, total, per in gm.throughput_curve(m8, h100, [1, 8, 16, 32, 64, 104, 169, 256]):
        print(f"batch {b:>3}  total {total:>7,.0f}  per-user {per:6.1f}")

    section("context length")
    for ctx in (1024, 4096, 32768):
        e = gm.estimate(m8, h100, context=ctx)
        print(f"context {ctx:>6}  sequences {e.max_concurrent:>4}  total {e.decode_tps_batch:>7,.0f}  "
              f"${e.cost_per_m_output:.2f} per 1M")

    for args in ((5.0, 32768, 400), (2.0, 32768, 400), (20.0, 16384, 200)):
        rps, kv, n = args
        section(f"hermes-lite batching --rps {rps:g} --kv-tokens {kv} --requests {n}")
        reqs = sim.workload(n=n, rate_per_s=rps)
        print(sim.format_results(sim.compare(reqs, sim.ServerSpec(kv_tokens=kv))))

    section("prefix caching on simulated agent traffic")
    traffic = opt.agent_traffic()
    for cap in (100_000, 5_000):
        print(f"capacity {cap:>7} blocks: hit rate {opt.prefix_cache_report(traffic, cap)['hit_rate']:.1%}")
    clock = opt.agent_traffic(edit_system_prompt=True)
    print(f"clock in system prompt: hit rate {opt.prefix_cache_report(clock, 100_000)['hit_rate']:.1%}")

    section("chunked prefill: 32,000-token prompt, 32 streaming users")
    for chunk in (None, 4096, 2048, 512, 256):
        r = opt.chunked_prefill_timeline(chunk=chunk)
        print(f"chunk {str(chunk):>5}  TTFT {r.long_prompt_ttft_ms / 1000:.2f} s  worst gap {r.max_inter_token_ms:.0f} ms")

    for c in (0.05, 0.2):
        section(f"speculative decoding, draft cost {c}")
        for a in (0.6, 0.7, 0.8, 0.9):
            k = opt.best_draft_length(a, c)
            print(f"alpha {a}  best k {k:>2}  speedup {opt.speculative_speedup(a, k, c):.2f}x")
    rng = np.random.default_rng(0)
    p, q = np.array([0.5, 0.3, 0.15, 0.05]), np.full(4, 0.25)
    draws = np.bincount([opt.speculative_step(p, q, rng)[0] for _ in range(30_000)], minlength=4) / 30_000
    print(f"30,000 draws: {np.round(draws, 3).tolist()}; max error {np.abs(draws - p).max() * 100:.1f} points; "
          f"acceptance {opt.acceptance_rate(p, q):.1f}")

    section("MoE, MLA and FP8")
    moe = gm.MODELS["moe-30b-a3b"]
    print("MoE 30B-A3B GB read at batch 1/4/16/64: "
          + " ".join(f"{moe.moe_bytes_read(b) / 1e9:.1f}" for b in (1, 4, 16, 64)))
    e = gm.estimate(moe, h100, gpus=2)
    per8 = gm.throughput_curve(moe, h100, [8], gpus=2)[0][2]
    print(f"MoE on 2 H100: one stream {e.decode_tps_single:.0f} tok/s; batch 8 per user {per8:.0f} tok/s; "
          f"dense 8B batch 8 per user {gm.throughput_curve(m8, h100, [8])[0][2]:.0f}")
    print(f"crossover: dense 8B {gm.arithmetic_intensity_crossover(m8, h100):,.0f}, "
          f"MoE {gm.arithmetic_intensity_crossover(moe, h100):,.0f}")
    big, h200 = gm.MODELS["moe-671b-a37b"], gm.GPUS["h200"]
    print(f"MLA KV {big.kv_bytes_per_token / 1024:.0f} KB per token; 70B GQA {gm.MODELS['70b'].kv_bytes_per_token / 1024:.0f} KB")
    for name in ("70b", "70b-fp8"):
        e = gm.estimate(gm.MODELS[name], h100)
        print(f"{name}: {e.gpus} GPUs, {e.decode_tps_single:.0f} tok/s per stream, ${e.cost_per_m_output:.2f} per 1M")
    print(gm.format_estimate(big, h200, gm.estimate(big, h200, gpus=8), 4096, 2048))
    e = gm.estimate(big, h200, gpus=8, comm_us_per_layer=20)
    print(f"with 20 us per layer of communication: {e.decode_tps_single:.0f} tok/s single, {e.decode_tps_batch:,.0f} total")

    section("API or self-host (worked example)")
    e = gm.estimate(m8, h100)
    monthly = h100.price_per_hour * 720
    capacity = e.decode_tps_batch * 720 * 3600
    print(f"${monthly:,.0f} per month; capacity {capacity / 1e9:.1f} B tokens per month; "
          f"1 B tokens is {1e9 / capacity:.0%} utilisation; ${monthly / 1000:.2f} per 1M; two GPUs ${2 * monthly / 1000:.2f}; "
          f"{monthly / 1000 / e.cost_per_m_output:.0f}x the headline")

# ---- lesson 40: retrieval at scale --------------------------------------------------------------------


@lesson("40")
def lesson40() -> None:
    from hermes_lite.rag import quantize as qz
    from hermes_lite.rag.ivf import IVFIndex

    section("sizing (worked)")
    print(f"100M x 1,024 x 4 bytes = {100e6 * 1024 * 4 / 1e9:.1f} GB; links {100e6 * 128 / 1e9:.1f} GB; "
          f"int8 {100e6 * 1024 / 1e9:.1f} GB; PQ m=64 codes {100e6 * 64 / 1e9:.1f} GB + ids {100e6 * 8 / 1e9:.1f} GB")

    allv = qz.synthetic_vectors(20_200, dim=64)
    data, queries = allv[:20_000], allv[20_000:]
    truth = qz.exact_search(data, queries, 10)

    section("int8")
    i8 = qz.Int8Quantizer().fit(data)
    codes8 = i8.encode(data)
    print(f"dim 0 max |x| {np.abs(data[:, 0]).max():.4f}; scale {i8.scale[0]:.5f}")
    fmt = lambda v: " ".join(f"{x:.4f}" for x in v)  # noqa: E731
    print(f"x [{fmt(data[0, :4])}]  code {codes8[0, :4].tolist()}  decoded [{fmt(i8.decode(codes8[:1])[0, :4])}]")
    print(f"{data[0, 0]:.4f} / {i8.scale[0]:.5f} = {data[0, 0] / i8.scale[0]:.2f}; half step {i8.scale[0] / 2:.3f}")
    print(f"mean abs error {np.abs(i8.decode(codes8) - data).mean():.4f}; mean |x| {np.abs(data).mean():.3f}")
    rows: list[tuple[str, float, float | None]] = [("int8", qz.recall(i8.search(codes8, queries, 10), truth), None)]

    section("binary and PQ")
    bq = qz.BinaryQuantizer()
    bcodes = bq.encode(data)
    bcand = bq.search(bcodes, queries, 100)
    rows.append(("binary", qz.recall(bcand[:, :10], truth), qz.recall(qz.rescore(bcand, data, queries, 10), truth)))
    b1000 = qz.recall(qz.rescore(bq.search(bcodes, queries, 1000), data, queries, 10), truth)
    print(f"binary, top 1,000 rescored: {b1000:.3f}")
    pqs = {}
    for m in (32, 16, 8):
        pq = qz.ProductQuantizer(m=m).fit(data)
        codes = pq.encode(data)
        pqs[m] = (pq, codes)
        cand = pq.search(codes, queries, 100)
        rows.append((f"PQ m={m}", qz.recall(cand[:, :10], truth), qz.recall(qz.rescore(cand, data, queries, 10), truth)))
    for name, raw, resc in rows:
        print(f"{name:<8} recall@10 {raw:.3f}" + (f"  rescored top 100 {resc:.3f}" if resc is not None else ""))

    pq, codes = pqs[16]
    dec = pq.decode(codes)
    print(f"PQ m=16: vector 0 codes {codes[0, :2].tolist()}; reconstruction error {((dec - data) ** 2).sum(1).mean():.2f}; "
          f"mean squared length {(data ** 2).sum(1).mean():.1f}")
    adc = pq.adc(codes[7:8], queries[:1])[0, 0]
    print(f"ADC {adc:.3f}; decoded {((dec[7] - queries[0]) ** 2).sum():.3f}; true {((data[7] - queries[0]) ** 2).sum():.3f}")

    section("oversample then rescore, PQ m=16")
    for n in (10, 20, 50, 100, 200):
        cand = pq.search(codes, queries, n)
        print(f"candidates {n:>3}: recall@10 {qz.recall(qz.rescore(cand, data, queries, 10), truth):.3f}")

    section("IVF, nlist=128")
    ivf = IVFIndex(nlist=128).train(data)
    ivf.add(data)
    sizes = ivf.list_sizes()
    print(f"list sizes {sizes.min()} to {sizes.max()}, median {np.median(sizes):.0f}")
    exact_ivf = {}
    for nprobe in (1, 2, 4, 8, 16, 32, 64, 128):
        found, scanned = ivf.search(queries, 10, nprobe)
        exact_ivf[nprobe] = qz.recall(found, truth)
        print(f"nprobe {nprobe:>3}: recall@10 {exact_ivf[nprobe]:.3f}  scanned {scanned:.1%}")
    order = np.argsort(qz.sq_dists(queries, ivf.centroids), axis=1)
    assign = qz.nearest(data, ivf.centroids)
    rank = np.array([[int(np.flatnonzero(order[q] == assign[t])[0]) for t in truth[q]] for q in range(len(queries))])
    print("true neighbour's list within the nearest 1/4/16/32 centroids: "
          + " ".join(f"{(rank < r).mean():.1%}" for r in (1, 4, 16, 32)))

    section("IVF-PQ (m=16), 100 candidates rescored")
    ivfpq = IVFIndex(nlist=128, pq=pq).train(data)
    ivfpq.add(data)
    for nprobe in (8, 16, 32):
        raw = qz.recall(ivfpq.search(queries, 10, nprobe)[0], truth)
        cand = ivfpq.search(queries, 100, nprobe)[0]
        cand = np.where(cand < 0, 0, cand)
        print(f"nprobe {nprobe:>2}: raw {raw:.3f}  rescored {qz.recall(qz.rescore(cand, data, queries, 10), truth):.3f}  "
              f"exact IVF {exact_ivf[nprobe]:.3f}")

    section("tail latency with S shards (worked)")
    print("  ".join(f"S={s}: {1 - 0.99 ** s:.1%}" for s in (1, 10, 20, 100)))

# ---- lesson 44: scaling laws and test-time compute ----------------------------------------------------


@lesson("44")
def lesson44() -> None:
    from hermes_lite.evals.stats import pass_hat_k
    from hermes_lite.internals import scaling_laws as sl

    section("fitting a power law: L = 1.7 + 400 C^-0.12")
    c = [1e18, 1e19, 1e20, 1e21, 1e22]
    loss = [1.7 + 400 * x ** -0.12 for x in c]
    true = 1.7 + 400 * 1e24 ** -0.12
    print("losses", " ".join(f"{x:.3f}" for x in loss))
    e, a, b = sl.fit_power_law_with_floor(c, loss)
    print(f"with floor: E = {e:.3f}, A = {a:.1f}, alpha = {b:.4f}, predicts {sl.predict(e, a, b, 1e24):.4f} (true {true:.4f})")
    a2, b2 = sl.fit_power_law(c, loss)
    print(f"without floor: alpha = {b2:.4f}, predicts {a2 * 1e24 ** -b2:.4f} ({1 - a2 * 1e24 ** -b2 / true:.0%} too low)")
    for seed in range(5):
        noisy = list(np.array(loss) * (1 + np.random.default_rng(seed).normal(0, 0.005, 5)))
        e, a, b = sl.fit_power_law_with_floor(c, noisy)
        pred = sl.predict(e, a, b, 1e24)
        print(f"0.5% noise, seed {seed}: E = {e:.3f}, alpha = {b:.4f}, predicts {pred:.4f} ({pred / true - 1:+.1%})")

    section("training FLOPs and Chinchilla")
    for n, d in ((70e9, 1.4e12), (7e9, 2e12), (8e9, 15e12)):
        print(f"{n / 1e9:g}B x {d / 1e12:g}T: {sl.training_flops(n, d):.3g} FLOPs")
    print(f"8B x 15T in H100-days at 40% MFU: {sl.training_flops(8e9, 15e12) / (989e12 * 0.4 * 86_400):,.0f}")
    for budget in (1e22, 1e23, 1e24, 1e25):
        n, d = sl.chinchilla_optimal(budget)
        print(f"{budget:.0e}: {n / 1e9:.1f}B params, {d / 1e12:.2f}T tokens")
    n, d = sl.chinchilla_optimal(sl.training_flops(8e9, 15e12))
    print(f"8B-on-15T budget, Chinchilla-optimal: {n / 1e9:.0f}B on {d / 1e12:.2f}T; serving {2 * 8e9:.2g} vs {2 * n:.3g} "
          f"FLOPs per token; after 10T tokens {(2 * n - 2 * 8e9) * 10e12:.2g} FLOPs")

    section("test-time compute, p = 0.3")
    print("coverage n=1/4/16/64:", " ".join(f"{sl.coverage(0.3, n):.3f}" for n in (1, 4, 16, 64)))
    print(f"samples_for: {sl.samples_for(0.3, 0.9)} {sl.samples_for(0.3, 0.99)} {sl.samples_for(0.1, 0.9)}")
    for n in (1, 5, 15, 45):
        print(f"majority vote n={n:>2}: {sl.majority_vote(0.4, n, [0.3, 0.2, 0.1]):.3f}  "
              f"{sl.majority_vote(0.3, n, [0.45, 0.25]):.3f}")
    for n in (1, 4, 16, 64):
        print(f"verified best-of-{n:>2}: good {sl.verified_best_of_n(0.3, n, 0.95, 0.05):.3f}  "
              f"weak {sl.verified_best_of_n(0.3, n, 0.70, 0.40):.3f}")
    for tpr, fpr in ((0.95, 0.05), (0.70, 0.40)):
        hit, miss = 0.3 * tpr, 0.7 * fpr
        print(f"ceiling tpr {tpr} fpr {fpr}: {hit:.3f} / {hit + miss:.3f} = {hit / (hit + miss):.3f}")
    for p in (0.3, 0.9):
        print(f"p = {p}: pass@4 {sl.coverage(p, 4):.4f}  pass^4 {p ** 4:.3f}  (pass_hat_k {pass_hat_k(100, int(p * 100), 4):.3f})")

# ---- lesson 26: cost, routing and caching -------------------------------------------------------------


@lesson("26")
def lesson26() -> None:
    from hermes_lite.internals import costs
    from hermes_lite.rag.embeddings import HashingEmbedder
    from hermes_lite.routing import SemanticCache

    section("agent runs ($3 / $15 per million, $0.30 cached)")
    pricing = costs.Pricing(3.0, 15.0, 0.30)
    for steps in (5, 20, 50):
        no, yes = costs.agent_run_cost(pricing, steps, cache=False), costs.agent_run_cost(pricing, steps)
        print(f"{steps}-step run: {no['input_tokens']:,} input tokens  no cache ${no['cost_usd']:.4f}  "
              f"with cache ${yes['cost_usd']:.4f}  ({no['cost_usd'] / yes['cost_usd']:.1f}x)")

    section("1M requests per day (worked)")
    req = 2000 * 3 / 1e6 + 300 * 15 / 1e6
    cached = 600 * 3 / 1e6 + 1400 * 0.30 / 1e6 + 300 * 15 / 1e6
    print(f"per request ${req:.4f}; per month ${req * 1e6 * 30:,.0f}; with 70% cached ${cached:.5f} "
          f"(${600 * 3 / 1e6:.4f} + ${1400 * 0.30 / 1e6:.5f} + ${300 * 15 / 1e6:.4f}), ${cached * 1e6 * 30:,.0f} per month, "
          f"{cached / req - 1:.0%}")

    section("semantic cache: similarity to 'how do I reset my password' (HashingEmbedder(512))")
    cache = SemanticCache(HashingEmbedder(512), threshold=0.0)
    cache.store("how do I reset my password", "answer")
    for q in ("how can I reset my password?", "reset password", "I forgot my password, how do I reset it",
              "how do I change my password", "how do I reset my router", "how do I delete my account"):
        hit = cache.lookup(q)
        print(f"{hit.similarity if hit else 0.0:.3f}  {q}")

    section("cascade economics (worked)")
    small, large = 2000 * 0.15 / 1e6 + 300 * 0.60 / 1e6, req
    print(f"small ${small:.5f}, large ${large:.4f}; break-even acceptance {small / large:.1%}")
    for a in (0.9, 0.7, 0.3, 0.0):
        cost = small + (1 - a) * large
        print(f"acceptance {a:.0%}: ${cost:.5f}  {large / cost:.1f}x cheaper  ({cost / large - 1:+.0%})")


# ---- lesson 36: capacity planning ---------------------------------------------------------------------


@lesson("36")
def lesson36() -> None:
    from hermes_lite.scaling import capacity as cap

    prices = cap.Prices(3.0, 15.0, 0.3)
    for cache_hit, calls in ((0.7, 1.0), (0.8, 10.0)):
        section(f"hermes-lite capacity ... --cache-hit {cache_hit} --calls {calls:g}")
        w = cap.Workload(1_000_000, 3000, 300, 8.0, calls, 3.0, cache_hit)
        print(cap.format_plan(w, cap.plan(w, prices, 2_000_000)))
    print(f"keys before rounding up: {(6_250_000 + 625_000) / 2_000_000:.1f}")

    section("M/M/1 wait in units of service time")
    print("  ".join(f"rho {r:.0%}: {r / (1 - r):.0f}" for r in (0.5, 0.8, 0.9, 0.95, 0.99)))
    section("Erlang C")
    print(f"erlang_c(1, 1.5, 2) = {cap.erlang_c(1, 1.5, 2):.4f}; mean_wait = {cap.mean_wait(1, 1.5, 2):.4f}")
    print(f"slots_for_wait(34.7, 8, 0.5) = {cap.slots_for_wait(34.7, 8, 0.5)}; erlang_c(34.7, 8, 287) = {cap.erlang_c(34.7, 8, 287):.3f}")
    a, b = cap.mean_wait(18, 1.0, 20), cap.mean_wait(9, 1.0, 10)
    print(f"pooled {a:.3f} s; split {b:.3f} s; ratio {b / a:.1f}x")
    for rho in (0.5, 0.7, 0.8, 0.9):
        print(f"utilisation {rho:.0%}: " + "  ".join(f"{cap.mean_wait(rho * c, 1.0, c):.3f}" for c in (1, 10, 100)))
    print(f"300 slots of 8 s at 95%: {cap.mean_wait(0.95 * 300 / 8, 8.0, 300):.2f} s")

# ---- lesson 25: fine-tuning -----------------------------------------------------------------------------


@lesson("25")
def lesson25() -> None:
    from hermes_lite.internals import lora

    section("adapter rank on a rank-4 change (500 steps each)")
    for r in (1, 2, 4, 8):
        before, after = lora.train_demo(r=r)
        print(f"r {r}: trainable {2 * 64 * r:,}  before {before:.5f}  after {after:.6f}  ({after / before:.0%} left)")
    rng = np.random.default_rng(0)
    rng.normal(0, 0.1, (64, 64))
    delta = rng.normal(0, 0.1, (64, 4)) @ rng.normal(0, 0.1, (4, 64))
    sv = np.linalg.svd(delta, compute_uv=False)[:4]
    energy = (sv ** 2).sum()
    print("singular values", " ".join(f"{x:.3f}" for x in sv), f"energy {energy:.3f}")
    for r in (1, 2):
        kept = (sv[:r] ** 2).sum()
        print(f"rank {r} keeps {kept:.3f}, leaves {(energy - kept) / energy:.0%}")

# ---- lesson 45: case study, scaling an agent product ----------------------------------------------------


@lesson("45")
def lesson45() -> None:
    from hermes_lite.scaling import capacity as cap
    from hermes_lite.scaling import gpu_math as gm

    w = cap.Workload(1_000_000, 6000, 400, 40.0, 8.0, 3.0, 0.8)
    section("hermes-lite capacity --requests-per-day 1000000 --input 6000 --output 400 --latency 40 --calls 8 --cache-hit 0.8")
    big = cap.plan(w, cap.Prices(3.0, 15.0, 0.3), 10_000_000)
    print(cap.format_plan(w, big))
    parts = {"uncached": 1200 * 3 / 1e6, "cached": 4800 * 0.3 / 1e6, "output": 400 * 15 / 1e6}
    call = sum(parts.values())
    print("per call: " + "  ".join(f"{k} ${v:.5f} ({v / call:.0%})" for k, v in parts.items())
          + f"  total ${call:.5f} x 8 = ${8 * call:.5f}")
    section("small model ($0.15 / $0.60, $0.075 cached)")
    small = cap.plan(w, cap.Prices(0.15, 0.6, 0.075), 10_000_000)
    print(cap.format_plan(w, small).splitlines()[4])
    print(f"{big.cost_per_request / small.cost_per_request:.0f}x cheaper; cascade with 15% escalations: "
          f"${small.cost_per_request + 0.15 * big.cost_per_request:.4f} per task")
    section("hermes-lite gpu --model 8b --gpu h100 --context 8192 --prompt 6000")
    m, g = gm.MODELS["8b"], gm.GPUS["h100"]
    e = gm.estimate(m, g, 8192, 6000)
    print(gm.format_estimate(m, g, e, 8192, 6000))
    out_tps = big.peak_output_tpm / 60
    prefill_tps = 0.2 * big.peak_input_tpm / 60
    per_gpu_prefill = 989e12 * 0.4 / (2 * 8e9)
    decode_gpus, prefill_gpus = out_tps / e.decode_tps_batch, prefill_tps / per_gpu_prefill
    total = math.ceil(decode_gpus) + math.ceil(prefill_gpus)  # you can't rent part of a GPU
    print(f"decode {out_tps / 1e3:.0f}k tok/s / {e.decode_tps_batch:,.0f} = {decode_gpus:.2f} -> {math.ceil(decode_gpus)} H100s; prefill "
          f"{prefill_tps / 1e3:.0f}k tok/s / {per_gpu_prefill / 1e3:.1f}k = {prefill_gpus:.1f} -> {math.ceil(prefill_gpus)} H100s; total {total}, "
          f"${total * 3.5 * 720 / 1e3:.0f}k per month; API 0.85 x ${small.cost_per_month / 1e3:.0f}k = "
          f"${0.85 * small.cost_per_month / 1e3:.0f}k per month")

# ---- lessons 18 and 19: retrieval ---------------------------------------------------------------------


@lesson("18")
def lesson18() -> None:
    from hermes_lite.rag.knowledge import rrf

    section("reciprocal rank fusion, k = 60")
    scores = rrf([[11, 12, 13, 14, 15], [13, 21, 11, 22, 23]])
    for doc, score in sorted(scores.items(), key=lambda kv: -kv[1])[:5]:
        print(f"chunk {doc}: {score:.4f}")


@lesson("19")
def lesson19() -> None:
    from hermes_lite.rag import bench
    from hermes_lite.rag import metrics as mt

    section("worked example")
    got, rel = ["05-agent.md", "06-memory.md", "02-chat.md", "08-sessions.md"], {"06-memory.md", "08-sessions.md"}
    print(f"hit_rate@3 {mt.hit_rate_at_k(got, rel, 3):.1f}  recall@3 {mt.recall_at_k(got, rel, 3):.1f}  "
          f"precision@3 {mt.precision_at_k(got, rel, 3):.3f}  rr {mt.reciprocal_rank(got, rel):.1f}  "
          f"ndcg@3 {mt.ndcg_at_k(got, {d: 1.0 for d in rel}, 3):.3f}")
    print(f"DCG {1 / np.log2(3):.3f}; ideal {1 + 1 / np.log2(3):.3f}")
    for k in (3, 1):
        section(f"python -m hermes_lite.rag.bench -k {k}")
        for mode, row in bench.run(bench.CORPUS_DIR, bench.ROOT / "evals/retrieval/queries.jsonl", k).items():
            print(f"{mode:8}" + "".join(f"{v:>8.3f}" for v in row.values()))

# ---- lessons 20 and 21: evals and judges ------------------------------------------------------------------


@lesson("20")
def lesson20() -> None:
    from hermes_lite.evals.stats import bootstrap_ci, paired_bootstrap, pass_at_k, pass_hat_k

    section("a task that passes 7 of 10 trials")
    print(f"pass rate {7 / 10:.2f}; pass@3 {pass_at_k(10, 7, 3):.2f}; pass^3 {pass_hat_k(10, 7, 3):.2f}; "
          f"pass^5 {pass_hat_k(10, 7, 5):.2f}")
    section("25 tasks: 13 both pass, 2 only A, 3 only B, 7 neither")
    pattern = [(1, 1)] * 13 + [(1, 0)] * 2 + [(0, 1)] * 3 + [(0, 0)] * 7
    a = {f"t{i:02d}": float(x) for i, (x, _) in enumerate(pattern)}
    b = {f"t{i:02d}": float(y) for i, (_, y) in enumerate(pattern)}
    for name, run in (("A", a), ("B", b)):
        m, lo, hi = bootstrap_ci(list(run.values()))
        print(f"{name}: {m:.0%}  95% CI [{lo:.0%}, {hi:.0%}]")
    r = paired_bootstrap(a, b)
    print(f"paired: mean diff {r['mean_diff'] * 100:+.0f} points, CI [{r['ci95'][0] * 100:.0f}, {r['ci95'][1] * 100:+.0f}], "
          f"p_better {r['p_better']:.2f}, significant {r['significant']}")


@lesson("21")
def lesson21() -> None:
    from hermes_lite.evals.judge import cohens_kappa

    section("Cohen's kappa")
    human, judge = ["pass"] * 9 + ["fail"], ["pass"] * 10
    print(f"degenerate: observed {sum(h == j for h, j in zip(human, judge, strict=True)) / 10:.2f}, kappa {cohens_kappa(human, judge):.1f}")
    human = ["pass"] * 40 + ["fail"] * 10
    judge = ["pass"] * 36 + ["fail"] * 4 + ["pass"] * 3 + ["fail"] * 7
    expected = 40 / 50 * 39 / 50 + 10 / 50 * 11 / 50
    print(f"calibration: observed {43 / 50:.2f}, expected {40 / 50 * 39 / 50:.3f} + {10 / 50 * 11 / 50:.3f} = {expected:.3f}, "
          f"kappa {cohens_kappa(human, judge):.3f}")

# ---- lesson 72: RL post-training ------------------------------------------------------------------------


@lesson("72")
def lesson72() -> None:
    from hermes_lite.internals import grpo

    section("GRPO runs: start = mean of the first 5 steps, end = mean of the last 10, KL at the final step")
    c = grpo.Config
    runs = [("GRPO default", c()), ("REINFORCE", c(method="reinforce")), ("no std scaling", c(scale_by_std=False)),
            ("beta 0", c(beta=0.0)), ("beta 0.2", c(beta=0.2)), ("G 4", c(group=4)), ("G 16", c(group=16)),
            ("hackable reward", c(hackable=True))]
    for name, cfg in runs:
        _, h = grpo.train(cfg)
        print(f"{name:<16} success {np.mean(h.success[:5]):.2f} -> {np.mean(h.success[-10:]):.2f}  "
              f"reward {np.mean(h.reward[-10:]):.2f}  no-signal groups {np.mean(h.zero_signal_groups[:5]):.2f} -> "
              f"{np.mean(h.zero_signal_groups[-10:]):.2f}  KL {h.kl[-1]:.2f}")



# ---- Part 14: forward deployed engineering (the Harbor Mutual case, generated from a fixed seed) -----------


def _fde(*argv: str) -> None:
    from hermes_lite.fde.cli import main as fde_main

    section("hermes-lite fde " + " ".join(argv))
    fde_main(list(argv))


def _harbor() -> str:
    import atexit
    import shutil
    import tempfile
    from contextlib import redirect_stdout
    from io import StringIO

    path = tempfile.mkdtemp(prefix="harbor-")
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    with redirect_stdout(StringIO()):
        _fde("case", path)
    return path


@lesson("76")
def lesson76() -> None:
    _fde("roi", "--units", "9000", "--minutes", "14", "--rate", "48", "--automation", "0.3", "--review-minutes", "6",
         "--llm-cost", "0.04", "--error-rate", "0.04", "--new-error-rate", "0.02", "--cost-per-error", "90",
         "--platform", "6000", "--build", "150000")


@lesson("77")
def lesson77() -> None:
    h = _harbor()
    _fde("profile", f"{h}/claims_export.csv", "--dupes", "Claim ID,Claimant,Amount")


@lesson("78")
def lesson78() -> None:
    h = _harbor()
    _fde("redact", f"{h}/inbox/FNOL-001.txt", "--names", "Maria Okafor")


@lesson("80")
def lesson80() -> None:
    from hermes_lite.fde.extraction import wilson_lower

    h = _harbor()
    _fde("score", f"{h}/gold.jsonl", f"{h}/predictions_baseline.jsonl")
    section("wilson_lower")
    print(f"wilson_lower(20, 20) = {wilson_lower(20, 20):.2f}")


@lesson("85")
def lesson85() -> None:
    h = _harbor()
    _fde("pilot", f"{h}/pilot_events.jsonl", "--baseline-minutes", "14", "--licensed", "20", "--customer", "Harbor Mutual")


def main(argv: list[str]) -> int:
    if not argv:
        print("lessons:", " ".join(LESSONS))
        return 0
    for name in argv:
        if name not in LESSONS:
            print(f"no demo for lesson {name!r}; have {' '.join(LESSONS)}", file=sys.stderr)
            return 2
        LESSONS[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

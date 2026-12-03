"""Simulate an inference server: static vs continuous batching, reserved vs paged KV (lesson 41).

vLLM's two big ideas, measured instead of asserted:

**Continuous batching** (Orca, 2022). Static batching collects B requests,
runs them together until the LAST one finishes, then takes the next batch.
Short answers finish early and their slots sit idle while the longest answer
drags on; new arrivals wait for the whole batch. Continuous (iteration-level)
batching re-forms the batch at every decode step: finished sequences leave,
waiting ones join immediately.

**PagedAttention** (vLLM, 2023). If each sequence reserves KV memory for its
maximum possible length up front, most of that reservation is never used
(answers are usually much shorter than max_tokens), so few sequences fit.
Paging allocates KV in small fixed blocks (16 tokens) as the sequence
actually grows, so many more sequences share the same memory. The price: if
memory runs out mid-generation, a sequence must be **preempted** (its KV
freed and recomputed later).

The model of time is the one from gpu_math: a decode step costs a fixed part
(reading the weights) plus a small part per sequence in the batch; prefill
costs time per prompt token. Units are abstract "ms"; ratios are what matter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hermes_lite.evals.stats import percentile


@dataclass
class Request:
    id: int
    arrival: float
    prompt: int
    output: int  # tokens it will generate (unknown to the scheduler)
    max_output: int  # the max_tokens the client asked for (what a reserving scheduler must assume)
    generated: int = 0
    first_token: float | None = None
    done: float | None = None
    preemptions: int = 0


@dataclass
class ServerSpec:
    kv_tokens: int = 32_768  # KV cache capacity in tokens
    max_batch: int = 64
    block: int = 16  # paged KV block size
    step_fixed_ms: float = 20.0  # per decode step: read the weights once
    step_per_seq_ms: float = 0.25  # per sequence in the batch: its KV reads + compute
    prefill_per_token_ms: float = 0.02


@dataclass
class SimResult:
    policy: str
    completed: int
    makespan_ms: float
    tokens_per_s: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    mean_batch: float
    preemptions: int
    requests: list[Request] = field(repr=False, default_factory=list)


def workload(n: int = 400, rate_per_s: float = 5.0, prompt_mean: int = 512, output_mean: int = 200,
             max_output: int = 1024, seed: int = 0) -> list[Request]:
    """Poisson arrivals; prompt and output lengths are long-tailed (lognormal), as in real traffic."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.exponential(1000.0 / rate_per_s, size=n))
    prompts = np.clip(rng.lognormal(math.log(prompt_mean) - 0.5, 1.0, n), 16, 8 * prompt_mean).astype(int)
    outs = np.clip(rng.lognormal(math.log(output_mean) - 0.5, 1.0, n), 4, max_output).astype(int)
    return [Request(i, float(t[i]), int(prompts[i]), int(outs[i]), max_output) for i in range(n)]


def _blocks(tokens: int, block: int) -> int:
    return -(-tokens // block)


def simulate(requests: list[Request], spec: ServerSpec, policy: str = "continuous-paged") -> SimResult:
    """policy: "static" | "continuous-reserved" | "continuous-paged"."""
    if policy not in ("static", "continuous-reserved", "continuous-paged"):
        raise ValueError(policy)
    reqs = [Request(r.id, r.arrival, r.prompt, r.output, r.max_output) for r in requests]  # fresh copies
    pending = sorted(reqs, key=lambda r: r.arrival)
    waiting: list[Request] = []
    running: list[Request] = []
    now, steps, batch_sum, preemptions = 0.0, 0, 0, 0
    paged = policy == "continuous-paged"
    total_blocks = spec.kv_tokens // spec.block

    def reserved(r: Request) -> int:  # tokens of KV this request holds
        if paged:
            return _blocks(r.prompt + r.generated + 1, spec.block) * spec.block
        return r.prompt + r.max_output  # reserve for the worst case up front

    def used() -> int:
        return sum(reserved(r) for r in running)

    def admit() -> float:
        """Move waiting requests into the batch while they fit. Returns prefill time spent."""
        cost = 0.0
        while waiting and len(running) < spec.max_batch:
            r = waiting[0]
            need = _blocks(r.prompt + r.generated + 1, spec.block) * spec.block if paged else r.prompt + r.max_output
            if used() + need > spec.kv_tokens:
                break
            waiting.pop(0)
            running.append(r)
            cost += (r.prompt + r.generated) * spec.prefill_per_token_ms  # (re)compute its KV
        return cost

    while pending or waiting or running:
        while pending and pending[0].arrival <= now:
            waiting.append(pending.pop(0))
        if not running:
            if not waiting:
                now = pending[0].arrival
                continue
            now += admit()
            if policy == "static" and not running:
                raise RuntimeError("a single request does not fit in KV memory")
            if not running:  # nothing fits (can't happen with sane specs)
                raise RuntimeError("request larger than KV capacity")
        elif policy != "static":
            now += admit()  # continuous: join at every step

        # Paged: make sure every running sequence has room for its next token, else preempt the newest.
        if paged:
            while _blocks_needed(running, spec) > total_blocks and len(running) > 1:
                victim = running.pop()
                victim.preemptions += 1
                preemptions += 1
                waiting.insert(0, victim)  # front of the queue: it keeps its place

        step = spec.step_fixed_ms + spec.step_per_seq_ms * len(running)
        now += step
        steps += 1
        batch_sum += len(running)
        for r in running:
            r.generated += 1
            if r.first_token is None:
                r.first_token = now
            if r.generated >= r.output:
                r.done = now
        running = [r for r in running if r.done is None]

    done = [r for r in reqs if r.done is not None]
    first = min(r.arrival for r in reqs)
    makespan = max(r.done for r in done if r.done is not None) - first
    ttft = [(r.first_token or 0) - r.arrival for r in done]
    lat = [(r.done or 0) - r.arrival for r in done]
    return SimResult(
        policy=policy,
        completed=len(done),
        makespan_ms=makespan,
        tokens_per_s=sum(r.output for r in done) / (makespan / 1000),
        ttft_p50_ms=percentile(ttft, 50),
        ttft_p95_ms=percentile(ttft, 95),
        latency_p50_ms=percentile(lat, 50),
        latency_p95_ms=percentile(lat, 95),
        mean_batch=batch_sum / max(1, steps),
        preemptions=preemptions,
        requests=reqs,
    )


def _blocks_needed(running: list[Request], spec: ServerSpec) -> int:
    return sum(_blocks(r.prompt + r.generated + 1, spec.block) for r in running)


def compare(requests: list[Request] | None = None, spec: ServerSpec | None = None) -> list[SimResult]:
    requests = requests or workload()
    spec = spec or ServerSpec()
    return [simulate(requests, spec, p) for p in ("static", "continuous-reserved", "continuous-paged")]


def format_results(results: list[SimResult]) -> str:
    head = f"{'policy':<21}{'tok/s':>8}{'TTFT p50':>10}{'TTFT p95':>10}{'lat p50':>9}{'lat p95':>9}{'batch':>7}{'preempt':>9}"
    rows = [head]
    for r in results:
        rows.append(
            f"{r.policy:<21}{r.tokens_per_s:>8,.0f}{r.ttft_p50_ms / 1000:>9.1f}s{r.ttft_p95_ms / 1000:>9.1f}s"
            f"{r.latency_p50_ms / 1000:>8.1f}s{r.latency_p95_ms / 1000:>8.1f}s{r.mean_batch:>7.1f}{r.preemptions:>9}"
        )
    return "\n".join(rows)

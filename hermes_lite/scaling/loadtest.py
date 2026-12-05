"""Load testing LLM endpoints against SLOs (lesson 43).

You don't know your system's capacity until you've pushed it past its limit
on purpose. A load test answers: at what request rate do latency SLOs break,
and what breaks first?

Two ways to generate load, and only one tells the truth:

* **Closed loop** (N virtual users, each sends its next request when the last
  one returns). When the server slows down, the users slow down too, so the
  load *drops* exactly when the server struggles. The stalls are hidden: this
  is **coordinated omission**. Fine for "how fast can it go", misleading for
  latency.
* **Open loop** (requests arrive on a schedule, e.g. Poisson at R per second,
  whether or not earlier ones finished). That's how real users behave. When
  the server falls behind, the queue grows and the latency you measure
  includes the wait. Use it for SLOs.

For LLMs, measure more than total latency:

    TTFT   time to first token: what a chat user feels ("is it working?")
    TPOT   time per output token after the first (streaming speed); a.k.a. ITL
    E2E    whole request; matters for agents and non-streaming calls
    goodput  requests per second that met the SLO, not just completed

Report percentiles (p50, p95, p99), never just the mean: averages hide the
tail, and at scale the tail is someone's experience thousands of times a day.

    uv run hermes-lite loadtest --base-url http://localhost:8001/v1 --model my-model --rps 5 --duration 30
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import openai

from hermes_lite.evals.stats import percentile


@dataclass
class Sample:
    start: float
    ttft_s: float | None
    e2e_s: float
    output_tokens: int
    error: str | None = None
    send_lag_s: float = 0.0  # how late the client actually sent it vs its schedule (open loop only)

    @property
    def tpot_s(self) -> float | None:
        if self.ttft_s is None or self.output_tokens < 2:
            return None
        return (self.e2e_s - self.ttft_s) / (self.output_tokens - 1)


@dataclass(frozen=True)
class SLO:
    ttft_p95_s: float | None = None
    e2e_p95_s: float | None = None
    tpot_p95_s: float | None = None
    max_error_rate: float = 0.01


@dataclass
class LoadReport:
    mode: str
    offered_rps: float | None
    duration_s: float
    samples: list[Sample] = field(repr=False)

    @property
    def ok(self) -> list[Sample]:
        return [s for s in self.samples if s.error is None]

    @property
    def error_rate(self) -> float:
        return 1 - len(self.ok) / len(self.samples) if self.samples else 0.0

    @property
    def achieved_rps(self) -> float:
        return len(self.ok) / self.duration_s if self.duration_s else 0.0

    def pct(self, metric: str, p: float) -> float | None:
        vals = [v for v in (getattr(s, metric) for s in self.ok) if v is not None]
        return percentile(vals, p) if vals else None

    def goodput(self, slo: SLO) -> float:
        """Requests per second that individually met every latency target."""
        def good(s: Sample) -> bool:
            return (
                (slo.ttft_p95_s is None or (s.ttft_s is not None and s.ttft_s <= slo.ttft_p95_s))
                and (slo.e2e_p95_s is None or s.e2e_s <= slo.e2e_p95_s)
                and (slo.tpot_p95_s is None or s.tpot_s is None or s.tpot_s <= slo.tpot_p95_s)
            )
        return sum(good(s) for s in self.ok) / self.duration_s if self.duration_s else 0.0

    def check(self, slo: SLO) -> list[str]:
        """Violated SLO clauses; empty means the run passed."""
        bad = []
        for metric, target in (("ttft_s", slo.ttft_p95_s), ("e2e_s", slo.e2e_p95_s), ("tpot_s", slo.tpot_p95_s)):
            got = self.pct(metric, 95)
            if target is not None and (got is None or got > target):
                bad.append(f"p95 {metric[:-2].upper()} {'n/a' if got is None else f'{got:.3f}s'} > {target}s")
        if self.error_rate > slo.max_error_rate:
            bad.append(f"error rate {self.error_rate:.1%} > {slo.max_error_rate:.1%}")
        return bad

    def summary(self) -> str:
        def f(metric: str, p: float) -> str:
            v = self.pct(metric, p)
            return "   n/a" if v is None else f"{v:6.3f}"

        lines = [
            f"{self.mode} load: {len(self.samples)} requests in {self.duration_s:.1f}s"
            + (f" (offered {self.offered_rps:g}/s)" if self.offered_rps else "")
            + f", achieved {self.achieved_rps:.2f}/s, errors {self.error_rate:.1%}",
            "            p50     p95     p99   (seconds)",
        ]
        for m in ("ttft_s", "tpot_s", "e2e_s"):
            lines.append(f"{m[:-2].upper():<6} {f(m, 50)}  {f(m, 95)}  {f(m, 99)}")
        worst_lag = max((s.send_lag_s for s in self.samples), default=0.0)
        if worst_lag > 0.05:
            lines.append(f"warning: the load generator sent requests up to {worst_lag:.2f}s late; "
                         "that lag is included in latency, but a faster client would give cleaner numbers")
        return "\n".join(lines)


Call = Callable[[], Awaitable[tuple[float | None, int]]]  # returns (ttft seconds or None, output tokens)


async def _timed(call: Call, scheduled: float | None = None) -> Sample:
    """Time one request. In an open loop, latency is measured from the SCHEDULED arrival time,
    not from when the client got round to sending it. If the client itself falls behind (event
    loop busy, connection pool full), that delay is real waiting a user would feel; timing from
    the actual send would quietly drop it: coordinated omission sneaking back in through the client."""
    sent = time.monotonic()
    origin = scheduled if scheduled is not None else sent
    lag = max(0.0, sent - origin)
    try:
        ttft, tokens = await call()
        return Sample(origin, None if ttft is None else ttft + lag, time.monotonic() - origin, tokens, send_lag_s=lag)
    except Exception as exc:  # noqa: BLE001 - every failure is a data point
        return Sample(origin, None, time.monotonic() - origin, 0, f"{type(exc).__name__}: {exc}"[:200], send_lag_s=lag)


async def open_loop(call: Call, rps: float, duration_s: float, seed: int = 0, max_outstanding: int = 10_000) -> LoadReport:
    """Poisson arrivals at `rps`, independent of how fast responses come back."""
    rng = random.Random(seed)
    tasks: list[asyncio.Task[Sample]] = []
    dropped: list[Sample] = []
    t0 = time.monotonic()
    next_at = 0.0
    while next_at < duration_s:
        scheduled = t0 + next_at
        delay = scheduled - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        if sum(not t.done() for t in tasks) < max_outstanding:  # a safety valve, not a concurrency limit
            tasks.append(asyncio.create_task(_timed(call, scheduled)))
        else:  # a request the client couldn't send is a failure, not a request that never existed
            dropped.append(Sample(scheduled, None, 0.0, 0, "dropped: client hit max_outstanding"))
        next_at += rng.expovariate(rps)
    samples = list(await asyncio.gather(*tasks)) + dropped
    return LoadReport("open-loop", rps, time.monotonic() - t0, samples)


async def closed_loop(call: Call, users: int, duration_s: float) -> LoadReport:
    """`users` virtual users, each waiting for its response before sending the next request."""
    samples: list[Sample] = []
    t0 = time.monotonic()

    async def user() -> None:
        while time.monotonic() - t0 < duration_s:
            samples.append(await _timed(call))

    await asyncio.gather(*(user() for _ in range(users)))
    return LoadReport(f"closed-loop ({users} users)", None, time.monotonic() - t0, samples)


def chat_call(client: openai.AsyncOpenAI, model: str, prompt: str = "Say hello in five words.", max_tokens: int = 64) -> Call:
    """A streaming chat completion that records time to first token and output length."""

    async def call() -> tuple[float | None, int]:
        start = time.monotonic()
        ttft = None
        chunks = 0
        usage_tokens = None
        stream = await client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens, stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if chunk.usage is not None:
                usage_tokens = chunk.usage.completion_tokens
            if chunk.choices and chunk.choices[0].delta.content:
                if ttft is None:
                    ttft = time.monotonic() - start
                chunks += 1
        return ttft, usage_tokens if usage_tokens is not None else chunks

    return call


async def find_knee(call: Call, rates: list[float], duration_s: float, slo: SLO) -> list[tuple[float, LoadReport, list[str]]]:
    """Step the offered load up; the last rate with no violations is your capacity under this SLO."""
    out = []
    for r in rates:
        rep = await open_loop(call, r, duration_s)
        out.append((r, rep, rep.check(slo)))
    return out

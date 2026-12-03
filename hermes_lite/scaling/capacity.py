"""Capacity planning for LLM systems (lesson 36).

Every scaling conversation starts with arithmetic. This module turns a
workload description into the numbers that decide your architecture:

    traffic      average and peak requests per second
    concurrency  requests in flight at once (Little's law: L = lambda * W)
    tokens       tokens per minute at peak (what provider rate limits count)
    cost         per request, per day, per month, with and without prompt caching
    keys         how many API keys / provider quota tiers you need for peak TPM
    queueing     how long requests wait for a free slot (Erlang C), and why
                 running close to 100% utilisation makes latency explode

    uv run hermes-lite capacity --requests-per-day 1000000 --input 3000 --output 300 --latency 8

The queueing model (M/M/c) assumes random arrivals and service times. Real
LLM traffic is burstier, so treat the numbers as a lower bound on waiting.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class Workload:
    requests_per_day: float
    input_tokens: int  # per model call, including system prompt and history
    output_tokens: int
    latency_s: float  # end-to-end time one request holds a slot
    calls_per_request: float = 1.0  # agent steps: model calls per user request
    peak_factor: float = 3.0  # peak traffic / average traffic
    cache_hit_rate: float = 0.0  # fraction of input tokens served from the prompt cache


@dataclass(frozen=True)
class Prices:
    input_per_m: float
    output_per_m: float
    cached_input_per_m: float | None = None


@dataclass
class CapacityPlan:
    avg_rps: float
    peak_rps: float
    peak_concurrency: float
    peak_calls_per_min: float
    peak_input_tpm: float
    peak_output_tpm: float
    cost_per_request: float
    cost_per_day: float
    cost_per_month: float
    cost_per_month_no_cache: float
    keys_needed: int | None

    def as_dict(self) -> dict:
        return asdict(self)


def littles_law(arrival_rate: float, time_in_system: float) -> float:
    """Average number of requests in the system: L = lambda * W."""
    return arrival_rate * time_in_system


def plan(w: Workload, p: Prices, tpm_limit_per_key: float | None = None, rpm_limit_per_key: float | None = None) -> CapacityPlan:
    avg_rps = w.requests_per_day / SECONDS_PER_DAY
    peak_rps = avg_rps * w.peak_factor
    calls_per_s = peak_rps * w.calls_per_request
    in_tpm = calls_per_s * 60 * w.input_tokens
    out_tpm = calls_per_s * 60 * w.output_tokens

    cached_price = p.cached_input_per_m if p.cached_input_per_m is not None else p.input_per_m
    input_price = (1 - w.cache_hit_rate) * p.input_per_m + w.cache_hit_rate * cached_price
    per_call = (w.input_tokens * input_price + w.output_tokens * p.output_per_m) / 1e6
    per_call_no_cache = (w.input_tokens * p.input_per_m + w.output_tokens * p.output_per_m) / 1e6
    per_request = per_call * w.calls_per_request

    keys = None
    if tpm_limit_per_key or rpm_limit_per_key:
        need = []
        if tpm_limit_per_key:
            need.append(math.ceil((in_tpm + out_tpm) / tpm_limit_per_key))
        if rpm_limit_per_key:
            need.append(math.ceil(calls_per_s * 60 / rpm_limit_per_key))
        keys = max(need)

    return CapacityPlan(
        avg_rps=avg_rps,
        peak_rps=peak_rps,
        peak_concurrency=littles_law(peak_rps, w.latency_s),
        peak_calls_per_min=calls_per_s * 60,
        peak_input_tpm=in_tpm,
        peak_output_tpm=out_tpm,
        cost_per_request=per_request,
        cost_per_day=per_request * w.requests_per_day,
        cost_per_month=per_request * w.requests_per_day * 30,
        cost_per_month_no_cache=per_call_no_cache * w.calls_per_request * w.requests_per_day * 30,
        keys_needed=keys,
    )


# ---- queueing: why you never run at 100% ------------------------------------------------
def erlang_c(arrival_rate: float, service_time: float, servers: int) -> float:
    """Probability that a request has to wait (M/M/c). 1.0 when the system is overloaded."""
    a = arrival_rate * service_time  # offered load in "Erlangs" = average busy servers needed
    if servers <= a:
        return 1.0
    b = 1.0  # Erlang B by its numerically stable recursion, then convert to Erlang C
    for k in range(1, servers + 1):
        b = a * b / (k + a * b)
    return servers * b / (servers - a * (1 - b))


def mean_wait(arrival_rate: float, service_time: float, servers: int) -> float:
    """Average time spent queueing before a slot frees up (seconds). inf when overloaded."""
    a = arrival_rate * service_time
    if servers <= a:
        return math.inf
    return erlang_c(arrival_rate, service_time, servers) * service_time / (servers - a)


def slots_for_wait(arrival_rate: float, service_time: float, max_mean_wait: float) -> int:
    """Smallest number of concurrent slots that keeps the average queueing delay under a target."""
    c = max(1, math.floor(arrival_rate * service_time) + 1)
    while mean_wait(arrival_rate, service_time, c) > max_mean_wait:
        c += 1
    return c


def utilisation_curve(service_time: float, servers: int, points: int = 19) -> list[tuple[float, float]]:
    """(utilisation, mean wait) pairs: watch the wait explode as utilisation approaches 1."""
    out = []
    for i in range(1, points + 1):
        rho = i / (points + 1)
        lam = rho * servers / service_time
        out.append((rho, mean_wait(lam, service_time, servers)))
    return out


def format_plan(w: Workload, cp: CapacityPlan) -> str:
    lines = [
        f"traffic      {cp.avg_rps:,.1f} req/s average, {cp.peak_rps:,.1f} req/s at peak (x{w.peak_factor:g})",
        f"concurrency  {cp.peak_concurrency:,.0f} requests in flight at peak (Little's law: {cp.peak_rps:,.1f}/s x {w.latency_s:g}s)",
        f"model calls  {cp.peak_calls_per_min:,.0f} per minute at peak ({w.calls_per_request:g} per request)",
        f"tokens/min   {cp.peak_input_tpm:,.0f} input + {cp.peak_output_tpm:,.0f} output at peak",
        f"cost         ${cp.cost_per_request:.5f}/request, ${cp.cost_per_day:,.0f}/day, ${cp.cost_per_month:,.0f}/month"
        + (f" (${cp.cost_per_month_no_cache:,.0f}/month without caching)" if w.cache_hit_rate else ""),
    ]
    if cp.keys_needed is not None:
        lines.append(f"provider     {cp.keys_needed} key(s)/quota tier(s) needed at peak")
    return "\n".join(lines)

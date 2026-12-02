"""Back-of-the-envelope LLM economics (lesson 13).

Interviewers love "how much would this cost / how fast would it be?". The
numbers come from two facts:

1. You pay per token: input (prompt) and output (generated) at different
   prices, output usually 3-5x more. Cached input is much cheaper.
2. Latency = time to first token (TTFT, dominated by prefill of the prompt)
   + output_tokens / decode speed (tokens per second).

The non-obvious one for agents: every loop iteration re-sends the WHOLE
conversation, so an n-step agent run costs O(n^2) input tokens, not O(n).
Prompt caching is what makes long agent loops affordable.

Run:  uv run python -m hermes_lite.internals.costs
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pricing:
    input_per_m: float  # $ per million input tokens
    output_per_m: float  # $ per million output tokens
    cached_input_per_m: float | None = None  # $ per million cache-read tokens


def request_cost(p: Pricing, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
    cached_price = p.cached_input_per_m if p.cached_input_per_m is not None else p.input_per_m
    uncached = input_tokens - cached_tokens
    return (uncached * p.input_per_m + cached_tokens * cached_price + output_tokens * p.output_per_m) / 1e6


def latency_s(input_tokens: int, output_tokens: int, prefill_tps: float = 5000, decode_tps: float = 80, overhead_s: float = 0.3) -> float:
    """Rough end-to-end latency: network/queue overhead + prefill + decode."""
    return overhead_s + input_tokens / prefill_tps + output_tokens / decode_tps


def agent_run_cost(
    p: Pricing,
    steps: int,
    system_tokens: int = 3000,
    tokens_added_per_step: int = 800,  # tool call + tool result appended each step
    output_per_step: int = 150,
    cache: bool = True,
) -> dict:
    """Total cost of an n-step agent loop. With caching, everything sent before is a cache hit."""
    total, context, input_total = 0.0, system_tokens, 0
    for _ in range(steps):
        cached = (context - tokens_added_per_step) if cache and context > system_tokens else 0
        total += request_cost(p, context, output_per_step, max(cached, 0))
        input_total += context
        context += tokens_added_per_step + output_per_step
    return {"steps": steps, "input_tokens": input_total, "final_context": context, "cost_usd": round(total, 4)}


if __name__ == "__main__":
    pricing = Pricing(input_per_m=3.0, output_per_m=15.0, cached_input_per_m=0.30)  # a typical mid-tier model
    print(f"one request (10k in, 500 out): ${request_cost(pricing, 10_000, 500):.4f}, ~{latency_s(10_000, 500):.1f}s")
    for steps in (5, 20, 50):
        no, yes = agent_run_cost(pricing, steps, cache=False), agent_run_cost(pricing, steps, cache=True)
        print(f"{steps:>2}-step agent run: {no['input_tokens']:>9,} input tokens  "
              f"no cache ${no['cost_usd']:<7} with cache ${yes['cost_usd']:<7} ({no['cost_usd'] / yes['cost_usd']:.1f}x)")

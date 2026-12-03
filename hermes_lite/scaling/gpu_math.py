"""Back-of-envelope GPU math for self-hosted inference (lesson 41).

Before renting GPUs, do this arithmetic. It answers "will it fit?", "how
many users per GPU?" and "is self-hosting cheaper than the API?" to within
a factor of ~2, which is enough to make the decision.

Four facts drive everything:

1. **Weights** take params x bytes/param: 8B params in bf16 = 16 GB.
2. **The KV cache** takes 2 (K and V) x layers x kv_heads x head_dim x bytes
   per token of context, per sequence. It is the memory that limits how many
   requests run at once. Grouped-query attention (fewer kv_heads) shrinks it.
3. **Decode is memory-bandwidth bound.** Every generated token reads all the
   weights (plus each sequence's KV cache) from GPU memory. One sequence:
   tokens/s ~ bandwidth / weight bytes. A batch of B sequences shares that
   one read of the weights, so throughput grows almost linearly with B until
   compute or KV memory runs out. **That's why batching is everything.**
4. **Prefill is compute bound.** Processing the prompt costs ~2 x params
   FLOPs per token, done in parallel: fast per token, but it's what sets
   time-to-first-token for long prompts.

Specs below are public datasheet numbers (dense bf16, no sparsity). Real
kernels reach maybe 60-80% of peak bandwidth and 30-50% of peak FLOPs
(model FLOPs utilisation, MFU), hence the efficiency factors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float  # billions of parameters
    layers: int
    kv_heads: int
    head_dim: int
    bytes_per_param: float = 2.0  # bf16; 1.0 for int8/fp8, ~0.55 for 4-bit
    bytes_per_kv: float = 2.0

    @property
    def weight_bytes(self) -> float:
        return self.params_b * 1e9 * self.bytes_per_param

    @property
    def kv_bytes_per_token(self) -> float:
        return 2 * self.layers * self.kv_heads * self.head_dim * self.bytes_per_kv


@dataclass(frozen=True)
class GPU:
    name: str
    memory_gb: float
    bandwidth_gbs: float  # HBM bandwidth, GB/s
    bf16_tflops: float  # dense
    price_per_hour: float  # rough cloud on-demand $, varies a lot by provider


# Typical open-weight shapes (grouped-query attention, 128-dim heads).
MODELS = {
    "8b": ModelSpec("8B dense", 8.0, layers=32, kv_heads=8, head_dim=128),
    "70b": ModelSpec("70B dense", 70.0, layers=80, kv_heads=8, head_dim=128),
}
GPUS = {
    "l4": GPU("L4 24GB", 24, 300, 121, 0.8),
    "a100": GPU("A100 80GB", 80, 2039, 312, 2.0),
    "h100": GPU("H100 80GB SXM", 80, 3350, 989, 3.5),
}


@dataclass
class ServingEstimate:
    fits: bool
    gpus: int  # tensor-parallel degree needed to hold the weights with room for KV
    kv_tokens: int  # total tokens of KV cache that fit
    max_concurrent: int  # sequences of `context` tokens that fit at once
    decode_tps_single: float  # tokens/s for one sequence
    decode_tps_batch: float  # aggregate tokens/s at max_concurrent
    prefill_s: float  # time to process a `prompt`-token prompt
    cost_per_m_output: float  # $ per 1M generated tokens at full batch


def estimate(
    model: ModelSpec,
    gpu: GPU,
    context: int = 4096,
    prompt: int = 2048,
    gpus: int | None = None,
    mem_util: float = 0.9,
    bw_eff: float = 0.7,
    mfu: float = 0.4,
) -> ServingEstimate:
    if gpus is None:  # smallest power of two that leaves at least 20% of memory for KV cache
        gpus = 1
        while model.weight_bytes > 0.8 * mem_util * gpus * gpu.memory_gb * 1e9 and gpus < 64:
            gpus *= 2
    usable = mem_util * gpus * gpu.memory_gb * 1e9
    kv_room = usable - model.weight_bytes
    if kv_room <= 0:
        return ServingEstimate(False, gpus, 0, 0, 0.0, 0.0, math.inf, math.inf)
    kv_tokens = int(kv_room / model.kv_bytes_per_token)
    max_conc = kv_tokens // context
    bw = gpus * gpu.bandwidth_gbs * 1e9 * bw_eff
    flops = gpus * gpu.bf16_tflops * 1e12 * mfu

    def step_time(batch: int) -> float:
        # One decode step: read the weights once + each sequence's KV (avg half the context),
        # or the compute for `batch` tokens, whichever is slower.
        mem = model.weight_bytes + batch * (context / 2) * model.kv_bytes_per_token
        compute = 2 * model.params_b * 1e9 * batch
        return max(mem / bw, compute / flops)

    single = 1 / step_time(1)
    batch_tps = max_conc / step_time(max_conc) if max_conc else 0.0
    prefill = 2 * model.params_b * 1e9 * prompt / flops
    cost = (gpus * gpu.price_per_hour) / (batch_tps * 3600) * 1e6 if batch_tps else math.inf
    return ServingEstimate(max_conc > 0, gpus, kv_tokens, max_conc, single, batch_tps, prefill, cost)


def throughput_curve(model: ModelSpec, gpu: GPU, batches: list[int], context: int = 4096, gpus: int = 1,
                     bw_eff: float = 0.7, mfu: float = 0.4) -> list[tuple[int, float, float]]:
    """(batch, aggregate tokens/s, per-sequence tokens/s): batching raises total throughput
    while each user's stream gets only a little slower, until compute becomes the limit."""
    bw = gpus * gpu.bandwidth_gbs * 1e9 * bw_eff
    flops = gpus * gpu.bf16_tflops * 1e12 * mfu
    out = []
    for b in batches:
        mem = model.weight_bytes + b * (context / 2) * model.kv_bytes_per_token
        t = max(mem / bw, 2 * model.params_b * 1e9 * b / flops)
        out.append((b, b / t, 1 / t))
    return out


def format_estimate(model: ModelSpec, gpu: GPU, e: ServingEstimate, context: int, prompt: int) -> str:
    if not e.fits:
        return f"{model.name} does not fit on {e.gpus}x {gpu.name} with room for any KV cache."
    return "\n".join([
        f"{model.name} on {e.gpus}x {gpu.name}",
        f"weights        {model.weight_bytes / 1e9:,.0f} GB; KV cache {model.kv_bytes_per_token / 1024:,.0f} KB per token",
        f"KV capacity    {e.kv_tokens:,} tokens = {e.max_concurrent} sequences of {context:,} tokens",
        f"decode         {e.decode_tps_single:,.0f} tok/s for one user; {e.decode_tps_batch:,.0f} tok/s total at full batch",
        f"prefill        {e.prefill_s * 1000:,.0f} ms for a {prompt:,}-token prompt",
        f"cost           ${e.cost_per_m_output:,.2f} per 1M output tokens at full utilisation",
    ])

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

Two architecture changes since 2024 alter the arithmetic, and both come up
in interviews:

5. **Mixture of experts (MoE).** Each token is routed to a few experts, so
   compute per token follows the ACTIVE parameters (37B of 671B for a
   DeepSeek-V3-shaped model) while memory must hold ALL of them. Decode reads
   only the experts the batch actually touches: for one sequence that's the
   active weights, but a large batch touches nearly every expert, so the
   bandwidth advantage of MoE shrinks as the batch grows (see moe_bytes_read).
6. **Multi-head latent attention (MLA).** Instead of caching K and V for every
   KV head, cache one compressed latent vector per layer (512 + 64 dims in
   DeepSeek-V3) and re-expand it inside attention. The KV cache per token
   shrinks by an order of magnitude versus a GQA model of similar size, which
   is what makes long contexts and big batches affordable.

And low precision: **FP8** weights halve memory and bandwidth versus bf16 AND
run on FP8 tensor cores at about twice the bf16 FLOPs (H100 and later).

Specs below are public datasheet numbers (dense, no sparsity). Real
kernels reach maybe 60-80% of peak bandwidth and 30-50% of peak FLOPs
(model FLOPs utilisation, MFU), hence the efficiency factors. Prices are
rough on-demand $/GPU-hour and move quickly; treat them as placeholders.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float  # billions of parameters (ALL of them: what must sit in memory)
    layers: int
    kv_heads: int
    head_dim: int
    bytes_per_param: float = 2.0  # bf16; 1.0 for int8/fp8, ~0.55 for 4-bit
    bytes_per_kv: float = 2.0
    active_params_b: float | None = None  # MoE: parameters used per token; None = dense
    kv_latent_dim: int | None = None  # MLA: cached latent (+ decoupled RoPE) dims per layer

    @property
    def weight_bytes(self) -> float:
        return self.params_b * 1e9 * self.bytes_per_param

    @property
    def active_b(self) -> float:
        return self.active_params_b if self.active_params_b is not None else self.params_b

    @property
    def kv_bytes_per_token(self) -> float:
        if self.kv_latent_dim is not None:  # MLA: one latent per layer, no separate K and V
            return self.layers * self.kv_latent_dim * self.bytes_per_kv
        return 2 * self.layers * self.kv_heads * self.head_dim * self.bytes_per_kv

    def moe_bytes_read(self, batch: int) -> float:
        """Weight bytes one decode step reads for `batch` sequences.

        Dense: all weights, once, whatever the batch. MoE: each token uses a fraction
        r = active/total of the weights; B tokens routed independently touch an expected
        1 - (1 - r)^B of them. (Real models have always-on shared layers and imbalanced
        routing; this approximation keeps the shape of the curve.)"""
        if self.active_params_b is None:
            return self.weight_bytes
        r = self.active_params_b / self.params_b
        return self.weight_bytes * (1 - (1 - r) ** max(1, batch))


@dataclass(frozen=True)
class GPU:
    name: str
    memory_gb: float
    bandwidth_gbs: float  # HBM bandwidth, GB/s
    bf16_tflops: float  # dense
    price_per_hour: float  # rough cloud on-demand $, varies a lot by provider
    fp8_tflops: float | None = None  # dense FP8 tensor cores; None = no FP8 support

    def tflops_for(self, model: ModelSpec) -> float:
        """FP8 weights run on FP8 tensor cores where the GPU has them."""
        if model.bytes_per_param <= 1.0 and self.fp8_tflops:
            return self.fp8_tflops
        return self.bf16_tflops


MODELS = {
    # Typical dense open-weight shapes (grouped-query attention, 128-dim heads).
    "8b": ModelSpec("8B dense", 8.0, layers=32, kv_heads=8, head_dim=128),
    "70b": ModelSpec("70B dense", 70.0, layers=80, kv_heads=8, head_dim=128),
    "70b-fp8": ModelSpec("70B dense FP8", 70.0, layers=80, kv_heads=8, head_dim=128, bytes_per_param=1.0, bytes_per_kv=1.0),
    # A small MoE: 30B total, 3B active per token, GQA with 4 KV heads.
    "moe-30b-a3b": ModelSpec("30B MoE (3B active)", 30.0, layers=48, kv_heads=4, head_dim=128, active_params_b=3.0),
    # DeepSeek-V3-shaped: 671B total, 37B active, MLA with a 512 latent + 64 RoPE dims, FP8 weights.
    "moe-671b-a37b": ModelSpec("671B MoE (37B active, MLA, FP8)", 671.0, layers=61, kv_heads=128, head_dim=128,
                               bytes_per_param=1.0, active_params_b=37.0, kv_latent_dim=576),
}
GPUS = {
    "l4": GPU("L4 24GB", 24, 300, 121, 0.8, fp8_tflops=242),
    "a100": GPU("A100 80GB", 80, 2039, 312, 2.0),
    "h100": GPU("H100 80GB SXM", 80, 3350, 989, 3.5, fp8_tflops=1979),
    "h200": GPU("H200 141GB", 141, 4800, 989, 4.0, fp8_tflops=1979),
    "b200": GPU("B200 180GB", 180, 8000, 2250, 6.0, fp8_tflops=4500),
    "mi300x": GPU("MI300X 192GB", 192, 5300, 1307, 3.5, fp8_tflops=2615),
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
    comm_us_per_layer: float = 0.0,
) -> ServingEstimate:
    """`comm_us_per_layer`: with gpus > 1, each layer of each decode step waits for collectives
    (two all-reduces for tensor parallelism, or the all-to-all dispatch/combine of expert
    parallelism), roughly 10-30 us each on NVLink. The default 0 gives the bandwidth/compute bound;
    pass ~20 to see why single-stream decode on a multi-GPU MoE is far below that bound."""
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
    flops = gpus * gpu.tflops_for(model) * 1e12 * mfu

    def step_time(batch: int) -> float:
        # One decode step: read the (touched) weights once + each sequence's KV (avg half the
        # context), or the compute for `batch` tokens (active params only), whichever is slower.
        mem = model.moe_bytes_read(batch) + batch * (context / 2) * model.kv_bytes_per_token
        compute = 2 * model.active_b * 1e9 * batch
        comm = 2 * model.layers * comm_us_per_layer * 1e-6 if gpus > 1 else 0.0
        return max(mem / bw, compute / flops) + comm

    single = 1 / step_time(1)
    batch_tps = max_conc / step_time(max_conc) if max_conc else 0.0
    prefill = 2 * model.active_b * 1e9 * prompt / flops
    cost = (gpus * gpu.price_per_hour) / (batch_tps * 3600) * 1e6 if batch_tps else math.inf
    return ServingEstimate(max_conc > 0, gpus, kv_tokens, max_conc, single, batch_tps, prefill, cost)


def throughput_curve(model: ModelSpec, gpu: GPU, batches: list[int], context: int = 4096, gpus: int = 1,
                     bw_eff: float = 0.7, mfu: float = 0.4) -> list[tuple[int, float, float]]:
    """(batch, aggregate tokens/s, per-sequence tokens/s): batching raises total throughput
    while each user's stream gets only a little slower, until compute becomes the limit."""
    bw = gpus * gpu.bandwidth_gbs * 1e9 * bw_eff
    flops = gpus * gpu.tflops_for(model) * 1e12 * mfu
    out = []
    for b in batches:
        mem = model.moe_bytes_read(b) + b * (context / 2) * model.kv_bytes_per_token
        t = max(mem / bw, 2 * model.active_b * 1e9 * b / flops)
        out.append((b, b / t, 1 / t))
    return out


def format_estimate(model: ModelSpec, gpu: GPU, e: ServingEstimate, context: int, prompt: int) -> str:
    if not e.fits:
        return f"{model.name} does not fit on {e.gpus}x {gpu.name} with room for any KV cache."
    return "\n".join([
        f"{model.name} on {e.gpus}x {gpu.name}",
        f"weights        {model.weight_bytes / 1e9:,.0f} GB"
        + (f" ({model.active_b:g}B of {model.params_b:g}B active per token)" if model.active_params_b else "")
        + f"; KV cache {model.kv_bytes_per_token / 1024:,.0f} KB per token",
        f"KV capacity    {e.kv_tokens:,} tokens = {e.max_concurrent} sequences of {context:,} tokens",
        f"decode         {e.decode_tps_single:,.0f} tok/s for one user; {e.decode_tps_batch:,.0f} tok/s total at full batch",
        f"prefill        {e.prefill_s * 1000:,.0f} ms for a {prompt:,}-token prompt",
        f"cost           ${e.cost_per_m_output:,.2f} per 1M output tokens at full utilisation",
    ])


def arithmetic_intensity_crossover(model: ModelSpec, gpu: GPU) -> float:
    """Batch size where decode stops being bandwidth bound and becomes compute bound (ignoring
    KV reads). For a dense model it's ~ FLOPs / (bandwidth x bytes_per_param / 2): a few hundred
    on an H100 in bf16. Below it, a bigger batch is nearly free throughput."""
    flops = gpu.tflops_for(model) * 1e12
    bw = gpu.bandwidth_gbs * 1e9
    # compute(B) = 2 * active * B ; memory = weight bytes read (dense: constant)
    return flops * model.weight_bytes / (bw * 2 * model.active_b * 1e9)

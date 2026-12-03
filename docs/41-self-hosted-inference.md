# Lesson 41: Self-hosted inference: GPUs, batching and the KV cache

**Code:** [`scaling/gpu_math.py`](../hermes_lite/scaling/gpu_math.py), [`scaling/inference_sim.py`](../hermes_lite/scaling/inference_sim.py) · **CLI:** `hermes-lite gpu`, `hermes-lite batching` · **Tests:** `tests/test_scaling.py`

At some volume, or for privacy or latency reasons, you run open-weight models yourself on an inference server:
vLLM, SGLang, TensorRT-LLM or TGI on datacenter GPUs, llama.cpp or Ollama on small hardware. All of them
expose an OpenAI-compatible endpoint, so pointing Hermes Lite at one is a configuration change:

```bash
HERMES_BASE_URL=http://gpu-box:8000/v1 HERMES_MODEL=my-8b-model uv run hermes-lite
```

Making the server work well is the hard part. That takes enough of a picture of what the GPU is doing to answer
three questions: *will the model fit*, *how many users can one GPU serve*, and *is it cheaper than the API*.
This lesson builds that picture from four facts, checks it with `gpu_math.py`'s calculator, and then uses
`inference_sim.py` to measure the two ideas that make modern servers fast: continuous batching and
PagedAttention.

## What you'll learn

- Memory: weights, the KV cache per token, and how the two decide concurrency. Worked through by hand.
- Why decode is memory-bandwidth bound, the roofline "ridge point", and why batching is the whole game.
- What context length does to throughput and cost (a 32× range in this lesson's numbers).
- Prefill vs decode: TTFT vs tokens per second.
- Static vs continuous batching, reserved vs paged KV memory, measured on a long-tailed workload, with
  the capacity arithmetic that explains every number.
- The other serving techniques worth knowing: chunked prefill, speculative decoding, prefix caching,
  quantization, disaggregation.
- The real API-vs-self-host comparison, including utilisation and redundancy.

## 1. Will it fit? Weights and the KV cache

```bash
uv run hermes-lite gpu --model 8b --gpu h100
```
```
8B dense on 1x H100 80GB SXM
weights        16 GB; KV cache 128 KB per token
KV capacity    427,246 tokens = 104 sequences of 4,096 tokens
decode         144 tok/s for one user; 5,553 tok/s total at full batch
prefill        83 ms for a 2,048-token prompt
cost           $0.18 per 1M output tokens at full utilisation
```

Every line is arithmetic you can do yourself.

**Weights** = parameters × bytes per parameter. 8B in bf16 (2 bytes) = 16 GB. In 8-bit (fp8/int8) it's
8 GB, and 4-bit is about 4.5 GB (the scales add a little).

**KV cache per token.** Lesson 13 built this cache: for every token in the context, every layer stores a key
and a value vector for each KV head.

```
2 (K and V) × layers × kv_heads × head_dim × bytes
= 2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KB per token       (8B model)
= 2 × 80 × 8 × 128 × 2 = 327,680 bytes = 320 KB per token       (70B model)
```

The `kv_heads = 8` is **grouped-query attention** (GQA): 32 query heads share 8 KV heads. With full multi-head
attention (32 KV heads) the cache would be 512 KB per token, 4× bigger, and a quarter as many users would fit.
GQA is one of the main reasons modern open models are cheap to serve.

**What fits.** `estimate()` uses 90% of GPU memory (the rest goes to activations, CUDA context and
fragmentation):

```
usable    = 0.9 × 80 GB          = 72 GB
KV room   = 72 − 16 (weights)    = 56 GB
KV tokens = 56e9 / 131,072        = 427,246 tokens
sequences = 427,246 / 4,096       = 104 sequences of 4k context at once
```

**KV capacity decides concurrency.** The weights are a fixed cost. Every extra user costs KV memory in
proportion to their context. One 128k-token conversation holds 128k × 128 KB = 16 GB of KV, as much as the
model's weights.

**Bigger models need several GPUs.** 70B in bf16 is 140 GB. The calculator picks the smallest power-of-two GPU
count whose memory leaves 20% for KV: 2 × H100 gives 0.8 × 0.9 × 160 = 115 GB, which is less than 140, so it
picks 4. Those 4 GPUs run with **tensor parallelism**: every layer's weight matrices are split across the GPUs,
each computes its slice, and they exchange partial results twice per layer over NVLink. The calculator treats
4 GPUs as one GPU with 4× the bandwidth and FLOPs. Real tensor parallelism loses some of that to
communication, more as the GPU count grows.

```
70B dense on 4x H100 80GB SXM
weights        140 GB; KV cache 320 KB per token
KV capacity    451,660 tokens = 110 sequences of 4,096 tokens
decode         67 tok/s for one user; 4,826 tok/s total at full batch
```

## 2. Decode is memory-bandwidth bound

To generate one token, the GPU runs the whole model once, so it has to read **every weight** from HBM (GPU
memory) once. Compare the two costs for one sequence on an H100:

```
memory:   16e9 bytes / (3,350 GB/s × 0.7 achievable)  = 6.8 ms     ← the limit
compute:  2 × 8e9 FLOPs / (989 TFLOPS × 0.4 MFU)       = 0.04 ms
```

Reading the weights takes 170× longer than the arithmetic. The compute units are idle more than 99% of the
time. Adding the sequence's own KV reads gives `step_time(1)` = 6.94 ms, or **144 tokens/s for one user**.
That's the ceiling for a single stream however many FLOPs the chip has. (The 0.7 and 0.4 are efficiency
factors: real kernels reach about 60-80% of peak bandwidth and 30-50% of peak FLOPs.)

**Batching** is the fix. One read of the weights can serve every sequence in the batch: B sequences produce B
tokens per step for barely more memory traffic. `throughput_curve` for the 8B model on one H100 at 4k context:

| Batch | Total tok/s | Per-user tok/s | |
|---|---|---|---|
| 1 | 144 | 144.1 | |
| 8 | 1,034 | 129.2 | 7× the throughput, each user 10% slower |
| 16 | 1,849 | 115.5 | |
| 32 | 3,052 | 95.4 | |
| 64 | 4,523 | 70.7 | |
| 104 | 5,553 | 53.4 | the KV memory limit at 4k context |
| 169 | 6,458 | 38.2 | beyond memory at 4k context: needs shorter contexts |
| 256 | 7,086 | 27.7 | |

The curve isn't linear forever, and the reason is the KV cache. Each sequence reads its own KV every step (on
average half its context: 2,048 × 128 KB = 268 MB). At batch 104 that's 27.9 GB of KV reads per step, *more
than the 16 GB of weights*. At large batch, decode is still memory bound, but now on the KV cache rather than
the weights. Every serving team turns the same dial: more batch means more total throughput and slower
individual streams.

**The ridge point.** When does compute finally become the limit? The GPU delivers
`395.6 TFLOPS / 2,345 GB/s ≈ 169 FLOPs per byte read`. A bf16 weight is 2 bytes and costs 2 FLOPs per token
(one multiply-add), so each token in the batch does 1 FLOP per weight byte. Ignoring KV, the batch must reach
about 169 before compute matters. In practice KV memory runs out first (104 at 4k context), which is why
memory is *the* resource in LLM serving.

## 3. Context length is a cost multiplier

The same 8B model on the same H100 at three context lengths:

| Context | Concurrent sequences | Total tok/s | $/1M output tokens |
|---|---|---|---|
| 1k | 417 | 22,232 | $0.04 |
| 4k | 104 | 5,553 | $0.18 |
| 32k | 13 | 694 | $1.40 |

Going from 1k to 32k context makes each token about 32× more expensive to serve. Fewer sequences fit, and each
reads more KV per step. API pricing hides this behind a per-token price, but on your own GPUs it's direct. For
agents, whose contexts grow with every tool result, this is the cost case for lesson 10's context compression:
a shorter context is more users per GPU.

## 4. Prefill: the compute-bound phase

The prompt is processed differently from the answer. All prompt tokens go through the model **in parallel**, as
one big matrix multiply, so the weights are read once for the whole prompt. Prefill is **compute bound**:

```
prefill = 2 × params × prompt_tokens / effective FLOPs
        = 2 × 8e9 × 2,048 / (989e12 × 0.4) = 83 ms
```

| Phase | Bound by | Sets | Scales with |
|---|---|---|---|
| prefill | compute (FLOPs) | time to first token (TTFT) | prompt length |
| decode | memory bandwidth | tokens/s per user (inter-token latency) | output length, batch, context |

So the symptoms point to different causes. **High TTFT with fine streaming speed** means prefill: long prompts,
or the request waiting in a queue, or prefills from other requests interrupting (section 7). **Slow streaming**
means decode: too big a batch, too long contexts, or a bandwidth-starved GPU. **Prefix caching** (vLLM's
automatic prefix caching, SGLang's RadixAttention) keeps the KV of shared prompt prefixes and skips recomputing
them. Agents resend the same long system prompt and tool definitions every turn, so this turns most of their
prefill into a lookup. It's the self-hosted equivalent of the provider prompt caching in lessons 13 and 26.

## 5. Static batching vs continuous batching, measured

`inference_sim.py` simulates a server with the same cost model: a decode step costs a fixed 20 ms (reading the
weights) plus 0.25 ms per sequence (its KV reads), and prefill costs 0.02 ms per prompt token. It replays 400
requests with Poisson arrivals and **long-tailed** lengths, like real traffic:

```
prompt tokens:  mean 484, median 302, p95 1,403, max 3,680
output tokens:  mean 173, median 114, p95 574, max 1,024 (the max_tokens cap)
```

```bash
uv run hermes-lite batching --rps 5
```
```
policy                  tok/s  TTFT p50  TTFT p95  lat p50  lat p95  batch  preempt
static                    235    109.0s    186.6s   112.0s   194.9s    5.1        0
continuous-reserved       652      0.1s      6.7s     4.2s    16.3s   16.3        0
continuous-paged          684      0.0s      0.1s     3.0s    14.4s   17.3        0
```

**Static batching** collects a batch, runs it until the *longest* answer finishes, then takes the next batch.
With long-tailed outputs, that is very wasteful. Take groups of 21 requests (about how many fit in memory, see
below): the average output is 173 tokens, but the average *longest* output in a group is 697. Every slot is
held for 697 steps and used for 173 on average, so **slot utilisation is 25%**. That matches the measured mean
batch of 5.1 (21 × 0.25 ≈ 5.2). Static capacity works out to about 240 tokens/s, well below the 866 tokens/s
this load offers (5 req/s × 173). The queue grows without limit, and the median request waits 109 s for its
first token.

**Continuous batching** (Orca, 2022) re-forms the batch at **every decode step**. A finished sequence leaves
right away and a waiting one takes its slot. No slot sits idle waiting for a straggler. On the same hardware it
handles the load: median TTFT 0.0-0.1 s instead of 109 s. Note that `tok/s` here is delivered tokens over the
run's length, so for the continuous policies it reflects the offered load, not the server's limit. Static's
235 *is* its limit. Every serious inference server batches continuously.

## 6. Reserved vs paged KV memory

`continuous-reserved` admits a request only if memory can hold **prompt + max_tokens**. The server can't know
how long the answer will be, so it reserves the worst case. On this workload that's 1,508 tokens per request on
average, while a sequence actually holds about 570 tokens midway through generation (prompt plus half its
output). **62% of reserved KV memory is never used.**

**PagedAttention** (vLLM, 2023) borrows virtual memory's idea: allocate the KV cache in fixed **16-token
blocks** as the sequence grows, from a shared pool, with a block table per sequence mapping logical positions
to physical blocks. Nothing is reserved for tokens that haven't been generated. The waste is at most one
partly filled block per sequence.

The capacity arithmetic explains the TTFT p95 difference in the run above (32,768 KV tokens):

```
reserved:  32,768 / 1,508 ≈ 21 sequences  →  21 / (20 + 0.25×21) ms ≈  830 tok/s capacity
paged:     32,768 /   570 ≈ 57 sequences  →  57 / (20 + 0.25×57) ms ≈ 1,660 tok/s capacity
offered:   5 req/s × 173 tokens          ≈  866 tok/s
```

Reserved runs right at its limit (830 against 866 offered), so queues form during bursts: TTFT p95 is 6.7 s.
Paged has twice the headroom: TTFT p95 is 0.1 s. At lower load, memory isn't the constraint and paging changes
nothing:

```
uv run hermes-lite batching --rps 2
continuous-reserved       297      0.0s      0.1s     2.6s    12.1s    6.5        0
continuous-paged          297      0.0s      0.1s     2.6s    12.1s    6.5        0
```

Under memory pressure (half the KV memory, 4× the load) the gap is large:

```
uv run hermes-lite batching --rps 20 --kv-tokens 16384 --requests 200
policy                  tok/s  TTFT p50  TTFT p95  lat p50  lat p95  batch  preempt
static                    156    108.7s    207.5s   114.0s   208.2s    3.3        0
continuous-reserved       375     36.0s     67.0s    40.9s    70.4s    8.5        0
continuous-paged          629     13.5s     26.7s    18.4s    33.5s   15.7       52
```

Nearly twice the batch and 1.7× the throughput from the same memory. Paging has a cost, though. Because it
doesn't reserve, sequences can outgrow the pool mid-generation. When the blocks run out, the simulator
**preempts** the newest sequence: frees its blocks and puts it at the front of the queue. When it's readmitted,
its prompt and generated tokens are prefilled again. That happened 52 times here. vLLM does the same
(recompute, or swap the KV to CPU memory). Every policy here is overloaded at this rate, which is why all the
latencies are long. Lesson 43 is about finding that limit before your users do.

## 7. Other techniques you should be able to name

| Technique | Problem it solves | Idea |
|---|---|---|
| **chunked prefill** | a 30k-token prompt's prefill stalls every other user's decode for seconds | split prefill into chunks (say 512 tokens) mixed into decode steps |
| **speculative decoding** | decode is memory bound, so compute is idle | a small draft model proposes k tokens; the big model verifies all k in one pass (one weight read); accepted tokens are free |
| **prefix caching** | agents resend the same long prefix | keep and share the KV blocks of common prefixes |
| **weight quantization** (fp8, int8, 4-bit AWQ/GPTQ) | weights dominate memory and bandwidth | half or quarter the bytes: more KV room *and* faster decode |
| **KV quantization** (fp8 KV) | KV dominates at large batch or long context | half the KV bytes, twice the sequences |
| **disaggregated prefill/decode** | compute-bound and memory-bound phases interfere on one GPU | separate GPU pools, KV transferred from prefill to decode |
| **multi-LoRA serving** | one GPU per fine-tuned variant wastes capacity | one base model, many small adapters swapped per request (lesson 25) |

Speculative decoding works *because* of section 2. Verifying k proposed tokens costs about the same as
generating one, since the weights are read once either way. When the draft model guesses well, you get several
tokens per weight read.

## 8. API or self-host?

The calculator's headline number, $0.18 per 1M output tokens for an 8B model on an H100, assumes **100%
utilisation**, so treat it as a best case. A worked example of what a real deployment pays:

```
1 H100 at $3.50/h × 720 h                         = $2,520 / month
capacity: 5,553 tok/s × 2.59M s/month             = 14.4 B tokens / month at 100%
your traffic: 1 B output tokens / month           → 7% utilisation
real cost: $2,520 / 1,000 M tokens                = $2.52 per 1M tokens          (14× the headline)
plus a second GPU for availability (no single point of failure) → $5.04 per 1M
```

That's before engineering time. The hidden costs the naive comparison misses:

- **Utilisation**: traffic is bursty and follows the day, and you size for the peak. 25-40% average
  utilisation is common for interactive traffic.
- **Redundancy**: one GPU is a single point of failure. Production means at least N+1 replicas.
- **Cold starts**: scaling up means loading weights. 140 GB for a 70B model takes minutes, so you can't scale
  as quickly as traffic changes, and you keep headroom running.
- **Operations**: on-call, driver and server upgrades, GPU supply, and an eval run (lesson 20) for every model
  or server change.
- **Quality**: the best API models may simply do your task better. Measure before deciding.
- **GPU choice matters**: in this table the A100 comes out *cheaper* per token than the H100 ($0.16 vs $0.18).
  The H100 is 1.6× faster on bandwidth but 1.75× the price. An L4 can't even hold the 8B model with room for a
  useful batch: 10 sequences, $1.98 per 1M tokens. On small GPUs, use quantized models.

Self-hosting wins at **high, steady volume** (batch jobs and evals keep GPUs busy around the clock), for
**privacy and data residency**, for **fine-tuned models** (lesson 25), and when you need **control over
latency**. The API wins for spiky, low or uncertain volume. Many teams do both: a self-hosted small model for
the bulk of easy traffic, and an API model for the hard cases, chosen by lesson 26's router.

## Common mistakes

- **Sizing on weights alone.** "It's 16 GB, it fits on a 24 GB card" gives you 10 concurrent users. The KV
  cache decides concurrency.
- **Quoting full-utilisation cost.** At realistic utilisation and with redundancy, cost per token is often
  10-30× the headline.
- **Ignoring context length.** Moving from 4k to 32k contexts makes each token about 8× more expensive on the
  same hardware.
- **Diagnosing latency without separating TTFT from inter-token latency.** They have different causes:
  prefill and queueing vs decode and batch size.
- **Static batching, or a naive server.** On long-tailed traffic that wastes about 75% of the slots.
- **Setting `max_tokens` far higher than needed.** With reserving schedulers it wastes memory directly. Even with
  paging, a runaway generation holds blocks for longer.
- **Forgetting tensor-parallel overhead.** 4 GPUs aren't quite 4× one GPU, and across nodes (no NVLink) it gets
  much worse.

## Key takeaways

- Memory = weights + KV cache. KV per token = 2 × layers × kv_heads × head_dim × bytes (128 KB for the 8B,
  320 KB for the 70B). Leftover memory ÷ KV per sequence = concurrency.
- Decode reads every weight per step, so it's memory-bandwidth bound: a single stream manages about 144 tok/s
  for an 8B model on an H100.
- Batching shares that read: 1 → 104 sequences gives 38× the throughput. At large batch, KV reads dominate.
- Prefill is compute bound and sets TTFT; decode is bandwidth bound and sets streaming speed.
- Continuous batching removes static batching's straggler waste (25% slot utilisation here). PagedAttention
  removes reservation waste (62% here) at the cost of occasional preemption.
- Self-hosting is cheaper only at high, steady utilisation. Compute cost at *your* utilisation, with redundancy.

## Interview questions

1. **How much GPU memory does a 70B model need to serve 4k-token contexts to 50 concurrent users?** Weights in
   bf16: 140 GB. KV: 50 × 4,096 × 320 KB ≈ 67 GB. Total about 207 GB plus overhead, so 3 H100s at the limit,
   or 4 with power-of-two tensor parallelism and headroom. With fp8 weights (70 GB) it fits on 2.
2. **Why is decode memory-bandwidth bound, and why does batching help so much?** Each step reads all the weights
   to produce one token per sequence. Arithmetic intensity is about 1 FLOP per weight byte, far below the GPU's
   ridge point of about 169. Batching makes one weight read produce B tokens, so throughput grows almost
   linearly until KV reads or compute catch up.
3. **Explain continuous batching and PagedAttention. What problem does each solve?** Continuous batching
   re-forms the batch every step, which fixes idle slots waiting for the longest sequence in a static batch.
   PagedAttention allocates KV in small blocks on demand, which fixes memory reserved for `max_tokens` that is
   never used. Its trade-off is preemption when memory runs out mid-generation.
4. **TTFT is high but tokens/s per user is fine. What do you look at?** Queueing (are requests waiting for
   admission? Is KV memory full?), prompt lengths, prefill interference (add chunked prefill), and prefix-cache
   hit rate for agents' repeated system prompts.
5. **When is self-hosting cheaper than an API? What hidden costs does the naive comparison miss?** At high,
   steady utilisation. Hidden costs: real utilisation (bursty traffic, peak sizing), redundancy replicas,
   cold-start headroom, operations and on-call, eval runs per change, and quality differences.
6. **Why does speculative decoding speed up generation without changing the output?** Decode is memory bound,
   so verifying k draft tokens in one forward pass costs about the same as generating one. Tokens are accepted
   only when they match what the large model would produce (with a rejection-sampling rule for sampled
   decoding), so the output distribution is unchanged.
7. **Your contexts grew from 4k to 32k after adding RAG. What happens to serving cost?** Concurrency falls from
   104 to 13 sequences per GPU, and throughput falls about 8× (5,553 → 694 tok/s), so cost per token rises
   about 8×. Fixes: retrieve less, compress context, use KV quantization or prefix caching.

## Exercises

1. Add a `--quant` option to `hermes-lite gpu` (8bit: `bytes_per_param = 1.0`; 4bit: about 0.55; optionally
   fp8 KV with `bytes_per_kv = 1.0`). What fits on an L4 now, and how many concurrent 4k sequences?
2. Add chunked prefill to the simulator (at most N prompt tokens per step, mixed into decode steps). Make prompts
   longer (`prompt_mean=4096`) and measure TTFT p95 and inter-token latency with and without it.
3. Add tensor-parallel communication overhead to `estimate()`: a per-layer all-reduce costing
   `2 × hidden × batch × bytes / NVLink bandwidth`. At what GPU count does adding GPUs stop helping?
4. Add speculative decoding to the simulator: a draft acceptance rate `a` and k proposed tokens give
   `(1 − a^(k+1)) / (1 − a)` expected tokens per step. Plot throughput against `a`.
5. If you have a GPU (or a free Colab/Kaggle one), run vLLM with a small model, point `hermes-lite loadtest` at
   it (lesson 43), and compare the measured tokens/s with `gpu_math`'s estimate. Which efficiency factor was off?

Next: [Lesson 42: Scaling the agent itself](42-scaling-agents.md)

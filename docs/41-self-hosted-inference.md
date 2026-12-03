# Lesson 41: Self-hosted inference: GPUs, batching and the KV cache

**Code:** [`scaling/gpu_math.py`](../hermes_lite/scaling/gpu_math.py), [`scaling/inference_sim.py`](../hermes_lite/scaling/inference_sim.py) · **CLI:** `hermes-lite gpu`, `hermes-lite batching` · **Tests:** `tests/test_scaling.py`

At some volume, or for privacy or latency, you run open-weight models yourself with an
inference server (vLLM, SGLang, TensorRT-LLM, TGI; llama.cpp and Ollama on small hardware).
Hermes Lite already talks to any OpenAI-compatible endpoint, so pointing it at vLLM is a config
change. The hard part is understanding what the GPU is doing well enough to size and tune it.

## Will it fit?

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

- **Weights** = parameters × bytes each. 8B in bf16 = 16 GB. Quantized to 8-bit: 8 GB; 4-bit: ~4.5 GB.
- **KV cache per token** = 2 (K and V) × layers × kv_heads × head_dim × bytes = 2 × 32 × 8 × 128 × 2
  = 128 KB. (Lesson 13 built this cache.) Grouped-query attention (8 KV heads shared by 32 query
  heads) makes it 4x smaller than full multi-head attention would.
- Whatever memory is left after the weights holds KV cache, and **KV capacity decides how many
  requests run at once**. Long contexts eat it: one 128k-token conversation takes 16 GB of KV.
- **70B in bf16 = 140 GB**: it needs several GPUs with **tensor parallelism** (each layer's
  matrices split across GPUs, which talk over fast NVLink). `--model 70b` picks 4x H100.

## Why batching is everything

Generating one token means reading **every weight** from GPU memory. An H100 reads ~3.35 TB/s,
so a 16 GB model manages at most ~200 tokens/s for a single sequence, however many FLOPs the chip
has. Decode is **memory-bandwidth bound**: the compute units mostly sit idle.

Batching fixes this. With 64 sequences in a batch, one read of the weights produces 64 tokens.
Aggregate throughput rises almost linearly while each user's stream slows only a little:

```
batch   total tok/s   per-user tok/s      (throughput_curve, 8B on H100)
   1          144          144
   8        1,034          129
  64        4,523           71
 256        7,086           28
```

Eventually the per-sequence KV reads and the compute catch up, and you trade per-user speed for
total throughput: that's the latency/throughput dial every serving team tunes. **Prefill** (the
prompt) is the opposite: all prompt tokens go through in parallel, so it's **compute bound**. It
sets time-to-first-token (TTFT) for long prompts. Prompt caching (prefix caching in vLLM) skips
recomputing shared prefixes, which matters a lot for agents (lesson 5).

## Continuous batching and PagedAttention, measured

`inference_sim.py` simulates a server with the same cost model and replays a workload with
long-tailed lengths (most answers are short, a few are very long):

```bash
uv run hermes-lite batching --rps 5
```
```
policy                  tok/s  TTFT p50  TTFT p95  lat p50  lat p95  batch  preempt
static                    235    109.0s    186.6s   112.0s   194.9s    5.1        0
continuous-reserved       652      0.1s      6.7s     4.2s    16.3s   16.3        0
continuous-paged          684      0.0s      0.1s     3.0s    14.4s   17.3        0
```

**Static batching** takes a batch and runs it until the *longest* answer finishes. Slots of
finished sequences sit idle, and arrivals wait for the whole batch. Throughput is 3x lower and
first tokens arrive minutes late.

**Continuous batching** (Orca, 2022) re-forms the batch at **every decode step**: finished
sequences leave, waiting ones join immediately. Same hardware, ~3x throughput, TTFT in
milliseconds.

**PagedAttention** (vLLM, 2023). With `continuous-reserved`, each sequence reserves KV memory for
prompt + max_tokens up front, because the server can't know how long the answer will be. Most of
that reservation is never used. Paging allocates KV in 16-token **blocks as the sequence grows**,
like virtual memory pages, so more sequences fit. Under memory pressure the difference is large:

```
uv run hermes-lite batching --rps 20 --kv-tokens 16384 --requests 200
policy                  tok/s  TTFT p50  TTFT p95  lat p50  lat p95  batch  preempt
static                    156    108.7s    207.5s   114.0s   208.2s    3.3        0
continuous-reserved       375     36.0s     67.0s    40.9s    70.4s    8.5        0
continuous-paged          629     13.5s     26.7s    18.4s    33.5s   15.7       52
```

Nearly twice the batch size and 1.7x the throughput from the same memory. The cost: when blocks
run out mid-generation, a sequence is **preempted** (its KV freed and recomputed later); 52 times
here. (This load is beyond capacity for all three, which is why latencies are long. Lesson 43 is
about finding that limit.)

Other techniques you should be able to name: **chunked prefill** (split long prompts so they
don't stall everyone's decode), **speculative decoding** (a small draft model proposes tokens, the
big one verifies several in one pass), **prefix caching**, **quantization** (fp8/int8/4-bit
weights; KV cache in fp8), and **disaggregated prefill/decode** (separate GPU pools for the
compute-bound and the memory-bound phase).

## API or self-host?

Full-utilisation cost for an 8B model on an H100 is ~$0.18 per 1M output tokens, far cheaper
than an API. But:

- **Utilisation is never 100%.** Traffic is bursty, so at 25% average utilisation the real cost is 4x.
- **Peak sizing**: you pay for GPUs for the peak, and scaling up takes minutes (cold starts:
  loading 140 GB of weights). APIs absorb bursts for you.
- **Operations**: on-call, upgrades, evals for every model change, GPU availability.
- **Quality**: the best API models may simply be better for your task. Measure with evals (lesson 20).

Self-hosting wins at **high, steady volume**, for **privacy/data residency**, for **fine-tuned
models** (lesson 25; LoRA adapters can be served many-per-GPU), and for latency control. The API
wins for spiky, low or uncertain volume. Many teams do both: a self-hosted small model for the
bulk of traffic, an API model for the hard cases (routing, lesson 26).

## Interview questions

1. How much GPU memory does a 70B model need to serve 4k-token contexts to 50 concurrent users?
2. Why is decode memory-bandwidth bound, and why does batching help so much?
3. Explain continuous batching and PagedAttention. What problem does each solve?
4. TTFT is high but tokens/s per user is fine. What do you look at?
5. When is self-hosting cheaper than an API? What hidden costs does the naive comparison miss?

## Exercises

1. Add a `--quant 4bit` option to `hermes-lite gpu` (bytes_per_param ≈ 0.55). What fits on an L4?
2. Add chunked prefill to the simulator (at most N prompt tokens per step) and measure TTFT p95.
3. If you have a GPU (or a free Colab/Kaggle one), run vLLM with a small model, point
   `hermes-lite loadtest` at it (lesson 43) and compare measured tokens/s with `gpu_math`'s estimate.

Next: [Lesson 42: Scaling the agent itself](42-scaling-agents.md)

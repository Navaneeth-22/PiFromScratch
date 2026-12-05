# Capstone 2: A GPT-2 inference engine from scratch

> **After Part 2** · **Time:** 1-2 weeks part-time · **Builds on lesson** 13 (BPE, attention, KV
> cache, sampling, cost math) · **Rules:** [capstones README](README.md)

## Why this project

"Explain attention" and "why is the first token slow?" come up in almost every AI engineering
interview, and most candidates answer from blog posts. You'll answer from having built it: load
OpenAI's real GPT-2 weights into **your own** implementation, prove it's correct by matching
Hugging Face's logits, then make it fast with a KV cache, batching and one advanced technique,
measuring every step.

Lots of people train a tiny GPT on Shakespeare, so that won't stand out. A from-scratch engine
that **matches a reference implementation** and has **measured speedups** is much rarer, and it's
exactly the knowledge that inference-serving teams hire for.

## What you're building

A small Python package and command-line tool:

```bash
tinyinfer generate "The meaning of life is" --max-tokens 50 --temperature 0.8 --top-p 0.95 --seed 1
tinyinfer generate --batch prompts.txt --kv-cache
tinyinfer perplexity data/wikitext2_sample.txt
tinyinfer bench --seq-lens 64,128,256,512 --batch-sizes 1,4,16
```

The target is GPT-2 small (124M parameters), which runs on a laptop CPU. GPT-2 medium is an
optional stretch.

## Rules for this capstone

- **Allowed:** PyTorch *tensor operations* (or NumPy, or JAX): `matmul`, `softmax`, `exp` and so
  on. `safetensors` to read the weight file. `matplotlib` for plots.
- **Not allowed in your engine:** `torch.nn.Transformer`, `nn.MultiheadAttention`,
  `F.scaled_dot_product_attention` (you can compare against it later), Hugging Face modelling
  code, or `tiktoken` for encoding. Write attention, layer norm, GELU and the tokenizer yourself.
- **Allowed in tests only:** `transformers` and `tiktoken`, as oracles to check you against.

## Milestones

### M1: The tokenizer
Byte-level BPE using GPT-2's own `vocab.json` and `merges.txt`: the pre-tokenization regex, the
byte-to-unicode mapping, merges by rank, and decoding. Also implement BPE *training* on a small
corpus as a separate module, so you understand where the merges come from.

**Done when**
- [ ] Your encoder matches `tiktoken`'s `gpt2` encoding exactly on at least 10,000 strings,
      including unicode, emoji, code, long runs of whitespace and empty strings.
- [ ] `decode(encode(s)) == s` for every test string.
- [ ] Encoding is cached so it isn't painfully slow, and you know how fast it is (tokens/s).

### M2: The forward pass
Embeddings (token and position), N transformer blocks (layer norm, causal multi-head
self-attention, residuals, MLP with GELU), the final layer norm, and the LM head tied to the
token embedding. Load the weights from the official safetensors file.

**Done when**
- [ ] Logits match Hugging Face's `GPT2LMHeadModel` to a max absolute difference below `1e-3`
      (fp32) on 20 varied prompts, with the same argmax at every position.
- [ ] A test compares the activations block by block, so a future regression points to a layer.
- [ ] You can explain every shape in the forward pass without looking.

### M3: Generation and sampling
Greedy, temperature, top-k, top-p, repetition penalty, stop sequences, a seed for reproducible
output, and streaming tokens as they're produced.

**Done when**
- [ ] Greedy output matches Hugging Face's greedy `generate` for 50 tokens on 10 prompts.
- [ ] Unit tests check each sampler's maths on hand-built distributions (for example, top-p 0.9 on
      a known distribution keeps exactly the expected tokens).
- [ ] The same seed gives the same output.

### M4: The KV cache
Cache keys and values per layer so each decoding step processes only the new token.

**Done when**
- [ ] Greedy output with the cache is identical to output without it.
- [ ] You've benchmarked tokens/s and time per token against sequence length, with and without the
      cache, and plotted it. You can explain the shape of both curves.
- [ ] You measure time to first token (prefill) separately from decode speed, and can explain why
      they scale differently.
- [ ] You can compute the cache's memory per token for GPT-2 small, and your measurement agrees.

### M5: Batched generation
Generate for several prompts of different lengths at once, with padding and attention masks
(left padding, with position ids that account for it).

**Done when**
- [ ] Each sequence's output in a batch is identical to generating it alone (greedy).
- [ ] You've plotted throughput (tokens/s across the batch) and per-request latency against batch
      size, and can explain the trade-off.

### M6: One advanced technique (pick one)
- **Speculative decoding** with `distilgpt2` (same tokenizer) as the draft model: measure the
  acceptance rate and speedup across draft lengths, and prove greedy output is unchanged. If you
  implement the sampling version, test that the output distribution is preserved.
- **Int8 weight quantization** (per-channel, absmax or similar): measure memory, speed and the
  perplexity change.
- **A paged KV cache** with fixed-size blocks and a block table, as vLLM does: show memory waste
  with and without paging for a batch of mixed-length requests.

**Done when**
- [ ] The technique is correct (an equivalence or distribution test), measured against the M5
      baseline, and the write-up explains when it helps and when it doesn't.

## The measurement

| Check | Your result | Reference |
|---|---|---|
| Tokenizer agreement with `tiktoken` (10k strings) | | 100% |
| Max abs logit difference vs Hugging Face | | < 1e-3 |
| Perplexity on a WikiText-2 sample (same text, same context length) | | Hugging Face's number on the same sample |
| Decode tokens/s at 512 tokens, cache off vs on | | |
| Throughput at batch 1 vs 16 | | |
| Your M6 technique: speedup / memory / quality change | | |

Report the hardware, PyTorch version and thread count with every timing, and run each timing
several times, reporting the median and spread. Plots go in the README.

## Stretch goals (one is needed for Portfolio-ready)
- Do a second M6 technique.
- GPT-2 medium (355M), or another open architecture (for example Llama-style: RMSNorm, RoPE,
  SwiGLU, grouped-query attention) with a reference check like M2.
- An OpenAI-compatible HTTP endpoint with streaming in front of your engine, so other tools can
  use it.
- Continuous batching: new requests join a running batch between decode steps. Measure the gain
  over static batching under a stream of requests.

## Where people get stuck
- GPT-2's weights come from a `Conv1D` layer, not a `Linear`. What does that mean for their shape?
- Where exactly does the causal mask go, and what value do masked positions get before softmax?
- GPT-2 uses a particular GELU approximation. Which one, and does it matter at `1e-3`?
- With left padding, what position id does the first real token get?
- Your timings vary by 30% between runs. What's varying, and how do you control it?

## Questions the review (and interviews) will ask
1. Draw one transformer block and give the shape of every tensor for batch 2, sequence 10.
2. Why is time to first token different from time per output token? Which one is memory-bound?
3. How much memory does the KV cache need for a 4k-token context in GPT-2 small? In a 70B model?
4. Why does top-p adapt better than top-k?
5. In speculative decoding, why is the output identical to what the big model would produce alone?
6. Your logits differ from the reference by 3e-4. Where does that difference come from?
7. Why does BPE work on bytes rather than characters?

## Resume bullet (fill in your numbers)
> Implemented **GPT-2 inference from scratch** in PyTorch tensor ops: byte-level BPE matching
> `tiktoken` exactly on 10k strings, logits within **X** of Hugging Face, a KV cache (**N×** faster
> decode at 512 tokens), batched generation, and speculative decoding (**M×** speedup at **P%**
> acceptance).

## Getting started
1. Download the GPT-2 small files (weights, `vocab.json`, `merges.txt`) and print every tensor
   name and shape in the safetensors file. Write down what each one is.
2. Do M1 first; it's self-contained and the tests are easy to write.
3. For M2, write the per-block comparison test *before* the model, so you know where you diverge.

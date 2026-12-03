# Lesson 13: LLM internals for engineers

**Code:** [`internals/bpe.py`](../hermes_lite/internals/bpe.py) · [`internals/attention.py`](../hermes_lite/internals/attention.py) · [`internals/sampling.py`](../hermes_lite/internals/sampling.py) · [`internals/costs.py`](../hermes_lite/internals/costs.py) · **Tests:** `tests/test_internals.py`

```bash
uv run python -m hermes_lite.internals.bpe        # train a tokenizer, see how text gets chopped
uv run python -m hermes_lite.internals.attention  # prove the KV cache gives identical output with ~20x less work
uv run python -m hermes_lite.internals.sampling   # temperature / top-p on a toy distribution
uv run python -m hermes_lite.internals.costs      # why agent loops cost O(n²) and caching fixes it
```

AI engineers don't train foundation models, but every interview checks that you know what's
inside the box, because it explains cost, latency and failure modes. This lesson covers the
parts that matter for building on top of LLMs.

## 1. The forward pass in one picture

```
"The cat sat"                                   next-token probabilities
     │ tokenizer                                         ▲
     ▼                                                   │ softmax(logits / T)
[464, 3797, 3332]  ─► embeddings ─► N × [ attention ─► MLP ] ─► final layer ─► logits (one per vocab token)
                      (+ position info,                       (vocab ~100k-200k)
                       e.g. RoPE)
```

A decoder-only transformer (GPT, Llama, Qwen, Claude, Gemini) does one thing: given tokens
1..n, output a probability for token n+1. Generation repeats this, appending each sampled token.
Everything else (chat, tools, JSON) is that loop plus training plus formatting conventions.

**Chat templates.** `messages=[{role, content}]` is turned into one token stream with special
tokens, e.g. `<|im_start|>user\n...<|im_end|>`. Tool definitions are injected as text in the
template, and tool calls are text the model was fine-tuned to emit in a parseable format. That's
why tool calling quality varies so much between models: it's learned behaviour, not an API feature.

## 2. Tokenization (`bpe.py`)

Byte-level BPE: start with 256 byte tokens, repeatedly merge the most frequent adjacent pair.
Our 80-line implementation trains, encodes and decodes losslessly.

What to remember:
- **~4 characters per token for English prose**, fewer for code, non-English text, numbers and
  rare words. Budget and price everything in tokens.
- **Failure modes come from tokenization**: letter counting ("strawberry" is 2-3 tokens, not 10
  letters), digit arithmetic, trailing whitespace changing the next token. In the demo the emoji
  becomes 4 byte-tokens, and decoded one by one they each become U+FFFD, the Unicode replacement character: a single token can be *part of* a
  character, which is why streaming decoders must buffer incomplete UTF-8.
- **Tokenizers differ between models**, so count with the target model's tokenizer (or the
  provider's count endpoint), not with a generic one.

## 3. Attention and the KV cache (`attention.py`)

`softmax(QKᵀ/√d + causal_mask) · V`. Each position builds a query, compares it with every
earlier position's key, and takes a weighted average of their values. The √d keeps the dot
products from growing with dimension, which would saturate the softmax. The causal mask stops
tokens from seeing the future. Multi-head attention runs h of these in parallel subspaces.

**Cost:** attention over n tokens is O(n²) in compute. That's the root reason context windows
are finite and long prompts are slow.

**KV cache:** when generating token n+1, the keys and values of tokens 1..n haven't changed.
Cache them, and each new step only computes Q/K/V for one token. Our demo checks the outputs are
*identical* with and without the cache, at ~20x less attention work for 32 tokens.

This explains production behaviour you'll be asked about:

| Phase | What happens | Bound by | You see it as |
|---|---|---|---|
| **Prefill** | process the whole prompt at once, fill the KV cache | compute (parallel) | **time to first token (TTFT)** grows with prompt length |
| **Decode** | one token per step, reading the whole KV cache | memory bandwidth | steady **tokens/second** while streaming |

- **KV cache memory** = 2 × layers × kv_heads × d_head × tokens × bytes. Llama-3-8B at 8k tokens
  is ~1 GiB *per concurrent sequence* (`kv_cache_bytes`). Long context limits server concurrency,
  which is why it costs more.
- **Grouped-query attention (GQA)** shares K/V across groups of query heads (Llama 3: 32 query
  heads, 8 KV heads), cutting cache memory 4x. **Multi-query attention (MQA)** goes to 1 KV head.
- **Prompt caching** (provider side) keeps the KV cache of a prompt *prefix* between requests.
  Same prefix → skip its prefill → lower TTFT and ~10x cheaper input. That's why lesson 5 freezes
  the system prompt and lesson 9 forks with identical prefixes.
- **Paged attention (vLLM)** stores the cache in pages like virtual memory, so many sequences
  share GPU memory without fragmentation. **Continuous batching** adds and removes sequences from
  a running batch every step. Together they're why self-hosted throughput is mostly a memory problem.

## 4. Decoding (`sampling.py`)

The model gives logits. You choose how to turn them into a token:

- **temperature** T: `softmax(logits / T)`. T→0 is greedy, T>1 more random.
- **top-k**: keep the k best. **top-p (nucleus)**: keep the smallest set covering probability p.
  It adapts: confident distributions keep 1-2 tokens, uncertain ones keep many.
- **logprobs**: many APIs return token log-probabilities, a cheap confidence signal (for
  classification, ask for one token and read its probability instead of asking the model
  "how confident are you?").
- **Determinism**: temperature 0 through an API is *not* guaranteed deterministic. Batched
  floating-point arithmetic can flip near-ties. For reproducibility, cache outputs and pin model
  versions.
- **Constrained decoding**: structured-output modes mask out tokens that would break a JSON
  schema at each step. That's how "guaranteed valid JSON" works (lesson 14).

## 5. Context windows in practice

- A 128k-token window doesn't mean 128k tokens of equal attention. Models recall information at
  the **start and end** of long contexts better than the middle ("lost in the middle"). Put
  instructions at the top, the question at the end, and retrieve (lesson 18) instead of stuffing.
- Output is limited separately (`max_tokens`), usually far below the context window.
- Effective context ≠ advertised context. Measure with your own needle-in-a-haystack tests.

## 6. Making models cheaper to run

| Technique | Idea | Trade-off |
|---|---|---|
| **Quantization** (int8, int4: GPTQ, AWQ, GGUF) | store weights in fewer bits | ~4x less memory at 4-bit, small quality loss |
| **Distillation** | train a small model on a big model's outputs | needs data + training; great for narrow tasks |
| **Mixture of Experts** | route each token to 2 of N expert MLPs | big total params, small *active* params per token |
| **Speculative decoding** | small model drafts k tokens, big model verifies them in one pass | faster decode, identical output distribution |

## 7. Cost and latency math (`costs.py`)

```
cost    = (uncached_in × p_in + cached_in × p_cache + out × p_out) / 1e6
latency ≈ overhead + input / prefill_speed + output / decode_speed
```

Output tokens usually cost 3-5x input and dominate latency: 500 output tokens at 80 tok/s is
over 6 seconds, regardless of input size.

**Agents are quadratic.** Each step re-sends everything so far. With 800 tokens added per step, a
50-step run sends ~1.3M input tokens. The demo shows caching cutting cost 6.5x at 50 steps.
Mitigations: prompt caching, compression (lesson 10), subagents (lesson 11), smaller tool outputs.

## Interview questions this lesson answers

1. Why does the first token take longer than the rest? *(prefill vs decode)*
2. What is the KV cache, and what does it cost? *(memory per sequence; GQA)*
3. How does prompt caching work, and how do you design prompts to benefit from it?
4. Explain temperature, top-k and top-p. When would you use temperature 0?
5. Why can't an LLM count the r's in "strawberry"?
6. Estimate the monthly cost of a support bot: 50k conversations, 6 turns, 2k-token context.
7. Your agent's costs grow faster than its number of steps. Why, and how do you fix it?
8. What's the difference between quantization and distillation?

## Exercises

1. Train the BPE on a Python file instead of prose. Which merges come first?
2. Add a `generate()` loop to `attention.py` with a random "language model head" and sample with
   `sampling.sample`. You've built a (useless) LLM decoding loop.
3. Use `agent_run_cost` to find the step count where an uncached run costs 10x a cached one.

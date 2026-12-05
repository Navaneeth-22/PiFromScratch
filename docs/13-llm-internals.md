# Lesson 13: LLM internals for engineers

**Code:** [`internals/bpe.py`](../hermes_lite/internals/bpe.py) · [`internals/attention.py`](../hermes_lite/internals/attention.py) · [`internals/sampling.py`](../hermes_lite/internals/sampling.py) · [`internals/costs.py`](../hermes_lite/internals/costs.py) · **Tests:** `tests/test_internals.py`

```bash
uv run python -m hermes_lite.internals.bpe        # train a tokenizer, see how text gets chopped
uv run python -m hermes_lite.internals.attention  # prove the KV cache gives identical output with ~20x less work
uv run python -m hermes_lite.internals.sampling   # temperature / top-p on a toy distribution
uv run python -m hermes_lite.internals.costs      # why agent loops cost O(n²) and caching fixes it
```

AI engineers don't train foundation models, but every interview checks that you know what's
inside the box, because it explains cost, latency and failure modes. Why is the first token slow?
Why does long context cost more? Why can't the model count letters? Why does temperature 0 still
vary? This lesson answers those questions by building the relevant pieces in small, runnable
numpy and Python files, then turns them into the back-of-the-envelope math you'll use in system
design.

## What you'll learn

- The forward pass of a decoder-only transformer, and how chat and tool calls are layered on it.
- How byte-level BPE tokenization works, by training one, and the failure modes it causes.
- Attention and the KV cache, with a proof that caching changes cost but not output.
- Prefill vs decode, and how they map to time-to-first-token and tokens per second.
- KV cache memory math, GQA, paged attention and prompt caching.
- Temperature, top-k, top-p, logprobs, and why "deterministic" isn't.
- Cost and latency estimation, and why agent loops are quadratic.

## 1. The forward pass in one picture

```
"The cat sat"                                   next-token probabilities
     │ tokenizer                                         ▲
     ▼                                                   │ softmax(logits / T)
[464, 3797, 3332]  ─► embeddings ─► N × [ attention ─► MLP ] ─► final layer ─► logits (one per vocab token)
                      (+ position info,                       (vocab ~100k-200k)
                       e.g. RoPE)
```

A decoder-only transformer (GPT, Llama, Qwen, Claude, Gemini) does one thing: given tokens 1..n,
output a probability for token n+1. Step by step:

1. **Tokenize**: text becomes integer ids (section 2).
2. **Embed**: each id indexes a row of a learned matrix, giving a vector of a few thousand numbers.
   Position information is added (modern models rotate the vectors by a position-dependent angle:
   RoPE), because attention on its own doesn't know word order.
3. **N layers** (32 in Llama-3-8B, ~80-120 in the largest models), each with:
   - **attention**: every position gathers information from earlier positions (section 3);
   - **MLP**: a per-position feed-forward network, where much of the model's factual knowledge
     lives. Most of the parameters are here.
4. **Logits**: the final vector is multiplied by a matrix with one row per vocabulary entry, giving
   one score per possible next token.
5. **Decode**: turn the scores into one chosen token (section 4), append it, repeat.

Generation is that loop: one forward pass per output token. Everything else (chat, tools, JSON) is
that loop plus training plus formatting conventions.

**Chat templates.** `messages=[{role, content}]` is turned into one token stream with special
tokens, e.g. `<|im_start|>user\n...<|im_end|>`. Tool definitions are injected as text in the
template, and tool calls are text the model was fine-tuned to emit in a parseable format, which
the server parses back into `tool_calls`. That's why tool calling quality varies so much between
models: it's learned behaviour, not an API feature. It's also why "system" has no enforced
priority (lesson 22): it's just tokens the model was trained to weight heavily.

## 2. Tokenization (`bpe.py`)

Models don't see characters or words; they see integer tokens from a fixed vocabulary, produced by
a tokenizer trained *before* the model. Most modern LLMs use **byte-level Byte Pair Encoding**:

1. Start with 256 tokens, one per byte. Any text (emoji, Chinese, binary) can be encoded, so
   nothing is ever "unknown".
2. Count adjacent token pairs in the training text and merge the most frequent pair into a new
   token. Repeat until the vocabulary reaches its target size (100k-200k for current models).
3. To encode new text, apply the learned merges in the order they were learned.

The training loop is short:

```python
chunk_counts = Counter(PRETOKENIZE.findall(text))        # unique "words" with frequencies
chunks = [list(c.encode("utf-8")) for c in chunk_counts]  # each as a list of byte ids
for new_id in range(256, vocab_size):
    pairs = _count_pairs(chunks, weights)                 # frequency of every adjacent pair
    best = max(pairs, key=lambda p: pairs[p])
    if pairs[best] < 2:
        break                                             # nothing repeats any more
    chunks = [_merge(ids, best, new_id) for ids in chunks]
    self.merges[best] = new_id
    self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
```

Two details worth noticing:

- **Pre-tokenization.** Text is first split by a regex (a simplified GPT-2 pattern) into chunks
  like `" agent"`, `"'s"`, `" 123"`, so merges never cross word boundaries. Note the leading space
  is *part of the word*: `" the"` and `"the"` are different tokens.
- **Counting unique chunks with weights** instead of scanning the raw text makes training fast:
  "the" appearing 10,000 times is counted once with weight 10,000.

Encoding applies the earliest-learned merge available at each step (`min` over merge ranks), which
reproduces the training order and makes encoding deterministic.

Run the demo. It trains a 300-token vocabulary on a few repeated sentences about agents, then
encodes four samples:

```
'the agent runs the tests'   ->  6 tokens ['t', 'he', ' agent', ' runs', ' the', ' tests']
'strawberry'                 -> 10 tokens ['s', 't', 'r', 'a', 'w', 'b', 'e', 'r', 'r', 'y']
'12345678'                   ->  8 tokens ['1', '2', '3', '4', '5', '6', '7', '8']
'naïve 🚀'                    -> 11 tokens ['n', 'a', '�', '�', 'v', 'e', ' ', '�', '�', '�', '�']
```

Read it closely; every line teaches something:

- Words common in the training text (`" agent"`, `" tests"`) become single tokens. Rare ones
  (`strawberry`, never seen) fall back to bytes. Real tokenizers are trained on trillions of tokens,
  so they cover far more, but the principle holds: **common text is cheap, unusual text is
  expensive.**
- `"the"` at the start of the sample (no leading space) splits as `t` + `he`, while `" the"` is one
  token. Leading whitespace changes tokenization, which is why a trailing space at the end of a
  prompt can noticeably change what the model writes next.
- `ï` is two bytes in UTF-8 and the rocket emoji is four, so they become 2 and 4 byte-tokens. Decoded
  one by one, each is an incomplete UTF-8 sequence and shows as U+FFFD (`�`). **A single token can
  be part of a character**, which is why streaming decoders must buffer incomplete UTF-8 before
  printing.

What to remember:

- **~4 characters per token for English prose**; fewer for code, non-English text, numbers and
  rare words. Budget and price everything in tokens.
- **Failure modes come from tokenization.** "How many r's in strawberry?" asks about letters the
  model never sees individually (a real tokenizer makes it 2-3 tokens). Long-number arithmetic is
  hard because numbers are chopped into arbitrary chunks. Code indentation and unusual whitespace
  cost more tokens than you'd expect.
- **Tokenizers differ between models**, so count with the target model's tokenizer (or the
  provider's count endpoint), not a generic one. The same text can differ by 20-30% between
  tokenizers, and non-English text by much more.

## 3. Attention and the KV cache (`attention.py`)

### Attention

```python
def attention(q, k, v, causal=True):
    d = q.shape[-1]
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(d)      # (..., n_q, n_k)
    if causal:
        scores = scores + causal_mask(q.shape[-2], k.shape[-2])
    weights = softmax(scores)
    return weights @ v, weights
```

`softmax(QKᵀ/√d + causal_mask) · V`. For each position the layer computes three vectors:

- **Q (query)**: "what am I looking for?"
- **K (key)**: "what do I contain?"
- **V (value)**: "what do I pass on if someone attends to me?"

Each position's query is compared (dot product) with every earlier position's key; softmax turns
the scores into weights summing to 1; the output is the weighted average of the values. In "The
cat sat because it was tired", the position for "it" can put most of its weight on "cat".

- **√d scaling** keeps dot products from growing with the vector dimension; without it, softmax
  saturates (one weight ≈ 1, the rest ≈ 0) and training stalls.
- **The causal mask** adds −∞ to scores for future positions, so after softmax their weight is
  exactly 0. A token can only use the past, which is what makes left-to-right generation possible.
- **Multi-head attention** (`MultiHeadAttention`) splits the vectors into h smaller "heads" that
  attend independently (one may track syntax, another coreference) and concatenates the results.

**Cost:** n tokens each attending to up to n tokens means O(n²) score computations per layer. That
is the root reason context windows are finite and long prompts are slow.

### The KV cache

When generating token n+1, the keys and values of tokens 1..n haven't changed: they depend only on
those tokens and the ones before them. Recomputing them every step is pure waste. So the model
**caches K and V**, and each new step computes Q, K, V for just the one new token:

```python
def __call__(self, x, cache=None):
    q, k, v = self._split(x @ self.wq), self._split(x @ self.wk), self._split(x @ self.wv)
    if cache is not None:
        if "k" in cache:
            k = np.concatenate([cache["k"], k], axis=1)   # old keys + the new one
            v = np.concatenate([cache["v"], v], axis=1)
        cache["k"], cache["v"] = k, v
    ...
```

The demo decodes 32 tokens twice, once recomputing everything each step and once with the cache,
and asserts the outputs are identical:

<!-- result: attention | measured -->
```
identical outputs: True; attention-score work without cache 732,160 vs with cache 33,792 (21.7x less)
Llama-3-8B-style KV cache at 8k tokens: 1.00 GiB per sequence
```
<!-- /result -->

The cache is an optimisation that changes cost, not results. The saving grows with sequence
length: the uncached work is O(n³) summed over n steps (O(n²) per step), the cached work O(n²) in
total (O(n) per step).

### Prefill and decode

The cache splits generation into two phases with very different performance:

| Phase | What happens | Bound by | You see it as |
|---|---|---|---|
| **Prefill** | process the whole prompt at once, fill the KV cache | compute (parallel, all positions at once) | **time to first token (TTFT)** grows with prompt length |
| **Decode** | one token per step, reading the whole KV cache and all weights | memory bandwidth | steady **tokens/second** while streaming |

Prefill is fast per token (thousands of tokens per second) because the GPU processes all prompt
positions in parallel. Decode is slow per token (tens to a few hundred per second) because each
step does a little arithmetic but must read every model weight and the whole cache from memory.
That's why a 50k-token prompt delays the first token by seconds, while the answer then streams at
the same rate as for a short prompt.

### KV cache memory

```python
def kv_cache_bytes(n_layers, n_kv_heads, d_head, seq_len, bytes_per_value=2):
    return 2 * n_layers * n_kv_heads * d_head * seq_len * bytes_per_value
```

The 2 is for K and V. Worked example, Llama-3-8B (32 layers, 8 KV heads, d_head 128, fp16 = 2
bytes) at 8,192 tokens:

```
2 × 32 × 8 × 128 × 8,192 × 2 bytes = 1,073,741,824 bytes = 1 GiB per concurrent sequence
```

A GPU with 80 GB, after ~16 GB of weights, can hold roughly 60 such sequences at once. At 32k
tokens each, only ~15. **Long context limits server concurrency, which is why it costs more.** The
architectural responses:

- **Grouped-query attention (GQA)** shares K/V across groups of query heads (Llama 3: 32 query
  heads, 8 KV heads), cutting cache memory 4×. **Multi-query attention (MQA)** goes to 1 KV head.
- **Paged attention (vLLM)** stores the cache in fixed-size pages like virtual memory, so many
  sequences share GPU memory without fragmentation. **Continuous batching** adds and removes
  sequences from a running batch every step. Together they're why self-hosted throughput is mostly
  a memory problem (lesson 41).
- **Prompt caching** (provider side) keeps the KV cache of a prompt *prefix* between requests.
  Same prefix → skip its prefill → lower TTFT and much cheaper input. That's why lesson 5 freezes
  the system prompt and lesson 9 forks with identical prefixes. Caches are matched on exact token
  prefixes, usually in blocks, and expire after minutes of inactivity.

## 4. Decoding (`sampling.py`)

The model gives logits; you choose how to turn them into one token:

```python
def probs_from_logits(logits, temperature=1.0):
    if temperature <= 0:                         # greedy: all mass on the argmax
        p = np.zeros_like(logits); p[np.argmax(logits)] = 1.0; return p
    z = logits / temperature
    z = z - np.max(z)                            # numerical stability; doesn't change the result
    e = np.exp(z)
    return e / e.sum()
```

The demo uses six "tokens" with logits `[6.0, 3.5, 3.0, 0.5, 0.2, -1.0]` for the next word after
"The capital of France is", sampling 1,000 times at each temperature:

<!-- result: sampling | toy -->
> **Toy model.** A made-up next-token distribution with six tokens; the sampler is real code.

```
T=0.0  entropy=0.00 bits  samples(%)={'Paris': 100.0}
T=0.5  entropy=0.08 bits  samples(%)={'Paris': 99.1, 'London': 0.8, 'Lyon': 0.1}
T=1.0  entropy=0.70 bits  samples(%)={'Paris': 88.2, 'London': 7.4, 'Lyon': 3.6, 'pizza': 0.3, 'the': 0.4, 'banana': 0.1}
T=2.0  entropy=1.72 bits  samples(%)={'Paris': 61.4, 'London': 17.6, 'Lyon': 13.2, 'pizza': 2.5, 'the': 3.4, 'banana': 1.9}
top_p=0.9 keeps: ['Paris', 'London']
```
<!-- /result -->

- **temperature** T divides the logits before softmax. T < 1 sharpens the distribution (more
  deterministic), T > 1 flattens it (more random). At T=2, "banana" appears 1.9% of the time: over
  a 500-token answer, low-probability picks like that are almost certain to happen somewhere,
  which is how high temperatures produce nonsense.
- **top-k** keeps the k most likely tokens and renormalises.
- **top-p (nucleus)** keeps the smallest set of tokens whose probability adds up to p. It adapts:
  when the model is confident it keeps 1-2 tokens (here, Paris and London cover 90%), when it's
  uncertain it keeps many. That's why top-p is usually preferred to top-k.
- **entropy** measures uncertainty in bits: 0 when one token has all the probability.

Practical points:

- **For agents and extraction, use low temperature.** You want the same correct tool call every
  time. Creative writing benefits from higher values.
- **logprobs**: many APIs return token log-probabilities, a cheap confidence signal. For
  classification, ask for a one-token answer and read its probability, instead of asking the model
  "how confident are you?" (models are poorly calibrated about their own confidence in words).
- **Determinism**: temperature 0 through an API is *not* guaranteed deterministic. Requests are
  batched with other users' requests; batch size changes the order of floating-point additions,
  and that can flip near-ties between the top two tokens. Once one token differs, the rest of the
  output diverges. For reproducibility, cache outputs and pin model versions.
- **Constrained decoding**: structured-output modes mask out tokens that would break a JSON schema
  at each step (set their probability to 0 before sampling). That's how "guaranteed valid JSON"
  works (lesson 14).

## 5. Context windows in practice

- A 128k-token window doesn't mean 128k tokens of equal attention. Models recall information at the
  **start and end** of long contexts better than the middle ("lost in the middle"). Put
  instructions at the top, the question at the end, and retrieve (lesson 18) instead of stuffing.
- Output is limited separately (`max_tokens`), usually far below the context window.
- Effective context ≠ advertised context. Measure with your own needle-in-a-haystack tests: hide a
  fact at different depths of a long document of the kind your app uses and check recall.

## 6. Making models cheaper to run

| Technique | Idea | Trade-off |
|---|---|---|
| **Quantization** (int8, int4: GPTQ, AWQ, GGUF) | store weights in fewer bits | ~4× less memory at 4-bit, small quality loss; faster decode since decode is memory-bound |
| **Distillation** | train a small model on a big model's outputs | needs data + training; great for narrow tasks |
| **Mixture of Experts** | route each token to 2 of N expert MLPs | big total params, small *active* params per token; all experts still need memory |
| **Speculative decoding** | small model drafts k tokens, big model verifies them in one pass | faster decode, identical output distribution |

Notice how each one follows from the sections above: decode is memory-bandwidth-bound, so fewer
bytes per weight (quantization) or fewer weights read per token (MoE) speed it up; verifying k
drafted tokens costs about one decode step because it's a mini-prefill, which is why speculative
decoding works.

## 7. Cost and latency math (`costs.py`)

```
cost    = (uncached_in × p_in + cached_in × p_cache + out × p_out) / 1e6
latency ≈ overhead + input / prefill_speed + output / decode_speed
```

With the demo's typical mid-tier pricing ($3 per million input tokens, $15 per million output,
$0.30 per million cached input) and speeds (5,000 tokens/s prefill, 80 tokens/s decode):

<!-- result: costs | worked -->
```
one request (10k in, 500 out): $0.0375, ~8.6s
```
<!-- /result -->

Break that down: input costs 10,000 × $3/1M = $0.030 and output 500 × $15/1M = $0.0075. The latency
is 0.3 s overhead + 2 s of prefill + **6.25 s of decode**. Output tokens usually cost 3-5× input and
dominate latency: 500 output tokens at 80 tok/s is over 6 seconds, regardless of input size. The
cheapest latency win is usually *asking for shorter output*.

### Agents are quadratic

Each step re-sends everything so far (lesson 2). `agent_run_cost` simulates an agent with a
3,000-token system prompt that adds 800 tokens (tool call + result) and 150 output tokens per step:

<!-- result: costs | worked -->
```
 5-step agent run:    24,500 input tokens  no cache $0.0848  with cache $0.0353  (2.4x)
20-step agent run:   240,500 input tokens  no cache $0.7665  with cache $0.1663  (4.6x)
50-step agent run: 1,313,750 input tokens  no cache $4.0537  with cache $0.6206  (6.5x)
```
<!-- /result -->

10× more steps (5 → 50) means 54× more input tokens: that's O(n²). With prompt caching, everything
already sent is a cheap cache read, so the cost is dominated by the new tokens per step and grows
much more slowly. Mitigations, in order of impact: prompt caching (stable prefixes), smaller tool
outputs (lesson 4's caps), subagents for bulky work (lesson 11), compression (lesson 10).

### A worked interview estimate

*"Estimate the monthly cost of a support bot: 50k conversations, 6 turns each, 2k-token context
per request."* State your assumptions out loud:

```
requests      = 50,000 × 6                    = 300,000 per month
input tokens  = 300,000 × 2,000               = 600M  → × $3/M   = $1,800
output tokens = 300,000 × 200 (assumed)       = 60M   → × $15/M  = $900
total                                          ≈ $2,700 / month (before caching)
```

Then improve it: if half of each 2k context is a stable system prompt that hits the cache, input
drops to 300M × $3 + 300M × $0.30 ≈ $990, total ≈ $1,900. A cheaper model for easy turns (lesson 26)
cuts it further. Interviewers care more about the structure and the assumptions than the exact
number.

## Interview questions this lesson answers

1. **Why does the first token take longer than the rest?** Prefill processes the whole prompt
   before the first output token; decode then produces one token per step at a steady rate.
2. **What is the KV cache, and what does it cost?** Cached keys and values of past tokens, so each
   decode step only processes the new token. It costs memory per concurrent sequence (1 GiB at 8k
   for Llama-3-8B), which limits concurrency; GQA/MQA reduce it.
3. **How does prompt caching work, and how do you design prompts for it?** The provider reuses the
   KV cache of an identical prefix. Put stable content first (system prompt, tools, documents), keep
   it byte-identical, append new content at the end.
4. **Explain temperature, top-k and top-p. When would you use temperature 0?** See section 4; for
   extraction, classification and tool use, accepting that it's still not fully deterministic.
5. **Why can't an LLM count the r's in "strawberry"?** It sees a few multi-letter tokens, not
   letters.
6. **Estimate the monthly cost of a support bot.** See the worked estimate above.
7. **Your agent's costs grow faster than its number of steps. Why, and how do you fix it?** Every
   step re-sends the whole history, so input is O(n²). Prompt caching, smaller tool outputs,
   compression and subagents.
8. **What's the difference between quantization and distillation?** Quantization stores the same
   model's weights in fewer bits; distillation trains a different, smaller model to imitate a
   bigger one.

## Exercises

1. Train the BPE on a Python file instead of prose (`tok.train(Path("hermes_lite/agent.py").read_text(), 400, verbose=True)`).
   Which merges come first? What happens to indentation?
2. Add a `generate()` loop to `attention.py` with a random "language model head" and sample with
   `sampling.sample`. You've built a (useless) LLM decoding loop.
3. Use `agent_run_cost` to find the step count where an uncached run costs 10× a cached one.
4. Compute the KV cache for a 70B model (80 layers, 8 KV heads, d_head 128) at 128k tokens. How
   many such sequences fit on an 8×80 GB server after 140 GB of fp16 weights?
5. Change the latency model's `decode_tps` from 80 to 300 (a fast provider) and re-run the single
   request. Which term dominates now?

## Capstone for Part 2

You've finished Part 2. Now build it yourself: **[a GPT-2 inference engine from scratch](capstones/02-inference-engine.md)**.
Load OpenAI's real GPT-2 weights into your own implementation, match Hugging Face's logits, then make it fast with a KV cache, batching and speculative decoding.
No starter code: design it, build it in your own repository, and submit it for review
([how reviews and help work](capstones/REVIEWING.md)).

Next: [Lesson 14: Structured outputs](14-structured-outputs.md)

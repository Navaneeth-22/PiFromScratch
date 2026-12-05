# DSA for AI engineers

Most AI engineering loops still include one or two coding rounds, and many of them are classic data
structures and algorithms. What has changed is the wrapping: the problem arrives as *"rank these
retrieved chunks"*, *"apply stop sequences to a stream"* or *"schedule these agent steps"*, and the
interviewer expects you to spot the pattern underneath. A second common format is the **practical,
multi-part round**: build something small, then extend it three times as the interviewer adds
requirements (see [the last section](#the-practical-multi-part-round)).

This page covers both. Every problem below has a reference solution in
[`hermes_lite/internals/dsa.py`](../../hermes_lite/internals/dsa.py) with the complexity in its
docstring, and [`tests/test_dsa.py`](../../tests/test_dsa.py) checks the edge cases interviewers probe.
[coding-drills.md](coding-drills.md) covers the LLM-system components (agent loop, BM25, BPE, retry,
breaker); this page covers the algorithmic patterns.

**How to practise.** Read the prompt, close this page, and solve it in a blank file in the target time,
talking out loud. Then run your version against the tests by swapping the import:

```bash
# in tests/test_dsa.py, temporarily: from scratch import my_dsa as dsa
uv run pytest -q tests/test_dsa.py
```

## The patterns, and where they appear in AI systems

| Pattern | AI-flavoured prompt | Function | Target |
|---|---|---|---|
| Heap of size k | top-k chunks from a million scores | `top_k_stream` | 10 min |
| k-way merge | merge ranked results from N shards | `merge_ranked` | 15 min |
| Heap + pruning | beam search decoding | `beam_search` | 20 min |
| Sliding window / deque | exact requests-per-minute limiter | `SlidingWindowLimiter` | 10 min |
| Reservoir sampling | sample traces for human review from a stream | `reservoir_sample` | 10 min |
| DP: edit distance | word error rate for speech evals | `edit_distance`, `word_error_rate` | 15 min |
| DP: LCS | ROUGE-L for summarisation evals | `rouge_l` | 15 min |
| DP: 0/1 knapsack | pack the most relevant chunks into a token budget | `pack_context` | 20 min |
| Topological sort | run an agent workflow DAG in parallel levels | `parallel_levels` | 15 min |
| Consistent hashing | sticky routing of sessions to replicas | `HashRing` | 20 min |
| String matching across chunks | stop sequences on a token stream | `StopSequenceFilter` | 20 min |
| Stack | parse partial JSON while it streams | `complete_partial_json` | 25 min |
| Interval merge | merge citation highlights / redaction spans | `merge_spans` | 5 min |
| Hashing / sketches | near-duplicate detection with MinHash | `minhash`, `jaccard` | 20 min |
| Binary search on the answer | largest batch size that meets the latency SLO | `max_feasible` | 10 min |
| Semaphore | at most N LLM calls in flight, results in order | `bounded_gather` | 10 min |
| Request coalescing | cache stampede protection | `SingleFlight` | 15 min |

---

## Heaps

### 1. Top-k from a stream

> *"A scoring service streams `(chunk_id, score)` pairs for a million chunks. Return the 10 best. Memory is limited."*

**Ask first:** are scores comparable across the stream? How are ties broken? Is k much smaller than n?

**Approach.** Keep a *min*-heap of size k. Its root is the worst of the current best k; a new item
replaces the root only if it's better. That's O(n log k) time and O(k) memory, against O(n log n) and
O(n) to sort. In Python, `heapq.nlargest(k, items)` does exactly this, and you should say so. Then
implement it anyway if asked.

**The detail that separates answers: ties.** The heap entry is `(score, -index, id)`, so on equal scores
the later item compares as *smaller* and is evicted first, which makes the result deterministic. Without
a tiebreaker, Python compares the ids, which is arbitrary and crashes if ids are not comparable.

**Follow-ups.** *"k is 100,000 and n is a billion?"* Shard, compute the top-k per shard, then merge (next
problem). *"Numpy?"* `np.argpartition(-scores, k)[:k]` is O(n), then sort just those k. That's what
`rag/knowledge.py` does for dense search.

### 2. Merge ranked shards

> *"Your vector index has 8 shards. Each returns its top results sorted by score. Return the global top-k, each document once."*

**Approach.** A heap of the head of each list. Pop the best, push that list's next item. That's
O(k log m) for m shards, and you never touch items below the global top-k. Deduplicate with a set,
because the same document can appear in two shards, for example after a re-index. The first occurrence
popped is its best score.

**Follow-up.** *"The shards use different similarity scales."* Then scores aren't comparable. Normalise
per shard, or use rank-based fusion (RRF, drill 7), which ignores raw scores.

### 3. Beam search

> *"Given `step(prefix) -> {token: logprob}`, implement beam search with width w."*

**Approach.** Keep the w best prefixes by total log-probability. Expand each, keep the w best candidates
(`heapq.nlargest`), and move finished sequences (ending in `</s>`) to a separate list so they stop
consuming beam slots. The test has a case where greedy decoding picks a token that leads somewhere worse,
and beam width 2 finds the better sequence.

**Follow-ups interviewers like.** Beam search favours short sequences, because every token adds a
negative log-probability. The fix is length normalisation (divide by `len^α`). And beam search is rarely
used for chat LLMs: it produces bland, repetitive text, and sampling with temperature and top-p is the
norm. It survives in translation, ASR and constrained decoding.

---

## Windows and streams

### 4. Sliding-window rate limiter

> *"Allow at most 3 requests in any 10-second window."*

**Approach.** Keep a deque of timestamps. On each request, pop timestamps older than `now - window` from
the left, then allow if fewer than `limit` remain. Amortised O(1), memory O(limit).

**Why not a fixed window?** A fixed window (`count[now // 10]`) allows 3 requests at t=9.9 and 3 more at
t=10.0: six in 0.1 s. The test shows the sliding log refusing exactly the request a fixed window would
allow.

**Follow-ups.** Memory per user matters at scale, so the *sliding window counter* approximates using two
fixed buckets weighted by overlap, at O(1) memory. Distributed: a Redis sorted set (`ZREMRANGEBYSCORE` +
`ZCARD` in a Lua script), or a token bucket (drill 3). For LLM APIs, the limit is on tokens as well as
requests, which needs estimate-then-settle (bug story #11).

**Trap:** floating-point boundaries. `1.2 - 1.0 < 0.2` in binary floating point, which bit this very test
when it was first written. Use integer milliseconds, or be explicit about `<` versus `<=` at the edge.

### 5. Reservoir sampling

> *"Sample 100 traces uniformly from today's stream for human review. You don't know how many there will be."*

**Approach (Algorithm R).** Keep the first k. For item i (0-based) after that, pick `j = randint(0, i)`;
if `j < k`, replace slot j. Every item ends up in the sample with probability k/n. Be ready to prove it:
item i enters with probability k/(i+1) and survives each later step j with probability 1 - 1/(j+1), and
the product telescopes to k/n.

**Follow-ups.** Weighted sampling (oversample errors or thumbs-down traces): use the A-Res algorithm, which
keys each item by `u^(1/w)` and keeps the top k in a heap. That's problems 1 and 5 combined. Distributed:
give every item a random key and keep the k smallest per worker, then merge.

---

## Dynamic programming

### 6. Edit distance and word error rate

> *"Compute the word error rate of a transcript against a reference."*

**Approach.** Levenshtein distance on *words*: `dp[i][j] = min(delete, insert, substitute)`. Only the
previous row is needed, so memory is O(min(n, m)). WER is that distance divided by the reference length.

**Edge cases.** An empty reference (define it explicitly). WER can exceed 1.0 when the hypothesis has many
insertions; the test checks 2.0. Normalise case and punctuation before comparing, or WER measures
formatting.

### 7. ROUGE-L

> *"Score a summary against a reference with ROUGE-L."*

**Approach.** The longest common subsequence of words, the same DP shape with `max` instead of `min`.
Precision is `LCS / len(candidate)` and recall is `LCS / len(reference)`; report F1.

**What to say about it.** ROUGE and BLEU reward word overlap, not meaning. For LLM output they correlate
poorly with human judgement, which is why lessons 20–21 use rubric-based LLM judges and task-specific checks.
Knowing the metric *and* its limits is the senior answer.

### 8. Packing context into a token budget

> *"You have retrieved chunks, each with a token count and a relevance score. Choose chunks to maximise relevance within 4,000 tokens."*

**Approach.** This is 0/1 knapsack. `best[b]` is the best relevance using at most b tokens. Iterate chunks
outer and budget *downwards* so each chunk is used at most once. That's O(n × budget), and you reconstruct
the choice with a keep table.

**The greedy trap.** Sorting by relevance per token is the usual heuristic, and the test has the classic
counterexample: a small, dense chunk is taken first and blocks two big chunks that together are worth
more. Greedy scores 31; optimal scores 50.

**Real-world answer.** In production, budgets are large and relevance scores are noisy, so greedy plus
dedup is usually fine, and order matters too (put the best chunks first or last, because models attend to
the middle less). Mention knapsack to show you see the structure, then say why you might not run it. That
judgement is what's being graded.

---

## Graphs

### 9. Parallel levels of a workflow DAG

> *"An agent workflow has steps with dependencies. Return groups of steps that can run in parallel, in order. Detect cycles."*

**Approach.** Kahn's algorithm by levels. Start with the steps that have no dependencies, run them as one
level, decrement the in-degree of their dependents, and the dependents that reach zero form the next
level. If fewer nodes were emitted than exist, there's a cycle, so report the nodes still waiting. That's
O(V + E).

**Pitfalls.** Nodes that appear only as dependencies (never as keys) must still be counted. Sort within a
level for deterministic output.

**Follow-ups.** *"Steps have durations; what's the minimum total time?"* The longest path through the DAG,
the critical path. *"A step fails?"* Cancel its dependents and keep running independent branches (lesson
46's workflow engine).

### 10. Consistent hashing

> *"Route each session to one of N agent servers so its cache stays warm. Servers come and go."*

**Approach.** Hash each server onto a ring many times (virtual nodes), keep the ring sorted, and route a
key to the first server clockwise from its hash with `bisect`. When a server leaves, only its keys move.
With `hash(key) % N`, changing N moves almost every key.

**The test proves it.** With 4 servers, removing one moves exactly that server's keys (about 25%), while
mod-N rehashing would move about 75%.

**Follow-ups.** Virtual nodes balance load. Bounded-load consistent hashing caps each node at
(1 + ε) × average. And stickiness is a performance optimisation, not correctness, so the server still
validates its cache (bug story #9).

---

## Strings and streams

### 11. Stop sequences across chunk boundaries

> *"Tokens stream in as text chunks. Stop as soon as any stop sequence appears, without emitting any part of it. Chunks can split a stop sequence."*

**Approach.** Buffer text. After each chunk, if a stop sequence is in the buffer, emit everything before it
and stop. Otherwise emit everything except the longest suffix of the buffer that is a *prefix* of some
stop sequence; that suffix might be the start of a stop and has to be held back. When the next chunk
proves it isn't, release it.

**Why it matters.** Holding back the whole buffer adds latency to every token. Emitting eagerly can leak
half a stop sequence (`<|en`) to the user. The test covers both: `"<"` is held, then released as `"<b"`
when the next chunk rules out a match.

**Follow-up.** Many stop sequences, long streams: an Aho–Corasick automaton finds all of them in one pass.

### 12. Completing partial JSON

> *"While the model streams a tool call's arguments, show the user what's been parsed so far."*

**Approach.** Scan with a stack of open brackets, tracking whether you're inside a string and whether the
last character was a backslash. To complete: close an open string (dropping a dangling backslash, or it
escapes your closing quote), remove a trailing comma or colon or a dangling key, then append the closers
from the stack in reverse.

**Edge cases the tests cover.** Brackets *inside* strings don't count (`"a}b"`). A dangling backslash. A key
with no value yet. Arrays of objects. A mismatched bracket raises.

**Follow-up.** Production libraries do this incrementally, keeping state between chunks rather than
rescanning the prefix (O(total) instead of O(total²)). Mention that the rescan is quadratic over a long
stream.

### 13. Merge spans

> *"Highlight the cited spans in a document. Spans overlap."*

Sort by start, extend the last span while the next one overlaps or touches. O(n log n). Ask whether
touching spans (`[0, 3)` and `[3, 4)`) should merge: for highlights yes, for redactions it doesn't matter.

---

## Hashing and estimation

### 14. Near-duplicate detection

> *"The RAG corpus has millions of documents, many near-duplicates (the same page with a different footer). Find them."*

**Approach.** Turn each document into shingles (word n-grams). Their Jaccard similarity is the target, but
comparing all pairs is O(n²). **MinHash** compresses each set to a signature: for each of k hash
functions, the minimum hash over the shingles. The probability that two sets have the same minimum is
exactly their Jaccard similarity, so the fraction of matching signature positions estimates it, with
standard error about 1/√k. **LSH** then splits signatures into bands and only compares documents that
share a band bucket, which takes you from O(n²) to roughly O(n).

**Why AI interviewers ask it.** Deduplication is a standard step in pre-training data pipelines, and
duplicates in a RAG corpus waste context with repeated chunks. Exact dedup is a hash of normalised text;
near-dedup is MinHash + LSH.

### 15. Binary search on the answer

> *"p95 latency grows with batch size. Find the largest batch size that meets a 50 ms SLO, with as few expensive benchmark runs as possible."*

**Approach.** The predicate "batch b meets the SLO" is monotone (true, then false), so binary-search the
largest true value: O(log range) benchmark runs, 10 for a range of 1,024. Use `mid = (lo + hi + 1) // 2`
when searching for the *last* true value, or the loop never ends.

**Follow-up.** Real benchmarks are noisy, so the predicate isn't strictly monotone. Repeat measurements
near the boundary, or fit the latency curve from a few points (lesson 41's roofline model) and solve it.

---

## Concurrency

### 16. Bounded concurrency, ordered results

> *"Call the LLM for 1,000 prompts, at most 8 at a time, results in input order."*

**Approach.** An `asyncio.Semaphore(8)` around each call, with `asyncio.gather`, which preserves input
order. Pass *factories* (functions returning coroutines), or every coroutine object exists up front. Also
say how errors behave: `gather` raises the first exception; `return_exceptions=True` collects them.

**Follow-ups.** Rate limits rather than concurrency limits (a token bucket before each call). Retries per
item. Cancellation if the user leaves. Lesson 37 builds the full version.

### 17. Single-flight

> *"Fifty requests for the same uncached prompt arrive at once. Make one LLM call."*

**Approach.** Map each key to an in-flight future. The first caller creates the future and makes the call;
everyone else awaits that future. When the call finishes, set the result (or the exception), and remove
the key in `finally`, so a failure isn't cached forever and the next caller retries.

**The subtle bit.** If the only caller fails, nobody awaits the future, and asyncio logs *"Future exception
was never retrieved"*. The reference marks the exception as retrieved. It's harmless, but noticing it
shows you've run concurrent code, not just written it.

---

## The practical multi-part round

Many AI startups and labs prefer a 60–90 minute round where you build something realistic in stages,
with the interviewer adding requirements as you go. Your code from part 1 has to survive parts 2–4, so
structure matters more than cleverness. A typical shape:

> **Part 1.** Implement an in-memory cache for LLM responses: `get(prompt, params)`, `put(...)`.
> **Part 2.** Entries expire after a TTL. Make time injectable so you can test it.
> **Part 3.** Bound memory: evict least recently used. (`OrderedDict.move_to_end` + `popitem(last=False)`.)
> **Part 4.** Fifty concurrent identical misses should make one upstream call. (Problem 17.)
> **Bonus.** It now runs on 4 replicas. What changes? (Shared cache such as Redis, consistent hashing,
> what's in the key: model, temperature, system prompt, tool definitions.)

Other shapes in the same style: a tokenizer (train BPE, then encode, then handle unknown bytes); a
streaming parser (SSE events, then tool-call fragments, then partial JSON); an agent loop (one tool, then
parallel tools, then a budget, then interruption and history repair); a key-value store with versions
(`set`, `get(key, timestamp)` via binary search over per-key history, then deletion, then compaction).

**How to do well:**

- **Ask what "done" means for each part** and write a small test for each before moving on.
- **Keep the first version simple** and make it easy to change: injectable clock, a single class with
  clear methods, no premature generality.
- **Say the trade-offs out loud** ("O(n) eviction scan is fine at this size; with more entries I'd use
  an ordered dict").
- **When stuck, narrate.** Interviewers give hints to candidates whose thinking they can follow.
- **If AI tools are allowed** (more common in 2026; see [take-home-guide.md](take-home-guide.md)), you're
  graded on how you direct and verify them: small prompts, reading every line, tests you wrote yourself.

## Classic problems worth knowing cold

These come up in general SWE rounds, and each maps to something in an AI system. If you've done the
seventeen above, these are short.

| Problem | Pattern | AI connection |
|---|---|---|
| LRU cache | hash map + doubly linked list | response cache, KV-cache block eviction |
| Top-k frequent elements | heap / bucket sort | most common failure tags in traces |
| Merge k sorted lists | heap | merging shard results |
| Time-based key-value store | binary search per key | versioned prompts and configs |
| Course schedule I/II | topological sort | workflow and dependency ordering |
| Sliding window maximum | monotonic deque | peak tokens-per-second over a window |
| Meeting rooms II | sort + heap | peak concurrent GPU sessions |
| Implement trie / autocomplete | trie | tokenizer vocab lookup, prefix routing |
| Longest common subsequence | DP | ROUGE-L, diffing model outputs |
| Word break | DP + set | greedy vs optimal tokenization |
| Find median from data stream | two heaps | running p50 latency (then: why p99 needs a sketch like t-digest) |
| Design hit counter | queue / circular buffer | per-minute request metrics |

# Lesson 26: Cost and latency: caching, routing, cascades

**Code:** [`routing.py`](../hermes_lite/routing.py) · cost model in [`internals/costs.py`](../hermes_lite/internals/costs.py) · **Tests:** `tests/test_platform.py`

```bash
uv run python -m hermes_lite.internals.costs     # per-request and per-agent-run cost, with and without caching
uv run hermes-lite traces -n 20                  # where your tokens actually go (lesson 16)
```

"It works" is half the job. The other half is "it works at a cost and latency the business can
afford". A prototype that costs $0.40 per conversation is fine for 100 users and a crisis at a
million. And users notice latency long before they notice a 2% quality difference.

This lesson works through the levers in order of how safe they are: measuring, provider-side prompt
caching, an exact-match cache, a semantic cache, routing requests to cheaper models, and cascades
that try cheap first and escalate. Each saves money in a different way and each can fail in a
different way. You'll see real numbers from the code, including a semantic-cache near miss and a
router that misclassifies a hard question, because knowing *how* these fail is what separates a
good answer in an interview from a list of buzzwords.

## What you'll learn

- How to find where the money goes before optimising anything.
- A full worked cost estimate, and why output tokens dominate once caching is on.
- Provider prompt caching: what to design for.
- Exact caching: canonical keys, TTLs, and when caching is a product change.
- Semantic caching: similarity thresholds, measured near misses, scoping by tenant.
- Routing vs cascades: the expected-cost formula, break-even points, and the failure modes of each.

## 1. Measure first

Before changing anything, find out where tokens go. The traces from lesson 16 record input and output
tokens per LLM call, per turn and per tool. Typical findings, roughly in order of how often they're
the culprit:

| Finding | Symptom in traces | Fix |
|---|---|---|
| Huge tool outputs re-sent every turn | input tokens jump after one `read_file` and stay high | truncate, page, summarise tool outputs |
| No prompt caching | cached tokens ≈ 0 | stable prefix (section 3) |
| Big model doing trivial work | short questions on the most expensive model | routing (section 6) |
| Long agent loops | input grows quadratically with steps | fewer steps, compression, subagents |
| Retries burning quota | duplicate spans after 429s | backoff, circuit breakers (lesson 15) |
| Verbose answers | output tokens ≫ needed | "answer in two sentences", lower `max_tokens` |

Fix the biggest line item first. A 50% saving on 5% of spend is 2.5%.

### The agent loop is quadratic

Every iteration of the agent loop resends the whole conversation (lesson 3). `internals/costs.py`
models an agent run with a 3,000-token system prompt where each step adds 800 tokens of tool call and
result plus 150 output tokens, at $3 / $15 per million input/output tokens and $0.30 for cached input:

<!-- result: lesson26 | worked -->
```
 5-step agent run:    24,500 input tokens  no cache $0.0848  with cache $0.0353  (2.4x)
20-step agent run:   240,500 input tokens  no cache $0.7665  with cache $0.1663  (4.6x)
50-step agent run: 1,313,750 input tokens  no cache $4.0537  with cache $0.6206  (6.5x)
```
<!-- /result -->

Ten times the steps (5 → 50) means 54 times the input tokens. That's why step count is a cost metric
(lesson 20 tracks tool calls per trial), and why caching matters more the longer the loop.

### Worked estimate: 1M requests per day

The interview classic: "1M requests/day, 2,000 input and 300 output tokens each, on a model priced
$3 / $15 per million tokens. What's the monthly bill? What changes with 70% prompt-cache hits
(cached input at $0.30)?"

<!-- result: lesson26 | worked | ignore=2,000 300 15 1,400 0.30 600 30 0.0060 -->
```
per request:  input  2,000 × $3  / 1M = $0.0060
              output   300 × $15 / 1M = $0.0045
              total                     $0.0105
per month:    $0.0105 × 1M × 30         = $315,000

with 70% of input cached:
              uncached   600 × $3    / 1M = $0.0018
              cached   1,400 × $0.30 / 1M = $0.00042
              output     300 × $15   / 1M = $0.0045
              total                         $0.00672   → $201,600 / month (−36%)
```
<!-- /result -->

Notice what happened: before caching, output was 43% of the bill; after, it's 67%. Once input is
cheap, **output tokens dominate**, and they also dominate latency (each one is a sequential decode
step, lesson 13). So the next lever is shorter answers, and smaller models, which are cheaper *and*
faster per output token.

## 2. Latency: what users feel

```
latency ≈ overhead + input_tokens / prefill_speed + output_tokens / decode_speed
```

With 5,000 tokens/s prefill and 80 tokens/s decode, a request with 10,000 input and 500 output tokens
takes ~0.3 + 2 + 6.25 ≈ 8.6 s, and 73% of that is generating output. Levers:

- **Stream** (lesson 24). Doesn't reduce total time, but time-to-first-token is what makes an
  interface feel responsive.
- **Fewer output tokens.** The biggest real latency win.
- **Prompt caching** also cuts time-to-first-token, since cached prefixes skip prefill.
- **Smaller models** decode faster.
- **Parallel tool calls** (lesson 3) instead of one per iteration.

## 3. Prompt caching (provider side)

Covered in lessons 5 and 13: providers store the processed state of a prompt prefix, so a request
sharing that prefix skips reprocessing it and pays a fraction of the input price. For agents, with
long system prompts, tool definitions and growing histories, it's usually the single biggest saving,
and it requires no infrastructure. But you have to design for it, because the cache matches an exact
prefix:

- **Frozen system prompt.** Hermes Lite builds it once per session (lesson 5); a timestamp in the
  system prompt would change it every turn and break every cache hit.
- **Stable tool order.** Tool definitions come before messages; reordering them invalidates everything after.
- **Append-only history.** Editing an old message invalidates the cache from that point.
  Compression (lesson 10) does exactly that, which is one reason to compress rarely and in one go.
- **Volatile content at the end.** Retrieved passages and the current time go in the latest user
  message, not the system prompt.

## 4. Exact cache (`ExactCache`)

Same model, same messages, same parameters → same answer, served from a local store.

```python
def request_key(model, messages, **params):
    canonical = json.dumps({"model": model, "messages": messages, "params": params}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()
```

**Canonical JSON** (`sort_keys=True`) matters because Python dicts preserve insertion order, so
`{"role": "user", "content": "hi"}` and `{"content": "hi", "role": "user"}` serialise differently
while meaning the same thing. Without sorting, logically identical requests miss the cache. The test
checks that both orders produce the same key. Every parameter that changes the output (temperature,
`max_tokens`, tools, the model name) must be in the key, or two different requests share an answer.

```python
def get(self, key):
    row = self._conn.execute("SELECT value, created FROM cache WHERE key=?", (key,)).fetchone()
    if row and self.clock() - row[1] < self.ttl:
        self.hits += 1
        return row[0]
    self.misses += 1
    return None
```

The **TTL** (a week by default) bounds staleness: if the model behind a name is updated, or the world
changes, old answers expire. The clock is injectable, so the test advances time by 11 seconds past a
10-second TTL and sees the entry expire without sleeping.

When does an exact cache hit? Less often than you'd hope in live traffic, because conversations
rarely repeat exactly. It shines on retries after a client timeout, page re-renders, batch jobs
re-run after a crash, and eval re-runs (re-grading results after changing a check costs nothing).

**Caching is a product decision when outputs are random.** At temperature 1.0, users who click
"regenerate" expect a different answer. Cache only deterministic settings (temperature 0), or
requests where any valid answer will do.

## 5. Semantic cache (`SemanticCache`)

Embed the query; if a cached query is close enough, return its answer:

```python
def lookup(self, query, scope="default"):
    vectors = self._vectors.get(scope)
    if not vectors:
        return None
    q = self.embedder.embed([query])[0]
    sims = np.stack(vectors) @ q
    best = int(np.argmax(sims))
    if sims[best] >= self.threshold:
        cached_query, answer = self._entries[scope][best]
        return SemanticHit(answer, float(sims[best]), cached_query)
    return None
```

This catches paraphrases an exact cache can't. It's a nearest-neighbour search (lesson 17) with a
yes/no cut-off, and **the threshold is everything**. Here are real similarities to the cached query
"how do I reset my password", using the hashing embedder from the test:

<!-- result: lesson26 | measured -->
| Query | Cosine | Same answer? |
|---|---|---|
| how can I reset my password? | 0.933 | yes |
| reset password | 0.856 | yes |
| I forgot my password, how do I reset it | 0.848 | yes |
| how do I change my password | 0.710 | **arguably not**: changing needs the old password, resetting doesn't |
| how do I reset my router | 0.573 | **no** |
| how do I delete my account | 0.267 | no |
<!-- /result -->

The test uses a threshold of 0.6, so "delete my account" correctly misses. But "reset my router" is
only 0.027 below the threshold, and "change my password" is above it. A word-hashing embedder sees
"reset my ___" and calls it similar; a neural embedder does better on meaning but has its own near
misses ("cancel my order" vs "cancel my subscription"). Between the true paraphrases (0.85+) and the
dangerous neighbours (0.57-0.71) there's a narrow band.

Treat the threshold like any classifier's: collect labelled pairs (same answer / different answer)
from real traffic, plot precision against recall as the threshold moves, and pick a point where
wrong hits are rare enough for the product. A wrong cached answer is worse than no cache: the user
asked one thing and got a confident answer to another.

### Rules for a safe semantic cache

- **Scope every entry** by tenant, model and system-prompt version. The test stores an answer for
  tenant A and checks the *identical* question from tenant B misses. Without scoping, one customer's
  cached answer (which may contain their data) is served to another: a data leak.
- **Only for stateless, non-personal, non-time-sensitive requests.** "How do I reset my password" is
  cacheable. "What's my balance", "what's the status of my order" and "what's the weather" are not.
  Usually the safest design is an allowlist: cache only an FAQ-like route.
- **Monitor.** Log the similarity and the cached query on every hit, and give users a way to report
  wrong answers.
- **Bound memory.** `max_entries` with FIFO eviction here; an LRU or a vector database in production.

## 6. Routing (`ModelRouter`)

Most traffic is easy. If a small model handles easy requests as well as a large one, send them
there. A router classifies each request *before* calling any model:

```python
def heuristic_difficulty(query):
    score = 0
    score += len(query) > 400
    score += "```" in query or bool(re.search(r"\b(def|class|function|SELECT|import)\b", query))
    score += len(HARD_SIGNALS.findall(query))   # debug, refactor, design, trade-offs, why does, ...
    return "hard" if score >= 2 else "easy"
```

Run on some queries:

```
easy | what is the capital of France?
hard | Compare REST and GraphQL trade-offs
hard | Why does this SELECT return duplicates?
hard | Debug this race condition: ```def f(): ...```
easy | fix the typo in README
easy | design a rate limiter            ← misrouted
```

"Design a rate limiter" is a hard question that scores only 1 (one signal word, short, no code), so
it goes to the small model. That's the router's characteristic failure: **it decides before seeing
any answer**, so a misclassification silently produces a worse answer, and nobody finds out unless
the eval measures quality per tier.

Ways to classify, from simplest:

1. **Heuristics**, like this one. Transparent, free, a baseline to beat.
2. **A small trained classifier** (logistic regression on embeddings, a fine-tuned small encoder)
   using labels from your own traffic: "did the small model's answer pass the eval?"
3. **A cheap LLM** with structured output deciding the route. More accurate, but adds a call.

`ModelRouter.counts` tracks the split. A router that sends 95% of traffic to the small model is only
a win if quality on that 95% holds, which only an eval can tell you.

## 7. Cascades (`cascade`)

A cascade doesn't predict difficulty. It **tries the cheap model, checks the answer, and escalates
only if the check fails**:

```python
def cascade(query, models, generate, accept):
    attempts = []
    for i, model in enumerate(models):
        answer = generate(model, query)
        attempts.append(model)
        if accept(query, answer) or i == len(models) - 1:
            return CascadeResult(answer, model, escalated=i > 0, attempts=attempts)
```

```
small model ─► accept(answer)? ─yes─► done          (most requests stop here)
                    │ no
                    ▼
             big model ─► done                       (the last model's answer is always returned)
```

The test's `accept` is `answer.isdigit()`: "maybe" from the small model fails, so the large model
answers "42" and `escalated` is true; "7" from the small model is accepted with one attempt.

### The economics, worked

Small model at $0.15 / $0.60 per million tokens, large at $3 / $15. For 2,000 input and 300 output
tokens, the small model costs $0.00048 and the large $0.0105 per request. With an acceptance rate `a`:

```
expected cost = c_small + (1 − a) × c_large
```

<!-- result: lesson26 | worked | ignore=0.10 0.30 0.70 1.00 -->
| Acceptance rate | Expected cost | vs always-large |
|---|---|---|
| 90% | 0.00048 + 0.10 × 0.0105 = $0.00153 | 6.9x cheaper |
| 70% | 0.00048 + 0.30 × 0.0105 = $0.00363 | 2.9x cheaper |
| 30% | 0.00048 + 0.70 × 0.0105 = $0.00783 | 1.3x cheaper |
| 0% | 0.00048 + 1.00 × 0.0105 = $0.01098 | 5% *more* expensive |
<!-- /result -->

The break-even is `a > c_small / c_large` ≈ 4.6% here: because the small model is so cheap, almost
any acceptance rate saves money. **Latency** is the less forgiving cost: escalated requests pay for
both calls in sequence. At 30% acceptance, 70% of users wait for two models.

### All the quality lives in `accept`

A cascade is only as good as its check. If `accept` passes wrong answers, the cascade returns cheap,
wrong answers with no sign anything went wrong. Options, from most to least trustworthy (the same
order as lesson 20's checks):

- **Execution**: code compiles and tests pass.
- **Validation**: output parses against a schema (lesson 14) on the first attempt.
- **Consistency**: two samples from the small model agree.
- **Confidence**: token log-probabilities above a threshold (needs calibration).
- **An LLM judge** (lesson 21): the most general and the most expensive.

### Router or cascade?

| | Router | Cascade |
|---|---|---|
| Decides | before generating | after generating |
| Cost of a mistake | silent quality loss (hard query on small model) | extra latency and cost (easy query escalated) |
| Needs | a classifier of difficulty | a checker of answers |
| Best when | difficulty is predictable from the input | answers are cheap to verify |

They combine: route the obviously hard requests straight to the large model, cascade the rest.

## 8. Other levers

- **Smaller context.** Truncate tool outputs, compress history (lesson 10), retrieve fewer but better
  passages (lessons 18-19), push side work to subagents with their own context (lesson 11).
- **Batch APIs** for offline work (evals, data generation, nightly summaries): providers typically
  discount them heavily, around 50%, in exchange for results within hours.
- **Fewer output tokens.** "Answer in one sentence" is a cost optimisation; so is a schema without
  verbose free-text fields.
- **Self-hosting** (vLLM plus an open model, lesson 41) wins at high, steady volume where you can keep
  GPUs busy; it loses on operational cost at low or spiky volume.

## Common mistakes

- **Optimising without measuring.** Shaving the system prompt while one tool output dominates.
- **Breaking the prompt cache** with a timestamp or a reordered tool list.
- **Non-canonical cache keys** and keys missing a parameter that changes the output.
- **A semantic cache without scoping.** Cross-tenant leaks.
- **A semantic cache on personal or time-sensitive queries.**
- **Picking a similarity threshold by feel** instead of from labelled pairs.
- **A router or cascade with no per-tier quality eval.** Savings are visible; quality loss isn't.
- **A weak `accept` check.** The cascade returns cheap wrong answers.

## Key takeaways

- Measure where tokens go first; agent loops are quadratic in steps.
- Prompt caching is the biggest free win; design a stable, append-only prefix.
- After caching, output tokens dominate both cost and latency.
- Exact caches are always correct; semantic caches trade correctness for hits through one threshold.
- Routers decide before generating; cascades verify after. Both need an eval to prove quality held.

## Interview questions

1. **Your LLM bill doubled last month. How do you investigate and cut it?** Break spend down by
   feature, model, input vs output and cached vs uncached using traces; look for prompt changes that
   broke caching, tool outputs bloating context, longer loops, retry storms, traffic growth. Fix the
   biggest item and verify with evals that quality held.
2. **Design a semantic cache. What can go wrong?** Embed queries, nearest neighbour above a tuned
   threshold, scoped by tenant/model/prompt version, allowlisted to stateless FAQ-like routes, with
   TTLs and monitoring. Failures: wrong answers to near-miss questions, cross-tenant leaks, stale or
   personal answers.
3. **Router vs cascade: when would you use each?** Router when difficulty is predictable from the input
   and latency matters; cascade when answers are cheap to verify. Combine them.
4. **Estimate monthly cost for 1M requests/day at 2k input / 300 output tokens on a $3/$15 model. What
   changes with 70% prompt-cache hits?** $315,000/month; $201,600 with caching, at which point output
   is two thirds of the bill.
5. **When does a cascade cost more than always using the large model?** When the acceptance rate is
   below c_small / c_large; and in latency, whenever a request escalates.

## Exercises

1. Wire `ExactCache` into the LLM client for tool-less, temperature-0 calls and measure the hit rate
   on an eval re-run.
2. Label 30 query pairs (same answer / different answer), compute their similarities with the hashing
   embedder and the neural one (lesson 17), and choose a threshold for each. Which embedder separates
   the classes better?
3. Train a tiny difficulty classifier (logistic regression on hashing-embedder features) on 50
   labelled queries and compare its accuracy with `heuristic_difficulty`. Does it fix "design a rate
   limiter"?
4. Build a cascade for the structured-output ticket classifier (lesson 14): small model first, accept
   if it validates on the first attempt. Measure the acceptance rate and the cost saving.
5. Change `agent_run_cost` so compression happens every 10 steps (shrinking context but breaking the
   cache once). Is the 50-step run cheaper?

Next: [Lesson 27: Extension projects](27-capstone.md)

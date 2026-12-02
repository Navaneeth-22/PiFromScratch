# Lesson 26: Cost and latency: caching, routing, cascades

**Code:** [`routing.py`](../hermes_lite/routing.py) · cost model in [`internals/costs.py`](../hermes_lite/internals/costs.py) · **Tests:** `tests/test_platform.py`

"It works" is half the job. The other half is "it works at a cost and latency the business can
afford". Levers in order of how safe they are:

## 0. Measure first

Traces (lesson 16) tell you where tokens go. Typical findings: huge tool outputs re-sent every
turn, a bloated system prompt, a big model doing trivial work, retries burning quota. Fix the
biggest line item first.

## 1. Prompt caching (provider side)

Covered in lessons 5 and 13: a stable prefix is processed once and billed at a fraction of the
price after that. Design for it: frozen system prompt, stable tool order, append-only history,
volatile content at the end. It's often the single largest saving for agents, and it's free.

## 2. Exact cache (`ExactCache`)

Same model + same messages + same parameters → reuse the answer. The key is a SHA-256 of
**canonical JSON** (sorted keys), so `{"role", "content"}` and `{"content", "role"}` hash the
same. TTL so stale answers expire. Never wrong; mostly hits on retries, re-renders and eval reruns.
Only for deterministic settings: caching a temperature-1.0 creative answer changes product behaviour.

## 3. Semantic cache (`SemanticCache`)

Embed the query; if a cached query is close enough (cosine ≥ threshold), return its answer.
Catches paraphrases ("how do I reset my password" ≈ "how can I reset my password?").

The risk is the threshold: too low and "how do I *delete* my account" gets the password-reset
answer (the test checks this doesn't happen at our threshold). Rules:
- **Scope** every entry by tenant, model and system-prompt version. Cross-tenant hits leak data
  (tested).
- Only for **stateless, non-personal, non-time-sensitive** requests (FAQ answers, not "what's my
  balance").
- Tune the threshold on labelled pairs (same answer / different answer) like any classifier, and
  monitor wrong-hit reports.

## 4. Routing (`ModelRouter`)

Most traffic is easy. Classify each request and send easy ones to a small model:
- **Heuristics** (`heuristic_difficulty`): length, code, keywords like "debug"/"design". A
  transparent baseline.
- **A small classifier** (a cheap LLM with structured output, or a fine-tuned BERT on labelled
  traffic): better, and measurable.
- Track the split (`router.counts`) and quality per tier in your evals.

## 5. Cascades (`cascade`)

Don't predict difficulty: **try cheap, verify, escalate**:

```
small model ─► accept(answer)? ─yes─► done          (most requests stop here)
                    │ no
                    ▼
             big model ─► done
```

All the quality lives in `accept`: a schema validation (lesson 14), unit tests passing, a
log-probability confidence threshold, or an LLM judge (lesson 21). A cascade costs more and is
slower on escalated requests (two calls), so it pays off when most requests are accepted at the
first tier.

## Other levers

- **Smaller context**: truncate tool outputs, summarise (lesson 10), retrieve less but better
  (lessons 18-19), use subagents (lesson 11).
- **Batch APIs** for offline work (often ~50% cheaper, results within hours).
- **Fewer output tokens**: output costs 3-5x input and dominates latency. "Answer in one
  sentence" is a cost optimisation.
- **Streaming** doesn't reduce cost but cuts *perceived* latency (time to first token).
- **Self-hosting** (vLLM + an open model) wins at high, steady volume; loses on ops cost at low volume.

## Interview questions

1. Your LLM bill doubled last month. How do you investigate and cut it?
2. Design a semantic cache. What can go wrong?
3. Router vs cascade: when would you use each?
4. Estimate monthly cost for 1M requests/day at 2k input / 300 output tokens on a model priced
   $3/$15 per million tokens. What changes with 70% prompt-cache hits? (Use `internals/costs.py`.)

## Exercises

1. Wire `ExactCache` into `ResilientLLM` for tool-less, temperature-0 calls and measure the hit
   rate on an eval rerun.
2. Train a tiny difficulty classifier (logistic regression on hashing-embedder features) on 50
   labelled queries and compare it with the heuristic.
3. Build a cascade for the structured-output ticket classifier (lesson 14): small model first,
   accept if it validates on the first attempt.

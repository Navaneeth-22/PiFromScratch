# Live-coding drills

AI engineering coding rounds rarely ask for a red-black tree. They ask you to build a small piece
of an LLM system in 30-45 minutes, cleanly, with edge cases handled. Each drill below is something
you've already built in this repo. Practise rewriting each **from a blank file, without looking**,
then compare with the reference and the tests.

| # | Drill | Target time | Reference | Edge cases interviewers probe |
|---|---|---|---|---|
| 1 | Agent loop with tool calling | 25 min | `lessons/03_agent_loop.py`, `agent.py` | tool errors as results, iteration cap, multiple tool calls per turn, call-id linking |
| 2 | Retry with exponential backoff + jitter | 15 min | `resilience.py: RetryPolicy` | which errors to retry, Retry-After, cap, max attempts |
| 3 | Token bucket rate limiter | 15 min | `resilience.py: TokenBucket` | refill math, burst capacity, thread safety, injectable clock |
| 4 | Circuit breaker | 15 min | `resilience.py: CircuitBreaker` | half-open trial, what counts as failure |
| 5 | Cosine top-k search | 10 min | `rag/knowledge.py: vector` | normalisation, argpartition vs sort, empty index |
| 6 | BM25 from scratch | 25 min | `internals/bm25.py` | IDF formula, tf saturation, length norm |
| 7 | Reciprocal rank fusion | 5 min | `rag/knowledge.py: rrf` | docs present in only one list |
| 8 | Text chunker with overlap and line numbers | 20 min | `rag/chunking.py` | long lines, overlap progress (no infinite loop), boundaries |
| 9 | Streaming tool-call accumulator | 20 min | `llm.py: complete` | fragments keyed by index, missing ids |
| 10 | JSON extraction + validate-and-repair loop | 20 min | `structured.py` | fences, braces inside strings, retry limit |
| 11 | Exact LRU / TTL cache for LLM calls | 15 min | `routing.py: ExactCache`, `server.py` LRU | canonical keys, TTL, eviction |
| 12 | Recall@k, MRR, nDCG | 15 min | `rag/metrics.py` | k > results, no relevant docs, graded relevance |
| 13 | pass@k estimator | 10 min | `evals/stats.py` | n−c < k, comb overflow (use the product form) |
| 14 | Bootstrap confidence interval | 10 min | `evals/stats.py` | seeding, percentile indices |
| 15 | Softmax + temperature + top-p sampling | 15 min | `internals/sampling.py` | numerical stability (subtract max), T=0 |
| 16 | Scaled dot-product attention with causal mask | 15 min | `internals/attention.py` | mask offsets with a KV cache |
| 17 | Byte-level BPE trainer | 30 min | `internals/bpe.py` | merge order at encode time, UTF-8 boundaries |
| 18 | SSE stream parser / producer | 15 min | `server.py: sse`, `tests/test_platform.py: parse_sse` | multi-line data, event types |
| 19 | Simple MCP stdio server | 20 min | `examples/mcp_demo_server.py` | notifications vs requests, isError vs JSON-RPC error |
| 20 | Secret redaction | 15 min | `security.py: redact` | overlapping patterns, keeping context around redactions |

## How to practise

1. Read the drill name, set a timer, write it in a scratch file with a couple of asserts.
2. Talk out loud while coding (interviewers grade communication): state assumptions, edge cases,
   complexity.
3. Run the repo's tests against your version by temporarily swapping imports.
4. Second pass: make it production-shaped (types, injectable clock, thread safety, docstring).

## What "senior" looks like in these rounds

- You ask about scale and failure behaviour before writing code.
- You make time and randomness injectable so the code is testable (see `TokenBucket(clock=..., sleep=...)`).
- You name the trade-off you're making ("brute force is fine below ~1M vectors; above that, HNSW").
- You write the test first or immediately after.

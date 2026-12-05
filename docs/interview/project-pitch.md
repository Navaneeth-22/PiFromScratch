# Presenting this project in interviews

> **Optional.** You don't have to present this course as a project. Most of this page is still worth
> doing for your own learning: generating your own numbers (the next section) is the fastest way to
> understand how models and retrieval really behave, and every round goes better when you can quote a
> measurement you made. If you build your own project on top of the course code, this page shows how to
> talk about it in a deep-dive round (see also round 4 in [mock-interviews.md](mock-interviews.md)).

A portfolio project only helps if you can talk about it like an engineer: what you built, *why*
each decision, what you measured, and what broke. This page helps you prepare that story.

**Honesty rule:** every number you quote must come from a run you did yourself. Run the eval
suite and the retrieval benchmark against real (free) models, save the result files, and quote
those. Interviewers dig, and a made-up number ends the conversation.

## Before your first interview: generate your own numbers

```bash
# 1. Agent evals on two free models (save both result files)
HERMES_PROVIDER=groq   uv run hermes-lite eval run evals/tasks -n 3
HERMES_PROVIDER=gemini uv run hermes-lite eval run evals/tasks -n 3
uv run hermes-lite eval compare evals/results/<groq>.json evals/results/<gemini>.json

# 2. Retrieval: offline hashing vs a real embedding model (Ollama, free)
uv run python -m hermes_lite.rag.bench
HERMES_EMBEDDINGS=provider HERMES_EMBED_MODEL=nomic-embed-text HERMES_PROVIDER=ollama uv run python -m hermes_lite.rag.bench

# 3. One experiment of your own, e.g. does spotlighting change pass rate? does the review loop save useful memories?
```

Write the results into a short `RESULTS.md` (what you ran, numbers with CIs, what surprised you).
That file is your interview material.

## 30-second version

> "I built a self-improving terminal agent from scratch in Python, modelled on Nous Research's
> Hermes Agent: tool loop, persistent memory, skills it writes itself, and full-text search over
> past sessions. Then I made it production-shaped: retries and provider fallback, OpenTelemetry-style
> tracing, hybrid RAG with an HNSW index I implemented, an eval harness with pass@k and paired
> bootstrap comparisons, a prompt-injection defense layer, an MCP client, and an HTTP API with SSE
> streaming. It runs on free model tiers, and the test suite runs against a fake OpenAI-compatible
> server, so CI needs no keys."

## 2-minute walkthrough (draw this)

```
CLI / HTTP API (SSE) ─► AIAgent.run_conversation ─► ResilientLLM (retries, fallback, tracing) ─► any OpenAI-compatible API
                              │
                              ├─ permission policy ─► tool registry ─► terminal · files · memory · skills · session_search
                              │   (ask/deny in code)                   knowledge_search (hybrid RAG) · delegate_task · MCP tools
                              ├─ redaction + spotlighting of tool output
                              ├─ compression when the context fills
                              └─ after the turn: background review fork ─► memory / skills  (the learning loop)
Everything ─► SQLite (sessions + FTS5, knowledge index) · traces as JSONL · eval harness on top
```

Then pick **one** thing to go deep on, the one you find most interesting: the learning loop, the
eval statistics, the injection defenses, or HNSW.

## Questions you should expect about this project, with the angle to take

1. **"Why build it from scratch instead of using LangChain/LlamaIndex?"** To understand every layer:
   I can explain exactly what goes into the context window and why. In a job I'd use libraries where
   they fit, and now I can evaluate them properly.
2. **"What was the hardest bug?"** Pick a real one from your experience, e.g. a dangling tool call
   after Ctrl+C making the next request invalid (→ `repair_history`), or a secret surviving
   redaction inside tool-call *arguments* (caught by a test).
3. **"How do you know your agent is any good?"** The eval harness: isolated trials, execution-based
   checks, validated graders, pass@k vs pass^k, CIs. Then quote your numbers.
4. **"Why is the system prompt frozen?"** Prompt caching; quote the cost math from `internals/costs.py`.
5. **"How does memory differ from session search?"** Curated, bounded, always in context vs
   unbounded, on demand. Why the hard character limit exists.
6. **"Walk me through what happens when a file contains a prompt injection."** The attack test,
   step by step: spotlighting → model tries the upload → policy asks → denied → model informed;
   secrets were already redacted. Then admit the limits: sandboxing is the real boundary.
7. **"How would you scale the HTTP server to 10k users?"** Postgres, distributed locks/queue,
   per-tenant memory and workspaces, rate limits, job queue for turns (lesson 24's list).
8. **"Hybrid search: did it actually help?"** Your benchmark numbers, including where it *didn't*
   (with the offline embedder, BM25 alone wins at k=3) and why. Showing a negative result, and
   explaining it, is a strong signal.
9. **"What would you do with more time?"** Real embedding benchmark, OTel exporter, sandboxed
   terminal backend, scheduled tasks, Telegram gateway, fine-tuning a small model on passing
   trajectories and measuring it on the eval suite.
10. **"What did you learn that surprised you?"** Prepare one honest answer.

## Resume bullets (fill the brackets from YOUR runs; delete any you can't back up)

- Built a self-improving LLM agent from scratch in Python (tool loop, bounded persistent memory,
  agent-authored skills, SQLite/FTS5 session search), modelled on Nous Research's Hermes Agent;
  [N] tests run in CI against a fake OpenAI-compatible server.
- Designed an agent evaluation harness (isolated trials, execution-based checks, pass@k/pass^k,
  paired bootstrap significance) and used it to compare [models/prompts]: [result with CI].
- Implemented hybrid retrieval (BM25 + embeddings, reciprocal rank fusion, LLM reranking, HNSW
  from scratch); improved hit@3 from [x] to [y] on a labelled benchmark.
- Hardened the agent against indirect prompt injection with output spotlighting, a code-enforced
  permission policy and secret redaction, validated by adversarial tests.
- Added production features: retries with jitter, circuit breaker, provider fallback,
  OpenTelemetry-style tracing, MCP client, and a FastAPI SSE service with bounded concurrency.

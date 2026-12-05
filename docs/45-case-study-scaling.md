# Lesson 45: Case study: Hermes Lite for a million users

This lesson puts Part 8 together the way a system design interview does: requirements, numbers,
architecture, bottlenecks, and what you'd do first. Work through it with the code from lessons
36-44, then present it out loud in under 15 minutes (it's also capstone material, lesson 27).

## Requirements

"Hermes Lite becomes a hosted coding-and-research assistant. 1M registered users, 20% active
daily, ~5 tasks each per day. Chat must feel responsive; tasks can run for minutes."

Clarify before designing (ask these in the interview):

- **Interactive vs background**: chat replies stream; long tasks ("refactor this repo") run as
  jobs with progress updates.
- **SLOs**: p95 TTFT < 2 s for chat; 99.5% of tasks finish without an infrastructure error; tasks
  finish within 15 minutes at p95.
- **Isolation**: users' memories, skills, sessions and files are private; code runs sandboxed.
- **Cost target**: say, under $0.05 per task on average.

## The numbers (lesson 36)

1M tasks/day; an agent averages 8 model calls per task; 6,000 input tokens per call (history
included), 400 output; 40 s per task end to end; peak = 3x average; 80% prompt-cache hits.

```bash
uv run hermes-lite capacity --requests-per-day 1000000 --input 6000 --output 400 --latency 40 \
    --calls 8 --cache-hit 0.8 --tpm-per-key 10000000
```
```
traffic      11.6 req/s average, 34.7 req/s at peak (x3)
concurrency  1,389 requests in flight at peak (Little's law: 34.7/s x 40s)
model calls  16,667 per minute at peak (8 per request)
tokens/min   100,000,000 input + 6,666,667 output at peak
cost         $0.08832/request, $88,320/day, $2,649,600/month ($5,760,000/month without caching)
provider     11 key(s)/quota tier(s) needed at peak
```

Read the output like an interviewer would:

- **$0.088 per task is over budget**, even with 80% caching. Without caching it would be twice as
  much: caching isn't optional at this scale.
- **100M input tokens per minute** at peak: you need a high enterprise tier or several providers.
- **1,389 agent runs in flight**: each holds an agent object, a sandbox and an open stream.

### Getting under the cost target

Same workload on a small model at $0.15/$0.60 per million ($0.075 cached):
`--price-in 0.15 --price-out 0.6 --price-cached 0.075` gives **$0.0062 per task** ($187k/month).
So the design is a **router** (lesson 26): the small model by default, escalating to the strong
model when the task is hard or the small model fails a check (a cascade). If 15% of tasks
escalate, cost is roughly 0.85 × 0.0062 + 0.15 × 0.088 ≈ **$0.018 per task**. Then shrink the
tokens: compression (lesson 10), truncated tool outputs, subagents for wide searches (lesson 42),
and skills that shorten repeated procedures (lesson 7). Track it with budgets (`RunBudget`).

## Architecture

```
                     ┌──────────── API gateway ────────────┐
 clients ── HTTPS ──>│ auth · per-tenant RPM/TPM (L38)      │
   (SSE)             │ request → job or stream              │
                     └──────┬──────────────────────┬───────┘
                            │ chat (stream)         │ tasks (enqueue + id)
                            v                       v
                   ┌──────────────────┐    ┌──────────────────┐
                   │ agent servers    │    │ durable job queue│  leases, idempotency,
                   │ (stateless, N)   │    │ (L39)            │  retries, dead letters
                   └────────┬─────────┘    └────────┬─────────┘
                            │                       │ claim
                            v                       v
                   ┌───────────────────────────────────────────┐
                   │ agent workers: AIAgent + RunBudget (L42)  │
                   │ parallel read-only tools · checkpoints    │
                   └──┬──────────────┬──────────────┬──────────┘
                      v              v              v
             ┌──────────────┐ ┌─────────────┐ ┌───────────────────┐
             │ LLM gateway  │ │ sandboxes   │ │ state             │
             │ fair queue   │ │ (container/ │ │ Postgres: sessions│
             │ router,      │ │ microVM     │ │ object store:     │
             │ cascade,     │ │ pool)       │ │ memory, skills    │
             │ fallback(L15)│ └─────────────┘ │ vector index (L40)│
             │ caches (L26) │                 │                   │
             └──────┬───────┘                 └───────────────────┘
                    v
        providers  +  self-hosted vLLM pool for the small model (L41)
```

Walk through the decisions:

1. **Stateless agent servers.** Sessions in Postgres (the SQLite schema from lesson 8 ports
   directly; FTS5 becomes Postgres full-text search or a search service); memory and skills in
   object storage keyed by user. Any replica can serve any session; per-session ordering via
   sticky routing or a lease (lesson 42).
2. **Two paths.** Chat streams directly (the SSE server from lesson 24). Long tasks go through the
   job queue so deploys and crashes don't lose work; the agent checkpoints after each step and
   resumes on retry.
3. **The LLM gateway** is where most scaling logic lives: per-tenant limits with reserve-then-
   settle, a fair queue with interactive (weight 4) and batch (weight 1) lanes, the router and
   cascade, exact and semantic caches, retries with jitter, provider fallback, usage metering for
   billing, and tracing.
4. **Self-host the small model?** At ~100M input tokens per minute at peak, maybe. Run
   `hermes-lite gpu` and `hermes-lite batching`: an 8B model does a few thousand output tokens/s
   per H100 at full batch, and prefill of 6k-token prompts dominates (prefix caching is essential).
   Compare $/task against the API at **realistic utilisation**, plus the cost of operating it.
5. **Sandboxes** are a capacity pool of their own: 1,389 concurrent runs at peak, though not all
   run code at once. Pre-warm a pool, reuse per session, cap CPU, memory and time, no network by
   default.
6. **Retrieval** (`knowledge_search`, session search): per-user indexes are small, so partition by
   user. A shared corpus (documentation) gets one IVF-PQ or HNSW index with replicas.
7. **The learning loop** (background review, lesson 9) is pure cost with no user waiting on it.
   Run it as low-priority batch jobs, on the small model, or through a batch API at ~50% off.

## Bottlenecks, in the order you'll hit them

1. **Provider TPM limits**, not your servers. Mitigate: caching, routing, more tiers/providers,
   fair queuing so one user can't starve others.
2. **Cost.** Per-task budgets, dashboards by feature, alerts on cost per task.
3. **Tail latency of long tasks**: one slow tool or model call stalls a run. Timeouts everywhere,
   hedged requests for slow providers, parallel tool calls.
4. **Sandbox capacity and cold starts.**
5. **Database write load** from message logging: batch inserts, partition by time, move old
   sessions to cheap storage.

## Reliability and operations

- **SLO dashboards**: TTFT p95, task success rate, queue age, dead-letter count, cost per task.
- **Load test** (lesson 43) every release with open-loop traffic replayed from real logs; find the
  knee; run at 70% of it; autoscale workers on queue depth.
- **Evals as release gates** (lessons 20-21): a router or prompt change that saves 30% cost but
  drops task success 5 points is a regression.
- **Degradation plan**: when the strong model's provider is down, route everything to the
  fallback and tell users; when overloaded, shed background reviews first, then batch jobs, never
  interactive chat.
- **Security at scale** (lesson 22): per-tenant isolation in every store, prompt-injection
  defences on all fetched content, redaction in logs and traces, audit logs for tool calls.

## Your turn

1. Redo the numbers for 10M users. What changes architecturally, not just in quantity?
2. The CFO asks for 50% lower cost next quarter. Give a plan with expected savings per item and
   how you'd verify quality didn't drop.
3. A new feature lets users upload 2,000-page PDFs. Size the ingestion pipeline (embedding cost,
   time, index memory) with lessons 37 and 40.
4. Present this design in 15 minutes to a friend, or to the website tutor (Part 8 on the site), and
   have them interrupt you with "what happens when ... fails?"

Next: [Lesson 46: The forward deployed engineer](46-the-fde-role.md) (Part 9: putting AI to work inside a customer's business)

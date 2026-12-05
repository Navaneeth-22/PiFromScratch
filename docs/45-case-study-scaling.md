# Lesson 45: Case study: Hermes Lite for a million users

**Tools:** `hermes-lite capacity` (lesson 36), `hermes-lite gpu` and `hermes-lite batching` (lesson 41), `hermes-lite loadtest` (lesson 43)

This lesson puts Part 8 together the way a system design interview does: requirements, numbers, architecture,
bottlenecks, and what you'd do first. Every number comes from running this course's own tools, and each design
decision points back to the lesson that measured it. Work through it with the commands, then present it out
loud in under 15 minutes. It's also capstone material (lesson 27).

The structure is the part to learn. In a design interview, the candidates who do well clarify before designing,
estimate before drawing boxes, let the numbers pick the architecture, and name their bottlenecks in the order
they'll hit them. This lesson does each step explicitly.

## What you'll learn

- How to turn a vague prompt into requirements and SLOs you can design against.
- Reading a capacity estimate like an interviewer: what each line implies.
- Where the money goes in an agent workload, and the order of the cost levers.
- An architecture where every box is justified by a number, and the self-host decision done properly.
- Bottlenecks in the order you'll hit them, plus reliability, degradation and security at scale.

## 1. Requirements: clarify before designing

The prompt: *"Hermes Lite becomes a hosted coding-and-research assistant. 1M registered users, 20% active daily,
about 5 tasks each per day. Chat must feel responsive; tasks can run for minutes."*

That's 200k daily users × 5 = **1M tasks a day**. Before drawing anything, ask the questions whose answers change
the design:

- **Interactive or background?** Chat replies stream. Long tasks ("refactor this repo") run as jobs with progress
  updates. Two paths with different SLOs, so this decides the shape of the system.
- **SLOs** (lesson 43): p95 TTFT < 2 s for chat. 99.5% of tasks finish without an infrastructure error. p95 task
  completion < 15 minutes.
- **Isolation**: memories, skills, sessions and files are private per user. Code runs sandboxed.
- **Cost target**: say, an average under **$0.05 per task**, set by the pricing plan.
- **Growth**: design for 3× without re-architecting, and know what changes at 10× (exercise 1).

Write the answers down. Every later decision gets checked against them.

## 2. The numbers

Assumptions, stated out loud so the interviewer can challenge them: an agent averages 8 model calls per task,
each sends 6,000 input tokens (history included) and gets 400 back, a task takes 40 s end to end, peak traffic is
3× average, and 80% of input tokens hit the prompt cache (lesson 42's frozen prefix).

```bash
uv run hermes-lite capacity --requests-per-day 1000000 --input 6000 --output 400 --latency 40 \
    --calls 8 --cache-hit 0.8 --tpm-per-key 10000000
```
<!-- result: lesson45 | worked -->
```
traffic      11.6 req/s average, 34.7 req/s at peak (x3)
concurrency  1,389 requests in flight at peak (Little's law: 34.7/s x 40s)
model calls  16,667 per minute at peak (8 per request)
tokens/min   100,000,000 input + 6,666,667 output at peak
cost         $0.08832/request, $88,320/day, $2,649,600/month ($5,760,000/month without caching)
provider     11 key(s)/quota tier(s) needed at peak
```
<!-- /result -->

Read it line by line, the way an interviewer would:

- **11.6 req/s average, 34.7 at peak.** Not much for a web service. Request rate isn't the hard part here.
- **1,389 runs in flight** (Little's law, lesson 36). Each one holds an agent's state, probably a sandbox, and
  an open stream. That number sizes the worker pool, the sandbox pool and the connection limits.
- **100M input tokens per minute at peak.** This is the hard part. It's far beyond a default provider tier: 11
  quota tiers at 10M TPM each, or several providers. Provider limits are the first bottleneck (section 6).
- **$0.088 per task: over budget**, even with 80% caching, and $5.76M/month without caching. Caching isn't an
  optimisation at this scale, it's a requirement.

### Where the money goes

The default prices are $3 / $15 per million input/output tokens, $0.30 cached. One model call costs:

<!-- result: lesson45 | worked | ignore=1,200 3.00 4,800 0.30 400 15.0 -->
```
uncached input   1,200 × $3.00/M  = $0.00360    33%
cached input     4,800 × $0.30/M  = $0.00144    13%
output             400 × $15.0/M  = $0.00600    54%
per call                            $0.01104  × 8 calls = $0.08832 per task
```
<!-- /result -->

With caching on, **output tokens are the biggest cost**, at a fifth of the input volume. So after caching, the next
levers are fewer calls per task (skills, better planning) and shorter outputs (no restating the plan every step,
compact tool arguments), ahead of more input trimming.

### Getting under the cost target

The same workload on a small model at $0.15 / $0.60 per million ($0.075 cached):

```bash
uv run hermes-lite capacity ... --price-in 0.15 --price-out 0.6 --price-cached 0.075
cost         $0.00624/request, $6,240/day, $187,200/month ($273,600/month without caching)
```

That's 14× cheaper, but a small model fails more hard tasks. So the design is a **cascade** (lesson 26): the small
model by default, escalating to the strong model when the task is classified as hard or the small model fails a
check (tests fail, the judge rejects the answer). If 15% of tasks escalate, and an escalated task pays for *both*
attempts:

<!-- result: lesson45 | worked -->
```
0.00624 (every task tries small first)  +  0.15 × 0.08832 (escalations)  ≈  $0.0195 per task
```
<!-- /result -->

That's under the target, with room to spare. The "with room to spare" depends entirely on the 15%, so it has to be
measured on the eval (lesson 20) rather than assumed, and monitored in production. Then reduce tokens: compression
(lesson 10), truncated tool outputs, subagents for wide searches, skills that shorten repeated procedures (lessons
7 and 42), and `RunBudget` caps so a looping run can't cost $5.

## 3. Architecture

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

Walk through the decisions, each tied to a number or a lesson:

1. **Stateless agent servers.** Sessions in Postgres (the SQLite schema from lesson 8 ports directly; FTS5 becomes
   Postgres full-text search or a search service). Memory and skills in object storage keyed by user. Any replica
   serves any session. Per-session ordering comes from sticky routing or a lease lock, because the in-process lock
   from lesson 24 only works inside one process (lesson 42).
2. **Two paths.** Chat streams directly (lesson 24's SSE server). Tasks take minutes, longer than load-balancer
   timeouts and deploy intervals, so they go through the job queue (lesson 39): a deploy or a crashed worker
   costs one lease of delay, not the task. Workers checkpoint the session after every step and `resume()` on
   retry, so a crash at step 7 doesn't repeat steps 1-6. The queue's write load (34.7 claims/s at peak plus
   heartbeats from 1,389 running jobs every 20 s ≈ 140 transactions/s) is close to lesson 39's measured SQLite
   ceiling, so it runs on Postgres with `SKIP LOCKED`.
3. **The LLM gateway** is where most of the scaling logic lives, because every model call passes through it:
   per-tenant limits with reserve-then-settle (lesson 38), a weighted fair queue with an interactive lane (weight
   4) and a batch lane (weight 1), the router and cascade, exact and semantic caches (lesson 26), retries with
   jitter and provider fallback (lesson 15), usage metering for billing, and tracing (lesson 16). Putting all of
   this in one place means agents can't bypass the limits.
4. **Agent workers** run `AIAgent` with a `RunBudget` that also covers subagents (lesson 42's exercise), parallel
   read-only tools, and tail-sampled tracing.
5. **Sandboxes** are a capacity pool of their own. With up to 1,389 runs at peak, holding 512 MB each would mean
   about 700 GB of RAM, so release sandboxes between turns, keep a warm pool to hide start-up time, cap CPU,
   memory and time, and allow no network by default (lesson 22).
6. **Retrieval.** Per-user indexes (`knowledge_search`, session search) are small, so partition by user: a query
   touches one partition, there's no scatter-gather tail (lesson 40), and deleting a user drops a partition. A
   shared documentation corpus gets one IVF-PQ or HNSW index with replicas.
7. **The learning loop** (background review, lesson 9) has no user waiting on it, so it's pure cost. Run it as
   low-priority batch jobs, on the small model, or through a batch API at a discount. It's the first thing to
   shed under load.

## 4. Self-host the small model? Do the arithmetic

The small model serves most traffic, so would running it ourselves be cheaper than $187k/month? Size it for the
peak with lesson 41's calculator, using contexts of 8k tokens and 6k-token prompts:

```bash
uv run hermes-lite gpu --model 8b --gpu h100 --context 8192 --prompt 6000
KV capacity    427,246 tokens = 52 sequences of 8,192 tokens
decode         142 tok/s for one user; 2,777 tok/s total at full batch
prefill        243 ms for a 6,000-token prompt
```

<!-- result: lesson45 | analytical | ignore=6.67 100 989 3.50 720 0.85 20 -->
> **Analytical.** Lesson 41's calculator (datasheet specs, assumed efficiencies, an assumed $3.50/h): a sizing sketch, not a quote.

```
decode at peak:   6.67M output tokens/min = 111k tok/s  ÷ 2,777 per H100  = 40.02 → 41 H100s
prefill at peak:  20% of 100M input tokens/min are uncached = 333k tok/s
                  ÷ ~24.7k tok/s per H100 (2 × 8e9 FLOPs per token at 40% of 989 TFLOPS)  = 13.5 → 14 H100s
total             = 55 H100s at peak  ×  $3.50/h  ×  720 h  ≈ $139k/month if sized for peak all month
API (small model, the 85% that doesn't escalate):  0.85 × $187k ≈ $159k/month
```
<!-- /result -->

It's roughly **break-even**, which is a real answer: self-hosting isn't clearly better here. Autoscaling toward
the average (a third of peak) would cut GPU cost, but GPU replicas take minutes to start (lesson 43), so in
practice you keep a lot of headroom. Add on-call, upgrades, evals for every model change, and redundancy. Also note
the prefill line assumes an 80% prefix-cache hit rate on *your* servers. That only happens if a session's requests
keep reaching the GPU that holds its KV cache, which needs cache-aware sticky routing. Without it, prefill needs
5× the GPUs. The decision: **use the API now**, and revisit when volume grows 3-5× or a fine-tuned model
(lesson 25) makes self-hosting necessary anyway.

## 5. Data at scale

- **Message log**: about 17 messages per task (user, 8 assistant, 8 tool results) is 17M rows a day, around 600
  inserts/s at peak. Postgres handles that, but tool outputs make rows big: at 2 KB average that's about 34 GB a
  day, 1 TB a month. Partition by time, batch inserts, move old sessions to object storage, and set a retention
  policy users are told about.
- **Embeddings**: per-user knowledge bases are small, but they're embedded on upload, which is a batch workload
  through lesson 37's runner with a provider batch API.
- **Privacy**: every store is keyed by tenant, every query is filtered by tenant *inside* the search (lesson 40),
  and logs and traces are redacted (lesson 22).

## 6. Bottlenecks, in the order you'll hit them

1. **Provider TPM limits**, long before your own servers: 100M tokens/min at peak. Mitigate with caching, routing
   to the small model, more tiers and providers, and fair queuing so one user can't starve the rest (lesson 38).
2. **Cost.** At $88k/day on the strong model alone, a 10% regression is $260k a month. Per-task budgets, a
   dashboard of cost per task by feature, and alerts on cost per task, not just total spend.
3. **Tail latency of long tasks.** Tails compound across the 8+ calls in a task: 1 − 0.95^8 = 34% of tasks hit at
   least one p95 call (lesson 43). Timeouts everywhere, hedged requests for slow providers, parallel tool calls.
4. **Sandbox capacity and cold starts**: warm pools, release between turns.
5. **Database write load** from message logging and the job queue: batching, time partitions, Postgres for the
   queue.

## 7. Reliability and operations

- **SLO dashboards**: TTFT p95, task success rate, queue age, dead-letter count, cost per task, stop reasons.
- **Load test every release** (lesson 43) with open-loop traffic replayed from real logs, varied prompts so caches
  don't flatter the results, find the knee, run at 70% of it, and autoscale workers on queue age.
- **Evals as release gates** (lessons 20-21): a router or prompt change that saves 30% of cost but drops task
  success by 5 points is a regression. Check the escalation rate specifically, since the cost model depends on it.
- **Degradation plan**, decided in advance: if the strong model's provider is down, route everything to the
  fallback and tell users. If overloaded, shed background reviews first, then batch jobs, and never interactive
  chat. The fair queue's lanes make that order mechanical.
- **Security at scale** (lesson 22): per-tenant isolation in every store, prompt-injection defences on all
  fetched content, redaction in logs and traces, audit logs for tool calls, and sandboxes as the blast-radius
  limit.

## 8. Presenting it

A 15-minute structure that works:

1. **Requirements and SLOs** (2 minutes): restate, clarify, write down the targets.
2. **Numbers** (3 minutes): the capacity output, what each line implies, the cost breakdown.
3. **Architecture** (5 minutes): the diagram, top to bottom, each box with the number that justifies it.
4. **Bottlenecks and trade-offs** (3 minutes): the list in section 6, the self-host arithmetic, the cascade's
   dependence on the escalation rate.
5. **Operations** (2 minutes): SLOs, load tests, eval gates, the degradation order.

Interviewers interrupt with "what happens when X fails?". The answers are in the design: a worker dies → the lease
expires and another worker resumes from the checkpoint (lesson 39); a provider goes down → circuit breaker and
fallback (lesson 15); a tenant floods you → per-tenant limits and fair queuing (lesson 38); a deploy happens →
stateless servers, queued tasks, graceful shutdown; a cost spike → budgets and alerts.

## Common mistakes

- **Drawing boxes before doing arithmetic.** The 100M tokens/min line, not the 34.7 req/s line, decides the
  design.
- **Assuming the cascade's savings.** At 15% escalation it's $0.0195 per task. At 40% it's $0.0416. Measure it.
- **Forgetting that escalated tasks pay twice.** The small attempt still costs money.
- **"Self-host to save money" without utilisation and cache affinity.** It came out roughly break-even here.
- **One path for everything.** Minute-long tasks on the chat path die on the first deploy.
- **No degradation order.** Under overload, something must give, and it shouldn't be decided during the
  incident.

## Key takeaways

- Clarify, estimate, then design. The numbers pick the architecture: token throughput and cost dominate this
  workload, not request rate.
- With caching on, output tokens are the largest cost. Fewer calls and shorter outputs come next.
- A cascade with a measured escalation rate gets a $0.088 task to about $0.02.
- Two paths: streaming for chat, a durable queue with checkpoints for tasks. Stateless servers, state in Postgres
  and object storage.
- The LLM gateway centralises limits, fair queuing, routing, caching, fallback and metering.
- Self-hosting needs real utilisation and cache-aware routing, and here it's only break-even.
- Name the bottlenecks in order (provider TPM, cost, tail latency, sandboxes, database) and have a degradation
  plan.

## Your turn

1. **Redo the numbers for 10M users.** What changes architecturally, not just in quantity? (Hints: provider
   quotas become negotiations or multi-provider routing; self-hosting moves from break-even to likely; the
   database needs sharding by tenant; regional deployment for latency and data residency.)
2. **The CFO asks for 50% lower cost next quarter.** Give a plan with expected savings per item (escalation rate,
   output tokens, calls per task, cache hit rate, batch APIs for background work) and how you'd check on the eval
   that quality didn't drop.
3. **A new feature lets users upload 2,000-page PDFs.** Size the ingestion pipeline (embedding cost, time, index
   memory) with lessons 37 and 40.
4. **Change one assumption and redo the cost section**: 20 calls per task instead of 8, or a 50% cache hit rate.
   Which lever matters most now?
5. **Present this design in 15 minutes** to a friend, or to the tutor on the course website, and have them
   interrupt with "what happens when ... fails?".

## Capstone for Part 8

You've finished Part 8. Now build it yourself: **[a durable, fair, load-tested agent job platform](capstones/08-agent-job-platform.md)**.
Durable jobs with checkpoints, fair scheduling between tenants, backpressure, a capacity model written before the load test, and chaos tests that kill workers.
No starter code: design it, build it in your own repository, and submit it for review
([how reviews and help work](capstones/REVIEWING.md)).

Next: [Lesson 46: Workflow patterns](46-workflow-patterns.md)

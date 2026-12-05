# Capstone 8: A durable, fair, load-tested agent job platform

> **After Part 8** · **Time:** 3 weeks part-time · **Builds on lessons** 36-45 (capacity planning,
> async concurrency, rate limits and fairness, durable queues, SLOs and load testing), plus 15 and
> 24 · **Rules:** [capstones README](README.md)

## Why this project

Agents don't fit the request-response model. A research or coding agent can run for ten minutes,
call a model fifty times, and crash halfway. Thousands of users share the same provider rate
limit, and one customer submitting 10,000 jobs must not starve everyone else. Every company
running agents for many users builds the system underneath: durable jobs, fair scheduling,
backpressure and crash recovery.

You'll build that system, **predict its capacity on paper first**, then load-test it and **kill
workers on purpose** to prove that no job is lost and no side effect happens twice. This is a
distributed-systems project with LLM-shaped constraints, and it's the strongest answer you can
give to "how would you scale this to a million users?"

## What you're building

A service where tenants submit long-running jobs and get results:

```bash
curl -X POST localhost:8000/v1/jobs -H "Authorization: Bearer tenant-a-key" \
     -H "Idempotency-Key: 7c1e..." -d '{"type": "research", "input": {"topic": "..."}, "priority": "interactive"}'
# → 202 {"job_id": "j_123", "status": "queued"}

curl localhost:8000/v1/jobs/j_123/events      # SSE: progress per step, then the result
```

Parts:
- **API servers** (stateless, run at least two replicas): accept jobs, stream progress, shed load.
- **A durable queue** in Postgres (`SELECT ... FOR UPDATE SKIP LOCKED`) or Redis Streams.
- **Async workers** that run jobs step by step: a job is a sequence of LLM calls and tool calls,
  for example your capstone 1 agent, or a "summarise these 200 documents" map-reduce.
- **Redis** for distributed rate limits.
- **A mock LLM provider** with realistic latency (for example lognormal) and its own rate limit,
  so load tests cost nothing.
- `docker compose up` starts everything, including Prometheus and Grafana.

## Rules for this capstone

- **Allowed:** FastAPI or similar, `asyncpg` or `psycopg`, `redis-py`, `prometheus-client`,
  OpenTelemetry, k6 or Locust, Docker Compose, Kubernetes (stretch).
- **Not allowed:** Celery, RQ, Dramatiq, Temporal, Hatchet, Inngest, or any job queue or workflow
  engine. You're building one. DESIGN.md must still explain when you'd choose Temporal over what
  you built, because in production that's often the right call.

## Milestones

### M1: A durable queue with leases
At-least-once delivery: a worker takes a job with a lease (visibility timeout), renews it with
heartbeats while it works, and the job goes back to the queue if the lease expires. Retries with
backoff, a dead-letter queue after N failures, and idempotency keys on submission.

**Done when**
- [ ] Submitting the same idempotency key twice returns the same job, even when both requests
      arrive at the same moment on different replicas (test it).
- [ ] A worker that dies mid-job loses its lease, and another worker picks the job up.
- [ ] A slow worker whose lease expired can't overwrite the result of the worker that took over
      (fencing tokens or equivalent), and a test proves it.

### M2: Steps, checkpoints and exactly-once effects
Jobs run as steps, and each finished step's output is checkpointed. After a crash, the job resumes
from the last checkpoint: finished LLM calls aren't paid for again. Side effects (for example
"send the result to this webhook") happen exactly once, using an idempotency ledger.

**Done when**
- [ ] Killing a worker at a random step and restarting produces the same final result with no
      repeated finished steps (count the mock provider's calls).
- [ ] The webhook receives each result exactly once, under crashes, in a test that runs many times.

### M3: Fairness between tenants
Per-tenant concurrency limits and tokens-per-minute budgets (distributed token buckets, made atomic
with a Redis Lua script or equivalent). Weighted fair scheduling between tenants, for example
deficit round robin. Priority tiers: interactive jobs before batch jobs.

**Done when**
- [ ] One tenant submitting 10,000 jobs doesn't stop another tenant's jobs from starting promptly
      (this is an experiment in the measurement section).
- [ ] Batch jobs aren't starved forever by a steady stream of interactive ones (aging, or reserved
      capacity), and DESIGN.md explains your choice.

### M4: Backpressure and the shared provider limit
All workers share one provider rate limit. Workers adapt their concurrency to the provider's
responses (for example AIMD: increase slowly, halve on a 429). When the queue gets too deep or too
old, the API rejects new work with 429 and `Retry-After` rather than accepting jobs it can't finish
in time.

**Done when**
- [ ] With the mock provider's limit below the offered load, the provider's 429 rate stays low and
      throughput stays near the limit, rather than collapsing into retries.
- [ ] Load shedding keeps admitted jobs within their SLO when overloaded (shown in the load test).

### M5: SLOs, metrics and the capacity model
Define SLOs, for example "95% of interactive jobs start within 10 s" and "99.9% of jobs complete".
Metrics and a Grafana dashboard for them. Then **before load testing**, write the capacity model:
from the mock provider's latency distribution, the steps per job and the provider's rate limit,
use Little's law to predict maximum throughput, the workers needed, and where the bottleneck will be.

**Done when**
- [ ] CAPACITY.md has the model and its predictions, committed *before* the load-test results
      (the git history shows it).
- [ ] Burn-rate alert rules for your SLOs, committed as Prometheus rules.

### M6: Load and chaos testing
**Done when**
- [ ] The experiments below are reproducible from one command each.

## The measurement

**Experiment 1: does the model predict reality?** Scale workers 1 → 2 → 4 → 8 → 16 and ramp the
load. Plot throughput and queue wait against offered load. Compare the measured saturation point
with your prediction, aiming to be within 20%. If you're not, explain what the model missed.

**Experiment 2: noisy neighbour.** Tenant A floods the system; tenant B submits at a steady,
modest rate. Report B's p95 time-to-start with fair scheduling and with plain first-in-first-out.

| Scheduler | Tenant B p95 time-to-start | Tenant B SLO met? | Tenant A throughput |
|---|---|---|---|
| FIFO | | | |
| Weighted fair | | | |

**Experiment 3: chaos.** Under sustained load, `kill -9` a random worker every 10 seconds, restart
Redis once, and restart one API replica. Run at least 10,000 jobs.

| Result | Value |
|---|---|
| Jobs submitted / completed / lost | / / 0 |
| Duplicate webhook deliveries | 0 |
| Repeated LLM calls for already-finished steps | 0 |
| p95 job latency, with chaos vs without | |

## Stretch goals (one is needed for Portfolio-ready)
- **Kubernetes** with autoscaling on queue depth (KEDA or a custom metric). Show it scaling up
  under load and back down.
- **Cancellation and deadlines** that propagate: cancelling a job stops its in-flight LLM call.
- **Cost controls:** per-tenant spending caps enforced *during* a job (stop at the step that would
  exceed the cap), and a report of spend per tenant.
- **A second queue backend** (Postgres and Redis Streams) behind one interface, with a benchmark
  comparing them.

## Where people get stuck
- A worker's heartbeat is delayed by a long garbage collection pause, and its lease expires while
  it's still working. What happens next, step by step?
- The idempotency check and the insert are two statements. What happens when two requests run them
  at the same moment?
- Your token bucket is in Redis, and each LLM call needs one round trip to it. What does that do to
  throughput, and how would you batch it?
- Adding workers stopped increasing throughput at 6. How do you find out what's saturated?
- Your chaos test passed 10 times. Why might it still be wrong?

## Questions the review (and interviews) will ask
1. Why at-least-once plus idempotency, rather than exactly-once delivery?
2. Walk me through what happens when a worker dies mid-step, from the lease expiring to the job
   finishing.
3. How does weighted fair scheduling work, and what does it cost compared with FIFO?
4. How did your capacity prediction compare with the measurement? What did you learn from the gap?
5. Where's the bottleneck in your system, and what would you change for 100× the load?
6. When would you use Temporal instead of this?
7. How do you deploy a new worker version without losing or breaking running jobs?

## Resume bullet (fill in your numbers)
> Built **&lt;name&gt;**, a multi-tenant platform for long-running LLM agent jobs: a Postgres
> SKIP LOCKED queue with leases, fencing and step checkpoints, Redis token-bucket rate limits,
> weighted fair scheduling and adaptive concurrency. Load-tested to **N** jobs/min with p95 queue
> wait **X s**; my capacity model predicted the limit within **Y%**; chaos tests killing a worker
> every 10 s lost **0** of **10,000+** jobs.

## Getting started
1. Write the mock provider and a trivial job type (three steps of "call the model") first.
2. Build M1 with tests that kill workers, before adding anything else; it's the foundation.
3. Write CAPACITY.md as soon as you know the job shape. Committing a prediction before measuring is
   what makes the result convincing.

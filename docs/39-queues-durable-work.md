# Lesson 39: Queues and durable long-running work

**Code:** [`scaling/jobs.py`](../hermes_lite/scaling/jobs.py) · **Tests:** `tests/test_scaling.py` (`test_job_*`, `test_workers_*`)

An agent task can run for 10 minutes. Doing that inside one HTTP request is fragile: load
balancers cut idle connections at 60-300 s, phones lose signal, and every deploy restarts your
servers mid-task. At scale, something is always restarting. The standard architecture:

```
client --POST /tasks--> API --enqueue--> [ durable queue ] <--claim-- worker pool --> LLM, tools
   ^                     |  returns job id immediately                    |
   +---- poll GET /tasks/{id}  or  stream events (SSE / websocket) <-------+  progress, result
```

The API stays fast and stateless; workers scale independently, by queue depth; a crashed worker's
job is picked up by another. `jobs.py` implements the queue on SQLite in ~200 lines with the same
semantics as SQS, Celery, RQ, Sidekiq and Postgres `SKIP LOCKED` queues.

## The five ideas

**1. Leases (visibility timeout).** `claim()` doesn't remove a job; it marks it `running` with
`lease_until = now + lease_s`. If the worker dies, the lease expires and the next `claim()` picks
the job up again. Long jobs call `heartbeat()` to extend their lease while they're alive
(`run_worker` passes the handler a heartbeat function). Choose the lease to be several heartbeat
intervals long, so one slow heartbeat doesn't cause a duplicate.

**2. Claiming must be atomic.** Two workers must never claim the same job. `claim()` runs the
SELECT and the UPDATE inside one `BEGIN IMMEDIATE` transaction, which holds the write lock. In
Postgres you'd write `SELECT ... FOR UPDATE SKIP LOCKED`, so workers skip rows others have locked
instead of waiting for them.

**3. At-least-once delivery, so handlers must be idempotent.** A worker can finish the work and
crash before `complete()` is recorded; the job then runs again. Exactly-once delivery isn't
achievable over an unreliable network; exactly-once *effects* are, if handlers are idempotent:

- check before acting ("is the PR already opened?"); upsert instead of insert;
- pass an idempotency key to external APIs (payment providers support this);
- store outputs keyed by job id, so a rerun overwrites rather than duplicates.

On the producer side, `enqueue(..., idempotency_key="req-123")` returns the existing job if the
client retries its submit after a timeout, instead of starting the work twice.

**4. Fencing.** A worker pauses (a 40 s GC pause, a network partition). Its lease expires, worker
B claims the job, then A wakes up and calls `complete()` with a stale result. To prevent this,
every claim increments `attempts`, and `complete`, `fail` and `heartbeat` succeed only if
`(worker, attempt)` still matches the row; otherwise they raise `StaleLease`. The attempt number
is a **fencing token**, the same idea distributed locks use (`test_expired_lease_is_reclaimed_and_zombie_is_fenced`).

**5. Retries with backoff, then a dead-letter state.** Transient failures (a 503, a timeout)
re-queue the job with exponential backoff and jitter, via `run_after`. After `max_attempts`, or
immediately for errors marked non-retryable (bad input), the job goes to `dead`. Without a
dead-letter state, one **poison message** retries forever and burns money. Dead jobs are
inspected by a human and replayed with `requeue_dead()` once the cause is fixed. A crash on the
final attempt also dead-letters, and `claim()` skips past it to the next ready job
(`test_crash_on_final_attempt_is_dead_lettered`).

## Durable workflows: beyond one job

An agent run is really many steps: call the model, run a tool, call the model... If the job
crashes at step 9 of 12, rerunning from step 1 re-pays for 8 model calls and may repeat side
effects. Two options:

- **Checkpoint**: persist the conversation after every step (Hermes Lite's session DB already
  does, lesson 8) and make the job "resume session X" rather than "run task X". `AIAgent.resume()`
  plus `repair_history()` is exactly this.
- **Durable execution engines** (Temporal, Restate, DBOS, Inngest, AWS Step Functions) record
  every step's result; on a retry, completed steps replay from the log instead of re-running.
  Each step must be deterministic or wrapped as an "activity" whose result is recorded.

## Operating a queue

- **Scale workers on queue depth and age** (oldest job waiting), not CPU: the workers are idle,
  waiting on the LLM.
- **Separate queues** for interactive vs batch work, or the fair queue from lesson 38.
- **Alert on**: oldest-job age, dead-letter count, retry rate.
- **Graceful shutdown**: on deploy, stop claiming, finish or release current jobs. The lease is
  the safety net if you can't.
- SQLite handles one machine; across machines use Postgres (`SKIP LOCKED`), Redis streams, SQS,
  Kafka or RabbitMQ. The semantics in this lesson carry over unchanged.

## Interview questions

1. Design the backend for "the user asks the agent to refactor a repo; it takes 15 minutes."
2. What's a visibility timeout? What happens if it's shorter than the job?
3. Why is exactly-once delivery impossible, and how do you get exactly-once effects anyway?
4. What is a fencing token? Describe the failure it prevents.
5. What's a poison message, and how do you stop one from taking down the pipeline?

## Exercises

1. Add `/v1/tasks` endpoints to `server.py`: POST enqueues an agent run (honouring an
   `Idempotency-Key` header), GET returns status and result; run workers with `run_worker`.
2. Make the agent handler checkpoint: store the session id on the job, and resume it on retry.
3. Add priorities: a `priority` column, and claim by `priority DESC, run_after`. What could starve?

Next: [Lesson 40: Retrieval at scale: compression, IVF and sharding](40-retrieval-at-scale.md)

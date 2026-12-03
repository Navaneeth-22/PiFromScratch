# Lesson 39: Queues and durable long-running work

**Code:** [`scaling/jobs.py`](../hermes_lite/scaling/jobs.py) · **Tests:** `tests/test_scaling.py` (`test_job_*`, `test_expired_lease_*`, `test_retries_then_dead_letter`, `test_crash_on_final_attempt_*`, `test_workers_*`)

An agent task can take 10 minutes. If you run it inside one HTTP request, it breaks easily. Load balancers cut
idle connections after 60-300 s, phones lose signal, and each deploy restarts servers in the middle of tasks.
At scale something is always restarting, so a request that must stay up for 10 minutes will eventually fail.
The standard fix is to separate *accepting* the work from *doing* it:

```
client --POST /tasks--> API --enqueue--> [ durable queue ] <--claim-- worker pool --> LLM, tools
   ^                     |  returns job id immediately                    |
   +---- poll GET /tasks/{id}  or  stream events (SSE / websocket) <-------+  progress, result
```

The API stays fast and stateless. Workers scale on their own, based on how deep the queue is. When a worker
crashes, another one picks up its job. `jobs.py` builds that queue on SQLite in about 200 lines. Its semantics
are the same ones SQS, Celery, RQ, Sidekiq and Postgres `SKIP LOCKED` queues share. Every number below comes
from running it: with a fake clock for the timing stories, and with real worker processes (including one that
crashes) for the concurrency stories.

## What you'll learn

- The job lifecycle as a state machine, and the one table that stores it.
- Leases (visibility timeouts) and heartbeats: how a crashed worker's job comes back.
- Why claiming must be atomic. Measured: what goes wrong without `BEGIN IMMEDIATE`.
- At-least-once delivery, and why it forces idempotent handlers.
- Fencing tokens: stopping a "zombie" worker from overwriting a newer result, and where fencing stops working.
- Retries with full-jitter backoff, poison messages and the dead-letter state.
- Durable workflows: checkpointing an agent run so a crash at step 9 doesn't repeat steps 1-8.
- Operating a queue: what to scale on, what to alert on, how far SQLite goes.

## 1. One table, four states

The whole queue is one table:

```sql
CREATE TABLE jobs (
    id TEXT PRIMARY KEY, queue TEXT, payload TEXT,
    idempotency_key TEXT UNIQUE,
    status TEXT,              -- queued | running | done | dead
    attempts INTEGER, max_attempts INTEGER,
    run_after REAL,           -- not before this time (delays, backoff)
    lease_until REAL, worker TEXT,
    result TEXT, error TEXT, created_at REAL, updated_at REAL);
CREATE INDEX idx_jobs_ready ON jobs(queue, status, run_after);
```

The state machine it stores:

```
            enqueue                claim (attempts += 1)
  (new) ──────────────► queued ─────────────────────────► running ──complete──► done
                          ▲  ▲                              │  │
                          │  └──── fail (retryable,         │  │ lease expires
                          │        attempts < max)          │  │ (worker died)
                          │        run_after = now+backoff ◄┘  └──► claimable again
                          │                                         (or dead, if it
           requeue_dead   │      fail (non-retryable,               was the last attempt)
           (operator)     │      or attempts == max)
                          └─────────────── dead ◄───────────────────
```

Two design decisions are worth noticing before any code runs:

- **A claimed job isn't removed.** It moves to `running` with a deadline. Removing it would lose the job if
  the worker died. Keeping the row and adding a deadline is what makes recovery possible.
- **`attempts` counts claims, not failures.** A worker that crashes never calls `fail()`, but its claim still
  counted. So a job that crashes its worker every time still runs out of attempts. This matters for poison
  messages (section 6).

The index `(queue, status, run_after)` matches the claim query exactly: "this queue, ready status, due by now,
oldest first". Without it, every claim would scan the table.

## 2. The producer side: `enqueue` and idempotency keys

```python
def enqueue(self, queue, payload, idempotency_key=None, max_attempts=5, delay_s=0.0) -> str:
    with self._tx() as c:
        if idempotency_key:
            row = c.execute("SELECT id FROM jobs WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
            if row:
                return row["id"]
        job_id = uuid.uuid4().hex
        c.execute("INSERT INTO jobs (...) VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?)", (...))
        return job_id
```

Here is the failure it prevents. The client sends `POST /tasks`. The server enqueues the job, and then the
response is lost (a timeout, a dropped mobile connection). The client can't tell whether the job was created,
so it retries. Without a key, two agents now refactor the same repo. With the key, the second submit returns
the first job's id:

```
a = enqueue("agent", {"task": "refactor"}, idempotency_key="req-123")
b = enqueue("agent", {"task": "refactor"}, idempotency_key="req-123")
a == b → True      stats → {'queued': 1}
```

The check and the insert happen inside one write transaction, and the column is also `UNIQUE`. So two retries
that arrive at the same moment still can't both insert. The key must come from the **client**, generated once
per user intent (a UUID created when the user pressed the button). If the server generates it, every retry gets
a new key and the protection is gone. Here keys never expire. Production APIs usually keep them for a window
(Stripe keeps them for 24 hours), so the table doesn't grow forever and a deliberate resubmit days later still
works.

## 3. Leases: how a dead worker's job comes back

`claim()` takes the oldest job that is ready. A job is ready in one of two cases:

```sql
SELECT ... FROM jobs WHERE queue = ? AND
  ((status = 'queued'  AND run_after   <= :now)     -- waiting and due
or (status = 'running' AND lease_until <  :now))    -- claimed, but the owner went silent
ORDER BY run_after, rowid LIMIT 1
```

and marks it `running` with `lease_until = now + lease_s`. SQS calls this the **visibility timeout**: the job
stays in the queue but is invisible to other workers until the lease ends. A worker proves it is alive by
calling `heartbeat()`, which pushes `lease_until` forward. `run_worker` passes the handler a heartbeat function
for this.

The fake-clock run, with a 60 s lease:

```
A claims attempt 1, lease_until = now + 60
t+30  B tries to claim       → None          (A's lease is still valid)
t+61  B tries to claim       → attempt 2     (A's lease expired; B takes over)
```

Now with real processes. There are 200 jobs of 10 ms each, a 1 s lease, and 4 worker processes. One worker runs
`os._exit(1)` partway through its 5th job, after doing the work and before `complete()`:

```
workers=1 crash=0: {'done': 200} in 3.08s; executions=200; ran twice={}
workers=4 crash=0: {'done': 200} in 0.79s; executions=200; ran twice={}
workers=4 crash=5: {'done': 200} in 1.14s; executions=201; ran twice={16: 2}
```

The crash cost one duplicate execution: job 16 ran twice. The run took about 0.35 s longer, because
three workers did the rest of the work instead of four and job 16 couldn't be reclaimed until its 1 s lease
ran out. Nobody restarted anything, and no job was lost.

**Choosing the lease length** is a trade-off:

| Lease | If a worker dies | If a worker is just slow |
|---|---|---|
| short (10 s) | job resumes quickly | a GC pause or slow LLM call loses the lease → duplicate work |
| long (30 min) | job sits stuck for up to 30 min | safe |
| medium + heartbeats every lease/3 | resumes within one lease | only lost if *several* heartbeats in a row fail |

The usual answer is the third row. A 60 s lease with a heartbeat every 20 s survives one or two missed
heartbeats. Recovery after a real crash still takes about a minute, not half an hour. The heartbeat must come
from the code doing the work, inside the agent loop between steps. A separate timer thread would keep
heartbeating even when the work is stuck in an infinite loop, which defeats the point.

Note the `ORDER BY run_after`: a reclaimed job keeps its original `run_after`, so it sorts ahead of newer
work. Crashed jobs get resumed first instead of waiting at the back of the queue.

## 4. Claiming must be atomic

Two workers must never claim the same job. The claim is a read (find a ready job) followed by a write (mark it
mine). If both workers read before either writes, both get the job. `_tx` prevents this:

```python
@contextmanager
def _tx(self):
    conn = self._connect()
    try:
        conn.execute("BEGIN IMMEDIATE")   # take the write lock BEFORE the SELECT
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK"); raise
        conn.execute("COMMIT")
    finally:
        conn.close()
```

To see why it matters, here is a measurement. 4 processes claim from 300 queued jobs until the queue is empty,
first with the real `_tx`, then with two broken variants (the same experiment as lesson 38's rate limiter):

| `_tx` variant | Claims | Distinct jobs | Jobs claimed 2+ times | `database is locked` errors |
|---|---|---|---|---|
| `BEGIN IMMEDIATE` (the real code) | 300 | 300 | 0 | 0 |
| no transaction (autocommit per statement) | 343 | 300 | **35** | 0 |
| plain `BEGIN` (deferred) | 300 | 300 | 0 | **3,850** |

(A second run gave 339 / 37 duplicates and 5,268 errors. The exact counts vary between runs; the pattern
doesn't.)

- **No transaction:** SELECT and UPDATE are separate. Two workers read the same row, both update it, and both
  run the job. More than 1 job in 10 would have run twice, and every one of those is a duplicate LLM bill and
  maybe a duplicate side effect.
- **Deferred `BEGIN`:** the transaction starts as a reader and tries to become a writer at the UPDATE. If
  another writer committed in between, SQLite refuses with "database is locked" right away. The busy timeout
  doesn't help here, because waiting can't make a stale read fresh. The workers retried in a loop, so the
  result was correct, but it took thousands of errors to get there.
- **`BEGIN IMMEDIATE`** takes the write lock first, so a claim waits its turn (up to `timeout=30`) and then
  reads fresh data. It is correct and gives no errors.

Postgres does this differently: `SELECT ... FOR UPDATE SKIP LOCKED` locks the chosen row, and other workers
**skip** locked rows instead of waiting on them. N workers then claim N different jobs at once, with no single
queue-wide lock. SQLite has only one writer at a time, so serialising claims is the best it can do.

**What that costs.** One worker running empty jobs measured about 5 ms per claim + complete (4.7-5.5 ms over
500 jobs). Each `_tx` opens a connection, sets WAL mode and commits to disk. That is why one worker took
3.08 s for 200 × 10 ms of work: 2.0 s of work plus about 1 s of queue bookkeeping. With all writes serialised,
the queue tops out at roughly 200 claim+complete cycles per second. For agent jobs that run for seconds or
minutes, the overhead is negligible. For millions of tiny jobs it would be the bottleneck, and those belong in
a different system (section 8).

## 5. At-least-once delivery, and why handlers must be idempotent

Look at the crash run again: job 16 ran twice. The worker did the work and died before `complete()` was
recorded. The queue had no way to know the work was done, so it ran the job again. **Every queue that survives
crashes does this.** Delivery is *at least once*.

Exactly-once *delivery* is impossible over an unreliable network. The worker either records completion before
doing the work (then a crash in between loses the work: at most once) or after it (then a crash in between
repeats it: at least once). No ordering of "do it" and "record it" closes that gap. This is the Two Generals
problem in a different form.

What you *can* get is **exactly-once effects**: make running a job twice have the same outcome as running it
once.

| Side effect | Making it idempotent |
|---|---|
| open a pull request | check first: "is there already an open PR from branch `job-<id>`?" |
| insert a database row | upsert keyed by job id instead of a plain insert |
| charge a card, send an email via an API | pass an idempotency key (the job id) to the provider |
| write an output file | name it by job id, so a rerun overwrites it instead of adding a copy |
| post a chat message | include the job id in metadata; skip if already posted |
| call the LLM | can't be undone, only made cheaper: checkpoint (section 7) so a rerun doesn't repeat it |

The job id is the natural key for all of these: it is stable across every attempt of the same job.

## 6. Fencing: the zombie worker

Leases bring a new problem. Worker A claims a job, then *pauses* without dying: a 40 s GC pause, a laptop lid
closed, a network partition. Its lease expires and B claims the job. Then A wakes up, unaware of any of this,
and calls `complete()` with its result. If that call succeeds, A's stale result overwrites B's work, or B's
result later overwrites A's, depending on timing.

The fix is a **fencing token**. Every claim increments `attempts`, and the attempt number goes into the
`ClaimedJob`. Every later write checks that the row still belongs to that exact claim:

```python
def _owned(self, c, job):
    row = c.execute("SELECT status, worker, attempts FROM jobs WHERE id=?", (job.id,)).fetchone()
    if not row or row["status"] != "running" or row["worker"] != job.worker or row["attempts"] != job.attempt:
        raise StaleLease(f"job {job.id} attempt {job.attempt} is no longer owned by {job.worker}")
```

`heartbeat`, `complete` and `fail` all call it inside the same transaction as their write. From the fake-clock
run, continuing the story from section 3:

```
A complete  → StaleLease: job a3af… attempt 1 is no longer owned by A
A heartbeat → StaleLease
B complete  → done {'pr': 2}  attempts=2  worker=B
```

`run_worker` catches `StaleLease` and simply moves on: the job belongs to someone else now, so the right move is
to drop the work. Checking the worker name alone isn't enough: if A's lease expired and A itself reclaimed the
job, the name would match an older claim. The attempt number is what makes each claim unique. Distributed locks
use the same idea (Martin Kleppmann's critique of Redlock is the classic write-up).

**Where fencing stops working.** The token protects the *queue row*. It does not protect anything outside it.
If zombie A opened a pull request before waking up and calling `complete()`, the PR exists, and the queue can't
undo it. To fence an external effect, the external system has to check the token too. For example, B could
write a "current attempt" marker that A's code checks before acting, or the target store could reject writes
carrying an attempt number lower than one it has already seen. When you can't do that, fall back on
idempotency (section 5): A's duplicate PR attempt finds B's PR and does nothing.

Two related hazards:

- **Clock skew.** `lease_until` is computed from the clock of the machine running `claim()`. On one machine
  with SQLite that's fine. Across machines, a worker whose clock is 30 s fast thinks leases expire 30 s early.
  Postgres-backed queues compute leases from the database's `now()`, so there is one clock.
- **Heartbeats can't save a paused worker.** A paused process doesn't heartbeat. This is why the zombie case
  exists at all, and why the fence is necessary rather than a nice extra.

## 7. Retries with backoff, and the dead-letter state

`fail()` decides between retrying and giving up:

```python
if retryable and row["attempts"] < row["max_attempts"]:
    delay = random.uniform(0, base_delay_s * 2 ** (row["attempts"] - 1))   # full jitter
    ... SET status='queued', run_after = now + delay ...
    return "queued"
... SET status='dead' ...
return "dead"
```

A flaky job with `max_attempts=4` failing every time (seed 7, `base_delay_s=1.0`):

```
attempt 1: fail -> queued, run_after +0.324s (cap 1s)
attempt 2: fail -> queued, run_after +0.302s (cap 2s)
attempt 3: fail -> queued, run_after +2.604s (cap 4s)
attempt 4: fail -> dead
requeue_dead -> queued, attempts 0, error None
```

Between attempts the job is `queued` but not due, so `claim()` returns `None` until `run_after` passes. Notice
that attempt 2's delay (0.302 s) is *shorter* than attempt 1's. That is full jitter at work: the delay is drawn
uniformly from zero up to a cap that doubles each time. Lesson 37 showed why. When a provider has an outage,
thousands of jobs fail at the same moment. Fixed backoff would bring them all back at the same moment too, and
knock the provider over again as it recovers. Jitter spreads them out.

**Why a dead state at all?** Take a job whose payload crashes the handler every time: a malformed document, or
a prompt that always overflows the context window. That is a **poison message**. Without a limit it retries
forever: it wastes a worker slot, bills every LLM call that fails partway, and in a strictly ordered queue it
blocks everything behind it. `max_attempts` bounds the damage, and `dead` keeps the job, with its last error,
for a human to look at.

Two refinements in the code:

- **Non-retryable errors skip the backoff.** `fail(job, "ValueError: bad input", retryable=False)` → `dead` on
  the first attempt. Retrying a 400 Bad Request four times just costs four times as much. `run_worker` takes an
  `is_retryable(exc)` function for this: retry timeouts, 429s, 5xx; dead-letter validation errors, 400s,
  "context length exceeded".
- **Crashing on the last attempt also dead-letters.** A job that kills its worker never calls `fail()`. When
  `claim()` finds an expired lease on a job that already used all its attempts, it marks the job dead and keeps
  looking:

  ```
  job 1 (max_attempts=2): claimed by A, lease expires; claimed by B, lease expires
  C claims → gets job 2 {'x': 2};  job 1: dead, "lease expired on final attempt"
  ```

  Without the `while True` loop in `claim()`, C would get `None` even though job 2 was ready. One dead job
  would make the queue look empty (`test_crash_on_final_attempt_is_dead_lettered`).

`requeue_dead()` is the operator's tool: once the cause is fixed (a bug deployed, a provider back up), it gives
the job a fresh set of attempts. It clears `error`, so if you need an audit trail, copy the error somewhere
first (exercise 4).

## 8. Durable workflows: beyond one job

An agent run is many steps: call the model, run a tool, call the model, run a tool... If the job crashes at
step 9 of 12, rerunning from the start pays for 8 model calls again and may repeat their side effects. A queue
alone only gives you "retry the whole thing". There are two ways to do better.

**Checkpointing**, which Hermes Lite already has the pieces for. The session database stores every message as
it is appended (`AIAgent._append` writes to `self.sessions`, lesson 8). So make the job payload "continue
session X" instead of "run task X":

```python
def agent_handler(payload, heartbeat):
    agent = make_agent()
    if payload.get("session_id"):          # a retry: pick up where the crashed attempt stopped
        agent.resume(payload["session_id"])
    ...
```

`resume()` reloads the history, and `repair_history()` takes care of the one dangerous spot. If the crash
happened after the model asked for a tool but before the tool's result was saved, the history ends with an
unanswered tool call, and the provider rejects the next request. `repair_history` adds an
`"Interrupted ... before this tool ran"` result for each unanswered call. Note what that means: the tool is
*not* silently re-run. The model sees it was interrupted and decides whether to call it again. That is the
safe default when you can't tell whether the side effect happened.

**Durable execution engines** (Temporal, Restate, DBOS, Inngest, AWS Step Functions) do this in general form.
Each step's result is recorded in a log. On retry, the workflow code runs again from the top, but completed
steps return their recorded results instead of executing. The catch is that workflow code must be
**deterministic**: the same inputs make the same sequence of steps. So anything non-deterministic (an LLM call,
`time.now()`, a random number, an HTTP request) must be wrapped as a recorded "activity". LLM calls are the
most non-deterministic thing in your system, so every one of them is an activity.

| | Queue + retry whole job | Queue + checkpoint (Hermes Lite) | Durable execution engine |
|---|---|---|---|
| Crash at step 9 of 12 costs | steps 1-9 again | step 9 only | step 9 only |
| Side effects repeated | all of them | maybe the interrupted one | the interrupted activity |
| What you build | nothing | resume logic per job type | adopt a framework and its rules |

## 9. Operating a queue

- **Scale workers on queue depth and age, not CPU.** Agent workers spend their time waiting on the LLM, so CPU
  stays low while the queue grows. Scale on "jobs waiting" and especially "age of the oldest waiting job", which
  is what users actually feel. Little's law (lesson 36) gives the size: workers ≈ arrival rate × average job
  time.
- **Separate interactive from batch.** One queue for "user is watching", another for nightly evals, or the fair
  queue from lesson 38. Otherwise one 10,000-job batch puts every interactive request at the back of the line.
- **Alert on:** oldest-job age, dead-letter count (any new dead job is worth a look), retry rate (a spike means
  a provider is struggling), and lease expiries (a spike means workers are crashing or leases are too short).
- **Graceful shutdown.** On deploy, a worker should stop claiming, finish its current job or `fail()` it so it
  goes back in the queue, then exit. `run_worker` does the first part: set `stop` and it stops claiming after
  the current job. The lease covers whatever graceful shutdown misses, at the cost of one lease of delay.
- **Clean up.** `done` rows pile up. Delete or archive them after a retention period, or the table and its
  index grow forever.
- **Know where SQLite stops.** It suits one machine and up to about 200 cycles/s (section 4). Across machines,
  Postgres with `SKIP LOCKED` is the usual next step, and many teams never need more. Beyond that come Redis
  streams, SQS, RabbitMQ and Kafka. Everything in this lesson carries over unchanged: leases, at-least-once
  delivery, idempotency, fencing, backoff and dead letters.

## Common mistakes

- **Running the agent inside the HTTP request.** It works in development and fails in production on the first
  load-balancer timeout or deploy.
- **Server-generated idempotency keys.** Each retry gets a new key, so the dedup never triggers. The client
  generates the key once per intent.
- **Assuming exactly-once.** Writing handlers that charge, post or open PRs without a check-first or a key. The
  crash test above ran one job twice with only one crash.
- **Claiming in two statements without a lock.** It passes every single-worker test and runs about 1 job in 10
  twice under 4 workers.
- **Heartbeating from a timer thread.** It keeps a stuck job leased forever. Heartbeat from the work loop.
- **No max attempts, or retrying non-retryable errors.** One poison message burns money indefinitely.
- **No backoff jitter.** After an outage every job retries at once and causes the next outage.
- **Ignoring the dead-letter queue.** Dead jobs are silent failures. Someone has to alert on them and look at
  them.

## Key takeaways

- Accept work fast, do it elsewhere: enqueue, return a job id, let workers run it, let clients poll or stream.
- A lease (visibility timeout) plus heartbeats turns "worker crashed" into "job resumes in about one lease".
- The claim must be atomic: `BEGIN IMMEDIATE` in SQLite, `FOR UPDATE SKIP LOCKED` in Postgres. Measured: no
  lock means about 12% duplicate claims; a deferred lock means thousands of lock errors.
- Delivery is at least once, always. Get exactly-once *effects* with idempotent handlers keyed by job id, and
  idempotency keys on submit.
- Fencing tokens (the attempt number) stop zombies from writing to the queue. External effects need their own
  fence or idempotency.
- Retry transient errors with full-jitter backoff, dead-letter poison and non-retryable ones, and have a human
  look at dead jobs.
- Long agent runs need checkpoints. The session database plus `resume()` and `repair_history()` turns "retry
  the job" into "continue the job".

## Interview questions

1. **Design the backend for "the user asks the agent to refactor a repo; it takes 15 minutes."**
   `POST /tasks` with a client idempotency key enqueues a job and returns its id. A worker pool claims jobs with
   leases and heartbeats between agent steps. Progress events stream over SSE, and `GET /tasks/{id}` serves the
   result. The session is checkpointed after every step so a retry resumes. The PR is opened idempotently (check
   for an existing PR from branch `job-<id>`). Scale workers on queue age. Add max attempts and a dead-letter
   state with an alert.
2. **What's a visibility timeout? What happens if it's shorter than the job?** The lease: how long a claimed job
   stays hidden from other workers. If the job outlasts it without heartbeating, another worker claims it and
   the job runs twice at the same time. Fencing then rejects the original worker's writes, but its side effects
   may already have happened. Fix: heartbeat every lease/3, or make the lease longer than the worst-case job.
3. **Why is exactly-once delivery impossible, and how do you get exactly-once effects anyway?** The worker
   records completion either before or after doing the work, and a crash between the two loses the work or
   repeats it. You get exactly-once effects by making repeats harmless: idempotent operations keyed by job id,
   provider idempotency keys, upserts, check-before-act.
4. **What is a fencing token? Describe the failure it prevents.** A number that increases with each claim,
   checked on every write. It prevents a paused worker whose lease expired (a GC pause, a partition) from waking
   up and overwriting the result of the worker that took over. It only protects systems that check it.
5. **What's a poison message, and how do you stop one from taking down the pipeline?** A message that fails
   every time it is processed, often by crashing the worker. Count claims rather than failures so crashes use up
   attempts too, cap attempts, dead-letter non-retryable errors immediately, skip past dead jobs when claiming,
   and alert on dead letters.
6. **Why does a plain `BEGIN` cause errors in SQLite where `BEGIN IMMEDIATE` doesn't?** A deferred transaction
   reads first and upgrades to a write lock later. If another writer committed in the meantime, the read
   snapshot is stale, and SQLite fails the upgrade at once ("database is locked") instead of waiting, since
   waiting can't fix a stale read. `BEGIN IMMEDIATE` takes the write lock before reading, so it just waits its
   turn.
7. **Your queue-depth graph is flat but users complain tasks take forever. What do you look at?** The age of the
   oldest job (depth can be flat while jobs sit for a long time), the retry rate and lease expiries (jobs going
   round in circles), dead letters, and whether one batch is starving interactive work in a shared queue.

## Exercises

1. Add `/v1/tasks` endpoints to `server.py`: POST enqueues an agent run (honouring an `Idempotency-Key`
   header) and returns 202 with the job id; GET returns status and result. Run workers with `run_worker`.
2. Make the agent handler checkpoint: store the session id on the job (in the payload or a new column) and
   `resume()` it on retry. Kill a worker mid-run and show that the retry doesn't repeat completed model calls.
3. Add priorities: a `priority` column, and claim by `priority DESC, run_after`. Add a matching index. What can
   starve, and how would aging (raising priority with wait time) fix it?
4. `requeue_dead` erases `error`. Add an `attempts_log` table recording every attempt's worker, start, end and
   error, so an operator can see the full history of a dead job.
5. Reproduce section 4's table: subclass `JobQueue` with a `_tx` that uses no transaction, then one with a
   plain `BEGIN`, and claim with 4 processes. Then add `SKIP LOCKED`-style behaviour as far as SQLite allows,
   and explain why it can't go further.
6. Measure the overhead in section 4, then reuse one connection per worker instead of opening one per
   transaction. How much faster does claim+complete get?

Next: [Lesson 40: Retrieval at scale: compression, IVF and sharding](40-retrieval-at-scale.md)

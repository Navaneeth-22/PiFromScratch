# Lesson 38: Multi-tenant rate limiting and fair scheduling

**Code:** [`scaling/limiter.py`](../hermes_lite/scaling/limiter.py), [`scaling/fair_queue.py`](../hermes_lite/scaling/fair_queue.py) · **Tests:** `tests/test_scaling.py`

Your product has thousands of customers ("tenants") and one pool of provider quota. Without controls,
one customer running a script consumes the whole tokens-per-minute budget, and everyone else gets 429s
or long waits. That's the **noisy neighbour** problem, and every LLM gateway (LiteLLM, Portkey, the
internal gateways at large companies) solves it with the two tools in this lesson:

1. **Per-tenant rate limits** stop any tenant from using more than its share over time.
2. **Fair scheduling** decides who goes first when shared capacity is saturated, so a tenant with 10,000
   queued jobs can't make a tenant with 3 wait behind all of them.

They solve different problems, and you need both. This lesson builds each, traces them with real numbers,
shows where the counters must live when you have more than one server (and the race you get if you get it
wrong), and points out a real limitation in the code.

## What you'll learn

- Token buckets for requests and tokens per minute, with a worked timeline.
- Reserve-then-settle: limiting tokens you can't know in advance.
- Why counters must be shared and updated atomically across replicas, and how SQLite and Redis do it.
- The rate-limiting algorithms (fixed window, sliding window, token bucket, leaky bucket) and their trade-offs.
- Deficit Round Robin: per-tenant fairness, weights for priority lanes, costs in tokens.
- How the pieces fit into an LLM gateway.

## Part 1: limits per tenant

### Two buckets per tenant

`TenantLimiter` enforces, per tenant:

- **requests per minute (RPM)**: protects against floods of tiny calls, each of which has fixed overhead;
- **tokens per minute (TPM)**: what costs money and what providers limit.

Each is a token bucket (lesson 15): capacity = the per-minute limit, refilling continuously at limit / 60 per
second. A bucket allows short bursts (a full bucket can be spent at once) while holding the long-run average
to the limit.

### Worked timeline

A tenant with `rpm=60, tpm=10,000` sends requests estimated at 3,000 tokens each, all at t = 0:

<!-- figures: worked -->
```
t=0 req 0  allowed                              TPM bucket 10,000 → 7,000
t=0 req 1  allowed                              7,000 → 4,000
t=0 req 2  allowed                              4,000 → 1,000
t=0 req 3  rejected: tokens per minute, retry after 12.0 s
```
<!-- /figures -->

Why 12 seconds? The bucket has 1,000 tokens and needs 3,000; it refills at 10,000 / 60 = 166.7 tokens per
second, so the missing 2,000 take 2,000 / 166.7 = 12 s. That number goes back to the client as
`Retry-After: 12`, so a well-behaved client waits exactly as long as needed instead of hammering.

Notice that the rejected request didn't consume an RPM slot either:

```python
ok, wait = self.store.take(f"tpm:{tenant}", estimated_tokens, lim.tpm / 60, lim.tpm, now)
if not ok:
    self.store.give(f"rpm:{tenant}", 1, lim.rpm)  # don't charge a request we're rejecting
    return Decision(False, wait, "tokens per minute")
```

RPM is checked first and was taken; when TPM fails, the request slot is refunded. Otherwise every rejected
attempt would also eat into the tenant's request budget, and a client retrying politely would be punished
twice. Small details like this are exactly what reviewers check.

### Reserve, then settle

Tokens are only known *after* the call, because output length varies. So the limiter reserves the worst case
and corrects afterwards:

```python
d = limiter.check("acme", estimated_tokens=input_tokens + max_tokens)   # reserve the worst case
if not d.allowed:
    return 429, {"Retry-After": ceil(d.retry_after_s)}                  # tell the client when
resp = call_model(...)
limiter.settle("acme", reserved=d.reserved_tokens, actual=resp.usage.total_tokens)  # refund the rest
```

Continuing the timeline: request 0 reserved 3,000 but actually used 1,200, so `settle` refunds 1,800. The
bucket goes from 1,000 to 2,800. A new 3,000-token request is still 200 short: `retry after 1.2 s`
(200 / 166.7). At t = 6 s the bucket has refilled another 1,000 tokens and the request is allowed.

- **Why reserve the worst case?** Counting only after the response means ten requests could all start
  against a nearly empty bucket and overshoot the limit by ten responses' worth. Reserving guarantees you
  never overshoot.
- **Why settle?** Without the refund, every tenant is charged for `max_tokens` on every call, typically
  several times what they used, and hits its limit far too early.
- **Oversized requests.** A request estimated at 20,000 tokens against a 10,000 TPM limit can never fit,
  however long it waits. `check` returns `retry_after_s=inf` with the reason "request needs 20000 tokens; the
  tenant limit is 10000/min", instead of a `Retry-After` the client would wait on forever.

### Overruns become debt

Sometimes actual usage exceeds the reservation (the input estimate was low, or a provider counts tokens
differently). The first version of `settle` used `take` for the difference, but `take` *refuses* when the
bucket is short, so the overrun was silently dropped: reserving 9,000 and using 12,000 left the bucket at
1,000 instead of −2,000. A tenant that always underestimates gets free tokens.

The tokens were already spent, so `settle` now **charges** them unconditionally:

```python
elif actual > reserved:
    self.store.charge(f"tpm:{tenant}", actual - reserved, lim.tpm / 60, lim.tpm, self.clock())

def charge(self, key, amount, rate, capacity, now):          # InMemoryStore
    with self._lock:
        tokens, last = self._b.get(key, (capacity, now))
        tokens = min(capacity, tokens + max(0.0, now - last) * rate)
        self._b[key] = (tokens - amount, now)                 # may go negative: that's the debt
```

The balance can go negative, and refills pay the debt off before the tenant can spend again. In the example,
the bucket ends at −2,000; at 166.7 tokens/s the next 3,000-token request waits (2,000 + 3,000) / 166.7 ≈ 30 s
instead of being admitted at once. `take` stays strict (it decides whether *new* work may start) while
`charge` records work that *already happened*: two different questions, two operations. Both stores
implement `charge` atomically (`SQLiteStore` inside `BEGIN IMMEDIATE`), and
`test_tenant_overrun_is_charged_even_when_the_bucket_is_low` checks the longer wait.

### Where the counters live

With one server, a dict and a lock (`InMemoryStore`) are correct. Behind a load balancer with 20 replicas,
each replica has its own dict and allows the full limit: **20× too much**. The counters must be shared.

Shared isn't enough. Read-refill-take must be **atomic**, or this happens:

```
replica A: read bucket → 10 tokens left
replica B: read bucket → 10 tokens left
replica A: take 10, write 0
replica B: take 10, write 0        ← both succeeded; 20 tokens spent from a bucket of 10
```

That's a classic lost-update race.

- **In production: Redis.** The bucket update runs as a Lua script, which Redis executes atomically on the
  server (no other command interleaves). Simpler: a fixed or sliding window counter with `INCR` + `EXPIRE`,
  each of which is atomic on its own.
- **Here: `SQLiteStore`**, the same pattern across processes on one machine:

```python
c.execute("BEGIN IMMEDIATE")        # take the write lock BEFORE reading
row = c.execute("SELECT tokens, last FROM buckets WHERE key=?", (key,)).fetchone()
tokens, last = row if row else (capacity, now)
ok, tokens, wait = _refill_and_take(tokens, last, amount, rate, capacity, now)
c.execute("INSERT OR REPLACE INTO buckets VALUES (?, ?, ?)", (key, tokens, now))
c.execute("COMMIT")
```

`BEGIN IMMEDIATE` acquires SQLite's write lock at the start of the transaction, so no other process can read
the old value in between. (A plain `BEGIN` would take the lock only at the first write, after the read: the
race above.) `test_sqlite_store_is_shared_across_processes` runs 4 processes making 100 attempts each at 10
tokens against a 1,000-token budget: exactly 100 succeed in total.

What happens without it, measured with the same 4 × 100 setup:

| Variant | Allowed | Errors |
|---|---|---|
| `BEGIN IMMEDIATE` (the real code) | 100 | 0 |
| no transaction (each statement on its own) | **250** | 0 |
| plain `BEGIN` (deferred) | 75 | 325 `database is locked` |

With no transaction, processes read the same balance and overwrite each other's writes: 2.5× the budget
was handed out. With a deferred `BEGIN`, SQLite notices that a transaction which read a stale snapshot is
trying to write, and refuses with "database is locked": no overspending, but most requests fail with an
error instead of a clean allow or deny. Only taking the write lock *before* reading gives correct and
clean results.

The trade-off: a shared store adds a network round trip (typically well under a millisecond for Redis in the
same data centre) to every request, and becomes a dependency that can fail. Common mitigations: local buckets
that sync with the shared store periodically (approximate but fast), giving each of N replicas 1/N of the
limit (simple, but unfair when traffic is uneven across replicas), and deciding in advance whether the gateway
fails open or closed if the store is down.

### Rate-limiting algorithms

| Algorithm | How | Trade-off |
|---|---|---|
| fixed window | count per calendar minute; reset at :00 | simple; allows 2× bursts at window edges |
| sliding window log | store timestamps of recent requests; count those in the last 60 s | exact; memory per request |
| sliding window counter | current count + previous window's count × fraction of it still in range | close to exact, O(1) memory |
| token bucket | refill continuously, take per request | controlled bursts up to capacity; what we use |
| leaky bucket | requests drain from a queue at a fixed rate | smooth output; no bursts, adds queueing delay |

The fixed window's edge problem, concretely: with a limit of 100 per minute, a client sends 100 requests at
0:59 and 100 more at 1:00. Each window sees 100, so all 200 are allowed within two seconds. The sliding window
counter fixes it: at 1:00:01 it estimates the last minute as `count(1:00 window) + count(0:59 window) × 59/60`
≈ 0 + 98, so the second burst is mostly rejected.

Token buckets are the usual choice for APIs because a burst *is* often legitimate (a user opens a page that
fires five requests), and capacity sets exactly how much burst you tolerate.

## Part 2: fair scheduling

Rate limits stop a tenant from *exceeding* its quota. They don't decide **who goes first** when shared capacity
(workers, GPUs, the provider quota) is saturated. With one FIFO queue, a tenant that enqueues 10,000 batch jobs
puts everyone else behind all of them: **head-of-line blocking**. Each tenant may be within its limits, and the
small tenant still waits an hour.

### Deficit Round Robin

`FairQueue` implements **Deficit Round Robin** (DRR; Shreedhar and Varghese, 1995), the algorithm network
routers use to share a link fairly between flows:

```
each tenant has its own FIFO and a "deficit" (credit) counter
visit tenants in turn:
    if the credit covers the next job's cost: serve it, subtract its cost
    else: add quantum × weight to the credit and move on to the next tenant
```

The core of `get()`:

```python
tenant, q = next(iter(self._queues.items()))
if self._deficit[tenant] >= q[0].cost:
    job = q.popleft()
    self._deficit[tenant] -= job.cost
    if not q:  # an idle tenant doesn't bank credit for later bursts
        del self._queues[tenant]
        self._deficit.pop(tenant, None)
    return job
self._deficit[tenant] += self.quantum * self._weights.get(tenant, 1.0)
self._queues.move_to_end(tenant)
```

### Traces

**Head-of-line blocking, fixed.** 100 bulk jobs arrive, then 3 small ones (all cost 1,000, quantum 1,000):

```
['bulk', 'small', 'bulk', 'small', 'bulk', 'small', 'bulk', 'bulk']
```

In FIFO order the small tenant's first job would be served 101st. With DRR, all three are served within the first
six dequeues, alternating with bulk. `test_fair_queue_beats_fifo_head_of_line_blocking` checks this.

**Weights for priority lanes.** Interactive chat at weight 4, batch at weight 1, both with plenty of work:

```
bCCCCbCCCCbCCCCbCCCC
```

Four chat jobs per batch job. Both lanes progress: batch is slower, never starved. Compare **strict priority**
(always serve chat first): under sustained chat load, batch jobs would wait forever. Weighted fairness gives
interactive traffic most of the capacity without that failure mode. `test_fair_queue_weights_and_costs`
checks the 4:1 ratio within 15%.

**Costs in tokens, not jobs.** One tenant sends 3,000-token jobs, another 300-token jobs:

```
first 120 dequeues: small 109 jobs, big 11 jobs → big 33,000 tokens, small 32,700 tokens
```

Fair by *tokens*, not by job count. If the scheduler counted jobs, the tenant sending 10× larger prompts would
get 10× the capacity. Costs make fairness measure what's actually scarce.

### Properties

- **Work-conserving.** If only one tenant has work, it gets the whole capacity. Fairness never leaves a slot idle.
- **O(1) per job** (amortised). No sorting, no scanning all tenants.
- **No banking.** A tenant whose queue empties loses its credit, so it can't save up credit while idle and then
  burst ahead of everyone.
- **Big jobs still get served.** A job costing more than one quantum waits a few rounds while its tenant's credit
  accumulates.

## Putting it together: an LLM gateway

```
request → auth → per-tenant limiter (429 + Retry-After) → fair queue (by tenant, by lane)
        → global concurrency limit (provider quota) → provider with fallback (lesson 15) → settle usage
```

Each stage has one job:

| Stage | Answers | Lesson |
|---|---|---|
| per-tenant limiter | "is this tenant over its quota?" | this one |
| fair queue | "whose request goes next?" | this one |
| global concurrency limit | "do we have provider capacity right now?" | 36, 37 |
| fallback | "the provider failed; where else?" | 15 |
| settle | "what did that actually cost?" | this one |

## Common mistakes

- **In-memory counters behind a load balancer.** Each replica allows the full limit.
- **Read-then-write without atomicity** in the shared store.
- **Counting tokens only after the response.** Concurrent requests overshoot.
- **Never refunding** the over-reservation.
- **Charging rejected requests** against the request budget.
- **One FIFO queue for all tenants.** Head-of-line blocking.
- **Strict priority** between lanes. Starvation.
- **Fairness by job count** when jobs differ 100× in tokens.

## Key takeaways

- Rate limits cap usage over time; fair scheduling orders work under contention. You need both.
- Token buckets per tenant for RPM and TPM; reserve the worst case, settle with real usage.
- Shared counters with atomic read-refill-take (Redis Lua, `BEGIN IMMEDIATE`) once there's more than one replica.
- DRR gives each active tenant throughput proportional to its weight, measured in tokens, without starvation.

## Interview questions

1. **Design per-customer rate limiting for an LLM API running on 30 servers.** Token buckets per customer for RPM
   and TPM in a shared store (Redis with a Lua script for atomic refill-and-take); reserve input + max_tokens,
   settle with real usage; 429 with Retry-After; decide fail-open vs fail-closed; optionally local caches for speed.
2. **Why reserve-then-settle for tokens? What goes wrong if you count only after the response?** Output length is
   unknown in advance; counting afterwards lets many concurrent requests start against the same remaining budget
   and overshoot. Reserving prevents overshoot; settling avoids overcharging.
3. **Token bucket vs sliding window: which allows bursts, and when do you want that?** Token bucket allows bursts up
   to its capacity; sliding window enforces a smoother rate. Bursts suit interactive APIs where clients legitimately
   fire several requests together.
4. **A customer complains their requests are slow even though they're under their limit. Why?** Shared capacity is
   saturated and a single FIFO queue puts them behind another tenant's backlog. Per-tenant fair queuing (DRR) serves
   them in the next round.
5. **Strict priority vs weighted fair queuing for interactive vs batch traffic?** Strict priority starves batch under
   sustained interactive load; weighted fairness gives interactive most capacity while batch still progresses.

## Exercises

1. Implement `RedisStore` with a Lua script and run the multi-process test against a local Redis.
2. Reproduce the table above: copy `SQLiteStore.take` into a subclass without the transaction, then with a plain
   `BEGIN`, and run the multi-process test against each. Explain both results.
3. Add a daily spend cap per tenant (dollars, not tokens) to `TenantLimiter`.
4. Debt is unbounded: one huge overrun can lock a tenant out for minutes. Cap the debt at one minute's quota
   and log the excess as a billing event instead. Write a test for both paths.
5. Put `FairQueue` in front of `server.py`'s semaphore so each API key gets fair access, and measure a small
   tenant's wait while another floods the server.

Next: [Lesson 39: Queues and durable long-running work](39-queues-durable-work.md)

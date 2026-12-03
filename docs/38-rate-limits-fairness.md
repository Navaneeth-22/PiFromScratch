# Lesson 38: Multi-tenant rate limiting and fair scheduling

**Code:** [`scaling/limiter.py`](../hermes_lite/scaling/limiter.py), [`scaling/fair_queue.py`](../hermes_lite/scaling/fair_queue.py) · **Tests:** `tests/test_scaling.py`

Your product has thousands of customers ("tenants") and one pool of provider quota. Without
controls, one customer running a script consumes the whole tokens-per-minute budget and everyone
else gets errors: the **noisy neighbour** problem. Every LLM gateway (LiteLLM, Portkey, the
gateways inside big companies) solves it with the two tools in this lesson.

## Part 1: limits per tenant

`TenantLimiter` enforces, per tenant, **requests per minute** (stops floods of tiny calls) and
**tokens per minute** (what costs money and what providers limit). Each is a token bucket:
capacity = the per-minute limit, refilling continuously at limit/60 per second. Buckets allow
short bursts while holding the average.

### Reserve, then settle

Tokens are only known *after* the call, since output length varies. So:

```python
d = limiter.check("acme", estimated_tokens=input_tokens + max_tokens)   # reserve the worst case
if not d.allowed:
    return 429, {"Retry-After": ceil(d.retry_after_s)}                  # tell the client when
resp = call_model(...)
limiter.settle("acme", reserved=d.reserved_tokens, actual=resp.usage.total_tokens)  # refund the rest
```

Reserving the worst case guarantees you never overshoot; settling refunds what wasn't used so the
tenant isn't over-charged. Note also: a request bigger than the whole per-minute limit can never
fit, and gets a clear error instead of an infinite retry loop. If the TPM check fails after the
RPM check passed, the request slot is refunded. Small details like these are what reviewers check.

### Where the counters live

With one server, a dict and a lock (`InMemoryStore`) are correct. Behind a load balancer with 20
replicas, each replica would allow the full limit: **20x too much.** Counters must be shared, and
read-refill-take must be **atomic**, or two replicas both read "1 token left" and both take it.

- In production: **Redis**, with the bucket update in a Lua script (runs atomically on the server)
  or a fixed/sliding-window counter with `INCR` + `EXPIRE`.
- Here: `SQLiteStore` does the same thing across processes with `BEGIN IMMEDIATE` (take the write
  lock, then read and update). `test_sqlite_store_is_shared_across_processes` runs 4 processes
  hammering one 1,000-token budget with 10-token requests: exactly 100 succeed. Remove the
  transaction and the test fails.

Trade-off: a shared store adds a network hop to every request. Common mitigations: local buckets
that sync periodically (approximate but fast), or giving each of N replicas 1/N of the limit.

### Rate-limiting algorithms

| algorithm | how | trade-off |
|---|---|---|
| fixed window | count per calendar minute | simple; allows 2x bursts at window edges |
| sliding window log | timestamps of recent requests | exact; memory per request |
| sliding window counter | weighted mix of current + previous window | close to exact, O(1) memory |
| token bucket | refill continuously, take per request | allows controlled bursts; what we use |
| leaky bucket | fixed outflow rate | smooths traffic; no bursts |

## Part 2: fair scheduling

Rate limits stop a tenant from *exceeding* its quota. They don't decide **who goes first** when
shared capacity is saturated. With one FIFO queue, a tenant that enqueues 10,000 batch jobs puts
everyone else behind them: **head-of-line blocking**.

`FairQueue` implements **Deficit Round Robin** (DRR), the algorithm network routers use to share
a link:

```
each tenant has its own FIFO and a "deficit" (credit) counter
visit tenants in turn:
    if the credit covers the next job's cost: serve it, subtract its cost
    else: add quantum × weight to the credit and move on to the next tenant
```

- **Work-conserving**: if only one tenant has work, it gets the whole capacity. No idle slots.
- **Weighted**: weight 4 gets 4x the throughput of weight 1 when both are busy. Use it for plan
  tiers, or for **priority lanes**: interactive chat at weight 4, batch jobs at weight 1. That's
  better than strict priority, under which batch work could starve forever.
- **Cost-aware**: cost is tokens, not job count. A tenant sending 30k-token prompts doesn't get
  10x the capacity of one sending 3k-token prompts (`test_fair_queue_weights_and_costs`).
- **O(1) per job.** A tenant that goes idle loses its banked credit, so it can't save up a huge
  burst.

In `test_fair_queue_beats_fifo_head_of_line_blocking`, the small tenant's 3 jobs are all served
within the first 6 dequeues despite 100 bulk jobs ahead of them in arrival order.

## Putting it together: an LLM gateway

```
request → auth → per-tenant limiter (429 + Retry-After) → fair queue (by tenant, by lane)
        → global concurrency limit (provider quota) → provider with fallback (lesson 15) → settle usage
```

## Interview questions

1. Design per-customer rate limiting for an LLM API running on 30 servers.
2. Why reserve-then-settle for tokens? What goes wrong if you count only after the response?
3. Token bucket vs sliding window: which allows bursts, and when do you want that?
4. A customer complains their requests are slow even though they're under their limit. Why might
   that be, and how does fair queuing fix it?
5. Strict priority vs weighted fair queuing for interactive vs batch traffic.

## Exercises

1. Implement `RedisStore` with a Lua script and run the multi-process test against a local Redis.
2. Add a daily spend cap per tenant (dollars, not tokens) to `TenantLimiter`.
3. Put `FairQueue` in front of `server.py`'s semaphore so each API key gets fair access.

Next: [Lesson 39: Queues and durable long-running work](39-queues-durable-work.md)

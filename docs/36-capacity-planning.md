# Lesson 36: Capacity planning: the arithmetic of scale

**Code:** [`scaling/capacity.py`](../hermes_lite/scaling/capacity.py) · **CLI:** `hermes-lite capacity` · **Tests:** `tests/test_scaling.py`

Part 8 is about **scaling AI systems**: serving many users, many requests and much data without
the system falling over or the bill exploding. Scaling LLM apps differs from scaling a normal web
app in three ways:

1. **Each request is slow and expensive.** A web request takes 20 ms and costs nothing. An LLM
   call takes 2-30 s and costs real money, and an agent makes 5-50 of them per user request.
2. **The bottleneck is usually someone else's quota.** Providers limit requests per minute (RPM)
   and tokens per minute (TPM). Long before your servers are busy, you hit 429s.
3. **Cost scales with tokens, not with servers.** Doubling traffic doubles the bill directly.
   Context length is the biggest lever, and agents grow context on every step.

So every scaling discussion, including every system design interview, starts with arithmetic.

## The numbers that matter

Take 1M requests/day, 3,000 input + 300 output tokens per call, 8 s per request, a model at
$3/$15 per million tokens ($0.30 cached):

```bash
uv run hermes-lite capacity --requests-per-day 1000000 --input 3000 --output 300 --latency 8 \
    --cache-hit 0.7 --tpm-per-key 2000000
```
```
traffic      11.6 req/s average, 34.7 req/s at peak (x3)
concurrency  278 requests in flight at peak (Little's law: 34.7/s x 8s)
model calls  2,083 per minute at peak (1 per request)
tokens/min   6,250,000 input + 625,000 output at peak
cost         $0.00783/request, $7,830/day, $234,900/month ($405,000/month without caching)
provider     4 key(s)/quota tier(s) needed at peak
```

Line by line:

- **Average vs peak.** 1M/day is only 11.6 req/s on average, but traffic isn't flat: daily
  cycles, launches and retries give peaks of 2-10x. **Plan for peak**, pay for average.
- **Little's law: L = λ × W.** Requests in the system = arrival rate × time each spends there.
  34.7 req/s × 8 s = **278 requests in flight at once**. That number sizes your connection
  pools, your concurrency limits and your memory. It holds for any stable system, whatever the
  distributions, which is why it's the most useful formula in this course.
- **Tokens per minute** is what the provider limits. 6.9M TPM at peak against a 2M TPM tier
  means 4 keys or tiers, or a higher tier, or a batch API for the work that can wait.
- **Cost.** $0.0135 per request without caching. A 70% prompt-cache hit rate cuts it to
  $0.0078 (lessons 5, 13, 26). That's $170k a month from a stable prompt prefix.

## Agents multiply everything

Make it an agent with 10 model calls per request (`--calls 10`) and 80% cache hits:

```
model calls  20,833 per minute at peak (10 per request)
tokens/min   62,500,000 input + 6,250,000 output at peak
cost         $0.07020/request, $70,200/day, $2,106,000/month ($4,050,000/month without caching)
provider     35 key(s)/quota tier(s) needed at peak
```

And the 3,000 input tokens per call is optimistic: an agent re-sends its growing history on every
step, so cost per request grows roughly **quadratically** with the number of steps (lesson 13).
This is why the cheapest scaling work is usually *fewer, smaller calls*: compression (lesson 10),
caching and routing (lesson 26), subagents with small contexts (lesson 11), and budgets (lesson 42).

## Queueing: why you never run at 100%

Little's law tells you the average. Queueing theory tells you about **waiting**. Model the
system as c slots (concurrent requests your quota or GPUs allow), requests arriving at random
(rate λ) and taking S seconds each. Utilisation is ρ = λS / c.

For one slot (M/M/1) the average wait is `ρ/(1-ρ) × S`:

| utilisation | 50% | 80% | 90% | 95% | 99% |
|---|---|---|---|---|---|
| wait (× service time) | 1 | 4 | 9 | 19 | 99 |

**Latency explodes as utilisation approaches 100%.** Going from 90% to 99% busy makes the
queue 11x longer. For c slots, `erlang_c()` gives the probability a request has to wait at all,
and `mean_wait()` the average wait:

```python
from hermes_lite.scaling.capacity import mean_wait, slots_for_wait, utilisation_curve
slots_for_wait(arrival_rate=34.7, service_time=8, max_mean_wait=0.5)   # 287 slots (Little said 278)
mean_wait(18, 1.0, 20), mean_wait(9, 1.0, 10)                          # 0.28 s vs 0.67 s
```

Two lessons from those lines:

1. **Little's law gives the floor; queueing adds headroom.** 278 busy slots on average, but 287
   to keep the mean wait under half a second.
2. **Pooling beats splitting.** Twenty shared slots at 90% load wait less than two separate pools
   of ten at the same load. One shared pool of quota beats a fixed slice per team, and large
   pools can safely run hotter: 300 slots at 95% utilisation still wait only ~0.15 s on average.

Real traffic is burstier than the model assumes, so treat these as lower bounds. Then confirm
with a load test (lesson 43).

## The capacity checklist

For any design question ("design a support bot for 10M users"), say these out loud:

1. Requests/day → average and peak req/s.
2. Calls per request × tokens per call → peak TPM and RPM → quota tier and number of keys.
3. Latency per request → concurrency (Little) → connection pools, workers, memory.
4. Cost per request → per month; then the levers (cache, smaller model, fewer tokens, batch API).
5. Which work is interactive (seconds) and which can wait (minutes to hours: queue it, lesson 39).

## Interview questions

1. Your app averages 50 req/s and each request takes 4 s. How many requests are in flight? What
   breaks if you allow only 100 concurrent provider calls?
2. Why does latency rise sharply before a system reaches 100% utilisation? What utilisation would
   you target, and does it depend on the size of the pool?
3. Estimate the monthly cost of an agent doing 8 calls per request, 500k requests/day. Which
   numbers would you want to measure before trusting the estimate?
4. Two teams each get half the provider quota. Argue for or against one shared pool.

## Exercises

1. Run `hermes-lite capacity` for your own capstone project's expected traffic.
2. Plot `utilisation_curve()` for 1, 10 and 100 slots on one chart. What do you notice?
3. Extend `plan()` to account for retries: if 2% of calls get a 429 and are retried once, what
   happens to peak TPM?

Next: [Lesson 37: Async concurrency and backpressure](37-async-concurrency.md)

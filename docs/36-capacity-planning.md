# Lesson 36: Capacity planning: the arithmetic of scale

**Code:** [`scaling/capacity.py`](../hermes_lite/scaling/capacity.py) · **CLI:** `hermes-lite capacity` · **Tests:** `tests/test_scaling.py`

Part 8 is about **scaling AI systems**: serving many users, many requests and much data without the
system falling over or the bill exploding. Scaling LLM applications differs from scaling a normal web
application in three ways:

1. **Each request is slow and expensive.** A typical web request takes 20 ms and costs a fraction of a
   cent in compute. An LLM call takes 2-30 s and costs real money, and an agent makes 5-50 of them per
   user request.
2. **The bottleneck is usually someone else's quota.** Providers limit requests per minute (RPM) and
   tokens per minute (TPM). Long before your own servers are busy, you hit 429s.
3. **Cost scales with tokens, not with servers.** Doubling traffic doubles the bill directly. Context
   length is the biggest lever, and agents grow their context on every step.

So every scaling discussion, including every system design interview, starts with arithmetic. This
lesson gives you the three tools that do that arithmetic: a capacity plan (traffic, tokens, cost, quota),
**Little's law** (how many requests are in flight), and **queueing theory** (how long they wait, and why
you can never run at 100%). Each comes with derivations you can redo on a whiteboard.

## What you'll learn

- How to turn "1M requests a day" into peak req/s, tokens per minute, cost per month and API keys needed.
- Little's law: what it says, why it's true, and what it sizes.
- How agents multiply every number, and why their cost grows quadratically with steps.
- Why waiting explodes near 100% utilisation, derived for one server and computed for many (Erlang C).
- Why pooled capacity beats split capacity, and why burstiness makes everything worse (Kingman).
- A checklist to say out loud in any system design interview.

## 1. The capacity plan

Take 1M requests per day, 3,000 input + 300 output tokens per call, 8 s per request, and a model at
$3 / $15 per million input/output tokens ($0.30 for cached input):

```bash
uv run hermes-lite capacity --requests-per-day 1000000 --input 3000 --output 300 --latency 8 \
    --cache-hit 0.7 --tpm-per-key 2000000
```

<!-- result: lesson36 | worked -->
```
traffic      11.6 req/s average, 34.7 req/s at peak (x3)
concurrency  278 requests in flight at peak (Little's law: 34.7/s x 8s)
model calls  2,083 per minute at peak (1 per request)
tokens/min   6,250,000 input + 625,000 output at peak
cost         $0.00783/request, $7,830/day, $234,900/month ($405,000/month without caching)
provider     4 key(s)/quota tier(s) needed at peak
```
<!-- /result -->

Every line is simple arithmetic. Redo it by hand once and you can do it in an interview:

<!-- result: lesson36 | worked | ignore=86,400 60 3,000 300 2,000,000 1,000,000 -->
```
average rate   1,000,000 / 86,400 s                       = 11.6 req/s
peak rate      11.6 × 3 (peak factor)                     = 34.7 req/s
in flight      34.7 req/s × 8 s                           = 278            (Little's law, section 2)
calls/min      34.7 × 1 call × 60                         = 2,083
input TPM      2,083 × 3,000                              = 6,250,000
output TPM     2,083 × 300                                = 625,000
keys           (6,250,000 + 625,000) / 2,000,000 → 3.4    → 4
```
<!-- /result -->

Cost per call, without caching: 3,000 × $3/M + 300 × $15/M = $0.0090 + $0.0045 = **$0.0135**. With 70%
of input tokens cached, the blended input price is 0.3 × $3 + 0.7 × $0.30 = $1.11 per million, so
3,000 × $1.11/M + $0.0045 = **$0.00783**. Times 1M requests × 30 days: $234,900 instead of $405,000. That's
$170,000 a month from a stable prompt prefix (lessons 5, 13, 26).

### Average vs peak

1M/day sounds like a lot and is only 11.6 req/s on average. But traffic isn't flat: daily cycles (people
use support bots in working hours), weekly cycles, launches, marketing emails, and retries during incidents
give peaks of 2-10× the average. **Plan capacity for peak; pay for average.** The `peak_factor` of 3 is a
common default; measure yours from real traffic as soon as you have any.

### Quota: the constraint you hit first

Providers enforce TPM and RPM per key, organisation or tier. At peak this workload needs 6.9M TPM against
a 2M TPM tier: 4 keys or tiers, or a higher tier negotiated with the provider, or moving work that can wait
to a batch API (lesson 39). `plan()` computes keys from both TPM and RPM and takes the larger, because
whichever limit you hit first is the one that matters.

## 2. Little's law

```
L = λ × W
requests in the system = arrival rate × time each spends in the system
```

34.7 requests per second, each taking 8 seconds: on average **278 requests are in flight at once**.

Why it's true, in one picture: imagine every request as a horizontal bar of length W (its time in the
system) starting at its arrival time. In a window of T seconds, about λT bars start, each of length W, so
the total bar length is λTW. At any instant, the number of bars crossing that instant is L. Averaged over
the window, total bar length / T = L. So L = λW.

That argument doesn't care about the distribution of arrivals or service times. Little's law holds for
any stable system (one where arrivals don't permanently exceed capacity), which is why it's the most
useful formula in this part of the course.

What the 278 sizes:

- **Concurrency limits**: the server's semaphore (lesson 24), the async runner's limit (lesson 37).
- **Connection pools**: HTTP connections to the provider; database connections if each request holds one.
- **Memory**: 278 agents' message lists, tool outputs and buffers, at the same time.
- **Provider concurrency limits**: some providers cap concurrent requests directly.

It also works backwards: if you can only afford 100 concurrent provider calls and each takes 8 s, you can
sustain at most 100 / 8 = 12.5 req/s, however many servers you add.

## 3. Agents multiply everything

Make it an agent: 10 model calls per user request, and 80% of input tokens cached:

```bash
uv run hermes-lite capacity --requests-per-day 1000000 --input 3000 --output 300 --latency 8 \
    --cache-hit 0.8 --tpm-per-key 2000000 --calls 10
```

<!-- result: lesson36 | worked -->
```
model calls  20,833 per minute at peak (10 per request)
tokens/min   62,500,000 input + 6,250,000 output at peak
cost         $0.07020/request, $70,200/day, $2,106,000/month ($4,050,000/month without caching)
provider     35 key(s)/quota tier(s) needed at peak
```
<!-- /result -->

Ten times the calls, ten times the tokens, ten times the quota, nearly ten times the cost. And this
estimate is optimistic, because it assumes 3,000 input tokens on every call. An agent re-sends its growing
history on every step (lesson 3), so call k carries the system prompt plus everything from calls 1 to k−1.
Lesson 26's cost model showed 5 → 50 steps multiplying input tokens 54×: cost per request grows roughly
**quadratically** with steps.

That's why the cheapest scaling work is usually *fewer, smaller calls*: compression (lesson 10), caching
and routing (lesson 26), subagents with small contexts (lesson 11), and per-request budgets (lesson 42).
Each step you remove saves more than the last one, because the late steps are the expensive ones.

## 4. Queueing: why you never run at 100%

Little's law gives averages. It doesn't say how long requests **wait** for a free slot. Queueing theory
does. Model the system as c slots (the concurrent calls your quota or GPUs allow), requests arriving at
random at rate λ, each taking S seconds. Utilisation is the fraction of slots busy on average:

```
ρ = λ × S / c
```

### One slot (M/M/1)

With random (Poisson) arrivals and random (exponential) service times, the average time spent waiting in
the queue is:

```
W_q = ρ / (1 − ρ) × S
```

<!-- result: lesson36 | analytical -->
> **Analytical.** Queueing formulas (Poisson arrivals, exponential service times); real traffic is burstier.

| Utilisation ρ | 50% | 80% | 90% | 95% | 99% |
|---|---|---|---|---|---|
| Wait (× service time) | 1 | 4 | 9 | 19 | 99 |
<!-- /result -->

Where does the 1/(1−ρ) come from? The intuition: arrivals are random, so sometimes several arrive close
together and a queue forms. The queue drains at the rate of *spare* capacity, which is (1−ρ). At 50%
utilisation there's as much spare capacity as used capacity and queues clear quickly. At 99%, spare
capacity is 1%, so a queue that forms takes a hundred times longer to drain, and new bursts arrive before
it's gone.

**Latency explodes as utilisation approaches 100%.** Going from 90% to 99% busy makes the wait 11× longer
for 10% more throughput. That's why you size for a target utilisation (often 60-80%), not for 100%.

### Many slots (M/M/c) and Erlang C

With c slots, a request waits only if all c are busy. The probability of that is the **Erlang C** formula,
and the average wait follows from it:

```
a       = λ × S                      offered load: how many slots are busy on average
P(wait) = ErlangC(a, c)              probability that all c slots are busy when a request arrives
W_q     = P(wait) × S / (c − a)      average wait in the queue
```

Worked small example: 2 slots, one request per second, 1.5 s each. Then a = 1.5 and ρ = 0.75.

<!-- figures: worked -->
```
ErlangC = [a^c/c! × c/(c−a)] / [Σ_{k<c} a^k/k! + a^c/c! × c/(c−a)]
        = [1.125 × 4] / [(1 + 1.5) + 4.5]        = 4.5 / 7 = 0.643
W_q     = 0.643 × 1.5 / (2 − 1.5)                = 1.93 s
```
<!-- /figures -->

`erlang_c(1, 1.5, 2)` returns 0.6429 and `mean_wait(1, 1.5, 2)` returns 1.9286. The code computes Erlang C
through the Erlang B recursion (`b = a·b / (k + a·b)`), which avoids the huge factorials of the textbook
formula and stays numerically stable for hundreds of slots.

### Back to the workload

```python
from hermes_lite.scaling.capacity import mean_wait, slots_for_wait, erlang_c
slots_for_wait(arrival_rate=34.7, service_time=8, max_mean_wait=0.5)   # 286 slots
erlang_c(34.7, 8, 287)                                                  # 0.465
```

Little's law said 278 slots are busy on average. To keep the *average wait* under half a second you need
286. Even then, 46% of requests wait for something: just not for long on average. **Little's law gives the
floor; queueing adds the headroom.**

### Pooling beats splitting

```python
mean_wait(18, 1.0, 20)     # 0.275 s: one pool of 20 slots at 90% load
mean_wait(9, 1.0, 10)      # 0.669 s: each of two pools of 10 slots at the same 90% load
```

Same total capacity, same total traffic, and the split version waits 2.4× longer. In a shared pool, a slot
freed by one team's request can serve the other team's waiting request; in split pools, one pool can have a
queue while the other has idle slots.

The utilisation curve shows how much bigger pools can run hotter (mean wait in units of S, at a given utilisation):

<!-- result: lesson36 | analytical -->
> **Analytical.** Queueing formulas (Poisson arrivals, exponential service times); real traffic is burstier.

| Utilisation | 1 slot | 10 slots | 100 slots |
|---|---|---|---|
| 50% | 1.0 | 0.007 | 0.000 |
| 70% | 2.33 | 0.074 | 0.000 |
| 80% | 4.0 | 0.205 | 0.001 |
| 90% | 9.0 | 0.669 | 0.022 |
<!-- /result -->

With 300 slots of 8-second requests at 95% utilisation, the average wait is still only ~0.15 s. Large pools
smooth out randomness: that's the statistical argument for one shared quota pool (with fairness on top,
lesson 38) rather than a fixed slice per team.

### Burstiness makes it worse

M/M/c assumes arrivals are random but not *bursty*. Real traffic has bursts (a batch job starts, a retry
storm, a launch). Kingman's approximation for one server shows the effect:

```
W_q ≈ ρ / (1 − ρ) × (c_a² + c_s²) / 2 × S
```

c_a and c_s are the coefficients of variation (standard deviation / mean) of inter-arrival and service
times. For the random case both are 1 and the formula reduces to M/M/1. If arrivals are bursty with
c_a² = 4, the wait is 2.5× the M/M/1 value at the same utilisation. LLM service times are also highly
variable (a 10-token answer vs a 2,000-token one), which raises c_s. **Treat the M/M/c numbers as lower
bounds, and confirm with a load test (lesson 43).**

## 5. The capacity checklist

For any design question ("design a support bot for 10M users"), say these out loud:

1. **Traffic**: requests/day → average and peak req/s (state your peak factor).
2. **Tokens**: calls per request × tokens per call → peak TPM and RPM → quota tier and number of keys.
3. **Concurrency**: latency per request → in-flight requests (Little) → connection pools, workers, memory;
   add queueing headroom for your latency target.
4. **Cost**: per request → per month; then the levers (cache, smaller model, fewer tokens, batch API).
5. **Interactive vs deferrable**: which work needs an answer in seconds, and which can wait minutes or hours
   (queue it, lesson 39; batch APIs are often around half price).

## Common mistakes

- **Planning for average traffic.** The peak is what falls over.
- **Forgetting calls per request.** An agent is 5-50 model calls, not one.
- **Assuming constant context.** Agent context grows each step; cost grows faster than linearly.
- **Targeting 100% utilisation.** Waits explode long before.
- **Splitting capacity into fixed slices** when one shared pool would wait less.
- **Trusting M/M/c for bursty traffic.** It's a lower bound.
- **Ignoring retries.** During incidents they add load exactly when you have the least capacity.

## Key takeaways

- Requests/day → peak req/s → TPM and cost → keys: arithmetic you can do on a whiteboard.
- Little's law, L = λW, holds for any stable system and sizes concurrency, pools and memory.
- Agents multiply everything by calls per request, and context growth makes it worse.
- Waiting grows like 1/(1−ρ): run at 60-80% utilisation, not 100%.
- Bigger shared pools can run hotter than small split ones; burstiness raises waits further.

## Interview questions

1. **Your app averages 50 req/s and each request takes 4 s. How many requests are in flight? What breaks if
   you allow only 100 concurrent provider calls?** 200 in flight. With 100 slots you can serve at most
   100 / 4 = 25 req/s, half the arrival rate, so the queue grows without bound and requests time out. You need
   more than 200 slots; about 206 keep the average wait under half a second.
2. **Why does latency rise sharply before a system reaches 100% utilisation?** Queues drain at the rate of
   spare capacity (1−ρ), so waits scale like ρ/(1−ρ): 9× service time at 90%, 99× at 99%. Target 60-80%,
   higher for big pools, lower for bursty traffic.
3. **Estimate the monthly cost of an agent doing 8 calls per request, 500k requests/day.** Calls × tokens ×
   price × requests × 30, with caching applied to input; then state what you'd measure: real tokens per call
   (it grows with steps), cache hit rate, calls per request distribution, peak factor.
4. **Two teams each get half the provider quota. Argue for or against one shared pool.** For: pooled capacity
   waits much less at the same utilisation and absorbs one team's burst with the other's idle capacity.
   Against without safeguards: one team can starve the other, so add per-team fairness and limits (lesson 38).

## Exercises

1. Run `hermes-lite capacity` for your own capstone project's expected traffic. Which number surprised you?
2. Plot `utilisation_curve()` for 1, 10 and 100 slots on one chart. At what utilisation does each cross a
   wait of 0.1 × S?
3. Extend `plan()` to account for retries: if 2% of calls get a 429 and are retried once, what happens to
   peak TPM? What if, during an incident, 30% are retried three times?
4. Verify Little's law by simulation: generate Poisson arrivals at 10/s with exponential service times of
   mean 2 s on unlimited servers for an hour of simulated time, and compare the average number in the system
   with λW.
5. Use Kingman's formula to estimate how much more headroom you need if arrivals come in bursts with
   c_a² = 3.

Next: [Lesson 37: Async concurrency and backpressure](37-async-concurrency.md)

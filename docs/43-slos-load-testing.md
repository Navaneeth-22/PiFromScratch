# Lesson 43: SLOs, load testing and finding the limit

**Code:** [`scaling/loadtest.py`](../hermes_lite/scaling/loadtest.py) · **CLI:** `hermes-lite loadtest` · **Tests:** `tests/test_scaling.py` (`test_closed_loop_*`, `test_load_test_*`)

"How many users can it handle?" has no answer until you define *handle*. That definition is a **service level
objective (SLO)**. To find the answer, push the system past its limit on purpose, before your users do. This
lesson covers how to write the definition, how to generate load that tells the truth (most quick benchmark
scripts don't), how to read the results, and how to find the knee: the rate where latency turns upward and
goodput collapses.

Every table below comes from running `loadtest.py`: against a simulated server with a known capacity (so you
can check the answers against queueing theory), against a server that stalls for a second, and against the
test suite's fake OpenAI-compatible endpoint through the real CLI.

## What you'll learn

- SLIs, SLOs, SLAs and error budgets, with the arithmetic and burn-rate alerting.
- The latency metrics specific to LLM systems: TTFT, TPOT, E2E, throughput, goodput.
- Why percentiles, and how tail latency compounds across the many calls of an agent run.
- Open-loop vs closed-loop load, and coordinated omission, measured on a stalling server.
- Finding the knee: what latency, throughput and goodput do as load passes capacity.
- How to load test LLM systems realistically, and what to autoscale on.

## 1. SLIs, SLOs, error budgets

- **SLI** (indicator): a measured number. "p95 time to first token", "fraction of requests that succeed".
- **SLO** (objective): a target for an SLI over a window. "p95 TTFT < 1.5 s and 99.5% success, over 28 days."
- **SLA** (agreement): a contract with penalties. It's set *looser* than the SLO, so you notice and fix problems
  before you owe anyone money.
- **Error budget**: 1 − the target. 99.5% success over 28 days allows 0.5% failures. In time terms that's
  0.005 × 28 × 24 = **3.4 hours** of complete outage, or proportionally more hours of partial degradation.

The error budget is the useful part, because it turns "is this reliable enough?" into a number product and
engineering can both agree on. While budget remains, ship features and take risks. When it's spent, freeze
risky launches and work on reliability. That shared rule ends the argument between "ship faster" and "slow
down".

**Burn-rate alerts.** Don't page on every failed request, and don't wait until the budget is gone. Alert on
how fast the budget is being *spent*. A burn rate of 1 uses exactly the whole budget over the window. A burn
rate of 14.4 sustained for one hour uses 14.4 / 720 = 2% of a 30-day budget, which is worth waking someone up
for. A burn rate of 3 over six hours is a ticket for the morning. Using two windows (a long one to be sure it's
real, a short one to be sure it's still happening) avoids paging on blips that already ended. This is the
approach in Google's SRE workbook.

**Choosing targets for an LLM product.** Start from what users feel. Chat users notice a first token later than
about a second. Agent users care about task completion time and success rate more than streaming. Then look at
what you can actually achieve: provider latency is part of your SLI, and you can't promise more than your
provider delivers, unless you add a fallback provider (lesson 15).

## 2. The latency metrics of LLM systems

| Metric | What it measures | Who cares |
|---|---|---|
| **TTFT**, time to first token | queueing + prefill (lesson 41) | chat users: "is it working?" |
| **TPOT / ITL**, time per output token | decode speed after the first token | people reading streamed text (20+ tok/s feels fine) |
| **E2E**, end-to-end latency | the whole request | agents, APIs, non-streaming callers |
| **throughput** | requests/s, tokens/s completed | capacity and cost |
| **goodput** | requests/s that **met the SLO** | what you can actually sell |

`loadtest.py` measures TTFT on the client side: `chat_call` streams the response and records when the first
content chunk arrives. TPOT comes from the rest:

```python
@property
def tpot_s(self):
    if self.ttft_s is None or self.output_tokens < 2:
        return None
    return (self.e2e_s - self.ttft_s) / (self.output_tokens - 1)
```

**Measure where the user is.** A server that logs "TTFT" from when *it* started processing leaves out the time
the request sat in a queue, which is exactly the time that grows under load. In section 4's stall experiment,
the simulated server reports a fixed 10 ms "TTFT", so the TTFT row stays at 0.010 s throughout while users wait
up to a second. All of that wait ends up in E2E (and, through the formula above, inflates TPOT). Client-side
measurement is the only kind that includes the queue.

**Goodput vs throughput.** Throughput counts every completed request. Goodput counts only those that met the SLO
individually:

```python
def goodput(self, slo):
    good = lambda s: (slo.ttft_p95_s is None or (s.ttft_s is not None and s.ttft_s <= slo.ttft_p95_s)) and ...
    return sum(good(s) for s in self.ok) / self.duration_s
```

Under overload they move in opposite directions: throughput holds at capacity while goodput collapses (section
5). A system that answers every request in 30 seconds has high throughput and zero goodput.

## 3. Percentiles, and why the tail compounds

Report **percentiles**: p50 for the typical request, p95 and p99 for the tail. The mean hides the tail, since
one 30-second request among 99 fast ones barely moves it. And at scale the tail is common: at 1M requests a
day, p99 happens 10,000 times.

The tail also **compounds** when one user action makes many calls. If each call independently has a 1% chance
of hitting its p99:

<!-- figures: worked -->
```
P(at least one call ≥ p99) = 1 − 0.99^n
n = 1:  1%        n = 10:  9.6%        n = 30:  26%
P(at least one call ≥ p95) with n = 30:  1 − 0.95^30 = 79%
```
<!-- /figures -->

An agent run of 30 model calls hits the per-call p95 in most runs, and a quarter of runs hit the p99. For
agents, *per-call* tail latency becomes *typical run* latency. That's why agent SLOs should be written on run
completion time, measured directly, and why cutting per-call tail latency (hedging, timeouts with retries,
lesson 15) pays off more for agents than for chat.

## 4. Open loop vs closed loop: coordinated omission

There are two ways to generate load, and they give very different answers when the system struggles.

```python
async def closed_loop(call, users, duration_s):
    async def user():
        while time.monotonic() - t0 < duration_s:
            samples.append(await _timed(call))        # wait for the reply, then send the next request

async def open_loop(call, rps, duration_s, seed=0):
    while next_at < duration_s:
        await asyncio.sleep(...)                      # wait until the next scheduled arrival
        tasks.append(asyncio.create_task(_timed(call, scheduled)))  # send it, whether or not earlier ones finished
        next_at += rng.expovariate(rps)               # Poisson arrivals
```

- **Closed loop**: N virtual users, each waiting for its response before sending the next. Most quick benchmark
  scripts work this way (a `for` loop of requests, or N threads doing the same).
- **Open loop**: requests arrive on a schedule (Poisson at R per second) regardless of whether earlier ones
  finished. That's how real users behave: thousands of independent people don't wait for each other.

The test `test_closed_loop_hides_the_stall_open_loop_shows_it` uses a one-worker server (10 ms per request) that
**freezes for one second** half a second in, like a GC pause, a deploy or a noisy neighbour. Both modes ran for
3 s:

<!-- figures: simulated -->
> **Simulated.** A one-worker fake server with a scripted one-second stall; re-runs differ slightly.

```
closed-loop (1 users) load: 196 requests in 3.0s, achieved 65.15/s, errors 0.0%
            p50     p95     p99   (seconds)
E2E     0.010   0.010   0.012

open-loop load: 99 requests in 3.0s (offered 40/s), achieved 32.98/s, errors 0.0%
            p50     p95     p99   (seconds)
E2E     0.130   0.865   0.981
```
<!-- /figures -->

Against an SLO of p95 E2E ≤ 100 ms:

<!-- figures: simulated -->
> **Simulated.** A simulated server driven in real time with asyncio; re-runs differ by a few percent.

| | Requests > 100 ms | p95 E2E | SLO | Goodput |
|---|---|---|---|---|
| closed loop | **1 of 196** | 0.010 s | met | 64.8/s |
| open loop | **57 of 99** | 0.865 s | violated | 14.0/s (of 33.0/s achieved) |
<!-- /figures -->

The server and the stall are identical, and the verdicts are opposite. The closed-loop user was *waiting* during
the stall, so it sent nothing and recorded one slow sample. In the open loop, about 40 requests arrived during
that second and every one of them waited, some for the whole second. The open-loop numbers are what users would
have experienced.

The closed loop reduced its request rate exactly when the system was struggling, so it never recorded the bad
measurements. Gil Tene named this **coordinated omission**: the load generator coordinates with the system under
test and omits the samples that matter. Use closed loops to answer "what's the maximum throughput?". Use **open
loops for anything about latency**.

### Coordinated omission can sneak back in through the client

An open loop only fixes the problem if latency is timed from the **scheduled** arrival. The first version of
`_timed` started its clock when the request was actually sent. If the load generator itself falls behind (its
event loop is busy, its connection pool is full, a GC pause in the client), a request scheduled for t = 1.000 s
might leave at t = 1.300 s, and those 300 ms vanish from the measurement. That's the same omission, now hidden
inside the client. The fix is one argument:

```python
async def _timed(call, scheduled=None):
    sent = time.monotonic()
    origin = scheduled if scheduled is not None else sent   # open loop passes the schedule
    lag = max(0.0, sent - origin)
    ttft, tokens = await call()
    return Sample(origin, ttft + lag, time.monotonic() - origin, tokens, send_lag_s=lag)
```

Each sample also records `send_lag_s`, and `summary()` prints a warning when the client was more than 50 ms
late: the numbers are still honest, but a faster client would give cleaner ones. Similarly, a request the
client *couldn't* send (it hit its `max_outstanding` safety valve) is recorded as an error sample, not silently
skipped: a user who never got served is the worst latency of all. This is exactly how wrk2 and HdrHistogram's
"expected interval" correction work. `test_open_loop_latency_includes_client_send_lag` checks it.

## 5. Finding the knee

A simulated server with a known capacity makes the results checkable: 4 workers, 200 ms per request, so
capacity is 4 / 0.2 = **20 requests/s**. SLO: p95 E2E ≤ 0.5 s. Open-loop steps of 10 s each (`find_knee` does
this loop for you):

<!-- figures: simulated -->
> **Simulated.** A fake server with a known capacity (4 workers × 200 ms) so the knee can be checked; real servers are noisier.

| Offered rps | Utilisation | Achieved | p50 | p95 | p99 | Goodput | SLO |
|---|---|---|---|---|---|---|---|
| 5 | 25% | 5.37 | 0.201 | 0.202 | 0.202 | 5.37 | met |
| 10 | 50% | 9.73 | 0.201 | 0.294 | 0.349 | 9.73 | met |
| 15 | 75% | 16.12 | 0.226 | 0.609 | 0.638 | 13.98 | violated |
| 18 | 90% | 18.46 | 0.325 | 0.869 | 0.934 | 12.89 | violated |
| 20 | 100% | 19.53 | 0.498 | 1.109 | 1.174 | 9.95 | violated |
| 22 | 110% | 19.67 | 0.862 | 1.752 | 1.783 | 2.51 | violated |
| 25 | 125% | 19.66 | 1.701 | 2.920 | 3.069 | 1.99 | violated |
<!-- /figures -->

(Achieved rates differ a little from offered because Poisson arrivals are random: seed 1 sent slightly more than
5/s and slightly fewer than 10/s.)

Read the simulated run column by column:

- **p50 is flat to 75% utilisation, then climbs.** That's lesson 36's queueing curve: waiting time grows like
  ρ / (1 − ρ). The **p95 moves first**, already at 50% (0.294 s vs 0.201 s in the simulation), because tails feel queueing
  earliest.
- **Achieved throughput flattens at about 19.7/s** and never exceeds capacity, however much you offer. Past
  that point, extra load only adds queue.
- **Goodput peaks below capacity and then collapses**: 14/s at 15 rps, 2/s at 25 rps. Overload doesn't just fail
  the extra requests. It makes *every* request wait in a growing queue, so almost none meet the SLO. And because
  this run stops after 10 s, the overloaded rows understate it: in a real overload the queue keeps growing for
  as long as it lasts. This is why lesson 37's load shedding (reject early with 429) protects goodput: a fast
  "no" to 20% of requests keeps the other 80% within the SLO.

**Capacity is the highest rate that still meets the SLO**, here between 10 and 15 rps, not the 20 rps where the
system "still works". Run at about 70% of that, to leave room for bursts and for losing a replica. The capacity
depends on the SLO: with a looser 1 s target this server would pass at 18 rps.

**The closed loop can't find the knee.** The same server under closed loops:

<!-- figures: simulated -->
> **Simulated.** A simulated server driven in real time with asyncio; re-runs differ by a few percent.

```
closed 4 users:  achieved 19.94/s   p50 0.201   p95 0.201
closed 8 users:  achieved 19.94/s   p50 0.401   p95 0.401
closed 16 users: achieved 19.94/s   p50 0.802   p95 0.803
```
<!-- /figures -->

Doubling users doubles latency and adds no throughput. That's Little's law (lesson 36): N = X × R, so with X
fixed at 20/s, R = N / 20. The closed loop never shows the collapse, because it can never offer more than the
system completes. It tells you the maximum throughput (19.94/s on the simulated server), and that's all it can tell you.

### Running it against a real endpoint

```bash
uv run hermes-lite loadtest --base-url http://localhost:8000/v1 --model my-model --rps 5 --duration 60 --slo-ttft 0.5 --slo-e2e 1
```

Against the test suite's fake endpoint (`FakeLLM(latency=0.2)`), open loop at 5/s, then a closed loop with 4
users:

<!-- figures: simulated -->
> **Simulated.** The test suite's fake endpoint, not a model.

```
open-loop load: 43 requests in 10.1s (offered 5/s), achieved 4.28/s, errors 0.0%
            p50     p95     p99   (seconds)
TTFT    0.204   0.209   0.299
TPOT    0.000   0.000   0.000
E2E     0.205   0.209   0.300
goodput 4.28 req/s within SLO; SLO met

closed-loop (4 users) load: 188 requests in 10.0s, achieved 18.73/s, errors 0.0%
...
goodput 18.73 req/s within SLO; SLO met
```
<!-- /figures -->

Poisson arrivals gave 43 requests rather than exactly 50. TPOT is 0 because the fake server sends its whole reply
in one chunk, while a real model streams token by token. `--users N` switches to a closed loop for measuring
throughput.

## 6. How to load test LLM systems properly

- **Realistic prompts and outputs.** Sample prompt and output lengths from production logs. Output length drives
  decode time and KV memory (lesson 41), so a "say hello" test measures almost nothing. Long-tailed lengths
  matter too: they're what made static batching fail in lesson 41.
- **Warm up first** (connection pools, caches, JIT, autoscaling) and leave the warm-up out of the results.
- **Watch caching.** Identical test prompts all hit prompt caches and response caches (lesson 26), so latency
  looks far too good. Vary the content, or measure cached and uncached traffic separately on purpose.
- **Don't load test someone else's production API** beyond your quota and their terms. Test your own components
  against a fake (`FakeLLM(latency=...)`), and real self-hosted servers on your own hardware.
- **Measure client-side, explain server-side.** Client measurements are the truth about users. Server metrics
  (queue depth, batch size, KV cache use, GPU utilisation, provider 429s) explain *why*.
- **Check the load generator itself.** A generator that can't keep up is a closed loop in disguise. Watch its
  CPU, its event loop lag and its connection limits. One example: Python's `http.server` listens with a backlog
  of 5 connections by default, and a burst beyond that gets connection attempts dropped and retried about a
  second later. The fake server sets `request_queue_size = 1024` for exactly this reason, and such a
  one-second cliff can look like a server problem when it's a socket setting.
- **Run the other test shapes too.** *Soak tests* (hours at moderate load) catch memory leaks, connection
  exhaustion and slowly growing tables (lesson 39's `done` rows). *Spike tests* (0 → 5× in seconds) check
  autoscaling and load shedding. *Stall tests*, like section 4's, check behaviour during a pause or a failover.

## 7. Autoscaling

Scale on the signal that *predicts* trouble. For LLM servers that's **queue depth, in-flight requests or KV
cache use**. CPU stays low while requests wait on the GPU or the provider, so CPU-based autoscaling never fires.
For agent workers, scale on job queue age (lesson 39).

Scaling has delays. A new GPU server has to load its weights: minutes for a 70B model (lesson 41). Autoscaling
can't react to a spike faster than that, so keep headroom (the 70% rule), scale ahead of known patterns
(predictive scaling from the daily traffic curve), and shed load while capacity arrives. Scale-to-zero saves
money on idle models but makes the first request wait for a cold start, which is fine for internal batch tools
and poor for user-facing chat.

## Common mistakes

- **Closed-loop latency numbers.** A stall that affected 57 of 99 users showed up as 1 slow sample in 196.
- **Reporting the mean.** It hides the tail, and the tail is what agents hit.
- **Server-side TTFT.** It leaves out queueing, the part that grows under load.
- **Calling the crash point "capacity".** The system "worked" at 25 rps with goodput at 2/s. Capacity is the
  highest rate that meets the SLO.
- **Identical test prompts.** Cache hits make everything look fast.
- **Running at 100% of measured capacity.** No room for bursts, a failed replica or a slow provider.
- **Autoscaling on CPU.** It stays low while requests queue for the GPU.
- **SLOs without error budgets.** The target becomes a slogan with no consequences.

## Key takeaways

- Define *handle* first: an SLO on user-visible SLIs (TTFT, E2E, success), with an error budget and burn-rate
  alerts.
- Report percentiles. Tails compound: an agent making 30 calls hits the per-call p95 in 79% of runs.
- Use open-loop load for latency. Closed loops hide stalls through coordinated omission: 1 slow sample instead
  of 57.
- As load passes capacity, throughput flattens, latency climbs without limit and goodput collapses. Capacity is
  the last rate that meets the SLO, and you run at about 70% of it.
- Measure on the client, use realistic and varied prompts, warm up, and check that the load generator itself
  keeps up.
- Autoscale on queue depth or KV use, not CPU, and plan for minutes of scale-up delay.

## Interview questions

1. **Define SLI, SLO, SLA and error budget for a chat assistant.** SLIs: p95 client-side TTFT, the fraction of
   requests completing without error. SLO: p95 TTFT < 1.5 s and 99.5% success over 28 days. SLA: a looser
   contractual promise, say 99%, with credits. Error budget: 0.5% of requests, or about 3.4 hours of full outage
   per 28 days, spent on deploys and experiments and protected by burn-rate alerts.
2. **Why report p95/p99 instead of the average? Why does the tail matter more for agents?** The mean hides rare
   slow requests, and at scale "rare" is thousands a day. An agent run makes many sequential calls, so
   P(some call hits p95) = 1 − 0.95^n, which is 79% at 30 calls. The per-call tail becomes the typical run.
3. **What is coordinated omission, and how do you design a load test that avoids it?** A closed-loop generator
   waits for responses, so it sends less load exactly when the system stalls, and the stall shows up as one
   sample instead of many. Avoid it with open-loop arrivals on a schedule, latency measured from the *intended*
   send time, and a generator checked for keeping up.
4. **Your load test shows a great p50 but a terrible p99. List likely causes.** Queueing near saturation, GC or
   compaction pauses, cold caches or cold starts, long-tailed prompt or output lengths, retries with backoff, a
   slow replica or shard (lesson 40's fan-out), provider rate limiting, connection-pool or socket-backlog limits,
   or the load generator itself.
5. **Which metric would you autoscale an LLM inference service on, and why not CPU?** Queue depth, in-flight
   requests or KV cache use, because they rise before latency does. CPU stays low because the work is on the GPU
   or with the provider. Add headroom and predictive scaling, since GPU replicas take minutes to start.
6. **Throughput is flat at 19.7/s while you raise load from 20 to 25 rps. What's happening to users?** The system
   is at capacity. Extra arrivals queue, so latency grows for as long as the overload lasts: p50 went from 0.5 s
   to 1.7 s, and goodput fell from 10/s to 2/s. Shed load or add capacity. More offered load can't add
   throughput.

## Exercises

1. Run `find_knee` against `FakeLLM` behind `server.py` (lesson 24) and find the rate where the semaphore starts
   returning 429s. How does goodput behave with shedding compared with section 5's server without it?
2. Add TPOT to the fake server: stream the reply word by word with a delay, then check `tpot_s` in the report.
3. Fix coordinated omission inside the open loop too: record each request's *intended* start time and measure
   latency from it. When does that differ from the actual start?
4. Compare section 5's table with the M/D/c queueing formulas (or a simulation): does the measured p95 at 75%
   utilisation match theory?
5. Write an SLO document for your capstone: SLIs, targets, window, error budget, burn-rate alert thresholds, and
   the measured values from a load test.

Next: [Lesson 44: Scaling laws and test-time compute](44-scaling-laws-test-time-compute.md)

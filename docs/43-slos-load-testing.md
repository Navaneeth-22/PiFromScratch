# Lesson 43: SLOs, load testing and finding the limit

**Code:** [`scaling/loadtest.py`](../hermes_lite/scaling/loadtest.py) · **CLI:** `hermes-lite loadtest` · **Tests:** `tests/test_scaling.py` (`test_closed_loop_*`, `test_load_test_*`)

"How many users can it handle?" has no answer until you define *handle*. That definition is a
**service level objective (SLO)**, and the way to find the answer is to push the system past its
limit on purpose, before your users do.

## SLIs, SLOs, error budgets

- **SLI** (indicator): a measured number. "p95 time to first token", "fraction of requests that
  succeed".
- **SLO** (objective): a target for the SLI over a window. "p95 TTFT < 1.5 s and 99.5% success,
  over 28 days."
- **Error budget**: 1 - the target. 99.5% success allows 0.5% failures, ~3.6 hours a month. While
  budget remains, ship features; when it's spent, prioritise reliability. It turns "is this good
  enough?" into a number both product and engineering agree on.
- **SLA**: a contract with penalties, set looser than your SLO.

## The latency metrics of LLM systems

| metric | what it measures | who cares |
|---|---|---|
| **TTFT** time to first token | queueing + prefill | chat users: "is it working?" |
| **TPOT/ITL** time per output token | decode speed | readers of streamed text (~20+ tok/s feels fine) |
| **E2E** end-to-end latency | the whole request | agents, APIs, non-streaming callers |
| **throughput** | tokens/s, requests/s | capacity and cost |
| **goodput** | requests/s that **met the SLO** | what you can actually sell |

Report **percentiles**: p50 (typical), p95/p99 (the tail). The mean hides the tail, and at
scale the tail matters: if one page load makes 10 calls, the chance at least one of them hits the
p99 is 1 - 0.99^10 ≈ 10%. An agent making 30 calls will hit its p99 most of the time.

## Open loop vs closed loop (coordinated omission)

There are two ways to generate load:

- **Closed loop**: N virtual users, each waits for its response before sending the next. Most
  quick benchmark scripts work this way.
- **Open loop**: requests arrive on a schedule (Poisson at R/s) whether or not earlier ones have
  finished. That's how real, independent users behave.

They give different answers when the system stalls. `test_closed_loop_hides_the_stall_open_loop_shows_it`
simulates a one-worker server (10 ms per request) that freezes for 1 s, like a GC pause or a
deploy:

- **Closed loop, 1 user**: the user waits out the stall, so the stall costs **one** slow sample
  among ~200 fast ones. p95 latency: **10 ms**. "Looks great."
- **Open loop, 40 req/s**: ~40 requests arrive during the stall and **all** of them wait.
  p50 latency: **130 ms**, p95: **860 ms**. That's what users would have experienced.

The closed loop slowed its own request rate exactly when the system struggled, and so omitted the
bad measurements. This is **coordinated omission** (Gil Tene's term). Use closed loops to
measure maximum throughput; use **open loops for latency SLOs**.

## Finding the knee

```bash
uv run hermes-lite loadtest --base-url http://localhost:8000/v1 --model my-model --rps 5 --duration 60
```

Here it is against `FakeLLM(latency=0.2)` for 10 s (Poisson arrivals, so 43 requests rather than
exactly 50):

```
open-loop load: 43 requests in 10.1s (offered 5/s), achieved 4.28/s, errors 0.0%
            p50     p95     p99   (seconds)
TTFT    0.205   0.208   0.263
TPOT    0.000   0.000   0.000
E2E     0.206   0.209   0.266
goodput 4.28 req/s within SLO; SLO met
```

(TPOT is 0 because the fake server sends its whole reply in one chunk; a real model streams.)

Step the offered rate up (`find_knee`): 1, 2, 5, 10, 20 req/s. Latency stays flat, then bends
up sharply (lesson 36's queueing curve), then errors start. **Capacity is the highest rate that
still meets the SLO**, not the rate at which things crash. Run at ~70% of it, to leave room for
bursts and a failed replica.

## How to load test LLM systems properly

- **Realistic prompts**: sample prompt and output lengths from production logs. Output length
  drives decode time and KV memory (lesson 41); a "say hi" test tells you little.
- **Warm up** first (connection pools, caches, JIT, autoscaling), and don't count the warm-up.
- **Watch prompt caching**: identical test prompts all hit the cache, so latency looks too good.
  Vary the content, or test cached and uncached deliberately.
- **Don't load test a provider's production API** beyond your quota and their terms. Test your
  own components with a fake (`FakeLLM(latency=...)`), and real self-hosted servers on your
  hardware.
- **Measure from the client side**, and record server-side metrics (queue depth, batch size, KV
  usage, GPU utilisation) to explain what you see.
- **Soak tests**: hours at moderate load catch memory leaks and connection exhaustion; **spike
  tests**: 0 → 5x in seconds checks autoscaling and load shedding.

## Autoscaling

Scale on the signal that predicts trouble: for LLM servers that's **queue depth or in-flight
requests** (and KV cache usage), not CPU, which stays low while waiting on the GPU or the
provider. Scaling GPU servers takes minutes (weights to load), so keep headroom or scale on a
predictive schedule. Scale-to-zero saves money but makes the first request slow (cold start).

## Interview questions

1. Define SLI, SLO, SLA and error budget for a chat assistant.
2. Why report p95/p99 instead of the average? Why does the tail matter more for agents?
3. What is coordinated omission? How would you design a load test that avoids it?
4. Your load test shows great p50 but terrible p99. List likely causes.
5. Which metric would you autoscale an LLM inference service on, and why not CPU?

## Exercises

1. Run `find_knee` against `FakeLLM` behind `server.py` and find the rate where the semaphore
   starts returning 429s.
2. Add TPOT to the fake server: stream the reply word by word with a delay, and check `tpot_s`.
3. Write an SLO report for your capstone: targets, measured values, error budget remaining.

Next: [Lesson 44: Scaling laws and test-time compute](44-scaling-laws-test-time-compute.md)

# Lesson 37: Async concurrency and backpressure

**Code:** [`scaling/async_runner.py`](../hermes_lite/scaling/async_runner.py) · **Tests:** `tests/test_scaling.py` (`run_batch`, `AsyncTokenBucket`)

You need to run an eval over 5,000 tasks, embed 2M chunks, or label 100k support tickets. One call at a
time at 3 s each is more than 4 hours for 5,000 calls. Run 50 at once and it's 5 minutes. So the
temptation is to fire everything at once, and that is how most batch pipelines cause their first outage.

This lesson builds `run_batch`, the core of every offline LLM pipeline: bounded concurrency, a shared rate
limit, per-call deadlines, retries that don't stampede, results in order, partial failure. Then it widens
to **backpressure**, the general principle that keeps overloaded systems degrading gracefully instead of
collapsing. Every number below comes from running the code against a simulated 200 ms LLM call.

## What you'll learn

- Why async suits LLM work, and when threads or processes are the better tool.
- Why `asyncio.gather` over thousands of calls is an outage, and the three controls that fix it.
- How concurrency translates into throughput (Little's law again), measured.
- Concurrency limits vs rate limits, and why you need both.
- Retrying without a thundering herd: backing off outside the semaphore, jitter, Retry-After.
- Backpressure, load shedding and retry storms.
- Ordering, partial failure, progress and resumability.

## 1. Why async fits LLM work

An LLM call spends almost all of its time waiting: for the network, for the provider's queue, for tokens
to be generated on someone else's GPU. Waiting doesn't need a CPU. Python's `asyncio` runs many tasks on
one thread: when a task `await`s a network response, the event loop switches to another task that's ready.
One thread can keep thousands of calls in flight.

| Work | Best tool | Why |
|---|---|---|
| 1,000 LLM / HTTP calls | `asyncio` | I/O-bound; one thread, cheap tasks, thousands in flight |
| a few blocking SDK calls inside an async app | threads (`asyncio.to_thread`, a pool) | the library isn't async; lesson 24's bridge |
| tokenising 1M documents, computing embeddings on CPU | processes (`ProcessPoolExecutor`) | CPU-bound; Python's GIL lets only one thread run Python bytecode at a time |

Threads also work for I/O (Hermes Lite's `delegate_task` and parallel tools use a pool, lessons 3 and 11),
but each OS thread reserves its own stack (often 8 MB of virtual memory) and the OS schedules them. At a
few dozen concurrent calls that's fine; at thousands, async is the standard choice.

## 2. The one-liner outage

```python
results = await asyncio.gather(*(client.chat.completions.create(...) for p in prompts))
```

With 5,000 prompts this starts 5,000 requests at the same instant. What happens next:

1. 5,000 connections open at once; the process may hit its file-descriptor limit.
2. The provider sees a burst far over your rate limit and returns a wall of 429s.
3. Every failed call retries after the same backoff, so they all collide again.
4. Calls that did get through are slow, because the provider is queueing them.

One line, four failure modes. Production code needs three controls.

## 3. Three controls, all in `run_batch`

```python
report = await run_batch(prompts, openai_caller(client, model), concurrency=16, rpm=500,
                         max_attempts=4, timeout_s=120)
```

### Control 1: a concurrency limit

```python
sem = asyncio.Semaphore(concurrency)
...
async with sem:      # the limit covers only the time we actually hold a request open
    res.output = await asyncio.wait_for(call(item), timeout_s)
```

At most N requests in flight. By Little's law (lesson 36), throughput ≈ N / latency. Measured with a
200 ms simulated call:

<!-- figures: simulated -->
> **Simulated.** A fake 200 ms call driven in real time; re-runs differ slightly.

```
concurrency   1: 20 items in  4.01s ->    5.0/s, peak in flight 1
concurrency   4: 200 items in 10.03s ->   19.9/s, peak in flight 4
concurrency  16: 200 items in  2.61s ->   76.6/s, peak in flight 16
concurrency  64: 200 items in  0.81s ->  248.3/s, peak in flight 64
concurrency 200: 200 items in  0.20s ->  979.1/s, peak in flight 200
```
<!-- /figures -->

The prediction for 16 slots is 16 / 0.2 s = 80/s; measured 76.6/s. Throughput scales linearly with
concurrency here because the simulated provider never slows down. A real provider does: past some
concurrency, its queue grows and per-call latency rises, so throughput flattens while latency climbs. That
inflection is the signal: **raise N until latency starts rising or you hit the provider's limit**; past that
point you're only moving the queue from your process to theirs. `test_more_concurrency_more_throughput`
checks the scaling: 12 slots beat 2 by more than 3×.

### Control 2: a rate limit

The semaphore bounds *concurrency*, but providers limit *rate*. Ten slots of 0.5 s calls is 20 req/s =
1,200 RPM, which may be far over your quota. So a token bucket, shared by all tasks, meters starts:

```python
class AsyncTokenBucket:
    async def acquire(self, n=1.0):
        async with self._lock:          # one waiter at a time keeps it fair (FIFO-ish) and correct
            while True:
                now = self.clock()
                self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
                self.last = now
                if self.tokens >= n:
                    self.tokens -= n
                    return
                await asyncio.sleep((n - self.tokens) / self.rate)
```

The bucket refills continuously at `rpm / 60` tokens per second up to a small capacity (the allowed burst).
`acquire` takes a token if one is available, or sleeps exactly long enough for one to accumulate. It uses
`asyncio.sleep`, never `time.sleep`, which would freeze the whole event loop and every other task with it.
The `asyncio.Lock` serialises waiters, so two tasks can't both see "1 token left" and both take it.

Measured, with 64 slots but `rpm=600` (10 per second, burst of 10):

<!-- figures: simulated -->
> **Simulated.** A fake 200 ms call driven in real time; re-runs differ slightly.

```
concurrency 64, rpm 600: 60 items in 5.20s -> 11.5/s, peak in flight 12
```
<!-- /figures -->

The first 10 start immediately (the burst), then one every 0.1 s: the other 50 take 5 s to start, and the
last one finishes 0.2 s later, so 5.2 s. The rate limit, not the semaphore, decides throughput, and only ~2-12 requests are ever in
flight (Little: 10/s × 0.2 s = 2 on average).

Ideally you'd also limit **tokens** per minute, since that's what providers count. A 50-token prompt and a
50,000-token prompt cost the same RPM but very different TPM. Lesson 38's limiter reserves estimated tokens
before a call and settles the real count after.

### Control 3: deadlines

```python
res.output = await asyncio.wait_for(call(item), timeout_s)
```

A hung connection must not hold a slot forever: with 16 slots, 16 hung calls stop the whole pipeline.
`wait_for` cancels the call after `timeout_s` and raises `TimeoutError`, which the retry logic treats as
retryable. Every network call in production has a timeout; the only question is whether it's chosen
deliberately or is the library's default (sometimes infinite).

## 4. Retries without a thundering herd

```python
except Exception as exc:
    res.error = f"{type(exc).__name__}: {exc}"[:300]
    retryable = isinstance(exc, asyncio.TimeoutError) or is_retryable(exc)
    if not retryable or attempt == max_attempts - 1:
        break
    delay = retry_after_seconds(exc) or random.uniform(0, min(20.0, 0.5 * 2**attempt))
finally:
    in_flight -= 1
...
await asyncio.sleep(delay)  # back off OUTSIDE the semaphore, so others can use the slot
```

`run_batch` retries what's worth retrying (429, 5xx, timeouts, connection errors; lesson 15) and fails fast
on the rest. A demo with 40 items that each time out 30% of the time, plus one item that raises a
non-retryable error:

```
attempts histogram [(1, 28), (2, 11), (3, 2)] errors 1 calls 56
bad item: 1 ValueError: 400-style: invalid input
```

28 items succeeded first time, 11 needed a second attempt, 2 a third; 56 calls for 41 items. The bad item
was tried **once**: a 400 won't succeed on attempt 4, and retrying it would waste quota and time.

Two details matter at scale:

- **Back off outside the semaphore.** Look at where `await asyncio.sleep(delay)` is: after the `async with sem`
  block has exited. A task sleeping 8 seconds for its next attempt gives its slot to another task. If it slept
  *inside* the block, a burst of 429s would leave every slot occupied by sleeping tasks: the pipeline would
  stall completely while doing nothing.
- **Full jitter, and Retry-After first.** If 200 tasks get a 429 at the same moment and all retry after exactly
  2 seconds, they collide again at exactly the same moment: a thundering herd. `random.uniform(0, cap)` spreads
  retries across the whole window (lesson 15's "full jitter"). If the provider sends a `Retry-After` header, it
  knows better than any guess, so it wins.

## 5. Backpressure

**Backpressure** means a slow consumer slows the producer down, instead of letting work pile up in between.
The semaphore *is* backpressure for provider calls: when 16 are in flight, the 17th task waits. The same idea
appears at every layer:

- **Bounded queues.** An `asyncio.Queue(maxsize=1000)` between a file reader and workers: `await queue.put()`
  blocks when the queue is full, so reading a 10 GB file doesn't load it all into memory while workers lag behind.
  An unbounded queue is a memory leak waiting for a slow day.
- **Early rejection.** A server that returns **429 or 503 when its own capacity is full** (the semaphore in
  `server.py`, lesson 24) instead of accepting work it can't finish. A fast "no, retry in 5 s" is kinder than a
  slow timeout after 60 s, and it tells clients and load balancers to go elsewhere.
- **Load shedding.** Under overload, drop the cheapest-to-lose work first: prefetching, background reviews,
  low-priority batch jobs, to protect interactive traffic.

### Retry storms: what happens without backpressure

```
1. traffic spike → queue grows → latency rises past client timeouts
2. clients time out and retry → arrival rate doubles
3. the server is still working on the requests clients gave up on → wasted capacity
4. latency rises further → more timeouts → more retries → collapse
```

Each step makes the next worse. The system's useful throughput can fall to near zero while it's 100% busy,
serving requests nobody is waiting for anymore. Three mechanisms break the loop: **bounded queues with early
rejection** (don't accept work you can't finish), **retry limits with jittered backoff** (lesson 15; also
retry budgets, retries ≤ ~10% of traffic), and **deadlines that propagate** (when the client gives up, stop
working on its request). Systems with these degrade: they serve fewer requests well. Systems without them
collapse: they serve none.

## 6. Order, partial failure, progress

- **Results in input order.** `asyncio.gather` returns results in the order the coroutines were passed, not
  the order they finished. Each `BatchResult` carries its `index`, `output` or `error`, `attempts` and
  `latency_s`, so one bad item doesn't kill a 5,000-item run, and you can see exactly which failed and why.
- **Stream results out.** `on_result` is called as each item finishes: write it to a JSONL file immediately, so
  a crash at item 4,000 doesn't lose the first 3,999. Better, make the job **resumable** by skipping indices
  already in the file (exercise 2).
- **Know when to stop being clever.** A job that takes hours, must survive restarts, or is shared by many
  workers belongs in a durable queue (lesson 39), not one process's memory.
- **Check for a batch API.** For big offline jobs, providers' batch APIs are often around half price, with
  results within hours and no rate-limit juggling on your side.

## Common mistakes

- **Unbounded `gather`** over thousands of calls.
- **Only a semaphore**, no rate limit (or the reverse).
- **`time.sleep` in async code**, freezing the event loop.
- **Backing off while holding the slot.**
- **Retrying non-retryable errors.**
- **No timeouts**, so hung calls eat the concurrency.
- **Unbounded queues** between stages.
- **Holding all results in memory** until the end of a long job.

## Key takeaways

- Async keeps thousands of I/O-bound calls in flight on one thread; use processes for CPU-bound work.
- Three controls: a concurrency limit (semaphore), a shared rate limit (token bucket), deadlines.
- Throughput ≈ concurrency / latency until the provider pushes back; then stop raising concurrency.
- Retry only what's retryable, with jitter and Retry-After, backing off outside the semaphore.
- Backpressure (bounded queues, early rejection, load shedding) makes overload degrade instead of collapse.

## Interview questions

1. **What's wrong with `asyncio.gather` over 10,000 API calls? Fix it.** It starts them all at once: file
   descriptors, a 429 wall, synchronised retries, provider queueing. Bound concurrency with a semaphore, meter
   starts with a token bucket, add timeouts, retry with jitter outside the semaphore.
2. **Concurrency limit vs rate limit: why do you need both?** Concurrency bounds simultaneous requests
   (resources, the provider's concurrency); rate bounds requests per unit time (the provider's RPM/TPM). Short
   calls can exceed the rate at low concurrency; long calls can exceed concurrency at a low rate.
3. **Why should backoff happen outside the semaphore?** Sleeping tasks would hold slots, so a burst of 429s stalls
   the pipeline while it does nothing.
4. **What is a retry storm, and which mechanisms prevent it?** Timeouts cause retries that add load that causes
   more timeouts. Prevent it with bounded queues and early rejection, limited jittered retries (retry budgets), and
   propagated deadlines.
5. **asyncio vs threads vs processes for (a) 1,000 LLM calls, (b) tokenising 1M documents?** (a) asyncio, I/O-bound.
   (b) processes, CPU-bound and limited by the GIL.

## Exercises

1. Add a tokens-per-minute bucket to `run_batch` (estimate tokens as `len(prompt) / 4 + max_tokens`). What happens
   when one prompt is larger than the bucket's capacity?
2. Make `run_batch` resumable: take a JSONL path, skip indices already in it, append as results arrive. Kill it
   halfway and restart.
3. Use `FakeLLM(latency=0.2)` and measure throughput for concurrency 1, 2, 4, ... 64. Where does it stop scaling,
   and why? (Hint: the fake server's thread pool and your CPU.)
4. Move `await asyncio.sleep(delay)` inside the `async with sem` block, make the fake call fail with a 429 for the
   first second, and measure how much longer the batch takes.
5. Simulate a retry storm: a server with capacity 10 req/s, clients with a 2 s timeout that retry immediately, and a
   spike to 15 req/s for 10 seconds. Plot useful throughput over time, then add a bounded queue with rejection.

Next: [Lesson 38: Multi-tenant rate limiting and fair scheduling](38-rate-limits-fairness.md)

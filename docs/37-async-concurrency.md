# Lesson 37: Async concurrency and backpressure

**Code:** [`scaling/async_runner.py`](../hermes_lite/scaling/async_runner.py) · **Tests:** `tests/test_scaling.py` (`run_batch`, `AsyncTokenBucket`)

You need to run an eval over 5,000 tasks, embed 2M chunks, or label 100k support tickets. One call
at a time at 3 s each is 4 hours for 5,000 calls. Run 50 at once and it's 5 minutes. This lesson
is about doing that **safely**.

## Why async fits LLM work

An LLM call spends ~99% of its time waiting on the network. Waiting doesn't need a CPU, so one
thread with an event loop (`asyncio`) can keep thousands of calls in flight. Threads work too (the
`delegate_task` tool uses a pool, lesson 11), but each OS thread costs memory and scheduling. At
hundreds or thousands of concurrent calls, async is the standard choice.

```python
results = await asyncio.gather(*(client.chat.completions.create(...) for p in prompts))
```

That one-liner is also the classic outage. With 5,000 prompts it opens 5,000 connections at once,
gets a wall of 429s, retries them all at the same moment, and runs out of file descriptors.

## Three controls (all in `run_batch`)

```python
report = await run_batch(prompts, openai_caller(client, model), concurrency=16, rpm=500,
                         max_attempts=4, timeout_s=120)
```

**1. Concurrency limit: `asyncio.Semaphore(N)`.** At most N requests in flight. By Little's law
(lesson 36), throughput ≈ N / latency: 16 slots at 2 s each is ~8 req/s. The test
`test_more_concurrency_more_throughput` shows 12 slots beating 2 by more than 3x. Raise N until
you hit the provider's limit or latency starts rising, which means you're now queueing at the
provider instead of in your code.

**2. Rate limit: a token bucket shared by all tasks.** The semaphore bounds *concurrency*, but
providers limit *rate*: 10 slots of 0.5 s calls is 20 req/s = 1,200 RPM, maybe over your quota.
`AsyncTokenBucket` refills at `rpm/60` per second and holds a small burst; `await
bucket.acquire()` sleeps without blocking the event loop. Ideally limit tokens too (TPM), since
that's what providers count: lesson 38's limiter does reserve-then-settle on tokens.

**3. Deadlines.** `asyncio.wait_for(call, timeout_s)`: a hung connection must not hold a slot
forever. Every network call in production has a timeout, and the whole batch can be cancelled.

## Retries without a thundering herd

`run_batch` retries what is retryable (429, 5xx, timeouts, connection errors; lesson 15) and
fails fast on the rest (a 400 won't succeed on attempt 4). Two details matter at scale:

- **Back off outside the semaphore.** A task sleeping for 8 s must give its slot to someone else.
  Sleeping while holding the slot turns one 429 into a stall of the whole pipeline.
- **Full jitter + Retry-After.** If 200 tasks get a 429 at the same moment and all retry after
  exactly 2 s, they collide again. Random delays spread them out; a `Retry-After` header from the
  provider overrides the guess.

## Backpressure

Backpressure means a slow consumer slows the producer down instead of letting work pile up in
memory. The semaphore *is* backpressure for the provider calls. The same idea appears everywhere:

- `asyncio.Queue(maxsize=1000)` between a reader and the workers: `await queue.put()` blocks when
  it's full, so reading a 10 GB file can't load it all into memory.
- A server that returns **429 or 503 when its own queue is full** (the semaphore in `server.py`,
  lesson 24) instead of accepting work it can't finish. Rejecting early is kinder than timing out
  late.
- **Load shedding**: under overload, drop the cheapest-to-lose work first (prefetching,
  background reviews) to protect interactive traffic.

Without backpressure, overload doesn't fail gracefully. Queues grow without bound, every request
times out, clients retry, and load doubles: a **retry storm**. Bounded queues and early rejection
are what make a system degrade instead of collapse.

## Order, partial failure, progress

- Results come back **in input order** (`gather` preserves it) with per-item `error` and
  `attempts`, so one bad item doesn't kill a 5,000-item run.
- `on_result` streams results out as they finish: write them to disk so a crash at item 4,000
  doesn't lose the first 3,999. Better still, make the job resumable by skipping items already
  done. Long batch work belongs in a durable queue (lesson 39).
- For big offline jobs, check whether the provider has a **batch API**: often ~50% cheaper, with
  results within hours.

## Interview questions

1. What's wrong with `asyncio.gather` over 10,000 API calls? Fix it.
2. Concurrency limit vs rate limit: why do you need both?
3. Why should backoff happen outside the semaphore?
4. What is a retry storm, and which three mechanisms prevent it?
5. asyncio vs threads vs processes for (a) 1,000 LLM calls, (b) tokenising 1M documents.

## Exercises

1. Add a tokens-per-minute bucket to `run_batch` (estimate tokens as `len(prompt) / 4 + max_tokens`).
2. Make `run_batch` resumable: take a JSONL path, skip indices already in it, append as results arrive.
3. Use `FakeLLM(latency=0.2)` and measure throughput for concurrency 1, 2, 4, ... 64. Where does
   it stop scaling, and why? (Hint: the fake server's thread pool and your CPU.)

Next: [Lesson 38: Multi-tenant rate limiting and fair scheduling](38-rate-limits-fairness.md)

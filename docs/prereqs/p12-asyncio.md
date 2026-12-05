# P12: asyncio in depth

**Time:** about 75 minutes · **Practice:** [`prereqs/exercises/p12_asyncio.py`](../../prereqs/exercises/p12_asyncio.py) · **Check:** `uv run pytest prereqs/tests/test_p12_asyncio.py`

An LLM application spends most of its life waiting: for the model, for the vector database, for a tool's HTTP call.
`asyncio` lets one thread wait on thousands of these at once. That's why every serious LLM server, gateway and batch
pipeline is async. P7 gave you `gather` and a semaphore. This module covers the model you need to write and debug
async code without surprises: what the event loop actually does, tasks and structured concurrency with `TaskGroup`,
cancellation and timeouts done right, bounded concurrency, queues with backpressure, hedged requests, merging streams,
and mixing in blocking code. Most "our async service is slow / hangs / leaks" incidents come from this list.

**Skip test:** you can explain coroutine vs task vs future, what happens to sibling tasks when one fails in a
`TaskGroup`, why swallowing `CancelledError` is a bug, and how to call a blocking SDK from async code.

## What you'll learn

- The event loop: a single-threaded scheduler that runs callbacks and resumes coroutines.
- Coroutines, tasks and futures; `create_task` and the lost-task bug.
- `gather` vs `TaskGroup` vs `as_completed` vs `wait`.
- Cancellation: `CancelledError`, cleanup, `shield`, and never swallowing it.
- Timeouts: `asyncio.timeout` and `wait_for`.
- Bounded concurrency (semaphores), queues and worker pools with backpressure.
- Hedged requests, merging async streams, and running blocking code with `to_thread`.
- Debugging: debug mode, slow-callback warnings, and testing async code.

## 1. The event loop in one picture

```
              ready queue                       waiting
        ┌──────────────────────┐      ┌──────────────────────────────┐
run --> │ task A  task C  ...  │      │ task B: socket 7 readable?   │
        └──────────────────────┘      │ task D: timer at t+0.5 s     │
             ^      │ runs until its  │ task E: future from thread   │
             │      │ next `await`    └──────────────────────────────┘
             └──────┴─────── OS (epoll/kqueue) says "socket 7 ready" -> B goes back to ready
```

The loop takes a ready task, runs it until it hits an `await` on something not yet done, parks it, and takes the next
one. There is **one thread**. Two consequences:

1. **Concurrency without parallelism.** A thousand requests can be in flight at once, but only one coroutine's Python
   code runs at any instant. That's perfect for I/O-bound work (LLM calls) and useless for CPU-bound work (use
   processes, P13).
2. **Anything that blocks blocks everything.** `time.sleep(1)`, `requests.get(...)`, a sync database driver, a big
   `json.loads` or a tokenizer over a long document all stall *every* task for that long. Code between two `await`s
   should be quick.

## 2. Coroutines, tasks, futures

```python
async def ask(prompt): ...

c = ask("hi")              # a coroutine object: NOTHING runs yet (it's like a generator, P10)
r = await c                # runs it to completion, here, now

t = asyncio.create_task(ask("hi"))   # schedules it on the loop: it starts at the next await point
...                                   # do other things meanwhile
r = await t                           # get the result (or the exception)
```

- A **coroutine** is the paused function. Awaiting it runs it inline.
- A **task** wraps a coroutine and schedules it to run concurrently. A task is a kind of **future** (a placeholder
  for a result that arrives later).
- `asyncio.run(main())` creates a loop, runs `main`, cancels leftover tasks and closes the loop. Call it once, at the
  top. Calling it inside a running loop raises `RuntimeError`, which is the error you hit when trying async code in
  Jupyter, where a loop is already running: use `await` there instead.

**The lost task.** The loop keeps only a *weak* reference to tasks. `asyncio.create_task(log_usage())` without storing
the result can be garbage collected mid-flight, and its exceptions are only printed as "Task exception was never
retrieved". Keep a reference (a set of background tasks, discarding each in a done-callback), or better, use a
`TaskGroup`.

## 3. Running things together

```python
# gather: results in input order. One failure propagates; the OTHERS KEEP RUNNING unless you cancel them.
a, b = await asyncio.gather(ask("x"), ask("y"))
results = await asyncio.gather(*coros, return_exceptions=True)   # exceptions returned as values

# TaskGroup (3.11+): structured concurrency. If one task fails, the rest are CANCELLED, and the errors
# are raised together as an ExceptionGroup when the block exits.
async with asyncio.TaskGroup() as tg:
    t1 = tg.create_task(ask("x"))
    t2 = tg.create_task(ask("y"))
print(t1.result(), t2.result())       # every task is finished when the block exits

# as_completed: handle results in the order they FINISH (streaming partial results to a UI)
for next_done in asyncio.as_completed(tasks):
    r = await next_done

# wait: lower level. FIRST_COMPLETED / FIRST_EXCEPTION / ALL_COMPLETED, returns (done, pending) sets
done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
```

Prefer `TaskGroup` in new code. Its guarantee is that no task outlives the block. That rules out a whole class of
leaks, such as a request handler that returns while its sub-tasks keep calling the API. Handle its errors with
`except* ValueError:` (P15).

## 4. Cancellation

`task.cancel()` raises `asyncio.CancelledError` *inside* the task at its current `await`. Cancellation is how timeouts,
`TaskGroup` failures, client disconnects and server shutdown are delivered, so code must cooperate:

```python
async def stream_answer(...):
    conn = await pool.acquire()
    try:
        async for tok in model_stream():
            yield tok
    finally:
        await pool.release(conn)       # runs on cancellation too
```

The rules:

- **Never swallow `CancelledError`.** `except Exception` doesn't catch it (since 3.8 it's a `BaseException`), but
  `except BaseException` or a bare `except:` does. If you must catch it, do the cleanup and **re-raise**. A retry loop
  that catches cancellation and retries turns "stop" into "keep going".
- Cleanup in `finally` may `await`. Keep it short: a second cancellation can interrupt it.
- `asyncio.shield(aw)` protects an inner operation from the outer cancellation, for example "finish writing the
  checkpoint even if the request is cancelled". The outer `await` is still cancelled. Use it sparingly.
- A cancelled `await task` raises `CancelledError` in the awaiter. Check `task.cancelled()` if you need to tell the
  cases apart.

## 5. Timeouts

```python
try:
    async with asyncio.timeout(10):                  # 3.11+: cancels the block's current await on expiry
        reply = await call_model(messages)
except TimeoutError:
    reply = None

reply = await asyncio.wait_for(call_model(messages), timeout=10)   # older, equivalent for one awaitable
```

Put timeouts at every network boundary, and set them from your latency SLO (lesson 43) rather than library defaults.
For a deadline across several steps (a 30-second agent turn budget, say), compute `deadline = loop.time() + 30` once
and use `asyncio.timeout_at(deadline)` around each step.

**Timeouts per item.** "Run these 10 calls and use whatever finished within 2 s" means wrapping *each* coroutine in its
own timeout, then gathering. A single timeout around the whole `gather` cancels the lot (`gather_with_timeout` in the
practice file).

## 6. Bounded concurrency and backpressure

Unbounded fan-out is the most common async scaling bug: `gather` over 10,000 documents opens 10,000 connections and
gets you rate limited (lesson 37). Two tools:

```python
sem = asyncio.Semaphore(16)              # at most 16 in flight
async def limited(doc):
    async with sem:
        return await embed(doc)
async with asyncio.TaskGroup() as tg:
    tasks = [tg.create_task(limited(d)) for d in docs]
```

A semaphore still creates every task up front (cheap: about a kilobyte each), so it's fine for thousands of items.
For millions of items, or a stream with no known end, use a **queue with a fixed pool of workers**. A bounded queue
makes the producer wait when workers fall behind. That is backpressure:

```python
queue = asyncio.Queue(maxsize=100)
async def worker():
    while (job := await queue.get()) is not None:
        try:
            await handle(job)
        finally:
            queue.task_done()
async with asyncio.TaskGroup() as tg:
    for _ in range(16):
        tg.create_task(worker())
    async for job in source():           # blocks when 100 jobs are waiting
        await queue.put(job)
    for _ in range(16):
        await queue.put(None)            # one sentinel per worker: clean shutdown
```

## 7. Patterns that show up in LLM systems

**Hedged requests.** For tail latency, send the same request to two providers (or the same one twice), take the first
success and cancel the other. `asyncio.as_completed` gives you results in finishing order. Cancel the losers in a
`finally`, so they're cancelled whether you return or raise. Hedging costs extra tokens, so hedge only when the first
request hasn't answered within the p95 latency.

**Merging streams.** Two agents stream tokens and you want to forward whichever arrives first. Run one "pump" task per
stream into a shared queue, and yield from the queue until every pump has signalled it's done.

**Retry with backoff.** `await asyncio.sleep(base * 2**k)` between attempts, with jitter. Retry only retryable errors
(429, 5xx, timeouts). Never catch `CancelledError`.

**Blocking code.** Many SDKs, PDF parsers and tokenizers are synchronous. `await asyncio.to_thread(parse_pdf, path)`
runs the call in a thread pool so the loop keeps serving. For CPU-heavy pure-Python work use a process pool via
`loop.run_in_executor(process_pool, fn, arg)`.

## 8. Debugging and testing async code

- `asyncio.run(main(), debug=True)` (or `PYTHONASYNCIODEBUG=1`) logs callbacks that block for over 100 ms and
  coroutines that were never awaited. Turn it on in CI once.
- "coroutine was never awaited" means you called an `async def` without `await`. The call did nothing.
- Hangs: `asyncio.all_tasks()` plus `task.print_stack()` show where everything is parked.
- Tests: call `asyncio.run(...)` inside a normal test (as this module's checks do), or use `pytest-asyncio` /
  `anyio`. Inject `sleep` and `clock` so backoff tests take microseconds.
- `contextvars` (P13) are copied into each task automatically, which is how trace ids follow a request through `gather`.

## Common mistakes

- Blocking calls inside `async def`. A sync HTTP client (`requests`, `httpx.Client`) or `time.sleep` stalls every task.
- Unbounded `gather` over large inputs.
- Fire-and-forget `create_task` without keeping a reference.
- Swallowing `CancelledError` in a broad `except` or a retry loop.
- One timeout around a whole batch when each item needs its own.
- Leaving losers running after a hedge or `FIRST_COMPLETED` wait.
- Mixing event loops across threads. Async objects (clients, locks, queues) belong to the loop that created them.

## Interview questions

1. **Coroutine vs task?** A coroutine is a paused function that runs only when awaited. A task schedules a coroutine
   to run concurrently on the loop and is a future you can await or cancel.
2. **`gather` vs `TaskGroup`?** Both run tasks concurrently. If one fails, `gather` leaves the others running (unless
   you cancel them) and raises the first error. `TaskGroup` cancels the siblings and raises an `ExceptionGroup` of
   all the errors. `TaskGroup` gives structured concurrency: nothing outlives the block.
3. **What happens if you call `requests.get` inside an async handler under load?** The event loop thread blocks for the
   whole request, so every other request on that worker stalls and latency grows linearly with traffic. Use an
   async client or `to_thread`.
4. **How do you implement "call two providers, use the faster, cancel the other"?** Create both tasks, iterate
   `as_completed` (or `wait(FIRST_COMPLETED)`), return the first success, and cancel the rest in a `finally`. Discuss
   cost, idempotency, and hedging only after a delay.
5. **Why is catching `CancelledError` dangerous?** Cancellation delivers timeouts, shutdown and client disconnects.
   Swallowing it makes those signals disappear, so work leaks and shutdown hangs. Always re-raise after cleanup.
6. **How would you embed 5 million documents through a rate-limited API from Python?** Stream the input, use a bounded
   queue with N async workers (or a semaphore plus a token bucket for RPM/TPM), batch requests, retry with backoff,
   checkpoint progress, and write results incrementally (lessons 37 and 39).

## Practice

Open `prereqs/exercises/p12_asyncio.py` and write:
- `gather_with_timeout` (per-item timeouts that cancel)
- `first_success` (hedged requests)
- `bounded_map` (semaphore plus `TaskGroup`)
- `worker_pool` (a bounded queue with sentinels)
- `retry_async`, which never retries cancellation
- `guarded` (cleanup on cancel)
- `merge_streams`
- `run_blocking` with `to_thread`

```bash
uv run pytest prereqs/tests/test_p12_asyncio.py -v
```

## Key takeaways

- One thread, one loop: awaiting yields control, blocking freezes everyone.
- Tasks run concurrently. Keep references, or better, use `TaskGroup` for structured concurrency.
- Cancellation is the stop signal: clean up in `finally`, and never swallow it.
- Timeouts at every boundary, per item where needed.
- Semaphores and bounded queues give limits and backpressure. `to_thread` handles blocking code.

Next: [P13: Concurrency and parallelism: threads, processes and the GIL](p13-concurrency.md)

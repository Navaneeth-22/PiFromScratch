# P13: Concurrency and parallelism: threads, processes and the GIL

**Time:** about 60 minutes · **Practice:** [`prereqs/exercises/p13_concurrency.py`](../../prereqs/exercises/p13_concurrency.py) · **Check:** `uv run pytest prereqs/tests/test_p13_concurrency.py`

Python gives you three ways to do several things at once: `asyncio` (P12), threads and processes. Choosing wrongly
is a classic performance bug. Threads make a CPU-bound chunker no faster. Processes make 10,000 API calls wasteful.
Sharing state wrongly is a classic correctness bug: a cache that computes the same embedding eight times, or a
counter that loses updates. This module explains the GIL properly, then the tools: thread pools, locks, thread-safe
queues, process pools, `contextvars`, and run-once initialisation. The course uses threads for parallel tool calls
and subagents (lessons 11 and 42), processes for CPU-bound benchmarks, and contextvars to keep traces connected
(lesson 16).

**Skip test:** you can say when threads speed Python up and when they don't, why `n += 1` is unsafe across threads,
what must be picklable for a process pool, and why a worker thread can't see your request id.

## What you'll learn

- Concurrency vs parallelism; I/O-bound vs CPU-bound.
- The GIL: what it protects, when it's released, and free-threaded Python (3.13+).
- `ThreadPoolExecutor`, futures, and race conditions.
- Locks, `RLock`, `Event`, `Condition`, `queue.Queue`, and deadlocks.
- `ProcessPoolExecutor`: pickling, start methods, overhead.
- `contextvars` across threads; double-checked locking for run-once initialisation.
- A decision table for picking the right tool.

## 1. Concurrency, parallelism and the GIL

**Concurrency** is having many things in progress. **Parallelism** is many things executing at the same instant on
different cores.

CPython's **Global Interpreter Lock** lets only one thread execute Python bytecode at a time in a process. It exists
to keep reference counting and interpreter internals simple and fast. What it means in practice:

- **I/O-bound threads do overlap.** Blocking I/O (sockets, files, `time.sleep`) *releases* the GIL while waiting. Eight
  threads each waiting 100 ms on an API finish in about 100 ms, not 800 ms.
- **CPU-bound pure-Python threads don't.** Eight threads computing in Python take about as long as one, or longer,
  because they fight over the GIL.
- **C extensions can release it.** numpy, hashlib, zlib, and tokenizers written in Rust release the GIL inside
  heavy loops, so threads *can* run them in parallel.
- The GIL does **not** make your code thread-safe. It switches between threads every few milliseconds, between any
  two bytecodes, so a read-modify-write of shared state can interleave.

**Free-threaded Python.** CPython 3.13 shipped an optional build without the GIL (PEP 703, `python3.13t`), and 3.14
made it officially supported. Pure-Python threads can then run on all cores, at some single-thread cost, and C
extensions must declare themselves safe for it. It's becoming practical for CPU-bound Python. Know that it exists,
and that removing the GIL makes the locking discipline below *more* important, not less.

## 2. Thread pools and futures

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

with ThreadPoolExecutor(max_workers=8) as pool:
    results = list(pool.map(fetch, urls))             # input order; first exception re-raised when reached

    futures = {pool.submit(fetch, u): u for u in urls}
    for f in as_completed(futures):                   # completion order
        url, page = futures[f], f.result()            # .result() re-raises the call's exception
```

The `with` block waits for every submitted call to finish. Threads are heavier than async tasks (each has its own OS
stack), so hundreds are fine and tens of thousands are not. Use threads when the code you call is synchronous (most
SDKs, `sqlite3`, file I/O) and you want overlap without rewriting it as async.

## 3. Race conditions and locks

```python
count = 0
def bump():
    global count
    for _ in range(100_000):
        count += 1          # LOAD count, ADD 1, STORE count: a thread switch in between loses an update
```

Run that on eight threads and you can end up with fewer than 800,000. The fix is a lock around the whole
read-modify-write:

```python
lock = threading.Lock()
def bump():
    global count
    for _ in range(100_000):
        with lock:          # acquire ... release, even on exceptions
            count += 1
```

Single operations on built-ins, like `list.append`, `dict[key] = v` and `deque.popleft()`, happen to be atomic in
CPython. Sequences of them are not. "Check then act" is the usual culprit:

```python
if key not in cache:            # two threads both see "missing"
    cache[key] = embed(text)    # ...and both pay for the embedding
```

Hold one lock across check *and* act. If the act is slow (an API call), use a lock per key, or a dict of futures so
later callers wait on the first caller's result.

| Primitive | Use |
|---|---|
| `Lock` | mutual exclusion; the default choice |
| `RLock` | the same thread may acquire it again (recursive code); usually a design smell |
| `Event` | one thread signals "ready/stop", others wait |
| `Condition` | wait until a predicate on shared state becomes true |
| `Semaphore` | cap concurrent access to a resource (N connections) |
| `queue.Queue` | thread-safe FIFO with blocking `get`/`put`; the cleanest way to share work |

**Deadlock.** Thread 1 holds A and waits for B while thread 2 holds B and waits for A. Prevent it by always acquiring
locks in the same order, by holding one lock at a time where possible, and by never calling unknown code (callbacks,
model calls) while holding a lock.

**Double-checked locking** for one-time initialisation, like loading a model or creating a client:

```python
if not self._done:                 # fast path: no lock once initialised
    with self._lock:
        if not self._done:         # re-check: another thread may have finished while we waited
            self._value = init()
            self._done = True
```

## 4. Processes for CPU-bound work

```python
from concurrent.futures import ProcessPoolExecutor

with ProcessPoolExecutor(max_workers=8) as pool:
    vectors = list(pool.map(featurise, documents, chunksize=64))
```

Each worker is a separate interpreter with its own GIL, so you get true parallelism. The costs:

- **Pickling.** The function and every argument and result are serialised to cross process boundaries. Lambdas,
  nested functions, open files, locks and clients can't be pickled. Use module-level functions and pass paths or ids
  rather than huge objects.
- **Overhead.** Starting a process costs milliseconds and sending data costs copying. Batch the work (`chunksize`)
  so each task does real work.
- **Start methods.** `fork` (the old Linux default) copies the parent's memory, which is fast but unsafe with threads
  and some libraries. `spawn` (macOS, Windows) starts a fresh interpreter and re-imports your module, so guard entry
  points with `if __name__ == "__main__":`. Python 3.14 made `forkserver` the default on Linux.
- Memory: N workers can mean N copies of a big model. For models, use one inference server (lesson 41), not one per
  process.

## 5. contextvars: per-request state that follows the work

A `ContextVar` holds a value for "the current context": the current request id, user or trace span (lesson 16).
asyncio copies the context into every task automatically. **Threads don't**: a new thread, or a pool worker, starts
from an empty context.

```python
request_id = contextvars.ContextVar("request_id", default=None)
ctx = contextvars.copy_context()           # snapshot in the caller's thread
pool.submit(ctx.run, handle, payload)      # run inside the snapshot: handle() sees request_id
```

This is exactly how the agent keeps parallel tool calls inside the turn's trace (`contextvars.copy_context().run` in
`agent.py`, lesson 42).

## 6. Choosing

| Workload | Use | Why |
|---|---|---|
| many network calls (LLM, HTTP, DB) with an async client | `asyncio` | thousands of concurrent waits on one thread |
| many network calls through a **sync** SDK | threads (or `asyncio.to_thread`) | I/O releases the GIL |
| CPU-heavy pure Python (parsing, chunking, regex over GBs) | processes | one GIL per process |
| numpy or Rust-tokenizer heavy work | threads may suffice | the extension releases the GIL |
| GPU inference | a dedicated server (vLLM etc.) | batching beats parallel Python |
| work that must survive crashes or run for minutes | a durable queue (lesson 39) | not a concurrency primitive at all |

Real systems combine them: an async API server, `to_thread` for a sync SDK, a process pool for PDF parsing, and a
job queue for long agent runs.

## Common mistakes

- Threads for CPU-bound Python (no speed-up), or processes for I/O-bound work (high overhead for no benefit).
- Check-then-act without one lock across both steps.
- Holding a lock while calling the network or user callbacks.
- Lambdas or clients passed to a process pool (pickling errors).
- Expecting contextvars or thread-locals to follow work into pool threads.
- Unbounded thread creation: one thread per request with no pool.

## Interview questions

1. **Does the GIL make Python code thread-safe?** No. It serialises bytecode, but threads switch between bytecodes,
   so compound operations race. Lock shared mutable state.
2. **When do threads speed up Python?** For I/O-bound work and for C extensions that release the GIL. For pure-Python
   CPU work, use processes, or the free-threaded build.
3. **Design a thread-safe embedding cache that never computes the same key twice.** An LRU behind a lock, plus
   per-key in-flight futures: the first caller computes, and concurrent callers wait on the same future. Bound the
   size, and consider a TTL.
4. **What can't you send to a `ProcessPoolExecutor`?** Unpicklable things: lambdas, local functions, open files,
   sockets, locks, live clients. Send module-level functions and plain data, and batch to amortise overhead.
5. **Your parallel tool calls lose their tracing parent. Why, and how do you fix it?** Threads start with an empty
   context. Submit `contextvars.copy_context().run` instead.
6. **asyncio vs threads for 1,000 concurrent LLM calls?** asyncio, if you have an async client: lower memory and
   explicit cancellation. Threads only if you're stuck with a sync SDK, and then with a bounded pool.

## Practice

Open `prereqs/exercises/p13_concurrency.py` and write:
- `parallel_map` on a thread pool
- `SafeCounter`
- a `ThreadSafeLRU` whose `get_or_compute` computes each key once
- `producer_consumer` with `queue.Queue` and sentinels (errors re-raised after joining)
- `cpu_parallel` with processes
- `run_with_context`
- `Once`, run-once initialisation

```bash
uv run pytest prereqs/tests/test_p13_concurrency.py -v
```

## Key takeaways

- I/O-bound: asyncio or threads. CPU-bound: processes (or extensions that release the GIL).
- The GIL is not a lock for your data. Guard compound operations, and never call out while holding a lock.
- `queue.Queue` and pools beat hand-rolled threads. Shut workers down with sentinels and join them.
- Processes need picklable, module-level work and batching.
- Copy contextvars into threads to keep request and trace context.

Next: [P14: Type hints and data modelling](p14-typing.md)

# P10: Iteration in depth: iterators, generators and streams

**Time:** about 60 minutes · **Practice:** [`prereqs/exercises/p10_iteration.py`](../../prereqs/exercises/p10_iteration.py) · **Check:** `uv run pytest prereqs/tests/test_p10_iteration.py`

P5 showed that `yield` makes a generator. This module goes underneath: the protocol every `for` loop uses, generators
as paused functions you can talk to, delegation with `yield from`, resource cleanup, `itertools`, and async generators.
These are the mechanics behind streaming tokens to a user, reading a 40 GB JSONL dataset one line at a time, and
packing retrieved chunks into a context window without loading everything first. Interviewers like this area because
the bugs are subtle (an iterator that silently yields nothing the second time) and the questions are short.

**Skip test:** you can explain the difference between an iterable and an iterator, say what `g.send(x)` returns, what
`yield from` evaluates to, and why a generator's `finally` can run without the loop finishing.

## What you'll learn

- The iterator protocol: `__iter__`, `__next__`, `StopIteration`, and what `for` really does.
- Iterables vs iterators, and the "exhausted iterator" bug.
- Generators as state machines: `send`, `throw`, `close`, and priming.
- `yield from`: delegation and return values.
- Lazy pipelines, with backpressure for free.
- Cleanup: `try/finally` in generators, `close()`, and `contextlib.closing`.
- `itertools` you'll actually use, and the `groupby` trap.
- Async iterators and async generators: `async for`, `aclose()`.

## 1. The protocol behind every `for` loop

```python
for x in thing:
    body(x)
```

is, almost exactly:

```python
it = iter(thing)          # calls thing.__iter__()
while True:
    try:
        x = next(it)      # calls it.__next__()
    except StopIteration:
        break
    body(x)
```

An **iterable** is anything with `__iter__` that returns an iterator (lists, dicts, files, ranges, your classes). An
**iterator** has `__next__` and an `__iter__` that returns *itself*. The difference matters:

```python
nums = [1, 2, 3]          # iterable: every iter(nums) starts fresh
list(nums), list(nums)    # ([1, 2, 3], [1, 2, 3])

it = iter(nums)           # iterator: one pass only
list(it), list(it)        # ([1, 2, 3], [])   <- the second pass is silently empty
```

The silent empty second pass is a real production bug. A function takes `docs`, runs `len(list(docs))` for logging,
then loops over `docs` to embed them, and embeds nothing because `docs` was a generator. If you need two passes,
either materialise once (`docs = list(docs)`), or accept an iterable and call `iter()` yourself each time.

Writing an iterator by hand:

```python
class Fib:
    def __init__(self, limit):
        self.limit, self.a, self.b = limit, 0, 1
    def __iter__(self):
        return self
    def __next__(self):
        if self.a > self.limit:
            raise StopIteration
        value = self.a
        self.a, self.b = self.b, self.a + self.b
        return value
```

To make a class re-iterable, give it an `__iter__` that is a generator function. Each call then returns a new
generator with its own position. `Countdown` in the practice file works this way.

## 2. Generators are paused functions

Calling a generator function runs **none** of its body. It returns a generator object. Each `next()` runs the body up
to the next `yield`, hands out the value, and freezes the whole frame: local variables, the position in loops, open
`try` blocks. That frozen frame is why generators are cheap and why they suit streams.

```python
def read_jsonl(path):
    with open(path) as f:             # the file stays open while the generator is paused
        for line in f:
            yield json.loads(line)

rows = read_jsonl("train.jsonl")      # nothing has happened yet: no file opened
first = next(rows)                    # opens the file, reads one line
```

A generator expression `(f(x) for x in xs)` is a generator in one line. `sum(len(d) for d in docs)` uses constant memory.
`sum([len(d) for d in docs])` builds the whole list first.

**Late binding in generator expressions.** Only the *first* iterable is evaluated immediately. Everything else is looked
up when the item is produced:

```python
n = 2
g = (x * n for x in range(3))
n = 10
list(g)                               # [0, 10, 20]: n was read lazily
```

## 3. Talking to a generator: send, throw, close

`yield` is an expression. `value = yield out` hands `out` to the caller and then receives whatever the caller passes
to `.send(value)`:

```python
def running_mean():
    total = count = 0
    mean = None
    while True:
        x = yield mean        # give the mean out, wait for the next number
        total += x; count += 1
        mean = total / count

g = running_mean()
next(g)                       # "prime" it: run to the first yield (returns None)
g.send(10)                    # 10.0
g.send(20)                    # 15.0
```

You must prime it first: `g.send(5)` on a fresh generator raises `TypeError`, because there's no paused `yield` to
receive the value yet.

- `g.throw(exc)` raises `exc` *at the paused yield*. The generator can catch it and carry on.
- `g.close()` raises `GeneratorExit` at the paused yield, so its `finally` blocks and `with` exits run. A generator that
  is garbage collected gets closed automatically. In CPython this happens as soon as the last reference goes away.

This is how frameworks drive generator-based "coroutines". It is also why a streaming generator can clean up when the
client disconnects: the server stops iterating, and the generator is closed.

## 4. `yield from`: delegation

`yield from sub` forwards everything between the caller and a sub-generator: values out, `send`s and `throw`s in. It
also **evaluates to the sub-generator's `return` value**:

```python
def part(xs):
    for x in xs:
        yield x
    return sum(xs)            # becomes StopIteration.value

def whole(parts):
    total = 0
    for p in parts:
        total += yield from part(p)
    return total
```

The everyday use is recursion over nested data:

```python
def flatten(nested):
    for item in nested:
        if isinstance(item, (list, tuple)):
            yield from flatten(item)
        else:
            yield item        # strings are leaves: iterating "ab" would recurse forever on "a"
```

`async def` coroutines grew out of exactly this machinery. `await` is, roughly, `yield from` for the event loop.

## 5. Lazy pipelines

Chain generators and each item flows through every stage before the next one is read:

```python
lines   = read_lines("corpus.txt")
clean   = (normalise(l) for l in lines if l.strip())
chunks  = chunk(clean, max_chars=1200)
batches = batched(chunks, 64)
for batch in batches:
    store(embed(batch))       # memory use: one batch, whatever the corpus size
```

You get **backpressure** for free. If `embed` is slow, nothing upstream runs ahead and fills memory, because each stage
only pulls when asked. A context-window packer is the same idea: take chunks while the running token cost stays under
budget, and stop reading at the first one that doesn't fit (`take_within_budget` in the practice file).

## 6. Cleanup and resources

A paused generator can hold a file, a socket, a database cursor or an HTTP stream. Put the cleanup in `try/finally`
(or a `with` block) inside the generator:

```python
def stream_with_stats(tokens, stats):
    count, complete = 0, False
    try:
        for t in tokens:
            count += 1
            yield t
        complete = True
    finally:                       # runs on exhaustion, on close(), and on garbage collection
        stats["tokens"], stats["complete"] = count, complete
```

Don't `yield` inside `finally` while handling `GeneratorExit`: Python raises `RuntimeError("generator ignored
GeneratorExit")`. When code outside the generator must guarantee closing it, use `contextlib.closing(gen)`, or put the
loop in a function that closes the generator in a `finally`.

## 7. itertools you'll use

| Tool | Does | AI-engineering use |
|---|---|---|
| `islice(it, n)` | first n items, lazily | peek at a dataset, cap a stream |
| `chain(a, b)`, `chain.from_iterable` | concatenate iterables | merge corpora |
| `batched(it, n)` (3.12+) | tuples of n | embedding batches (write your own on 3.11) |
| `pairwise(it)` | (a,b), (b,c), ... | adjacent chunks for overlap checks |
| `groupby(it, key)` | runs of equal keys | group rows by document id |
| `accumulate(it)` | running totals | cumulative token cost |
| `tee(it, n)` | n independent copies | rarely: buffers everything one copy is ahead by |
| `count()`, `cycle()`, `repeat()` | endless streams | ids, round-robin over API keys |

**The groupby trap.** `groupby` groups *adjacent* equal keys only. On `[a, b, a]` you get three groups, not two. Sort by
the same key first (sorting is stable, so the original order within each group survives), or use a
`defaultdict(list)` when you don't need laziness.

## 8. Async iterators and async generators

A model's streaming response arrives over the network, so producing each item needs an `await`. The async versions of
the protocol are `__aiter__` and `__anext__`, consumed with `async for`. An `async def` containing `yield` is an
**async generator**:

```python
async def tokens(response):
    try:
        async for chunk in response:          # e.g. the OpenAI SDK's async stream
            yield chunk.choices[0].delta.content or ""
    finally:
        await response.close()                # free the HTTP connection

async def first_n(stream, n):
    out = []
    try:
        async for t in stream:
            out.append(t)
            if len(out) >= n:
                break
    finally:
        await stream.aclose()                 # async generators are NOT closed promptly by GC
    return out
```

Async generators need an explicit `aclose()` (or `contextlib.aclosing`). Garbage collection can't simply run their
`finally`, because the cleanup might need to `await`. The event loop finalises them eventually, but "eventually" can
mean a connection held open after the user has left. Lesson 24's SSE server and lesson 37's batch runner rely on
these mechanics. P12 covers the event loop itself.

## Common mistakes

- Iterating an iterator twice (the second pass is empty), or calling `len()` on a generator (TypeError).
- Priming: `send()` before the first `next()`.
- Expecting `groupby` to group non-adjacent keys.
- Holding resources in a generator without `try/finally`, or never `aclose()`-ing async generators.
- A generator expression that captures a variable which changes before consumption.
- Building a list just to `sum`/`max`/`any` it. Pass a generator expression.

## Interview questions

1. **Iterable vs iterator?** An iterable's `__iter__` returns a new iterator. An iterator's `__iter__` returns itself
   and `__next__` advances it. Iterables can be looped over many times, iterators once.
2. **What happens when a `return` runs inside a generator?** It raises `StopIteration(value)`. `yield from` (and the
   `value` attribute of the exception) gives you the returned value. Raising `StopIteration` yourself inside a
   generator becomes `RuntimeError` (PEP 479).
3. **How would you process a 50 GB JSONL file?** Stream it: a generator per line, filtering and transforming
   generators, batch with `islice`/`batched`, and write results incrementally. Memory stays at one batch. Add
   checkpoints (the byte offset or line number) so a crash can resume.
4. **What does `g.close()` do?** It raises `GeneratorExit` at the paused `yield` so `finally` and `with` cleanups run.
   If the generator yields again instead, that's a `RuntimeError`.
5. **Why must you `aclose()` an async generator?** Its cleanup may need to `await`, so GC can't finish it
   synchronously. Without an explicit close, connections or locks can stay held until the loop finalises it.
6. **Generator vs list comprehension, when?** Use a list when you need several passes, `len`, or indexing, or when the
   data is small. Use a generator for one pass over large or endless data, or to start producing results early.

## Practice

Open `prereqs/exercises/p10_iteration.py` and write:
- `Countdown`, a re-iterable class
- `Fib`, a hand-written iterator
- `sliding_window`, which works on endless input
- `running_mean`, using `send`
- a recursive `flatten`, using `yield from`
- `stream_with_stats`, whose cleanup runs on early stop
- `delegate_and_total`, which returns a value through `yield from`
- the lazy `take_within_budget` packer
- `group_runs`, which avoids the groupby trap
- `first_n`, which closes an async generator

```bash
uv run pytest prereqs/tests/test_p10_iteration.py -v
```

## Key takeaways

- `for` = `iter()` + repeated `next()` until `StopIteration`. Iterators are one-shot.
- Generators are paused frames: lazy, constant-memory, and able to receive values (`send`) and clean up (`close`).
- `yield from` delegates and returns the sub-generator's return value.
- Pipelines of generators stream with natural backpressure. Put cleanup in `try/finally`.
- Async generators power token streaming, and they must be closed explicitly.

Next: [P11: Decorators, closures and functools in depth](p11-decorators.md)

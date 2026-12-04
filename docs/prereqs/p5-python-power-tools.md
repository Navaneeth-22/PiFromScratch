# P5: Python power tools

**Time:** about 40 minutes · **Practice:** [`prereqs/exercises/p5_power_tools.py`](../../prereqs/exercises/p5_power_tools.py) · **Check:** `uv run pytest prereqs/tests/test_p5_power_tools.py`

Five features show up all over AI engineering code:
- **Generators** stream tokens.
- **Decorators** register tools and add retries.
- **Context managers** time spans for tracing.
- **Closures** hold state for callbacks.
- **Regular expressions** pull code and JSON out of model output and redact secrets.

You'll meet each of them in the lessons, often in one line. This module makes those lines readable.

**Skip test:** if you can explain what `@functools.wraps` is for and write a generator, a decorator factory and a
context manager without looking anything up, move on to P6.

## 1. Generators: values on demand

A function containing `yield` returns a generator. Each value is produced only when asked for, so it can stream
things that don't fit in memory or haven't happened yet, such as tokens arriving from a model.

```python
def stream_words(text):
    for word in text.split():
        yield word                      # pause here; resume on the next request

for w in stream_words("hello there agent"):
    print(w)

squares = (x * x for x in range(10**9))  # generator expression: nothing computed yet
next(squares)                            # 0
```

`itertools.islice(gen, n)` takes the first n items and `itertools.count()` counts forever. In lesson 2 the
streaming client hands you an iterator of chunks that you consume with `for chunk in stream`, and lesson 37 does the
same with `async for`.

## 2. Closures: functions that remember

A function defined inside another can use the outer function's variables, even after the outer one returns.
`nonlocal` lets it reassign them.

```python
def make_counter():
    count = 0
    def next_value():
        nonlocal count
        count += 1
        return count
    return next_value

c = make_counter()
c(), c()    # (1, 2)
```

## 3. Decorators: wrapping functions

A decorator is a function that takes a function and returns a replacement. `@deco` above `def f` means
`f = deco(f)`.

```python
import functools, time

def log_calls(fn):
    @functools.wraps(fn)                 # keep fn's name and docstring on the wrapper
    def wrapper(*args, **kwargs):
        print(f"calling {fn.__name__}")
        return fn(*args, **kwargs)
    return wrapper

def retry(times):                        # a decorator FACTORY: takes settings, returns a decorator
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except TimeoutError:
                    if attempt == times - 1:
                        raise
        return wrapper
    return decorator

@retry(times=3)
def call_model(prompt): ...
```

Hermes Lite's tool registry (lesson 4) uses a decorator factory: `@registry.tool("read_file", "file", description,
schema)` records the function under that name and returns it unchanged. When a decorator *does* return a wrapper,
`functools.wraps` matters: without it, every wrapped function reports its name as `wrapper`, which breaks logs,
traces and anything that looks functions up by name.

## 4. Context managers: setup and guaranteed cleanup

`with` runs setup, then your block, then cleanup, even if the block raises. Files are the classic case. Make your
own with `@contextmanager`:

```python
from contextlib import contextmanager
import time

@contextmanager
def timed(label):
    start = time.perf_counter()
    try:
        yield                            # the with-block runs here
    finally:
        print(f"{label}: {time.perf_counter() - start:.3f}s")

with timed("retrieval"):
    docs = search("query")
```

Tracing spans (lesson 16), database transactions (P9) and temporary directories in tests all use this pattern.

## 5. Regular expressions

Models return text, and you often need a piece of it.

```python
import re

re.search(r"\d+", "took 42 ms").group()          # '42': first match
re.findall(r"#(\w+)", "#rag and #evals")          # ['rag', 'evals']: every match (the group's text)
re.sub(r"\s+", " ", "too   many    spaces")       # replace
m = re.search(r"(\w+)=(\d+)", "retries=3")
m.group(1), m.group(2)                            # ('retries', '3')
re.findall(r"```(?:\w+)?\n(.*?)```", reply, flags=re.S)   # code blocks in a model reply
```

| Piece | Means |
|---|---|
| `.` `\d` `\w` `\s` | any char, digit, word char (letter, digit, `_`), whitespace |
| `*` `+` `?` `{2,5}` | 0+, 1+, 0 or 1, between 2 and 5 |
| `*?` `+?` | non-greedy: as few as possible (vital for "everything up to the next fence") |
| `[abc]` `[^abc]` | one of, none of |
| `^` `$` `\b` | start, end, word boundary |
| `(...)` `(?:...)` `a|b` | capture group, group without capturing, alternative |

Always write patterns as raw strings (`r"..."`) so backslashes reach the regex engine untouched. Pass `re.S` so `.`
matches newlines, `re.I` for case-insensitive matching, and `re.M` so `^`/`$` match at every line.

## Practice

Open `prereqs/exercises/p5_power_tools.py` and write:
- a lazy `batches` generator that works on endless input
- a closure counter
- a `retry` decorator factory that keeps the function's name
- a `timed` context manager that records time even when the block fails
- code-block extraction
- `key=value` parsing with quoted values
- email redaction
- a `memoize` decorator

```bash
uv run pytest prereqs/tests/test_p5_power_tools.py -v
```

## Key takeaways

- Generators produce values lazily: streaming, endless sequences, big files.
- Decorators wrap functions; always use `functools.wraps`; a factory adds settings (`@retry(times=3)`).
- Context managers guarantee cleanup; `try`/`finally` around `yield`.
- Regex with raw strings, non-greedy `.*?` and `re.S` extracts structure from model text.

Next: [P6: Tooling, testing and debugging](p6-tooling-testing.md)

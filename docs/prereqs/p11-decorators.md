# P11: Decorators, closures and functools in depth

**Time:** about 60 minutes · **Practice:** [`prereqs/exercises/p11_decorators.py`](../../prereqs/exercises/p11_decorators.py) · **Check:** `uv run pytest prereqs/tests/test_p11_decorators.py`

Every agent framework is built from decorators: `@tool` turns a function into a schema the model can call, `@retry`
wraps a flaky API, `@traced` opens a span, `@cache` avoids paying twice for an embedding. P5 showed the basic shape.
This module covers what you need to *write* framework-quality decorators: closures and the late-binding trap,
decorators that keep signatures, decorators with arguments, decorators that work on `async def`, class-based
decorators with state, building a JSON tool schema from type hints, self-registering plugins, and the parts of
`functools` worth knowing.

**Skip test:** you can write a decorator factory that works on both sync and async functions, explain why
`[lambda: i for i in range(3)]` misbehaves, and build a tool schema from `inspect.signature`.

## What you'll learn

- Functions as objects: attributes, closures, cells, and late binding.
- Decorator mechanics: order, factories, `functools.wraps`, `__wrapped__`, signatures.
- Decorators for `async def`, and class-based decorators with state.
- Why decorating methods works (descriptors, in brief).
- Registry decorators and deriving tool schemas from type hints, as agent frameworks do.
- `__init_subclass__` for plugins; `functools`: `cache`, `lru_cache`, `partial`, `singledispatch`, `cached_property`.

## 1. Functions are objects

A `def` creates an object you can pass around, store in dicts, and give attributes:

```python
def handler(x): return x
handler.calls = 0                  # functions have a __dict__
TOOLS = {"echo": handler}          # dispatch tables: the heart of a tool registry
```

A **closure** is a function that uses variables from an enclosing scope. Python stores those variables in *cells*
shared between the inner function and the scope that defined them:

```python
def make_counter():
    count = 0
    def inc():
        nonlocal count             # assign to the enclosing variable, not a new local
        count += 1
        return count
    return inc
```

**Late binding.** A closure captures the *variable*, not its value at the time:

```python
fns = [lambda x: x * i for i in range(3)]
[f(10) for f in fns]               # [20, 20, 20]: every lambda reads i after the loop ended (i == 2)

fns = [lambda x, i=i: x * i for i in range(3)]   # default args are evaluated at definition time
[f(10) for f in fns]               # [0, 10, 20]
```

This bites when building callbacks in a loop, for example one handler per tool name or one task per document. Fix it
with a default argument, `functools.partial(fn, i)`, or a factory function.

## 2. Decorator mechanics

```python
@a
@b
def f(): ...
# is f = a(b(f)): b wraps first, a is outermost, so a's code runs first on each call
```

A decorator *factory* takes settings and returns the decorator: `@retry(times=3)` is `retry(times=3)(f)`.

`functools.wraps(fn)` copies `__name__`, `__qualname__`, `__doc__`, `__module__` and `__dict__` onto the wrapper and sets
`wrapper.__wrapped__ = fn`. `inspect.signature` follows `__wrapped__`, so the wrapper reports the original
parameters. That matters well beyond tidy logs. Anything that introspects functions, such as tool-schema builders,
FastAPI and pytest fixtures, sees `(*args, **kwargs)` without it, and breaks.

```python
import functools, inspect

def count_calls(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return fn(*args, **kwargs)
    wrapper.calls = 0
    return wrapper

@count_calls
def search(query: str, k: int = 5): ...
inspect.signature(search)          # (query: str, k: int = 5)
```

## 3. Decorating `async def` correctly

A plain wrapper around a coroutine function returns the coroutine *without awaiting it*. So retries never see the
exception, timers measure nothing, and `inspect.iscoroutinefunction(wrapper)` is False, which confuses frameworks that
branch on it. Detect async functions and build an async wrapper:

```python
def retry(times, exceptions=(Exception,), delay=0.0):
    def decorator(fn):
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*args, **kwargs):
                for attempt in range(times):
                    try:
                        return await fn(*args, **kwargs)
                    except exceptions:
                        if attempt == times - 1:
                            raise
                        await asyncio.sleep(delay)      # never time.sleep in async code
            return awrapper

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == times - 1:
                        raise
                    time.sleep(delay)
        return wrapper
    return decorator
```

Make `sleep` and `clock` injectable (parameters with defaults) so tests run instantly and deterministically. The
course's resilience code does this throughout (lesson 15).

## 4. Class-based decorators, and why methods work

An object with `__call__` can be a decorator, and it holds state naturally:

```python
class CountCalls:
    def __init__(self, fn):
        functools.update_wrapper(self, fn)
        self.fn, self.calls = fn, 0
    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.fn(*args, **kwargs)
```

There's a catch. Used on a *method*, `CountCalls` breaks: `obj.method()` no longer passes `self`. Plain functions work
as methods because they are **descriptors**. A function has a `__get__` that binds `self` when it's looked up
through an instance. A function-based decorator returns a function, which still has `__get__`. A class-based one
needs its own `__get__` (return `functools.partial(self, obj)`). This is one reason most decorators are written as
functions. `property`, `classmethod`, `staticmethod` and `functools.cached_property` are all descriptors.

## 5. Registries and tool schemas: what frameworks do

A registry decorator records the function and returns it **unchanged**, so it costs nothing at call time:

```python
class ToolRegistry:
    def __init__(self):
        self.tools = {}
    def register(self, name=None):
        def decorator(fn):
            self.tools[name or fn.__name__] = fn
            return fn
        return decorator
```

Every agent SDK (the OpenAI Agents SDK's `@function_tool`, LangChain's `@tool`, Pydantic AI, FastMCP) goes one step
further and **derives the JSON schema from the signature**, so the model sees the same contract your code enforces:

```python
import inspect, typing

def tool_schema(fn):
    hints = typing.get_type_hints(fn)          # resolves string annotations from `from __future__ import annotations`
    props, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        props[name] = json_type(hints[name])   # str -> string, int -> integer, list[str] -> array ...
        if p.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "function", "function": {
        "name": fn.__name__,
        "description": inspect.getdoc(fn).splitlines()[0],
        "parameters": {"type": "object", "properties": props, "required": required}}}
```

Use `typing.get_type_hints`, not `fn.__annotations__`. With postponed annotations the latter holds *strings*. `X |
None` is a `types.UnionType` and `Optional[X]` is a `typing.Union`: handle both with `typing.get_origin`. P14 extends
this to nested types, and pydantic does it in full (`TypeAdapter(...).json_schema()`).

## 6. Self-registering classes: `__init_subclass__`

When plugins are classes (document loaders, rerankers, providers), let subclasses register themselves:

```python
class Loader:
    registry = {}
    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if "suffix" in cls.__dict__:           # only classes that declare it, not intermediate bases
            Loader.registry[cls.suffix] = cls

class PdfLoader(Loader):
    suffix = ".pdf"
```

This replaces most uses of metaclasses. Reach for a metaclass only when you need to control *class creation* itself,
which an application engineer almost never does.

## 7. functools worth knowing

| Tool | Use | Watch out |
|---|---|---|
| `@cache` / `@lru_cache(maxsize=n)` | memoise pure functions (tokenizer loading, config parsing) | args must be hashable; unbounded `cache` grows forever; on methods it keeps `self` alive (a leak) |
| `@cached_property` | compute an attribute once per instance | needs instance `__dict__` (not with `__slots__`) |
| `partial(fn, a, k=v)` | pre-fill arguments; callbacks in loops | inspect it with `.func`, `.args` and `.keywords` |
| `@singledispatch` | choose an implementation by the first argument's type | dispatches on the class, not on Literal values |
| `@wraps`, `update_wrapper` | keep metadata on wrappers | always |
| `reduce`, `total_ordering` | folds; fill in comparison methods | prefer a plain loop when it's clearer |

A time-to-live (TTL) cache is a common "write a decorator" interview question: store `(timestamp, value)` per argument
key, and recompute when `clock() - timestamp >= ttl`. Inject the clock so tests can move time.

## Common mistakes

- Forgetting `functools.wraps`, so introspection and schema building break.
- Wrapping an `async def` with a sync wrapper, so exceptions and timing are lost.
- `time.sleep` inside async retries, which freezes the event loop.
- Late-binding closures in loops.
- `lru_cache` on methods or on functions taking unhashable dicts/lists.
- Decorators with import-time side effects that depend on configuration (environment variables read too early).

## Interview questions

1. **What does `@functools.wraps` do, and why does it matter beyond pretty names?** It copies the metadata and sets
   `__wrapped__`, so `inspect.signature`, docs, tracing, FastAPI and schema builders see the real function.
2. **Write a decorator factory that retries with exponential backoff, for sync and async functions.** See section 3.
   Mention injectable sleep, jitter, and retrying only retryable exceptions.
3. **Why does `[lambda: i for i in range(3)]` return 2 three times?** Closures capture variables, not values. Fix with
   a default argument or `partial`.
4. **How do agent SDKs turn a Python function into a tool?** They read the signature and type hints to build JSON
   Schema, take the docstring as the description, validate the model's arguments against it (often with pydantic),
   then call the function.
5. **Class-based decorator vs function-based?** Classes hold state naturally but need `__get__` to work on methods.
   Functions work everywhere and keep state in closures or attributes.
6. **When would you use `__init_subclass__` over a metaclass?** For subclass registration and validation, which is
   nearly always. A metaclass is for customising class creation itself.

## Practice

Open `prereqs/exercises/p11_decorators.py` and write:
- `make_multipliers`, without the late-binding bug
- `count_calls`
- a `retry` that works for sync and async functions
- a `ttl_cache` with an injectable clock
- `tool_schema`, built from type hints
- a `ToolRegistry`
- self-registering `Plugin`s
- `to_text`, using `singledispatch`

```bash
uv run pytest prereqs/tests/test_p11_decorators.py -v
```

## Key takeaways

- Closures capture variables, not values: watch loops.
- Decorators: `f = deco(f)`; factories add settings; always `functools.wraps`.
- Async functions need async wrappers. Make sleep and clock injectable.
- Registries return functions unchanged. Tool schemas come from signatures and type hints.
- `__init_subclass__` for plugins; `functools` for caching, partials and dispatch.

Next: [P12: asyncio in depth](p12-asyncio.md)

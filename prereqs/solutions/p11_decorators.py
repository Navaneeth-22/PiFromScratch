"""Prerequisite P11: functions as objects, closures, decorators and functools in depth. Reference solutions.

Check your own version with: uv run pytest prereqs/tests/test_p11_decorators.py
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import time
import types
import typing
from collections.abc import Callable
from typing import Any


def make_multipliers(n: int) -> list[Callable[[int], int]]:
    """Return n functions; the i-th multiplies its argument by i. Beware late binding: the obvious
    `[lambda x: x * i for i in range(n)]` makes every function multiply by n-1."""
    return [lambda x, i=i: x * i for i in range(n)]


def count_calls(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator: the wrapper counts its calls in a `.calls` attribute (starting at 0) and keeps fn's
    name, docstring and signature (functools.wraps)."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        wrapper.calls += 1  # type: ignore[attr-defined]
        return fn(*args, **kwargs)

    wrapper.calls = 0  # type: ignore[attr-defined]
    return wrapper


def retry(times: int, exceptions: tuple[type[BaseException], ...] = (Exception,),
          sleep: Callable[[float], Any] | None = None, delay: float = 0.0) -> Callable:
    """Decorator factory that works on BOTH plain and `async def` functions: retry up to `times` attempts
    while one of `exceptions` is raised, re-raising the last one. Between attempts call `sleep(delay)`
    (default time.sleep for sync functions; for async functions await asyncio.sleep(delay), or await
    `sleep(delay)` if it was given and is a coroutine function). The wrapper of an async function must
    itself be a coroutine function (inspect.iscoroutinefunction is True)."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def awrapper(*args: Any, **kwargs: Any) -> Any:
                for attempt in range(times):
                    try:
                        return await fn(*args, **kwargs)
                    except exceptions:
                        if attempt == times - 1:
                            raise
                        if sleep is not None and inspect.iscoroutinefunction(sleep):
                            await sleep(delay)
                        elif sleep is not None:
                            sleep(delay)
                        else:
                            await asyncio.sleep(delay)

            return awrapper

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == times - 1:
                        raise
                    (sleep or time.sleep)(delay)

        return wrapper

    return decorator


def ttl_cache(ttl: float, clock: Callable[[], float] = time.monotonic) -> Callable:
    """Decorator factory: cache results by positional+keyword arguments for `ttl` seconds (per `clock`).
    Expired entries are recomputed. The wrapper gets a `.cache_clear()` method."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        store: dict[Any, tuple[float, Any]] = {}

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = (args, tuple(sorted(kwargs.items())))
            now = clock()
            hit = store.get(key)
            if hit is not None and now - hit[0] < ttl:
                return hit[1]
            value = fn(*args, **kwargs)
            store[key] = (now, value)
            return value

        wrapper.cache_clear = store.clear  # type: ignore[attr-defined]
        return wrapper

    return decorator


_JSON_TYPES: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _json_type(tp: Any) -> dict[str, Any]:
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _json_type(args[0])
    if origin is list:
        (item,) = typing.get_args(tp) or (str,)
        return {"type": "array", "items": _json_type(item)}
    if tp in _JSON_TYPES:
        return {"type": _JSON_TYPES[tp]}
    raise TypeError(f"unsupported parameter type: {tp!r}")


def tool_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """Build an OpenAI-style tool definition from a function's signature, type hints and docstring:
    {"type": "function", "function": {"name", "description", "parameters": {"type": "object",
    "properties": {...}, "required": [...]}}}. The description is the docstring's first line. Types map
    str->string, int->integer, float->number, bool->boolean, list[X]->array with items; `X | None` maps
    like X. A parameter is required unless it has a default. Use typing.get_type_hints (hints may be
    strings under `from __future__ import annotations`). Raise TypeError for any other type."""
    hints = typing.get_type_hints(fn)
    props: dict[str, Any] = {}
    required: list[str] = []
    for name, param in inspect.signature(fn).parameters.items():
        props[name] = _json_type(hints.get(name, str))
        if param.default is inspect.Parameter.empty:
            required.append(name)
    doc = (inspect.getdoc(fn) or "").strip().splitlines()
    return {"type": "function", "function": {
        "name": fn.__name__, "description": doc[0] if doc else "",
        "parameters": {"type": "object", "properties": props, "required": required},
    }}


class ToolRegistry:
    """A registry like the course's tool registry (lesson 4)."""

    def __init__(self) -> None:
        self.tools: dict[str, Callable[..., Any]] = {}

    def register(self, name: str | None = None) -> Callable:
        """Decorator factory: `@reg.register()` or `@reg.register("alias")` stores the function under
        `name` (default: its __name__) and returns the function UNCHANGED. Registering a name twice
        raises ValueError."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            key = name or fn.__name__
            if key in self.tools:
                raise ValueError(f"tool {key!r} already registered")
            self.tools[key] = fn
            return fn

        return decorator

    def call(self, name: str, **kwargs: Any) -> Any:
        """Call a registered tool with keyword arguments; unknown name -> KeyError."""
        return self.tools[name](**kwargs)


class Plugin:
    """Base class whose SUBCLASSES register themselves automatically (__init_subclass__): every subclass
    with a class attribute `name` is stored in Plugin.registry under that name. Subclasses without `name`
    are not registered."""

    registry: dict[str, type[Plugin]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__:
            Plugin.registry[cls.__dict__["name"]] = cls


@functools.singledispatch
def to_text(obj: Any) -> str:
    """Render an object for a prompt, dispatching on type with functools.singledispatch:
    str -> itself; list/tuple -> each item rendered, joined with newlines, each prefixed "- ";
    dict -> "key: value" lines (values rendered recursively, inline); anything else -> repr(obj)."""
    return repr(obj)


@to_text.register
def _to_text_str(obj: str) -> str:
    """str -> itself."""
    return obj


@to_text.register(list)
@to_text.register(tuple)
def _to_text_seq(obj: list | tuple) -> str:
    """list/tuple -> "- item" lines."""
    return "\n".join(f"- {to_text(x)}" for x in obj)


@to_text.register
def _to_text_dict(obj: dict) -> str:
    """dict -> "key: value" lines."""
    return "\n".join(f"{k}: {to_text(v)}" for k, v in obj.items())

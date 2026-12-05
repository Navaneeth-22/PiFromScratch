"""Checks for prerequisite P11: decorators in depth. Run: uv run pytest prereqs/tests/test_p11_decorators.py"""

from __future__ import annotations

import asyncio
import inspect

import pytest
from conftest import load

m = load("p11_decorators")


def test_make_multipliers_avoids_late_binding():
    fns = m.make_multipliers(4)
    assert [f(10) for f in fns] == [0, 10, 20, 30]


def test_count_calls_keeps_metadata():
    @m.count_calls
    def add(a: int, b: int = 1) -> int:
        """Add two numbers."""
        return a + b

    assert add.calls == 0
    assert add(1) == 2 and add(1, b=5) == 6
    assert add.calls == 2
    assert add.__name__ == "add" and add.__doc__ == "Add two numbers."
    assert list(inspect.signature(add).parameters) == ["a", "b"]


def test_retry_sync():
    calls, slept = [], []

    @m.retry(3, exceptions=(ConnectionError,), sleep=slept.append, delay=0.5)
    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError
        return "ok"

    assert flaky() == "ok" and slept == [0.5, 0.5]

    @m.retry(2, exceptions=(ConnectionError,), sleep=lambda s: None)
    def wrong():
        raise ValueError("not retried")

    with pytest.raises(ValueError):
        wrong()


def test_retry_async():
    calls = []

    @m.retry(3, exceptions=(TimeoutError,))
    async def flaky_async(x):
        """Async."""
        calls.append(x)
        if len(calls) < 2:
            raise TimeoutError
        return x * 2

    assert inspect.iscoroutinefunction(flaky_async)
    assert flaky_async.__name__ == "flaky_async"
    assert asyncio.run(flaky_async(21)) == 42 and calls == [21, 21]

    @m.retry(2, exceptions=(TimeoutError,))
    async def always():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        asyncio.run(always())


def test_ttl_cache():
    now = [0.0]
    calls = []

    @m.ttl_cache(10, clock=lambda: now[0])
    def embed(text, model="small"):
        calls.append((text, model))
        return len(text)

    assert embed("abc") == 3 and embed("abc") == 3 and len(calls) == 1
    embed("abc", model="big")
    assert len(calls) == 2
    now[0] = 10.5
    embed("abc")
    assert len(calls) == 3
    embed.cache_clear()
    embed("abc")
    assert len(calls) == 4


def test_tool_schema():
    def search(query: str, k: int = 5, filters: list[str] | None = None, exact: bool = False) -> str:
        """Search the knowledge base.

        More details here."""
        return ""

    s = m.tool_schema(search)
    assert s["type"] == "function"
    f = s["function"]
    assert f["name"] == "search" and f["description"] == "Search the knowledge base."
    assert f["parameters"] == {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "k": {"type": "integer"},
            "filters": {"type": "array", "items": {"type": "string"}},
            "exact": {"type": "boolean"},
        },
        "required": ["query"],
    }

    def bad(x: dict) -> None: ...

    with pytest.raises(TypeError):
        m.tool_schema(bad)


def test_tool_registry():
    reg = m.ToolRegistry()

    @reg.register()
    def read_file(path: str) -> str:
        return f"contents of {path}"

    @reg.register("ls")
    def list_dir(path: str = ".") -> str:
        return f"listing {path}"

    assert read_file("x") == "contents of x"  # returned unchanged
    assert reg.call("read_file", path="a.txt") == "contents of a.txt"
    assert reg.call("ls") == "listing ."
    with pytest.raises(ValueError):
        reg.register("ls")(lambda: None)
    with pytest.raises(KeyError):
        reg.call("nope")


def test_plugin_auto_registration():
    class Pdf(m.Plugin):
        name = "pdf"

    class Abstract(m.Plugin):
        pass

    class Html(Abstract):
        name = "html"

    assert m.Plugin.registry["pdf"] is Pdf and m.Plugin.registry["html"] is Html
    assert Abstract not in m.Plugin.registry.values()


def test_to_text_dispatch():
    assert m.to_text("hi") == "hi"
    assert m.to_text(["a", 1]) == "- a\n- 1"
    assert m.to_text({"model": "x", "n": 2}) == "model: x\nn: 2"
    assert m.to_text(3.5) == "3.5"

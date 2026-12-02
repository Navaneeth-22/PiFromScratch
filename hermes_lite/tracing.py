"""Tracing (lesson 16): seeing what your agent actually did.

When an agent misbehaves in production, the first question is "what
happened?". Which model calls, how many tokens, which tools, how long each
took, what failed and was retried. Logs can't answer that well; **traces**
can. A trace is a tree of **spans**, one per unit of work:

    agent.turn                      4.21s
    ├── llm.chat  (1,240 in / 85 out tokens, ttft 0.4s)   1.10s
    ├── tool.read_file                                     0.01s
    ├── llm.chat  (1,610 in / 40 out)                      0.95s
    │   └── retry  429 rate limited, waited 1.0s
    └── tool.terminal  exit=0                              2.10s

Design notes (these are the interview talking points):

* The current span lives in a ``contextvars.ContextVar``, so nested
  ``with tracer.span(...)`` calls build the tree with no explicit plumbing.
  Context does NOT flow into new threads automatically; code that fans out
  (subagents) must copy it (see delegate_tool.py).
* Attribute names follow the OpenTelemetry GenAI semantic conventions
  (``gen_ai.usage.input_tokens`` ...), so swapping the JSONL exporter for an
  OTel exporter (Jaeger, Honeycomb, Langfuse, Phoenix) is mechanical.
* Exporting is pluggable: JSONL file for the CLI, in-memory for tests.
"""

from __future__ import annotations

import contextvars
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator, Protocol

_current: contextvars.ContextVar[Span | None] = contextvars.ContextVar("hermes_current_span", default=None)


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None
    start: float
    end: float | None = None
    status: str = "ok"  # ok | error
    attributes: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)

    def set(self, **attrs) -> None:
        self.attributes.update(attrs)

    def event(self, name: str, **attrs) -> None:
        self.events.append({"name": name, "time": time.time(), **attrs})

    @property
    def duration(self) -> float:
        return (self.end or time.time()) - self.start


class Exporter(Protocol):
    def export(self, span: Span) -> None: ...


class InMemoryExporter:
    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._lock = threading.Lock()

    def export(self, span: Span) -> None:
        with self._lock:
            self.spans.append(span)

    def by_name(self, name: str) -> list[Span]:
        return [s for s in self.spans if s.name == name]


class JSONLExporter:
    """One JSON object per finished span, appended to a daily file."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, span: Span) -> None:
        path = self.directory / f"{time.strftime('%Y-%m-%d')}.jsonl"
        line = json.dumps(asdict(span), default=str)
        with self._lock, path.open("a") as f:
            f.write(line + "\n")


class Tracer:
    def __init__(self, exporters: list[Exporter] | None = None) -> None:
        self.exporters: list[Exporter] = list(exporters or [])

    def add_exporter(self, exporter: Exporter) -> None:
        self.exporters.append(exporter)

    @contextmanager
    def span(self, name: str, **attributes) -> Iterator[Span]:
        parent = _current.get()
        span = Span(
            name=name,
            trace_id=parent.trace_id if parent else uuid.uuid4().hex,
            span_id=uuid.uuid4().hex[:16],
            parent_id=parent.span_id if parent else None,
            start=time.time(),
            attributes=dict(attributes),
        )
        token = _current.set(span)
        try:
            yield span
        except BaseException as exc:
            span.status = "error"
            span.set(**{"error.type": type(exc).__name__, "error.message": str(exc)[:500]})
            raise
        finally:
            span.end = time.time()
            _current.reset(token)
            for exporter in self.exporters:
                try:
                    exporter.export(span)
                except Exception:  # noqa: BLE001 - observability must never break the app
                    pass


def current_span() -> Span | None:
    return _current.get()


_tracer = Tracer()


def get_tracer() -> Tracer:
    return _tracer


# ---- pricing, for cost attributes --------------------------------------------------
def price_per_million() -> tuple[float, float]:
    """$ per 1M (input, output) tokens. Free tiers are $0; set these to see what paid usage would cost."""
    return float(os.environ.get("HERMES_PRICE_IN", "0")), float(os.environ.get("HERMES_PRICE_OUT", "0"))


# ---- reading traces back ------------------------------------------------------------
def load_spans(directory: Path) -> list[dict]:
    spans = []
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                spans.append(json.loads(line))
    return spans


def render_trace(spans: list[dict]) -> str:
    """Pretty tree of one trace's spans."""
    children: dict[str | None, list[dict]] = {}
    for s in sorted(spans, key=lambda s: s["start"]):
        children.setdefault(s["parent_id"], []).append(s)

    lines: list[str] = []

    def describe(s: dict) -> str:
        a = s["attributes"]
        bits = []
        if "gen_ai.usage.input_tokens" in a:
            bits.append(f"{a['gen_ai.usage.input_tokens']:,} in / {a.get('gen_ai.usage.output_tokens', 0):,} out")
        if a.get("ttft_s") is not None:
            bits.append(f"ttft {a['ttft_s']:.2f}s")
        if a.get("attempts", 1) > 1:
            bits.append(f"{a['attempts']} attempts")
        if a.get("endpoint"):
            bits.append(a["endpoint"])
        if a.get("cost_usd"):
            bits.append(f"${a['cost_usd']:.5f}")
        if s["status"] == "error":
            bits.append(f"ERROR {a.get('error.type', '')}")
        dur = (s["end"] or s["start"]) - s["start"]
        return f"{s['name']}  {dur:.2f}s" + (f"  ({', '.join(bits)})" if bits else "")

    def walk(parent: str | None, prefix: str) -> None:
        kids = children.get(parent, [])
        for i, s in enumerate(kids):
            last = i == len(kids) - 1
            lines.append(prefix + ("└── " if last else "├── ") + describe(s))
            for e in s.get("events", []):
                lines.append(prefix + ("    " if last else "│   ") + f"  · {e['name']} " + " ".join(f"{k}={v}" for k, v in e.items() if k not in ("name", "time")))
            walk(s["span_id"], prefix + ("    " if last else "│   "))

    roots = [s for s in spans if s["parent_id"] is None or s["parent_id"] not in {x["span_id"] for x in spans}]
    for root in roots:
        lines.append(describe(root))
        walk(root["span_id"], "")
    return "\n".join(lines)

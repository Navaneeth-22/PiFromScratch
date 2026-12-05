# Lesson 16: Observability: tracing an agent

**Code:** [`tracing.py`](../hermes_lite/tracing.py) · wired into `agent.py`, `resilience.py`, `review.py`, `tools/delegate_tool.py` · **Tests:** `tests/test_production.py` (lesson 16 section)

An agent that works in your terminal and fails for a user is undebuggable without traces. "It gave
a wrong answer" could mean the model misread a tool result, a retry fell back to a weaker model,
compression dropped a key fact, or a tool silently returned an error. Unlike a normal web request,
one agent turn is a tree of a dozen model calls and tool runs, each with its own latency, tokens and
failures. This lesson builds a small tracer that records that tree, shows it in the CLI, and stores
it in a format real observability tools understand.

## What you'll learn

- Why traces, rather than logs or metrics alone, fit agents.
- Spans, traces, and how context propagates (including the thread gotcha).
- How the tracer is implemented in ~60 lines with `contextvars` and a context manager.
- What to record on each span, using OpenTelemetry's GenAI conventions.
- How to derive latency, cost and reliability metrics from traces.
- A debugging walkthrough, and the privacy trade-offs of logging prompts.

## 1. Logs, metrics and traces

| Signal | Answers | Weakness for agents |
|---|---|---|
| **logs** | "what happened at this moment?" | lines from 12 model calls and 3 subagents interleave; reconstructing one turn is detective work |
| **metrics** | "how often / how fast, in aggregate?" | tell you p95 latency rose, not *why* for this request |
| **traces** | "what happened inside this one request, and how long did each part take?" | need instrumentation |

Traces keep the *structure*: which model call led to which tool, which retry belonged to which call,
which subagent ran under which tool call. And you can derive metrics from traces (section 6), so
they're the richest of the three signals. Run a task, then type `/trace`:

<!-- figures: illustrative -->
> **Illustrative.** An example trace; your timings and token counts will differ.

```
agent.turn  4.21s
├── llm.chat  1.10s  (1,240 in / 85 out, ttft 0.41s, groq)
├── tool.read_file  0.01s
├── llm.chat  2.03s  (1,610 in / 40 out, 2 attempts, groq)
│     · retry endpoint=groq status=429 wait_s=1.0
└── tool.terminal  2.10s
```
<!-- /figures -->

In one glance: the turn took 4.2 s, half of it in a test run; the second model call was slowed by a
429 and a 1 s backoff (lesson 15). Every span is also appended to
`~/.hermes-lite/traces/<date>.jsonl` for later analysis.

## 2. Spans, traces and context propagation

- A **span** is one unit of work: name, start/end, status, attributes, events.
- A **trace** is the tree of spans for one request, linked by `trace_id` (shared by all spans in
  the tree) and `parent_id` (the span that contains this one).
- **Events** are timestamped notes *inside* a span: a retry, an open circuit, a local rate-limit
  wait.

The key implementation question is: when code deep inside `resilience.py` opens a span, how does it
know its parent is the `agent.turn` span opened in `agent.py`, without passing a span object through
every function? The answer is a **context variable**:

```python
_current: contextvars.ContextVar[Span | None] = contextvars.ContextVar("hermes_current_span", default=None)

@contextmanager
def span(self, name, **attributes):
    parent = _current.get()                                  # whatever span is open around us
    span = Span(
        name=name,
        trace_id=parent.trace_id if parent else uuid.uuid4().hex,   # join the trace, or start one
        span_id=uuid.uuid4().hex[:16],
        parent_id=parent.span_id if parent else None,
        start=time.time(), attributes=dict(attributes),
    )
    token = _current.set(span)                               # we are now the current span
    try:
        yield span
    except BaseException as exc:
        span.status = "error"
        span.set(**{"error.type": type(exc).__name__, "error.message": str(exc)[:500]})
        raise                                                # record, never swallow
    finally:
        span.end = time.time()
        _current.reset(token)                                # restore the parent as current
        for exporter in self.exporters:
            try:
                exporter.export(span)
            except Exception:
                pass                                         # observability must never break the app
```

Line by line, the important parts:

- **`_current.get()`** finds the enclosing span, so nesting `with tracer.span(...)` builds the tree
  automatically, across any number of function calls.
- **`_current.reset(token)`** in `finally` restores exactly the previous value, even if an exception
  is propagating. Without it, an error would leave a dead span as "current" and every later span
  would attach to it.
- **Errors are recorded and re-raised.** The span is marked `error` with the exception type and
  message; the exception continues to the caller unchanged.
- **Export happens when the span ends**, so a child is written *before* its parent. The JSONL file
  is in completion order; `render_trace` rebuilds the tree from `parent_id`s.
- **Exporter failures are swallowed.** A full disk or a down tracing backend must never crash the
  agent. This is the one place in the codebase where a bare `except Exception: pass` is correct.

Using it is one line wherever work happens:

```python
with get_tracer().span("agent.turn", session_id=..., turn=..., model=...) as span:
    final = self._run_turn(user_message)
    span.set(iterations=..., tool_calls=..., answer_chars=len(final))
```

### Threads don't inherit context

A `ContextVar` is per-thread. When `delegate_task` (lesson 11) or parallel tool execution (lesson 5)
starts work in a `ThreadPoolExecutor`, the new thread sees `_current.get() == None`, so the
subagent's spans would start a brand-new, orphaned trace. The fix is to run each task inside a copy
of the current context:

```python
futures = [pool.submit(contextvars.copy_context().run, run, task) for task in tasks]
```

`copy_context()` snapshots the caller's context variables (including the current span), and
`.run(fn, ...)` executes `fn` inside that snapshot. Now each subagent's spans nest under the
`tool.delegate_task` span. (Async tasks created with `asyncio.create_task` *do* copy context
automatically; threads and process pools don't. A good interview detail.)

Between *services*, context travels in an HTTP header: the W3C `traceparent` header carries the
trace id and parent span id, so a gateway, an agent service and a tool service can contribute spans
to one trace.

## 3. Exporters

```python
class Exporter(Protocol):
    def export(self, span: Span) -> None: ...
```

Anything with an `export(span)` method can receive finished spans:

- **`JSONLExporter`** appends one JSON object per span to a daily file, under a lock (spans finish on
  several threads). JSON Lines is append-only, crash-safe (a crash loses at most the last line) and
  trivially analysable with `jq` or pandas.
- **`InMemoryExporter`** collects spans in a list for tests: `test_tracer_builds_a_tree_and_records_errors`
  checks parent/child links and error status, and `test_agent_turn_is_traced_end_to_end` runs a full
  agent turn against the fake LLM and checks the `agent.turn` → `llm.chat` / `tool.*` structure.

One stored line looks like:

```json
{"name": "llm.chat", "trace_id": "9f2c...", "span_id": "a41b...", "parent_id": "77de...",
 "start": 1764761234.12, "end": 1764761236.15, "status": "ok",
 "attributes": {"gen_ai.request.model": "openai/gpt-oss-120b", "gen_ai.usage.input_tokens": 1610,
                "gen_ai.usage.output_tokens": 40, "attempts": 2, "endpoint": "groq",
                "fallback_used": false, "ttft_s": 0.38, "finish_reason": "tool_calls", "cost_usd": 0.0},
 "events": [{"name": "retry", "time": 1764761234.9, "endpoint": "groq", "status": "429", "wait_s": 1.0}]}
```

`/trace` in the CLI loads the spans with the agent's `last_trace_id` and renders them with
`render_trace`.

## 4. What to record

| Span | Attributes (OpenTelemetry GenAI names where they exist) |
|---|---|
| `agent.turn` | session id, turn number, model, iterations, tool call count, answer length |
| `llm.chat` | `gen_ai.request.model`, `gen_ai.usage.input_tokens/output_tokens`, `finish_reason`, `ttft_s`, `attempts`, `endpoint`, `fallback_used`, `cost_usd`; events for retries, open circuits and local rate-limit waits |
| `tool.<name>` | `gen_ai.tool.name`, argument/result sizes, `is_error` |
| `context.compress` | messages before/after |
| `agent.review` | number of memory/skill writes |

Using the **OpenTelemetry GenAI semantic conventions** (standard attribute names like
`gen_ai.usage.input_tokens`) means you can swap the JSONL exporter for an OTLP exporter and view the
same traces in Jaeger, Grafana Tempo, Honeycomb, or LLM-specific tools (Langfuse, Arize Phoenix,
LangSmith) without changing the instrumentation.

Two attributes deserve a note:

- **`ttft_s`** (time to first token) is measured inside `ResilientLLM` by wrapping the text callback
  and recording the time of the first delta. It's the latency users *feel* in a streaming UI.
- **`cost_usd`** uses `HERMES_PRICE_IN`/`HERMES_PRICE_OUT` (dollars per million tokens). Free tiers
  cost $0, but setting list prices shows what the same usage would cost on a paid plan, which is
  how you'd budget a launch.

**Privacy:** we record sizes, not prompt contents. Logging full prompts is very useful for debugging,
but it's also a store of user data and possibly secrets (file contents, API keys in command output).
In production, make content capture opt-in, redact it (lesson 22), restrict access, and set
retention limits.

## 5. A debugging walkthrough

*"The agent gave a wrong answer yesterday for user X."*

1. **Find the trace.** Filter yesterday's spans by `session_id` (on `agent.turn`) to the turn in
   question.
2. **Read the shape.** How many iterations? Did it hit the iteration cap (`stop_reason`)? Was there
   a `context.compress` span mid-turn (maybe the summary lost the detail)?
3. **Check the model calls.** Any `fallback_used: true`? The fallback model may be weaker at the
   task. Any `finish_reason: "length"` (truncated output)?
4. **Check the tools.** Any `is_error: true`? A tool that failed and the model "worked around" it by
   guessing is a classic cause of confident wrong answers.
5. **Replay.** The session database (lesson 8) holds the exact messages; load them and re-run the
   failing step against the same model to reproduce it.
6. **Prevent recurrence.** Turn the case into an eval task (lesson 20) so the fix is measured and
   stays fixed.

Traces tell you *where* to look; the session store gives you *what* the model saw.

## 6. Metrics you derive from traces

Because every span has a duration and attributes, aggregate metrics are a query away. For example,
p95 turn latency from the JSONL files:

```python
from statistics import quantiles
from hermes_lite.tracing import load_spans
turns = [s["end"] - s["start"] for s in load_spans(home / "traces") if s["name"] == "agent.turn"]
p95 = quantiles(turns, n=20)[-1]
```

What to put on a dashboard:

- **Latency**: p50/p95/p99 of `agent.turn` and of `ttft_s`. Users feel TTFT; p99 is where timeouts
  and retries show up. Averages hide the slow tail that users complain about.
- **Cost**: sum `cost_usd` per user, feature and model. Spot the user whose agent loops for 200
  iterations.
- **Reliability**: retry rate, fallback rate, tool error rate per tool. A rising tool error rate
  often means a model update changed behaviour.
- **Agent health**: iterations per turn, hits on the iteration cap, compression frequency, review
  writes per day.

What to alert on: sustained fallback usage (your primary is down), error rate per endpoint, p95 TTFT
over the SLO (lesson 43), and cost per hour over budget. Alert on symptoms users feel, not on every
single retry.

At high traffic, storing every span gets expensive; production systems **sample** (keep, say, 10% of
successful traces and 100% of traces with errors).

## Interview questions

1. **How do you debug "the agent gave a wrong answer yesterday for user X"?** Section 5.
2. **What would you put on an LLM application dashboard? What would you alert on?** Section 6.
3. **How do traces propagate across threads, async tasks and services?** `contextvars` (copy them
   into threads explicitly; async tasks copy automatically); the W3C `traceparent` header between
   services.
4. **Should you log prompts and completions? What are the risks?** Very useful for debugging and
   evals, but it's a store of user data and secrets: opt-in, redaction, access control, retention
   limits.

## Exercises

1. Add `hermes-lite traces --stats`: p50/p95 latency and total tokens per day from the JSONL files.
2. Add an OpenTelemetry exporter behind an optional dependency.
3. Record which skill was loaded in a turn, then find which skills correlate with tool errors.
4. Remove `contextvars.copy_context().run` from `delegate_tool.py`, run a delegation, and look at
   `/trace`. Where did the subagent spans go?
5. Add tail sampling to `JSONLExporter`: buffer a trace's spans and write them only if the trace had
   an error or a 1-in-10 random draw succeeds. Why must the decision wait until the root span ends?

## Capstone for Part 3

You've finished Part 3. Now build it yourself: **[an LLM gateway: reliable, observable, OpenAI-compatible](capstones/03-llm-gateway.md)**.
Retries, circuit breakers, fallbacks, rate limits, structured-output repair and tracing in one service, proved with a chaos experiment.
No starter code: design it, build it in your own repository, and submit it for review
([how reviews and help work](capstones/REVIEWING.md)).

Next: [Lesson 17: RAG foundations](17-rag-foundations.md)

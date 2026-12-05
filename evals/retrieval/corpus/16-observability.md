# Lesson 16: Observability: tracing an agent

**Code:** [`tracing.py`](../hermes_lite/tracing.py) · wired into `agent.py`, `resilience.py`, `review.py`, `tools/delegate_tool.py` · **Tests:** `tests/test_production.py` (lesson 16 section)

An agent that works in your terminal and fails for a user is undebuggable without traces. Run a
task, then type `/trace`:

```
agent.turn  4.21s
├── llm.chat  1.10s  (1,240 in / 85 out, ttft 0.41s, groq)
├── tool.read_file  0.01s
├── llm.chat  2.03s  (1,610 in / 40 out, 2 attempts, groq)
│     · retry endpoint=groq status=429 wait_s=1.0
└── tool.terminal  2.10s
```

Every span is also appended to `~/.hermes-lite/traces/<date>.jsonl` for later analysis.

## Spans, traces and context propagation

- A **span** is one unit of work: name, start/end, status, attributes, events.
- A **trace** is the tree of spans for one request, linked by `trace_id` and `parent_id`.
- The *current* span lives in a `contextvars.ContextVar`, so nesting `with tracer.span(...)`
  builds the tree automatically, including across function boundaries.
- **Threads don't inherit context.** The subagent `ThreadPoolExecutor` would produce orphan
  traces, so `delegate_tool.py` runs each task in `contextvars.copy_context()`. (Async tasks *do*
  copy context; threads and process pools don't. A good interview detail.)

## What to record

| Span | Attributes (OpenTelemetry GenAI names where they exist) |
|---|---|
| `agent.turn` | session id, turn number, iterations, tool call count |
| `llm.chat` | `gen_ai.request.model`, `gen_ai.usage.input_tokens/output_tokens`, `finish_reason`, `ttft_s`, `attempts`, `endpoint`, `fallback_used`, `cost_usd`; events for retries and open circuits |
| `tool.<name>` | `gen_ai.tool.name`, argument/result sizes, `is_error` |
| `context.compress` | messages before/after |
| `agent.review` | number of memory/skill writes |

Using the OpenTelemetry GenAI semantic conventions means you can swap the JSONL exporter for an
OTLP exporter and view the same traces in Jaeger, Grafana Tempo, Honeycomb, or LLM-specific tools
(Langfuse, Arize Phoenix, LangSmith) without changing the instrumentation.

**Privacy:** we record sizes, not prompt contents. Logging full prompts is very useful for
debugging, but it's also a store of user data and possibly secrets. In production, make it opt-in,
redact (lesson 22), and set retention limits.

## Metrics you derive from traces

- **Latency**: p50/p95/p99 of `agent.turn` and of `ttft_s`. Users feel TTFT; p99 is where
  timeouts and retries show up.
- **Cost**: sum `cost_usd` per user, feature and model (`HERMES_PRICE_IN/OUT` gives list-price
  estimates even on free tiers).
- **Reliability**: retry rate, fallback rate, tool error rate per tool. A rising tool error rate
  often means a model update changed behaviour.
- **Agent health**: iterations per turn, hits on the iteration cap, compression frequency.

## Interview questions

1. How do you debug "the agent gave a wrong answer yesterday for user X"?
2. What would you put on an LLM application dashboard? What would you alert on?
3. How do traces propagate across threads, async tasks and services? (contextvars; W3C
   `traceparent` header between services.)
4. Should you log prompts and completions? What are the risks?

## Exercises

1. Add `hermes-lite traces --stats`: p50/p95 latency and total tokens per day from the JSONL files.
2. Add an OpenTelemetry exporter behind an optional dependency.
3. Record which skill was loaded in a turn, then find which skills correlate with tool errors.

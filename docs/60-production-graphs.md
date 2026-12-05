# Lesson 60: Graphs in production, and a deep-research agent

**Code:** [`graph/engine.py`](../hermes_lite/graph/engine.py) (`RetryPolicy`, `stream`, `emit`, tracing, `to_mermaid`), [`graph/patterns.py`](../hermes_lite/graph/patterns.py) (`deep_research`) · **Tests:** `tests/test_graph.py` · **Run:** `uv run python -m hermes_lite.graph`

The last lesson of Part 10 covers what it takes to run graphs for real users: streaming progress to a UI, tracing
every node, retrying the right failures, testing graphs without an API key, running them on a queue, and keeping
cost under control. Then it maps what you built onto the frameworks you'll meet at work, and ends with a case
study that uses every idea from the part: a **deep-research agent** with a human-approved plan, parallel research
with retries, a bounded revision loop and checkpoints throughout.

## What you'll learn

- Streaming: the four stream modes, which to send to a UI, and live events from inside a running node.
- Tracing and metrics for graphs: run, step and node spans, and the numbers worth putting on a dashboard.
- Retries, timeouts and fallbacks per node, and how not to multiply retries across layers.
- Testing graphs: nodes, routers, whole graphs, termination, topology and crash recovery.
- Running graphs at scale: queues, workers, leases, async, cost budgets.
- The framework landscape (LangGraph, OpenAI Agents SDK, Google ADK, LlamaIndex, CrewAI, Microsoft Agent
  Framework, Pydantic AI, Temporal) in terms of the concepts you built.
- A complete deep-research graph, drawn, tested and explained.

## 1. Streaming

An agent that works for 90 seconds in silence feels broken. `stream(input, config, mode=...)` yields events as the
run progresses:

| Mode | Yields | Use it for |
|---|---|---|
| `"values"` | the whole state after each superstep (and the input first) | simple UIs, debugging |
| `"updates"` | `{node: update}` for each node that ran in a superstep; `{"__interrupt__": [...]}` on a pause | progress ("researching… writing…"), the most useful default |
| `"custom"` | whatever nodes pass to `emit(event)`, **while they're still running** | per-item progress, partial tokens, "found 12 sources" |
| `"debug"` | tasks scheduled, task results (with attempts and seconds), checkpoints | tooling, tests, the demo's superstep counts |

Pass a list, `mode=["updates", "custom"]`, to get `(mode, payload)` tuples. `emit()` works from inside a node running
in a worker thread. The engine forwards events through a queue while the step is still in flight, and
`test_stream_modes_and_live_custom_events` checks that an event arrives *before* the node finishes. That's how you
stream model tokens: the node calls the model with streaming on and emits each chunk.

To get events to a browser, run the graph in a background worker and push events over server-sent events or a
WebSocket, keyed by thread id. If the client disconnects and reconnects, it reads the current state with
`get_state(config)` and resubscribes. The run never depended on the connection, because the checkpoints hold its
progress.

## 2. Tracing and metrics

Every run creates nested spans through the course's tracer (lesson 15), with this structure:

```text
graph.run      graph=deep_research thread_id=t-42 interrupted=False
├── graph.step step=0 tasks=1
│   └── graph.node.plan         task_id=0:plan attempt=1
├── graph.step step=2 tasks=3
│   ├── graph.node.research     task_id=2:research:send0 attempt=1
│   ├── graph.node.research     task_id=2:research:send1 attempt=1
│   └── graph.node.research     task_id=2:research:send1 attempt=2      <- a retry
...
```

`test_tracing_nests_nodes_under_steps_under_the_run` pins this nesting. Model calls made inside a node nest under
the node's span, so a trace shows which node spent the tokens. Export to any OpenTelemetry backend, or use
LangSmith, Langfuse or Phoenix with a framework.

The metrics to put on a graph's dashboard, each broken down by graph version:

- **Stop reasons**: answered, max_steps, loop_detected, rejected, error. A shift here is usually the first sign of a
  regression.
- **Per-node latency and error rate**, with the p95. One slow node is usually the whole latency story.
- **Retries per node.** A node that succeeds only on attempt 2 is a reliability problem hidden by the retry policy.
- **Supersteps per run, and model calls and cost per run**, as distributions. The tail is where budgets matter.
- **Interrupts**: time paused, approval rate, edit rate, timeouts (lesson 58).
- **Resumes after errors**: how often runs crash and recover, and how much work the checkpoints saved.

## 3. Retries, timeouts and fallbacks

A `RetryPolicy` on a node retries it in place, inside the same superstep:

```python
g.add_node("research", research, retry=RetryPolicy(
    max_attempts=3, initial_interval=0.5, backoff=2.0, max_interval=30, jitter=True,
    retry_on=(TimeoutError, ConnectionError, RateLimitError)))
```

The rules from lesson 14 apply, plus three that are specific to graphs:

- **Retry transient errors only.** Timeouts, connection errors, 429s and 5xx. A `ValueError` from bad input will
  fail the same way three times, slowly. `test_retry_policy_retries_only_what_it_should` checks that a `ValueError`
  runs once.
- **Interrupts are never retried.** `GraphInterrupt` isn't an error. The engine catches it before the retry logic.
- **Don't stack retries.** If the model client retries 3 times (`ResilientLLM`), the node retries 3 times, and the
  job queue retries the whole run 3 times, one bad minute at the provider becomes 27 attempts per call. Retry at
  one layer, usually the client for model calls, and use node retries for flaky tools and APIs.

A retry inside a superstep doesn't redo the step's other tasks. A failure that exhausts its retries stops the run
with a checkpoint that holds the other tasks' pending writes (lesson 57), so a later resume runs only the failed
task.

**Timeouts.** Python can't kill a running thread, so put timeouts where the waiting happens: the HTTP client's
timeout, `asyncio.timeout` in async code (P12), a sandbox's wall-clock limit (lesson 71). A whole-run deadline goes
in the state, checked by routers like any other budget.

**Fallbacks.** When a node fails for good, route around it instead of crashing: catch the error in the node, write
`{"error": ..., "route": "fallback"}`, and let a conditional edge send the run to a cheaper model, a cached answer,
a human, or an honest "I couldn't finish this part". The plan-and-execute executor does this: a failed step becomes
an `ERROR:` result for the replanner to deal with.

## 4. Testing graphs

Graphs are easier to test than loops, because every piece is a plain function and the engine is deterministic given
the model's replies. Five layers, from fast to slow:

1. **Nodes.** A node is `state -> update`. Call it with a hand-written state and assert on the update. Scripted
   `FunctionModel`s stand in for the model.
2. **Routers, as tables.** A router is `state -> route`. A parametrised test with one row per case documents the
   routing logic better than any comment:
   ```python
   @pytest.mark.parametrize("last, steps, expected", [
       ({"tool_calls": []}, 1, "done"),
       ({"tool_calls": [call]}, 1, "tools"),
       ({"tool_calls": [call]}, 8, "wrap_up"),
   ])
   def test_route(last, steps, expected): ...
   ```
3. **Whole graphs, with a scripted model.** Assert on the outcome *and* on counts: model calls, supersteps, which
   nodes ran. Counts catch regressions that outcomes miss, like a refactor that adds a coordinator call per turn. Every
   number in Part 10 comes from tests and demos built this way.
4. **Termination.** Run the graph many times against a model that returns random tool calls and random routing
   choices, and assert that every run ends with a stop reason before the recursion limit. This is a property test,
   and it finds missing exits.
5. **Topology and recovery.** Snapshot `to_mermaid()` in a test, so an accidental change to the graph's shape shows
   up in code review as a diff of the drawing. Inject a crash into each node in turn and assert that resume completes
   without redoing finished nodes.

On top of these come **evals** (lessons 20 and 21): end-to-end quality on a dataset, plus per-node evals for the
nodes that make decisions (the router's accuracy, the critic's agreement with humans). A graph gives evals natural
seams: you can evaluate the planner's plans without running the research.

## 5. Running graphs at scale

A production deployment usually looks like this:

```text
API ──enqueue──▶ job queue (lesson 45) ──lease──▶ worker: app.invoke(input or Command(resume=…), {"thread_id": t})
 ▲                                                   │  checkpoints ──▶ Postgres
 │                                                   │  events ──▶ pub/sub ──▶ SSE/WebSocket to the client
 └──── resume request (after a human answers) ◀──────┘  paused? write a review-queue row, release the lease
```

- **Every run and every resume is a job.** The worker runs until the graph ends or pauses, then releases its lease.
  A paused run costs nothing but a row. A crashed worker's lease expires, and another worker resumes from the last
  checkpoint.
- **One worker per thread at a time**, enforced by the lease (lesson 57's concurrency section).
- **Fairness and limits per tenant** (lesson 43) apply to graph runs as to any job. Fan-out inside a run counts
  against the tenant's model-call rate.
- **Async.** This engine runs sync nodes in a thread pool, which is fine for I/O-bound work: the GIL is released while
  waiting on the network (P13). An async engine runs a superstep's nodes as tasks in a `TaskGroup` (P12) instead.
  The superstep model, reducers and checkpoints are identical. LangGraph supports both (`invoke` and `ainvoke`).
- **Cost budgets per run**, in the state, checked by routers (lesson 55), with a hard ceiling enforced by the
  gateway (lesson 42) in case the graph's own checks have a bug.

## 6. The framework landscape

You've built the concepts, and frameworks give them names. As of late 2026:

| Concept (this engine) | LangGraph | Others |
|---|---|---|
| `StateGraph(TypedDict)` with `Annotated` reducers | the same | Pydantic AI `pydantic_graph`: nodes are dataclasses, edges come from return-type hints |
| node: `state -> update` | the same; also the functional API (`@entrypoint`, `@task`) | LlamaIndex Workflows: `@step` methods consume and emit typed events (event-driven rather than a declared graph) |
| conditional edges, path map | `add_conditional_edges` | CrewAI Flows: `@start`, `@listen`, `@router`; Google ADK: `SequentialAgent`, `ParallelAgent`, `LoopAgent` |
| `Send` map-reduce | `Send` | ADK `ParallelAgent`; Microsoft Agent Framework fan-out/fan-in edges |
| `Command(goto=...)` handoffs | `Command` | OpenAI Agents SDK handoffs; ADK agent transfer between `sub_agents` |
| checkpointer, `thread_id` | `InMemorySaver`, `SqliteSaver`, `PostgresSaver`; `config={"configurable": {"thread_id": ...}}` | Agents SDK sessions; ADK session services; Temporal event history |
| `interrupt()`, `Command(resume=...)` | the same | Agents SDK and ADK: approval and confirmation hooks on tools; Temporal signals |
| `recursion_limit` | `recursion_limit` (default 25) | Agents SDK `max_turns`; ADK `LoopAgent(max_iterations=...)` |
| stream modes | `values`, `updates`, `custom`, `messages`, `debug` | most frameworks stream events of their own kinds |
| `get_state_history`, `update_state` | the same | rare elsewhere: one of LangGraph's distinguishing features |

How to choose, in one paragraph each:

- **LangGraph** when you need explicit control flow, durable state, human-in-the-loop and time travel: the closest
  match to this part, and the most-requested in agent job descriptions.
- **OpenAI Agents SDK or Google ADK** for agent-first designs (agents, tools, handoffs, guardrails, sessions) where
  the control flow is mostly "the model decides", with good tracing and their providers' hosted tools. Both work with
  other providers' models too.
- **LlamaIndex Workflows** when the system is retrieval-heavy and event-driven. **CrewAI** for quick role-based crews,
  with Flows when you need deterministic structure. **Microsoft Agent Framework** (the successor to AutoGen and
  Semantic Kernel) in .NET- and Azure-centred shops. **Pydantic AI** when type safety is the priority.
- **Temporal** (or another workflow engine) when the hard part is the business process (days-long waits, retries
  across systems, compensation), with agents as activities inside it (lesson 57).
- **No framework**, meaning a loop or a small engine like this one, when the system is simple, when you need full
  control over prompts and context, or when the framework's abstractions fight your design. Plenty of production
  agents are a few hundred lines of plain code. Knowing how to build the engine is what lets you make this choice on
  the merits.

Interviewers rarely care which framework you used. They care whether you can explain what it does underneath:
supersteps, reducers, checkpoints, the re-run rule. That's what this part taught.

## 7. Case study: a deep-research agent

`deep_research(model, search, checkpointer, max_questions=4, max_revisions=2, human_review=True)` puts the whole part
together:

1. **plan**: the model splits the question into at most `max_questions` sub-questions (one model call).
2. **review_plan**: `interrupt()` shows the plan to the user, who approves it or edits the list of questions. The
   expensive part hasn't started yet, so this is the cheapest moment for a human to steer.
3. **research**: one `Send` per sub-question, all in one superstep. Each searches and summarises with citations, and
   appends to `findings` (an `operator.add` reducer) with its index. It has a `RetryPolicy` because search APIs time
   out, and it `emit()`s progress for the UI.
4. **write**: a cited report from the findings, in index order, addressing the critic's feedback if there is any.
5. **critique**: the model checks for unsupported claims and gaps. It either approves or returns feedback.
6. **write again or finalize**: a bounded loop. `revisions` is a counter, so the critic can't keep the run going
   forever.

Checkpoints after every step mean the run survives the user taking a day to approve the plan, and a crash during
research costs only the unfinished sub-question. The demo draws it:

<!-- result: graph | measured -->
```mermaid
flowchart TD
  START([start])
  END([end])
  plan[plan]
  research[research]
  write[write]
  critique[critique]
  finalize[finalize]
  review_plan[review_plan]
  START --> plan
  plan --> review_plan
  research --> write
  write --> critique
  finalize --> END
  review_plan -.->|research| research
  critique -.->|write| write
  critique -.->|finalize| finalize
```
<!-- /result -->

Solid arrows are fixed edges, and dashed arrows are conditional (labelled with the router's output).
`review_plan → research` is dashed because it's a `Send` fan-out, one task per approved sub-question.

`test_deep_research_end_to_end_with_human_edit_and_flaky_search` runs it end to end with a scripted model. The plan
has three questions, and the human trims it to two. One search call times out and is retried by the node's policy.
The critic rejects the first draft, and the second is approved. The test asserts on each of these. Read the test and
the 60 lines of `deep_research` side by side: every Part 10 idea appears exactly where you'd expect it.

**What a production version adds**: a real search tool, plus URL fetching and reading (lesson 51), with an
allowlist (lesson 71). Source deduplication through a reducer (lesson 56). Citation checking in code, so that every
`[n]` in the report maps to a real source. A per-run cost budget. Streaming progress to the UI. An eval set of
research questions with rubric grading (lesson 21). Each of these is a node or a reducer added to the graph you
already have.

## Common mistakes

- **Streaming only the final answer.** Users abandon silent runs. Stream `updates` for progress and `custom` for
  tokens and per-item progress.
- **Retrying everything at every layer.** Retries multiply. Retry transient errors once, at the right layer.
- **Testing only the happy path end to end.** Test routers as tables, termination as a property, topology as a
  snapshot, and recovery by injecting crashes.
- **Running long graphs inside the request handler.** A deploy kills them. Put runs on a queue, and let checkpoints
  and leases handle restarts.
- **Choosing a framework by popularity.** Choose by the concepts you need (durable state, HITL, handoffs, event-driven
  steps), or none.
- **No per-node metrics.** Without them, "the agent is slow" can't be traced to the one node responsible.

## Key takeaways

- Stream `updates` for progress and `custom` events (live, from inside nodes) for tokens and per-item progress. The
  run never depends on the client's connection.
- Trace run → step → node, and watch stop reasons, per-node latency and errors, retries, and cost per run.
- Put retry policies on flaky nodes, for transient errors only, at one layer. Timeouts belong in clients, and fallbacks
  are routes.
- Test nodes, routers (as tables), whole graphs with scripted models (assert counts), termination (as a property), and
  topology and recovery.
- At scale, every run and resume is a job with a lease, checkpoints live in Postgres, and paused runs cost nothing.
- Frameworks rename the same concepts. Knowing the engine is what lets you choose one, or none, on the merits.

## Interview questions

1. **How would you stream an agent's progress to a web UI?** Run the graph in a worker, publish `updates` (which node
   finished) and `custom` events (tokens, "found 12 sources") to a channel keyed by thread id, and push them to the
   client over SSE or a WebSocket. On reconnect, the client loads the current state from the checkpoint and
   resubscribes.
2. **How do you test an agent graph without calling a real model?** Scripted fake models. Unit-test nodes and test
   routers as tables. Run whole graphs asserting on outcomes and counts (calls, supersteps). Property-test termination
   with random model choices, snapshot the topology, and inject crashes to test resume. Then run evals with the real
   model on a dataset.
3. **Your graph's p95 latency doubled after a release. How do you find out why?** Compare per-node latency and
   retry counts between versions in the traces. Then check supersteps and model calls per run, since a routing change
   may have added a loop iteration. Then check whether the stop reasons shifted. Usually one node or one new edge
   explains it.
4. **Where should retries live in an agent system?** At one layer per failure type. The model client handles provider
   blips. Node retry policies handle flaky tools. The job queue handles crashed workers, with resume from checkpoints
   rather than re-running. Retry only transient errors, with backoff and jitter. Stacked retries multiply.
5. **LangGraph, the OpenAI Agents SDK, or no framework, for a new agent product?** It depends on what's hard. Choose
   explicit control flow, durability and human-in-the-loop with time travel: LangGraph or similar. Choose
   model-driven tool use with handoffs and hosted tools: an agent SDK. Choose a simple loop with full control over
   context: plain code. Whichever you pick, you should be able to explain how it works underneath.
6. **Design a deep-research agent.** Plan the sub-questions, then a human approval interrupt. Parallel research via
   `Send`, with per-item retries and a reducer for findings. Write with citations, then a bounded critique loop.
   Checkpoints throughout, streaming progress, source dedup, citations checked in code, a cost budget, and an eval set
   with rubric grading.

## Exercises

1. Add a **termination property test**: a `FunctionModel` that returns random tool calls (from a small set, with
   random arguments) or a final answer with probability 0.1. Run `react_agent` 200 times with `max_steps=8` and assert
   every run ends with a stop reason and never raises `GraphRecursionError`.
2. Add a **snapshot test** for `deep_research(...).to_mermaid()`. Then change the graph (add a `dedupe` node between
   `research` and `write`) and watch the test fail with a readable diff.
3. Write a tiny **async engine**: `async def ainvoke(...)` that runs each superstep's tasks with
   `asyncio.TaskGroup` and awaits async nodes. Reuse `apply_writes` and `_next_tasks`. Test it on `map_reduce` with
   `asyncio.sleep` workers.
4. Add a **citation checker** node to `deep_research` between `write` and `critique`: every `[n]` in the draft must
   refer to an existing source. If not, route back to `write` with feedback, without spending a critic call.
5. Run `deep_research` against a real model (Groq or Gemini's free tier, through `ResilientLLM`) and a real search
   API or a local corpus. Record model calls, tokens, wall time and the stop reason for 5 questions, and write up
   what failed.

## Capstone for Part 10

You've finished Part 10. Now build it yourself: **[a durable research-and-action agent on your own graph engine](capstones/10-graph-agent.md)**.
Build a small graph engine (supersteps, reducers, joins, `Send`, checkpoints, interrupts), then a real agent on it
that survives crashes, pauses for approval, and is measured against a plain loop.
No starter code: design it, build it in your own repository, and submit it for review
([how reviews and help work](capstones/REVIEWING.md)).

Next: [Part 11, Lesson 61: Ingestion pipelines](61-ingestion-pipelines.md)

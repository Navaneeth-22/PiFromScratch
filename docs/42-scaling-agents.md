# Lesson 42: Scaling the agent itself

**Code:** [`agent.py`](../hermes_lite/agent.py) (`PARALLEL_SAFE_TOOLS`, `_run_tools`, `RunBudget`), [`server.py`](../hermes_lite/server.py) · **Tests:** `tests/test_scaling.py` (`test_read_only_*`, `test_writes_*`, `test_run_budget_*`)

Lessons 36-41 scaled the infrastructure around model calls. Agents have scaling problems of their
own: one user request fans out into many model calls and tool calls, runs for minutes, holds
state, and can loop. This lesson covers making a single run faster and cheaper, and running many
runs at once safely.

## 1. Parallel tool calls

Models often request several tools in one reply ("read these four files"). Running them one by
one wastes wall time. Hermes Lite now runs a batch **in parallel when every call in it is
read-only**:

```python
PARALLEL_SAFE_TOOLS = {"read_file", "search_files", "knowledge_search", "session_search",
                       "skill_view", "skills_list", "repo_map"}
```

- **Only reads.** If the batch contains `write_file` then `read_file`, the read must see the
  write, so the batch runs sequentially (`test_writes_stay_sequential`). A conservative allow-list
  is safer than guessing which writes commute.
- **Results go back in the model's order**, matched by `tool_call_id`, whatever order the threads
  finish in. Providers pair results to calls by id; humans reading the transcript expect order.
- **Context propagation.** Tracing keeps the current span in a `contextvars.ContextVar`, which
  new threads don't inherit. Each worker runs under `contextvars.copy_context().run(...)` so its
  `tool.*` span nests under the turn (the same fix as `delegate_task`, lesson 11).
- **Bounded**: at most `MAX_TOOL_WORKERS = 8` threads.

`test_read_only_tool_batches_run_in_parallel`: four 0.3 s reads finish in well under 1.2 s.
Production harnesses commonly do something similar. Find how Hermes decides in its turn-phase
modules (lesson 34 maps where they live) and compare its rules with this allow-list.

## 2. Budgets: cap every run

An agent in a loop with a bug can make 200 model calls overnight. `max_iterations` caps steps,
but steps vary hugely in cost. `RunBudget` caps what matters:

```python
agent = AIAgent(cfg, budget=RunBudget(max_tokens=200_000, max_tool_calls=60, max_seconds=600))
```

After each round of tools, the loop checks the budget. When it's exceeded, the agent doesn't just
stop: it asks the model for a status report (what's done, what remains) without tools, and records
`agent.stop_reason`. A useful partial answer beats a silent cutoff. In production, budgets come
from the tenant's plan, and a cost estimate (lesson 26) can turn tokens into dollars.

Exercise for later: a subagent's tokens should count against its parent's budget. Today each child
has its own `RunBudget`; pass a shared counter instead.

## 3. Make each step cheaper

Most agent scaling wins are context wins, because cost grows roughly quadratically with steps:

- **Prompt caching**: the frozen system prompt and append-only history (lessons 5, 13) make most
  input tokens cache hits. This is the biggest lever and why Hermes treats caching as sacred.
- **Compression** at ~80% of the window (lesson 10); **truncate big tool outputs** (read the
  head and tail of a log, not all 50,000 lines).
- **Subagents** for wide searches: the child burns tokens in its own small context and returns
  a summary (lesson 11). Several run in parallel.
- **Route** easy steps to a smaller model (lesson 26).
- **Skills** turn a learned 20-step procedure into a 5-step one (lesson 7). Self-improvement
  is also a cost optimisation.

## 4. Many agents at once: the serving side

`server.py` (lesson 24) already has the core pieces:

| problem | mechanism |
|---|---|
| too many runs at once | a semaphore → 429 when full (backpressure, lesson 37) |
| two messages to one session interleaving | a per-session lock → 409 |
| memory for idle sessions | an LRU cache of agents, rebuilt from the session DB on demand |
| process restarts | state lives in SQLite (sessions) and files (memory, skills), not in RAM |

To scale out to many servers:

- **Make servers stateless.** Any replica must be able to serve any session: keep sessions in a
  shared database (Postgres) and memory/skills in shared storage, not on local disk.
- **Per-session serialisation across replicas**: a per-process lock isn't enough. Use sticky
  routing (hash session id → replica) or a distributed lock with a lease and a fencing token
  (lesson 39).
- **Long runs go to a job queue** (lesson 39); the HTTP layer just streams progress events.
- **Sandboxed tool execution**: at scale, `terminal` runs in a container or microVM per session
  (Hermes has Docker/SSH/Modal backends), with CPU, memory and time limits. Sandboxes become the
  next capacity bottleneck: pool and reuse them.
- **Per-tenant limits and fair queuing** (lesson 38) in front of everything.

## 5. Observability at scale

With 10,000 runs a day you can't read transcripts. Track, per run: steps, tokens, cost, tool
errors, stop reason, latency; alert on regressions. Sample traces (keep 1% of successes and
all failures). Turn failures into eval cases (lesson 20), then into fixes.

## Interview questions

1. When is it safe to run an agent's tool calls in parallel? How would you decide automatically?
2. Your agent sometimes loops for 100+ steps. What controls do you add, and what should the user see?
3. Design the backend for 10,000 concurrent agent sessions with code execution.
4. Why is "stateless servers" harder for agents than for a typical web app?
5. List five ways to cut an agent's cost per task without switching models.

## Exercises

1. Make the budget shared with subagents (one counter object passed down by `spawn_child`).
2. Add a `max_cost_usd` to `RunBudget` using `internals/costs.py` pricing.
3. Let tools declare `read_only=True` in the registry instead of the hard-coded set, so MCP tools
   with a read-only annotation can join parallel batches.

Next: [Lesson 43: SLOs, load testing and finding the limit](43-slos-load-testing.md)

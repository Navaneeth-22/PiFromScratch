# Lesson 42: Scaling the agent itself

**Code:** [`agent.py`](../hermes_lite/agent.py) (`PARALLEL_SAFE_TOOLS`, `_run_tools`, `RunBudget`, `spawn_child`), [`server.py`](../hermes_lite/server.py) · **Tests:** `tests/test_scaling.py` (`test_read_only_*`, `test_writes_*`, `test_run_budget_*`)

Lessons 36-41 scaled the infrastructure *around* model calls: capacity, concurrency, rate limits, queues,
retrieval, GPUs. Agents have scaling problems of their own. One user request fans out into dozens of model
calls and tool calls. It runs for minutes, holds conversation state, and can loop. Its cost grows faster than
linearly with the number of steps. This lesson covers three things: making a single run faster (parallel tools),
making it bounded (budgets), and making it cheaper (context), followed by running many runs at once safely
(serving, statelessness, sandboxes, observability).

Every behaviour below was run against the test suite's fake LLM server, so the timings and stop messages are
real. Two of the runs show where Hermes Lite's limits are *softer* than they look, which is worth knowing
before you rely on them.

## What you'll learn

- When an agent's tool calls can safely run in parallel, how `_run_tools` does it, and what it gains, measured.
- Why results must keep the model's order, and why threads lose tracing context unless you pass it on.
- Run budgets: what they cap, the wrap-up call, and the two ways they overshoot.
- Why agent cost grows quadratically with steps, and the levers that bring it back to linear.
- Serving many agents: concurrency caps, per-session locks, LRU caches, and what changes across replicas.
- Sandboxes and observability at 10,000 runs a day.

## 1. Where an agent's time and money go

One turn of the loop from lesson 5 is: call the model, run the requested tools, append the results, repeat.
For a 15-step coding task:

```
wall time  = Σ model latency (15 calls × ~3 s)  +  Σ tool time (shell, file reads, searches)
cost       = Σ over calls of (input tokens × price_in  +  output tokens × price_out)
```

Each lever in this lesson goes after one of these terms. Parallel tools shrink the tool-time sum. Budgets cap
the number of terms. Context work shrinks the input tokens per call, which turns out to be the term that
dominates.

## 2. Parallel tool calls

Models often ask for several tools in one reply: "read these four files", "search for X and for Y". Running
them one after another wastes wall time. `_run_tools` runs a batch **in parallel when every call in it is
read-only**:

```python
PARALLEL_SAFE_TOOLS = frozenset(
    {"read_file", "search_files", "knowledge_search", "session_search", "skill_view", "skills_list", "repo_map"})
MAX_TOOL_WORKERS = 8

def _run_tools(self, tool_calls):
    calls = [(c["id"], c["function"]["name"], c["function"]["arguments"]) for c in tool_calls]
    parallel = self.parallel_tools and len(calls) > 1 and all(name in PARALLEL_SAFE_TOOLS for _, name, _ in calls)
    if parallel:
        with ThreadPoolExecutor(max_workers=min(MAX_TOOL_WORKERS, len(calls))) as pool:
            futures = [pool.submit(contextvars.copy_context().run, self._one_tool, name, args)
                       for _, name, args in calls]
            results = [f.result() for f in futures]
    else:
        results = [self._one_tool(name, args) for _, name, args in calls]
    for (call_id, _, _), result in zip(calls, results, strict=True):
        self._append({"role": "tool", "tool_call_id": call_id, "content": result})
```

Measured: four `read_file` calls, each slowed to 0.3 s:

```
parallel=True:  0.37s
parallel=False: 1.22s
```

That's 3.3× faster for this batch. Across a whole run, the gain is limited by how much of the wall time is
tools (Amdahl's law): if model calls are 80% of the time, perfect tool parallelism saves at most 20%. Agents
that read many files or run many searches gain the most.

Four details make it correct.

**Only when *every* call is a read.** Take a batch of `write_file x.txt` then `read_file x.txt`. The read has to
see the write, and run in parallel it might not. `test_writes_stay_sequential` checks that the read sees
`"one"`. Any writer in the batch makes the whole batch sequential, in the model's order. Couldn't some writes
safely run in parallel, like two writes to different files? Yes, but proving that two `terminal` commands
don't interact means knowing what arbitrary shell commands touch. A short allow-list of tools that obviously
only read is conservative, easy to review, and never wrong. When in doubt, sequential is the safe default.

**Results go back in the model's order.** `results = [f.result() for f in futures]` waits on the futures in
*submission* order, whatever order the threads finish in. The test checks that the `tool_call_id`s line up with
the calls. Providers match results to calls by id, so a different order usually still works, but transcripts
are easier for people to read, and `strict=True` in the `zip` makes a count mismatch an error instead of a
silent drop.

**Tracing context has to be handed to the threads.** The tracer (lesson 16) keeps the current span in a
`contextvars.ContextVar`. A new thread starts with an *empty* context, so without help each `tool.read_file`
span would start a new trace, disconnected from the turn. `contextvars.copy_context().run(...)` runs each
worker inside a copy of the caller's context, so the spans nest under `agent.turn`. `delegate_task` needed the
same fix (lesson 11). Anything stored in a `ContextVar` (request ids, tenant ids, trace context) has this
problem whenever work crosses into a thread.

**Bounded.** At most 8 workers. A model asking for 50 reads gets 8 at a time, not 50 threads. Tool calls that
hit an external API (a search provider, say) also count against that API's rate limits (lesson 38).

## 3. Budgets: cap every run

An agent stuck in a loop can make 200 model calls overnight. `max_iterations` caps *steps*, but steps differ
enormously in cost: one step with a 100k-token context costs more than 50 steps with small ones. `RunBudget`
caps what actually matters:

```python
@dataclass
class RunBudget:
    max_tokens: int | None = None       # prompt + completion tokens summed over every model call
    max_tool_calls: int | None = None
    max_seconds: float | None = None

    def exceeded(self, tokens, tool_calls, elapsed) -> str | None:
        if self.max_tokens is not None and tokens >= self.max_tokens:
            return f"token budget ({tokens:,} of {self.max_tokens:,} tokens used)"
        ...

agent = AIAgent(cfg, budget=RunBudget(max_tokens=200_000, max_tool_calls=60, max_seconds=600))
```

The loop checks it after each round of tools. When it trips, the agent doesn't just stop. `_wrap_up` appends
a user message and makes one more model call **with no tools**:

```
[You have used up this turn's token budget (360 of 250 tokens used). Stop using tools.
 Summarize what you did, what works, and what remains.]
```

The run that produced this used a fake model that reports 120 tokens per call and asks to read the same file
forever. The agent stopped after 3 calls and returned the model's status report:

```
notice:       ⏹  Stopped: token budget (360 of 250 tokens used)
final:        Status: I re-read a.txt three times; nothing else done.
stop_reason:  token budget (360 of 250 tokens used)
```

A useful partial answer ("here's what's done, here's what's left") beats a silent cutoff, and
`agent.stop_reason` lets the caller tell a completed run from a stopped one.

**The two ways it overshoots.** Look at "360 of 250". The budget is checked *after* each model call and tool
round, so the call that crosses the line still happens. The check can't know what a call costs until it
returns. A second run shows the other gap: one reply asking for 8 tool calls, with `max_tool_calls=3`:

```
notice:  ⏹  Stopped: tool-call budget (8 of 3 calls used)
```

All 8 ran, because the check comes after the whole batch. The wrap-up call isn't counted either. So treat these
as **soft limits**: the run stops at the first check past the line, overshooting by at most one model call, one
tool batch and the wrap-up. To make them hard:

- check `max_tool_calls` *before* dispatching, and run only as many calls from the batch as the budget allows
  (answer the rest with "budget exhausted" results so every call still has a result, lesson 5's invariant);
- set `max_tokens` on each model call to the budget remaining;
- leave headroom: set the budget a little below the real limit.

**Subagents share the parent's meter.** The first version of `spawn_child` built the child with no `budget=`
argument, so a child got the default `RunBudget()`, which is *unlimited*. `delegate_task` runs up to 3
children in parallel with up to 30 iterations each, so one parent step could start 90 model calls that no
budget counted: a "$2 per task" limit that a single delegation could blow through. Now usage is counted in a
`BudgetMeter`, and children get the parent's budget *and* its meter:

```python
class BudgetMeter:
    """Usage counted against a RunBudget. Shared by a parent and its subagents."""
    def __init__(self):
        self.tokens = self.tool_calls = 0
        self.started = time.monotonic()
        self._lock = threading.Lock()           # children run in parallel threads

    def add(self, tokens=0, tool_calls=0):
        with self._lock:
            self.tokens += tokens
            self.tool_calls += tool_calls

# in spawn_child:
AIAgent(..., budget=self.budget, shared_meter=self.meter)
```

A child stops itself when the shared meter crosses the line, and the parent sees the same totals at its next
check and stops with `token budget`. The lock matters: three children incrementing an int from three threads
is a lost-update race, the same bug as the rate limiter's (lesson 38). The meter is reset at the start of each
parent turn, but never by a child. `test_subagents_count_against_the_parent_budget` gives the parent a 250-token budget and a child
that would loop forever: the child stops after two tool rounds (360 tokens on the shared meter), and the parent
then stops with `token budget`.

In production, budgets come from the tenant's plan (lesson 38), and a price table (lesson 26,
`internals/costs.py`) turns tokens into dollars, so "max $2 per task" can be the limit users actually see.

## 4. Why agent cost is quadratic, and the levers that fix it

Each model call resends the whole conversation. Take a system prompt with tool definitions of 4,000 tokens, and
say each step adds 1,500 tokens (the assistant's reply plus a tool result). Call i sends `4,000 + 1,500 × i`
input tokens:

```
total input over n steps = n × 4,000 + 1,500 × n(n−1)/2

n = 10:    40,000 +    67,500 =   107,500 tokens
n = 30:   120,000 +   652,500 =   772,500 tokens     (3× the steps, 7× the tokens)
n = 60:   240,000 + 2,655,000 = 2,895,000 tokens     (6× the steps, 27× the tokens)
```

The growing history dominates fast. The levers, roughly in order of impact:

**Prompt caching.** The system prompt is frozen for the session and the history is append-only (lessons 5 and
13), so each call's input is the previous call's input plus a little more. Providers cache that prefix and
charge less for it. Suppose cached tokens cost 10% of normal input (discounts vary by provider, commonly
50-90%). In the 30-step run, only 4,000 + 29 × 1,500 = 47,500 tokens are ever new, and the other 725,000 are
cache reads:

<!-- figures: worked -->
```
without caching:  772,500 token-equivalents
with caching:      47,500 + 0.1 × 725,000 = 120,000     (6.4× cheaper)
```
<!-- /figures -->

This is why Hermes treats the frozen prompt as sacred. Editing the system prompt mid-session, or reordering old
messages, turns every later call into a cache miss.

**Compression** (lesson 10) at about 80% of the window, and **truncating big tool outputs**: read the head and
tail of a 50,000-line log, not all of it. Capping the context turns the quadratic sum back into a linear one.

**Subagents for wide searches** (lesson 11). The child spends tokens in its own small context and returns a
summary of a few hundred tokens. Without it, every page of search results stays in the parent's history and is
resent on every later call.

**Routing** easy steps to a smaller model (lesson 26).

**Skills** (lesson 7) turn a 20-step procedure the agent worked out once into a 5-step recipe. By the formula
above, that cuts input tokens by about 10×, not 4×. Self-improvement is also a cost optimisation.

## 5. Many agents at once: the serving side

`server.py` (lesson 24) runs agents behind HTTP, and its mechanisms are the ones every agent service needs:

| Problem | Mechanism in `server.py` | What happens at the limit |
|---|---|---|
| too many runs at once | `BoundedSemaphore(max_concurrent)`, acquired with `blocking=False` | 429 with `Retry-After: 5` (backpressure, lesson 37) |
| two messages to one session interleaving | a per-session `threading.Lock`, `acquire(blocking=False)` | 409 "already processing" |
| memory for idle sessions | an `OrderedDict` LRU of agents (`cache_size=64`) | evict the least recent; rebuild it later with `resume()` |
| process restarts | sessions in SQLite, memory and skills in files | nothing is lost; agents are rebuilt on demand |

Two details are worth noticing.

**The locks live outside the LRU.** If a session's agent is evicted while its turn is still running, the next
request rebuilds a *new* agent for the same session from the database. Two agents for one session would corrupt
its history, but the per-session lock is in a separate dict that is never evicted, so the second request gets
409 until the first turn ends. The flip side: that dict grows by one lock per session forever. At scale you'd
expire locks with the sessions, or use the shared mechanism below.

**Order of checks.** The session lock is taken first, then a global slot. If no slot is free, the session lock
is released before returning 429. Getting this backwards, or forgetting the release, makes a session 409
forever after one capacity rejection.

### Scaling out to many replicas

On one process, these mechanisms are enough. With N replicas behind a load balancer:

- **Make servers stateless.** Any replica must be able to serve any session. Move sessions to a shared
  database (Postgres), and memory and skills to shared storage. The `server.py` docstring makes the same point:
  state lives in the database, and the in-process agents are only a cache.
- **Serialise per session across replicas.** A `threading.Lock` only works inside one process. Options: sticky
  routing (hash the session id to a replica, so one session's requests always reach the same process; simple,
  but rebalancing when replicas change needs care), or a distributed lock with a lease and a fencing token
  (lesson 39's ideas, in Redis or Postgres advisory locks).
- **Long runs go to a job queue** (lesson 39). The HTTP layer enqueues the turn and streams progress events;
  workers run the agent. A deploy then doesn't kill a 10-minute run in progress.
- **Per-tenant limits and fair queuing** (lesson 38) go in front of everything, so one tenant's batch of runs
  can't take every slot.

Why is "stateless" harder for agents than for a typical web app? A web request reads state, writes state and
finishes in milliseconds. An agent turn holds a growing conversation in memory for minutes, has a cached
system prompt it must not change, may have background work in progress (the review fork from lesson 9), and
its tools may have changed the filesystem. All of that has to be either reconstructible from storage
(`resume()` + `repair_history()`) or pinned to one place for the duration of the turn.

## 6. Sandboxes: the next bottleneck

At scale, the `terminal` tool can't run commands on the API server's own machine. Each session gets an
isolated sandbox: a container, a gVisor sandbox or a Firecracker microVM, with limits on CPU, memory, disk,
network and time. Hermes has Docker, SSH and Modal backends for this. Sandboxes bring capacity problems of
their own:

- **Start-up time.** A cold container takes seconds, a microVM about a second or less. Keep a **warm pool** of
  started sandboxes and hand one out per session.
- **Density.** Each sandbox reserves memory. 10,000 concurrent sessions × 512 MB = 5 TB of RAM, if every
  session holds one. Sandboxes that sit idle while the model thinks are the main waste, so suspend or release
  them between turns and snapshot or restore their filesystem.
- **Isolation is part of security** (lesson 22): the sandbox is what makes a prompt-injected `rm -rf` hit a
  disposable filesystem instead of your server.

## 7. Observability at scale

At 10,000 runs a day, nobody reads transcripts. Per run, record: steps, tokens (input, cached, output), cost,
tool calls and tool errors, `stop_reason`, latency, and the model. Then:

- **Alert on regressions** in cost per run, stop-reason mix ("budget exceeded" rising means something loops),
  tool error rate and p95 latency.
- **Sample traces sensibly.** Keeping everything is expensive. Head-based sampling (decide at the start: keep
  1%) loses most failures. Tail-based sampling (decide at the end) keeps every failed or budget-stopped run and
  1% of successes, which is what you want for agents.
- **Close the loop**: failed runs become eval cases (lesson 20), eval cases drive fixes, and fixes are
  checked by the eval before shipping.

## Common mistakes

- **Parallelising every tool call.** A write and a read in the same batch can then run in either order.
  Parallelise only batches that provably only read.
- **Losing context in threads.** Tool spans show up as separate traces, and per-request context (tenant,
  request id) disappears in worker threads.
- **Treating soft budgets as hard limits.** The check runs after the call or batch that crosses the line. A
  reply with 8 tool calls runs all 8 against a budget of 3.
- **Budgets that don't cover subagents.** The child agents here have no budget at all, only an iteration cap.
- **Stopping without a summary.** The user gets nothing from a run that did 80% of the work.
- **Breaking the prompt cache.** Editing the system prompt mid-session (a timestamp, a re-rendered memory
  snapshot) makes every later call pay full price.
- **In-process locks with multiple replicas.** Two replicas can run turns on the same session at once.
- **Head-based trace sampling.** Exactly the runs you need to debug get thrown away.

## Key takeaways

- An agent's cost is dominated by input tokens, and they grow quadratically with steps. Caching, compression,
  subagents and skills are the levers.
- Parallel tool execution is safe only for read-only batches. Keep results in the model's order, hand
  `contextvars` to worker threads, and bound the pool. 4 reads took 0.37 s instead of 1.22 s.
- Cap every run on tokens, tool calls and time, and finish with a status report. Know that the checks are
  soft, and make subagents count against the parent's budget.
- Serving: a global cap gives 429, a per-session lock gives 409, an LRU of agents is rebuilt from the database.
  Across replicas, use shared storage, sticky routing or distributed locks, and a job queue for long runs.
- Sandboxes and trace sampling are the next bottlenecks after the model calls themselves.

## Interview questions

1. **When is it safe to run an agent's tool calls in parallel? How would you decide automatically?** When none
   of them has side effects that another call in the batch could observe. Read-only tools are always safe.
   Decide with an allow-list or a `read_only` annotation on each tool (MCP has one), and fall back to sequential
   for any batch containing a writer.
2. **Your agent sometimes loops for 100+ steps. What controls do you add, and what should the user see?**
   Budgets on tokens, tool calls, time and cost, shared with subagents, checked before dispatch where possible.
   Loop detection (the same tool call with the same arguments repeated). At the limit, a no-tools wrap-up call
   whose status report the user sees, plus a recorded stop reason and an alert if the rate rises.
3. **Design the backend for 10,000 concurrent agent sessions with code execution.** Stateless API replicas with
   per-tenant rate limits and fair queues; a job queue and workers for turns; sessions in Postgres; per-session
   serialisation by sticky routing or a lease lock; a warm pool of microVM sandboxes released between turns;
   prompt caching; budgets; tail-sampled tracing; dashboards on cost per run and stop reasons.
4. **Why is "stateless servers" harder for agents than for a typical web app?** Turns last minutes, the
   conversation is a growing in-memory state that must stay byte-identical for caching, tools change sandbox
   filesystems, and background work may still be running. All of it must be reconstructible from storage or
   pinned for the turn.
5. **List five ways to cut an agent's cost per task without switching models.** Prompt caching (a frozen
   prefix, append-only history), context compression and truncating tool outputs, subagents for wide searches,
   skills that shorten repeated procedures, and budgets that stop loops. Routing easy steps to a cheaper model
   is a sixth, if switching models for some steps is allowed.
6. **A run reports "token budget (360 of 250 tokens used)". Is the budget broken?** No, it's soft: checked
   after each call, so the call that crosses the line completes. Make it harder by passing the remaining budget
   as each call's `max_tokens` and checking before dispatching tools.

## Exercises

1. The shared meter lets one greedy child use the whole budget, starving its siblings. Give each child a slice
   (say, remaining / number of children) while still counting against the shared meter. When is a slice worse?
2. Make `max_tool_calls` hard: in `_run_tools`, run only as many calls as the budget allows and answer the rest
   with a "budget exhausted" tool result.
3. Add `max_cost_usd` to `RunBudget` using `internals/costs.py` pricing, counting cached input tokens at their
   discounted price.
4. Let tools declare `read_only=True` in the registry instead of the hard-coded set, so MCP tools with a
   read-only annotation can join parallel batches.
5. Add loop detection: if the same tool is called with identical arguments 3 times in a turn, inject a note
   telling the model, and stop after 5.
6. Using the formula in section 4, plot input tokens against steps with and without compression at a 20k-token
   cap. Where do the curves separate?

Next: [Lesson 43: SLOs, load testing and finding the limit](43-slos-load-testing.md)

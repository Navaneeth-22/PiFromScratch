# Lesson 11: Subagents

**Code:** [`tools/delegate_tool.py`](../hermes_lite/tools/delegate_tool.py) · `AIAgent.spawn_child` in [`agent.py`](../hermes_lite/agent.py) · **Test:** `tests/test_agent.py::test_delegate_task_runs_subagents_with_fresh_context`

Lesson 10 shrinks a context that has grown too big. Subagents stop it growing in the first place.
A subagent is just another `AIAgent` with an **empty context**: the parent hands it a goal, it
works with its own tools, and only its final report comes back. This lesson builds delegation,
explains when it helps and when it hurts, and covers the guard rails every multi-agent setup
needs.

## What you'll learn

- What a subagent is, mechanically: one tool call that runs a whole agent.
- Why context hygiene, not speed, is the main reason to delegate.
- How tasks run in parallel with threads, and what that requires from shared state.
- The guard rails: no recursion, lower limits, observable child sessions.
- How to write a task brief a subagent can succeed with.
- When delegation is the wrong tool.

## 1. One tool call, a whole agent

From the parent model's point of view, delegation is an ordinary tool:

```json
{"name": "delegate_task", "arguments": {
  "tasks": [
    {"goal": "Find where auth tokens are validated", "context": "Python repo; start in ./src"},
    {"goal": "List the API endpoints in ./src/api that have no tests in ./tests"}
  ],
  "toolsets": ["file", "terminal"]
}}
```

Inside the tool, each task becomes a fresh agent:

```python
def run(task):
    child = factory(toolsets=toolsets)                      # ctx.agent_factory = parent.spawn_child
    prompt = f"{CHILD_INSTRUCTIONS}\n\nTask: {goal}"
    if task.get("context"):
        prompt += f"\n\nContext:\n{task['context']}"
    report = child.run_conversation(prompt)                 # the child's whole agent loop
    return {"goal": goal, "status": "completed", "report": report, "session_id": child.session_id}
```

and the result the parent sees is just the reports:

```json
{"results": [
  {"goal": "Find where auth tokens are validated", "status": "completed",
   "report": "Tokens are validated in src/auth/middleware.py:41 (verify_jwt) ...",
   "session_id": "20261203-101500-9c1e2a"},
  {"goal": "List the API endpoints ...", "status": "completed", "report": "...", "session_id": "..."}]}
```

The child's instructions tell it what kind of answer to give:

> You are a subagent working on one task for a parent agent. Work independently with your tools.
> When finished, reply with a concise report: what you did, what you found, and the exact file
> paths or commands that matter. **The parent sees ONLY this final report.**

`spawn_child` builds the child with its own empty message list but *shares* the parent's
infrastructure: the same LLM client (connection pool, retries, fallbacks), permission policy,
memory, skills, session database and working directory.

## 2. Why delegate: context hygiene

Suppose the task is "find where auth tokens are validated". Doing it in the main agent might take
12 tool rounds: search for "token", read four candidate files (2,000 lines each), follow two
imports, read a test. That's easily 40,000 tokens of file contents, now sitting in the main
context, re-sent on every future request of the session, pushing it toward compression, and
distracting the model from the actual task (lesson 2).

Delegated, the same exploration happens in the child's context, which is thrown away. The
parent's context grows by one report of a few hundred tokens:

```
without delegation:  parent context +40,000 tokens (search results, 4 files, tests)
with delegation:     parent context    +300 tokens (the report)
                     child context  +40,000 tokens, discarded after the report
```

This is the main reason to delegate, more than speed. The same principle drives multi-agent
designs in production coding agents: an orchestrator keeps the plan and the decisions; workers do
the bulky reading and return conclusions.

The cost is that the parent sees conclusions, not evidence. If the report says "validated in
`middleware.py:41`", the parent has to trust it or read that one location itself. A good report
includes the exact paths and line numbers so verification is cheap.

## 3. Parallelism

```python
MAX_PARALLEL = 3
tasks = tasks[:MAX_PARALLEL]
with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
    futures = [pool.submit(contextvars.copy_context().run, run, task) for task in tasks]
    results = [f.result() for f in futures]
```

Independent tasks run at the same time in threads. Threads (rather than processes or asyncio) are
the simple choice here because the work is I/O-bound: almost all the time is spent waiting for the
model's HTTP responses, and Python releases the GIL while waiting on the network. Three tasks that
take 40 seconds each finish in about 40 seconds, not 120.

Running agents in parallel only works if everything they share is thread-safe:

| Shared resource | Why it's safe |
|---|---|
| the `openai` client | thread-safe; its HTTP connection pool handles concurrent requests |
| `MemoryStore`, `SkillStore` | a lock around each read-modify-write (lessons 6, 7) |
| `SessionDB` | WAL mode plus a lock on writes (lesson 8) |
| the working directory | **not** protected: two children editing the same file will conflict |

That last row is why parallel delegation suits *reading and research* best. Two subagents writing
to the same files at once is a race condition no lock in this code prevents. Lesson 42 discusses
how real systems isolate parallel writers (separate worktrees or sandboxes).

`contextvars.copy_context().run` carries the tracing context into each thread (contextvars don't
cross threads on their own), so each child's spans nest under the parent's `delegate_task` call
in the trace (lesson 16). The cap of 3 limits the burst of concurrent requests against rate
limits (lessons 15 and 38).

Failures are isolated: an exception inside one child becomes
`{"status": "failed", "error": "..."}` for that task, and the others still report.

## 4. Guard rails

```python
def spawn_child(self, toolsets=None, callbacks=None):
    child_toolsets = [t for t in (toolsets or ["terminal", "file"]) if t != "delegation"]   # no recursion
    return AIAgent(
        replace(self.cfg, max_iterations=min(self.cfg.max_iterations, 30)),
        ..., policy=self.policy,
        callbacks=callbacks or AgentCallbacks(approve=self.callbacks.approve),
        session_source="subagent", parent_session_id=self.session_id,
        enable_review=False, stream=False,
    )
```

- **No recursion.** The `delegation` toolset is always removed, so a child can't spawn
  grandchildren. Without this, a model that delegates "explore the repo" might have each child
  delegate again, and the tree grows exponentially, along with your bill. The test asserts that no
  child request includes `delegate_task` among its tools.
- **Default toolsets `terminal` and `file`.** The parent can pass others, but children don't get
  memory or skills tools unless asked: research workers shouldn't be editing the user profile.
- **Lower iteration cap** (30 instead of 50): a stuck child wastes less before it wraps up and
  reports (lesson 5's `_wrap_up`).
- **No background review**: the child's work is reviewed as part of the parent's conversation, if
  at all.
- **The same permission policy and approval callback.** Delegating doesn't escalate privileges: a
  dangerous command from a child still asks the user (lesson 22).
- **Observable.** Child sessions are stored with `source='subagent'` and `parent_id` pointing at
  the parent session (lesson 8). When a report looks wrong, you can read exactly what that child
  did, tool call by tool call. The test checks two subagent sessions were stored.

## 5. Writing a good task brief

The tool description says *"Give each task a clear goal and all the context it needs: subagents
can't see this conversation."* This is the most common failure in multi-agent systems: the parent
knows what it means, the child doesn't.

| Weak brief | Strong brief |
|---|---|
| "Check the tests" | "Run `uv run pytest tests/test_auth.py -q` and report each failing test with its assertion error. Don't modify any files." |
| "Find the config" | "Find where the database URL is read from the environment (search for `DATABASE_URL` and `os.environ`). Report file:line and the default value." |
| "Look into the bug we discussed" | (impossible: the child never saw the discussion) |

A good brief states the goal, the constraints (read-only? which directory?), the relevant facts
from the conversation, and what the report should contain. The `context` field exists for exactly
this.

## 6. When not to delegate

- **Small tasks.** Spawning an agent costs at least one extra round trip plus the child's own
  system prompt (with no cache benefit from the parent). Reading one known file is cheaper inline.
- **Tightly coupled work.** If step 2 depends on the details of step 1, a child that returns only
  a summary loses the details the parent needs. Delegate the leaves of the task tree, not the
  trunk.
- **Tasks needing the conversation's nuance.** Anything that depends on preferences or decisions
  expressed earlier is hard to brief completely.
- **Concurrent writes to the same files**, as discussed above.

## Key takeaways

- A subagent is a fresh `AIAgent` started by a tool call; only its report returns to the parent.
- The main payoff is context hygiene: bulky exploration stays out of the parent's context.
- Parallel children are I/O-bound threads sharing thread-safe stores, but not safe file edits.
- Remove delegation from children, lower their limits, keep the same permissions, and store their
  sessions for inspection.
- The brief is everything: the child knows only what the parent writes down.

## Exercises

1. Let the parent pick a model per task (a cheap model for searching, a strong one for writing).
   Add a `model` field to each task and pass it to `spawn_child`.
2. Give the parent the same exploration task twice: once with delegation disabled (`--toolsets`
   without `delegation`) and once enabled. Compare the parent's final `prompt_tokens`.
3. Add a per-subagent timeout and return a partial report when it fires (hint: `RunBudget` from
   lesson 42 has `max_seconds`).
4. Ask the parent to delegate two tasks that edit the same file. What happens? How would you
   detect or prevent the conflict?
5. Read a stored subagent session from the database and compare the child's tool calls with its
   report. Did the report leave out anything the parent would have needed?

Next: [Lesson 12: Where to go next](12-next-steps.md)

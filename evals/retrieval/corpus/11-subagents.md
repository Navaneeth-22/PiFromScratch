# Lesson 11: Subagents

**Code:** [`tools/delegate_tool.py`](../hermes_lite/tools/delegate_tool.py) · `AIAgent.spawn_child` in [`agent.py`](../hermes_lite/agent.py) · **Test:** `tests/test_agent.py::test_delegate_task_runs_subagents_with_fresh_context`

A subagent is just another `AIAgent` with an **empty context**. The parent hands it a goal, it
works with its own tools, and only its final report comes back.

```json
{"tasks": [{"goal": "Find where auth tokens are validated", "context": "repo at ./src"},
           {"goal": "List the API endpoints that lack tests"}]}
```

## Why

- **Context hygiene.** The child may read 20 files and run 30 commands, but the parent's context
  only grows by one short report. This is the main reason, more than speed.
- **Parallelism.** Up to 3 tasks run at once in a `ThreadPoolExecutor`. The OpenAI client is
  thread-safe, and the SQLite and file stores are locked.

## Guard rails

- **No recursion.** `spawn_child` removes the `delegation` toolset, so subagents can't delegate.
- **Fewer iterations** (max 30) and no background review.
- **Subagents can't see the parent conversation.** The tool description says so, which pushes
  the parent to write complete task briefs. A vague brief is the #1 cause of bad subagent output.
- **Observable.** Child sessions are stored with `source='subagent'` and `parent_id`, so you can
  read exactly what a subagent did.

## Exercises

1. Let the parent pick a model per task (a cheap model for searching, a strong one for writing).
2. Run *all* tool calls from one assistant message in parallel when they're read-only
   (`read_file`, `search_files`). Which tools are unsafe to parallelise, and why?
3. Add a per-subagent timeout and return a partial report when it fires.

Next: [Lesson 12: Where to go next](12-next-steps.md)

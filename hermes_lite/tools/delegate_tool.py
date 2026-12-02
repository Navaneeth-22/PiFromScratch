"""delegate_task (lesson 11): subagents.

A subagent is just another AIAgent with an empty context. The parent hands it
a goal, it works with its own tools, and only its final report comes back.
Two payoffs:

* **Context hygiene**: the child might read 20 files and run 30 commands, but
  the parent's context only grows by one short report.
* **Parallelism**: independent tasks run at the same time, in threads.

Subagents can't delegate further (no runaway recursion), and their sessions
are stored with source='subagent' so you can inspect them afterwards.
"""

from __future__ import annotations

import contextvars
from concurrent.futures import ThreadPoolExecutor

from hermes_lite.tools.registry import ToolContext, registry

MAX_PARALLEL = 3

CHILD_INSTRUCTIONS = (
    "You are a subagent working on one task for a parent agent. Work independently with your tools. "
    "When finished, reply with a concise report: what you did, what you found, and the exact file "
    "paths or commands that matter. The parent sees ONLY this final report."
)


@registry.tool(
    "delegate_task",
    "delegation",
    "Hand self-contained tasks to subagents that have their own fresh context and tools. Use it for "
    "research, exploring a codebase, or independent pieces of work, so their tool output doesn't "
    "clutter your context. Give each task a clear goal and all the context it needs: subagents "
    f"can't see this conversation. Up to {MAX_PARALLEL} tasks run in parallel.",
    {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "description": "Tasks to run in parallel",
                "items": {
                    "type": "object",
                    "properties": {
                        "goal": {"type": "string", "description": "What the subagent must accomplish"},
                        "context": {"type": "string", "description": "Background, file paths, constraints"},
                    },
                    "required": ["goal"],
                },
            },
            "toolsets": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Toolsets for the subagents (default: terminal, file)",
            },
        },
        "required": ["tasks"],
    },
)
def delegate_task(tasks: list[dict], ctx: ToolContext, toolsets: list[str] | None = None) -> dict:
    factory = ctx.agent_factory
    if factory is None:
        return {"error": "Delegation is not available here."}
    if not tasks:
        return {"error": "Give at least one task."}
    tasks = tasks[:MAX_PARALLEL]

    def run(task: dict) -> dict:
        goal = str(task.get("goal", "")).strip()
        child = factory(toolsets=toolsets)
        prompt = f"{CHILD_INSTRUCTIONS}\n\nTask: {goal}"
        if task.get("context"):
            prompt += f"\n\nContext:\n{task['context']}"
        try:
            report = child.run_conversation(prompt)
            return {"goal": goal, "status": "completed", "report": report, "session_id": child.session_id}
        except Exception as exc:  # noqa: BLE001
            return {"goal": goal, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    # Tracing context lives in contextvars, which new threads don't inherit. Copy it per task
    # so each subagent's spans nest under this tool call in the trace (lesson 16).
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = [pool.submit(contextvars.copy_context().run, run, task) for task in tasks]
        results = [f.result() for f in futures]
    return {"results": results}

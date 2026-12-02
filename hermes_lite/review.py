"""The learning loop (lesson 9).

Memory and skills are only useful if they actually get written. Models busy
with a task rarely stop to take notes, so Hermes adds a step after the turn: a
**background review**. A forked copy of the agent re-reads the conversation
with one job: save anything worth keeping.

    user turn -> agent works -> answer shown -> (background) review fork
                                                  - user preferences/corrections -> memory(target='user')
                                                  - environment/project facts    -> memory(target='memory')
                                                  - a reusable multi-step task   -> skill_manage(create)
                                                  - a skill that was wrong       -> skill_manage(patch)

Details that make it work well:
  * It runs in a background thread, so the user never waits for it.
  * It triggers when it's likely to pay off: after a turn with many tool
    calls (a "complex task" that may deserve a skill), and every few turns
    (to catch preferences).
  * The fork reuses the parent's exact system prompt, tool definitions and
    messages, so the provider's prompt cache makes the re-read cheap. Only
    memory/skill tools are *allowed* at runtime; anything else is refused.
"""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_lite.agent import AIAgent

REVIEW_TOOLS = ["memory", "skill_manage", "skill_view", "skills_list"]
COMPLEX_TURN_TOOL_CALLS = 5  # a turn with at least this many tool calls is reviewed for skills
REVIEW_EVERY_N_TURNS = 4  # and every N turns, for memory

REVIEW_PROMPT = """[BACKGROUND REVIEW - the user does not see this message or your reply]
Look back over the conversation above and decide what is worth keeping for future sessions.

1. Memory. Save with the `memory` tool, only if not already in memory:
   - target='user': the user's preferences, corrections, working style, facts about them.
   - target='memory': durable environment facts, project conventions, tool quirks, lessons learned.
2. Skills. If the conversation completed a non-trivial, multi-step task that is likely to come up
   again (especially one that took trial and error), save the working procedure with
   `skill_manage` action='create' (sections: When to Use, Procedure, Pitfalls, Verification).
   If an existing skill was used and turned out wrong or incomplete, patch it.

Be selective: one-off details, secrets, and things easy to rediscover don't belong in memory.
Saving nothing is often the right call. Finish with ONE line: what you saved, or "Nothing to save." """


def should_review(turn_number: int, tool_calls_this_turn: int) -> bool:
    return tool_calls_this_turn >= COMPLEX_TURN_TOOL_CALLS or (turn_number > 0 and turn_number % REVIEW_EVERY_N_TURNS == 0)


def run_review(parent: AIAgent) -> list[str]:
    """Run the review fork synchronously. Returns one notice per successful write."""
    from hermes_lite.agent import AgentCallbacks, AIAgent

    notices: list[str] = []

    def on_tool_end(name: str, args: str, result: str) -> None:
        try:
            ok = json.loads(result).get("success")
            parsed_args = json.loads(args or "{}")
        except (json.JSONDecodeError, AttributeError):
            return
        if not ok:
            return
        if name == "memory":
            target = parsed_args.get("target")
            notices.append(f"💾 {'User profile' if target == 'user' else 'Memory'} updated ({parsed_args.get('action')})")
        elif name == "skill_manage":
            notices.append(f"💾 Skill '{parsed_args.get('name')}': {parsed_args.get('action')}")

    fork = AIAgent(
        replace(parent.cfg, max_iterations=min(parent.cfg.max_iterations, 8)),  # a copy: don't touch the parent's config
        client=parent.client,
        llm=parent.llm,
        policy=parent.policy,
        toolsets=parent.toolsets,  # same tool *definitions* as the parent -> same cached prefix
        allowed_tools=REVIEW_TOOLS,  # ...but only these may actually run
        memory=parent.memory,
        skills=parent.skills,
        sessions=None,  # the review isn't a conversation worth storing
        knowledge=parent.ctx.knowledge,  # keep the same tool list as the parent
        callbacks=AgentCallbacks(on_tool_end=on_tool_end),
        cwd=parent.ctx.cwd,
        system_prompt=parent.system_prompt,
        enable_review=False,  # no reviews of reviews
        stream=False,
    )
    fork.messages = [dict(m) for m in parent.messages]  # snapshot; parent keeps going independently
    from hermes_lite.tracing import get_tracer

    with get_tracer().span("agent.review", parent_session_id=parent.session_id) as span:
        fork.run_conversation(REVIEW_PROMPT)
        span.set(writes=len(notices))
    return notices


def review_in_background(parent: AIAgent) -> threading.Thread:
    def work() -> None:
        try:
            for notice in run_review(parent):
                parent.callbacks.on_notice(notice)
        except Exception as exc:  # noqa: BLE001 - a failed review must never break the chat
            parent.callbacks.on_notice(f"(background review failed: {exc})")

    thread = threading.Thread(target=work, name="hermes-review", daemon=True)
    thread.start()
    return thread

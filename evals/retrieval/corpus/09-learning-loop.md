# Lesson 9: The learning loop

**Code:** [`review.py`](../hermes_lite/review.py) · **Test:** `tests/test_agent.py::test_learning_loop_review_saves_memory_and_skill`

Memory and skills only help if they get written, and a model busy with a task rarely stops to
take notes. Hermes's answer, and the feature it's best known for, is a **closed learning loop**:
after the answer is shown, a background fork of the agent reviews the conversation and saves
what's worth keeping.

```
user ─► agent works ─► answer shown ─► (background) review fork
                                         ├─ preference / correction  → memory(target="user")
                                         ├─ environment fact         → memory(target="memory")
                                         ├─ reusable multi-step task → skill_manage(create)
                                         └─ skill that was wrong     → skill_manage(patch)
```

## When it runs

`should_review()` triggers after a turn with **≥5 tool calls** (a complex task that may deserve
a skill) and **every 4 turns** (to catch preferences in normal chat). Reviews cost tokens, so
don't run them after every "thanks!".

## How the fork is built

```python
fork = AIAgent(
    cfg, client=parent.client,
    toolsets=parent.toolsets,          # same tool DEFINITIONS as the parent...
    allowed_tools=REVIEW_TOOLS,        # ...but only memory/skill tools may RUN
    system_prompt=parent.system_prompt,
    sessions=None, enable_review=False,
)
fork.messages = copy(parent.messages)
fork.run_conversation(REVIEW_PROMPT)
```

Two ideas worth stealing for any agent:

1. **Cache-friendly forking.** The fork sends the *same* system prompt, tool schemas and message
   prefix as the parent's last request, so the provider's prompt cache covers almost all of it,
   and the review costs a fraction of a fresh request. (Change the tool list and you'd lose that.)
2. **Runtime allow-list instead of a different schema.** The fork *sees* `terminal` but can't run
   it: `dispatch(..., allowed=REVIEW_TOOLS)` refuses. The test checks a sneaky `terminal` call is
   refused.

It runs in a **daemon thread**, so the user never waits. Successful writes surface as notices
(`💾 Skill 'deploy-app': create`). Thread safety comes from locks in the memory and skill stores.

## The prompt

`REVIEW_PROMPT` asks for selectivity: "saving nothing is often the right call". Without that
line, models save trivia, memory fills with noise, and you get the junk drawer from lesson 6.

## Exercises

1. Add a `/refine` command that runs a review immediately, in the foreground.
2. Route the review to a cheaper model (`HERMES_REVIEW_MODEL`). What do you lose? (Hint: the
   prompt cache is per model.)
3. Add `write_approval`: stage review writes in a pending file and approve them with
   `/memory approve`, so the agent never learns a wrong assumption about you unchecked.

Next: [Lesson 10: Context compression](10-compression.md)

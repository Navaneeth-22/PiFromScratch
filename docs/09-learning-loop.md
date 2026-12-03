# Lesson 9: The learning loop

**Code:** [`review.py`](../hermes_lite/review.py) · **Test:** `tests/test_agent.py::test_learning_loop_review_saves_memory_and_skill`

Memory (lesson 6) and skills (lesson 7) only help if they get written. A model in the middle of
a task is focused on the task; it rarely stops to note "the user prefers tabs" or "that deploy
needed three tries, I should save the working version". Hermes's answer, and the feature it's
best known for, is a **closed learning loop**: after the answer is shown, a background fork of
the agent reviews the conversation and saves what's worth keeping.

## What you'll learn

- Why asking the main agent to "remember things" isn't enough.
- When the review runs, and why it doesn't run after every turn.
- How the fork is built so that prompt caching makes it cheap.
- How a runtime allow-list restricts the fork without changing what it sees.
- How it runs in the background safely, and what can go wrong.
- How to write a review prompt that saves signal, not noise.

## 1. Why a separate review step

You could rely on the main agent alone: its system prompt says "save proactively", and it has the
memory and skill tools. In practice that's unreliable for three reasons:

- **Competing goals.** Mid-task, the model's attention is on the bug. Note-taking is a secondary
  goal, and secondary goals get dropped.
- **Hindsight.** Whether a procedure is worth saving as a skill is only clear *after* it worked.
  During the task, the model doesn't yet know which of its three attempts was the right one.
- **Latency.** Saving costs extra tool rounds while the user waits.

A review after the turn fixes all three: it has one job, it sees the whole finished exchange,
and it runs while the user reads the answer.

```
user ─► agent works ─► answer shown ─► (background) review fork
                                         ├─ preference / correction  → memory(target="user")
                                         ├─ environment fact         → memory(target="memory")
                                         ├─ reusable multi-step task → skill_manage(create)
                                         └─ skill that was wrong     → skill_manage(patch)
```

That's the loop: **act → reflect → store → (next session) load and act better.** The "closed" in
closed learning loop means the output of reflection feeds directly into future behaviour through
the system prompt (memory snapshot, skills index), with no human in between. That's also what
makes it powerful and what makes its quality controls important.

## 2. When it runs

```python
COMPLEX_TURN_TOOL_CALLS = 5   # a turn with at least this many tool calls is reviewed for skills
REVIEW_EVERY_N_TURNS = 4      # and every N turns, for memory

def should_review(turn_number, tool_calls_this_turn):
    return tool_calls_this_turn >= COMPLEX_TURN_TOOL_CALLS or (
        turn_number > 0 and turn_number % REVIEW_EVERY_N_TURNS == 0)
```

Two triggers, tuned to two kinds of learning:

- **After a complex turn (5+ tool calls).** Many tool calls means a multi-step task, possibly
  with trial and error: exactly what a skill should capture.
- **Every 4 turns.** Preferences and facts come up in ordinary chat ("call me Sam", "we use
  Postgres here"), often in turns with no tool calls at all.

Why not review every turn? Each review is a model call over the whole conversation, with up to 8
tool rounds of its own. On a free tier, that's requests you'd rather spend on work; on a paid API,
it's money. Most turns ("thanks!", "now rename it") contain nothing worth saving. The thresholds
are heuristics: cheap to compute and right often enough. Exercise 4 asks you to measure them.

`_after_turn` in `agent.py` also skips the review when it's disabled (`enable_review=False`, used
by subagents and by the review fork itself, so there are never reviews of reviews) or when there's
nothing to write to (no memory and no skills store).

## 3. How the fork is built

```python
fork = AIAgent(
    replace(parent.cfg, max_iterations=min(parent.cfg.max_iterations, 8)),
    client=parent.client, llm=parent.llm, policy=parent.policy,
    toolsets=parent.toolsets,            # same tool DEFINITIONS as the parent...
    allowed_tools=REVIEW_TOOLS,          # ...but only memory/skill tools may RUN
    memory=parent.memory, skills=parent.skills,
    sessions=None,                       # the review isn't a conversation worth storing
    knowledge=parent.ctx.knowledge,      # keeps the tool list identical to the parent's
    system_prompt=parent.system_prompt,  # identical system prompt
    enable_review=False, stream=False,
    callbacks=AgentCallbacks(on_tool_end=on_tool_end),
)
fork.messages = [dict(m) for m in parent.messages]   # snapshot of the conversation
fork.run_conversation(REVIEW_PROMPT)
```

A "fork" is just another `AIAgent`, constructed to look as much like the parent as possible, with
a copy of its messages and one extra user message: the review prompt. Every argument is a
deliberate choice. Two of them are ideas worth stealing for any agent.

### Idea 1: cache-friendly forking

The fork's first request is:

```
[same system prompt] [same tool schemas] [same messages as the parent's last request] + [review prompt]
└──────────────────────────── identical prefix: prompt-cache hit ───────────────────┘   └── new ──┘
```

Because the system prompt, tool definitions and messages are byte-identical to what the parent
just sent, the provider's prompt cache (lesson 2) covers nearly the whole request. The review
re-reads a 30,000-token conversation for roughly the cost of processing the few hundred new
tokens. This is why the fork passes `knowledge=parent.ctx.knowledge` even though the review never
searches documents: without it, the fork would drop the `knowledge_search` tool (lesson 5), its
tool list would differ, and the cache would miss.

It also explains exercise 2's hint: routing the review to a cheaper *model* sounds like a saving,
but caches are per model, so the cheaper model pays full price for the whole prefix.

### Idea 2: a runtime allow-list instead of a different schema

The obvious way to restrict the fork is to give it only the memory and skill tools. But that
changes the tool schemas, which breaks idea 1. Instead the fork *sees* every tool the parent has,
including `terminal` and `write_file`, but `allowed_tools=REVIEW_TOOLS` means `dispatch` refuses
anything else:

```python
REVIEW_TOOLS = ["memory", "skill_manage", "skill_view", "skills_list"]
# in dispatch:
if entry is None or (allowed is not None and name not in allowed):
    return _error(f"Unknown tool {name!r}. Available tools: {available}")
```

If the fork decides to "just run the tests again" with `terminal`, it gets an error listing the
four tools it may use. The test suite scripts exactly this: a sneaky `terminal` call from the
review is refused and nothing runs. The general principle: **enforce permissions at execution
time, in your code, not by hoping the model won't ask.** Lesson 22 builds on it.

### The other choices

- **`max_iterations` capped at 8**, using `dataclasses.replace` so the parent's config object
  isn't mutated (both agents share it, and changing it would cap the parent too).
- **`sessions=None`**: the review's internal deliberation isn't a conversation you'd want to
  search later.
- **`stream=False`**: nobody is watching, so streaming only adds overhead.
- **A snapshot of messages** (`[dict(m) for m in parent.messages]`): the parent keeps chatting
  while the review runs; they must not share a list.

## 4. Running in the background

```python
def review_in_background(parent):
    def work():
        try:
            for notice in run_review(parent):
                parent.callbacks.on_notice(notice)
        except Exception as exc:          # a failed review must never break the chat
            parent.callbacks.on_notice(f"(background review failed: {exc})")
    thread = threading.Thread(target=work, name="hermes-review", daemon=True)
    thread.start()
    return thread
```

- **A thread**, so the user can type their next message immediately.
- **`daemon=True`**, so quitting the CLI doesn't wait for a review to finish. The trade-off: a
  review in flight when you quit is lost. That's acceptable for best-effort learning.
- **Every exception is caught.** A rate limit or a provider outage during the review shows a dim
  notice and nothing else. Background work should never be able to crash foreground work.
- **Writes are thread-safe** thanks to the locks in `MemoryStore`, `SkillStore` and `SessionDB`
  (lessons 6-8), since the main agent may be writing at the same moment.

Successful writes surface as notices: `on_tool_end` inspects each memory or skill call that
returned `"success": true` and produces lines like `💾 User profile updated (add)` or
`💾 Skill 'deploy-app': create`. Visibility matters: the user should know what the agent learned
about them, and can correct it with `/memory` or by editing the files.

For tests and for a foreground `/refine` command, `run_review` can also be called synchronously
(`background_review=False`).

## 5. The review prompt

```
[BACKGROUND REVIEW - the user does not see this message or your reply]
Look back over the conversation above and decide what is worth keeping for future sessions.
1. Memory. ... only if not already in memory ...
2. Skills. If the conversation completed a non-trivial, multi-step task that is likely to come up
   again (especially one that took trial and error), save the working procedure ...
   If an existing skill was used and turned out wrong or incomplete, patch it.
Be selective: one-off details, secrets, and things easy to rediscover don't belong in memory.
Saving nothing is often the right call. Finish with ONE line: what you saved, or "Nothing to save."
```

What each part is for:

- **The header** stops the model from addressing the user ("Great question! I've saved...").
- **"only if not already in memory"**: the fork sees the memory snapshot in its system prompt, so
  it can avoid duplicates.
- **"working procedure"** and **"especially trial and error"**: the skill should be the version
  that worked, not a transcript of the failures.
- **"Saving nothing is often the right call."** Without this line, models treat the review as a
  task to complete and always save *something*: trivia fills memory and you get the junk drawer
  from lesson 6. Selectivity has to be explicitly permitted.
- **The one-line ending** keeps the final answer cheap and easy to log.

## 6. Risks of a self-modifying agent

A closed loop amplifies mistakes as well as lessons:

- **Wrong assumptions stick.** If the review infers "the user prefers JavaScript" from one remark,
  every future session starts with that belief. Exercise 3 adds an approval step.
- **Poisoning becomes persistent.** If the conversation contained a prompt injection (from a web
  page or file, lesson 22), the review might save it. The memory scanner (lesson 6) and the
  `writing-skills` guidance (lesson 7) are partial defences.
- **Drift.** Patches accumulate; a skill edited ten times may no longer match reality. Skills
  should be reviewed by a human occasionally, like any documentation.

The test that covers the loop (`test_learning_loop_review_saves_memory_and_skill`) scripts a
review that saves a memory entry and creates a skill, and checks both files exist afterwards: the
loop is a deterministic piece of code around a non-deterministic judgment, and only the code part
can be unit-tested. Whether the judgments are *good* is an eval question (lesson 20).

## Key takeaways

- A separate review after the turn learns more reliably than asking the working agent to take
  notes.
- Trigger reviews where they pay off: complex turns (skills) and periodic turns (preferences).
- Fork with an identical prefix so the prompt cache makes the review cheap.
- Restrict the fork with a runtime allow-list, not a different tool schema.
- Run it in a daemon thread that can never crash the conversation; surface what it saved.
- Explicitly permit "save nothing", or the loop fills memory with noise.

## Exercises

1. Add a `/refine` command that runs a review immediately, in the foreground, and prints what it
   saved.
2. Route the review to a cheaper model (`HERMES_REVIEW_MODEL`). What do you lose? (Hint: the prompt
   cache is per model.) Estimate the break-even conversation length.
3. Add `write_approval`: stage review writes in a pending file and approve them with
   `/memory approve`, so the agent never learns a wrong assumption about you unchecked.
4. Log every review's outcome for a week of use (saved something vs "Nothing to save", and after
   which trigger). Are the thresholds right?
5. Remove "Saving nothing is often the right call." from the prompt and run ten reviews over the
   same conversations. Compare what gets saved.

Next: [Lesson 10: Context compression](10-compression.md)

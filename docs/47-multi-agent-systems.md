# Lesson 47: Multi-agent systems

**Code:** [`multiagent.py`](../hermes_lite/multiagent.py) · **Tests:** `tests/test_multiagent.py` · **Run:** `uv run python -m hermes_lite.multiagent`

Lesson 11 built one multi-agent pattern: a parent agent that hands self-contained tasks to child agents with
empty contexts. Production systems and agent frameworks use several more. Specialist agents pass a
conversation between them. A supervisor calls other agents as if they were tools. A writer and a critic go back
and forth. Agents coordinate through shared state. "Design a multi-agent system for X" is now a standard
interview question, and the strongest answers explain both how to build one and when *not* to.

This lesson builds each pattern in `multiagent.py`, about 300 lines that run on any model with a `complete()`
method, including a real OpenAI-compatible endpoint (`test_team_runs_on_a_real_openai_compatible_endpoint`).
Then it measures what multi-agent designs cost: extra model calls and tokens, facts lost at each handoff, and
errors compounding through a pipeline. Those costs are why the honest default is a single agent, with more
agents added only for a reason you can name.

## What you'll learn

- The multi-agent patterns, and what each is for.
- Handoffs: how a conversation moves between specialist agents, implemented as tool calls.
- The guard rails: turn budgets, handoff budgets, ping-pong detection, refusing illegal handoffs.
- Supervisors (agents as tools), with parallel workers in fresh contexts.
- What multi-agent costs, measured: model calls, tokens, latency, facts lost between agents.
- Shared state with optimistic concurrency, so agents don't overwrite each other.
- Writer/critic loops and error compounding in pipelines.
- How multi-agent systems fail, how to evaluate them, and how to secure them.

## 1. The patterns

| Pattern | Shape | Use it for | Built in |
|---|---|---|---|
| **orchestrator-workers** | parent hands tasks to children with fresh contexts | wide research, many independent subtasks | lesson 11 (`delegate_task`), lesson 46 (`orchestrate`) |
| **handoffs** | specialists share one conversation; control moves between them | triage → billing → tech support; distinct tools and permissions per stage | `Team` |
| **supervisor** (agents as tools) | a coordinator calls workers like tools and keeps the plan | research and report writing, multi-part analysis | `agent_as_tool`, `supervisor` |
| **writer / critic** | one generates, another reviews | drafts that must meet a bar | lesson 46's `evaluate_optimize` with two agents |
| **pipeline** | agent A's output is agent B's input, in a fixed order | extract → enrich → write | a lesson 46 chain whose steps are agents |
| **shared state** (blackboard) | agents read and write a common store | long-running collaboration, parallel workers building one artifact | `Blackboard` |

All of them come down to the same few questions. **Who decides what happens next** (code, a coordinator model,
the active agent)? **What context does each agent see** (everything, a brief, a shared store)? **How does work
come back** (a final answer, a handoff, a write to shared state)? **What stops it** (budgets, guards, an
approval)?

There are three good reasons to use more than one agent:

1. **Context separation.** A worker spends 50,000 tokens reading search results and returns a 300-token summary.
   The coordinator's context stays small and focused (lesson 11's main argument).
2. **Different tools, prompts or permissions per role.** The billing agent can issue refunds. The triage agent
   can't. Separating them is least privilege (lesson 22), and each prompt stays short and specific.
3. **Parallelism.** Independent work runs at the same time.

"It's more like a human team" is not a reason. Each extra agent adds model calls, tokens, coordination failures
and places for information to get lost, as sections 5 and 6 measure.

## 2. Handoffs: a conversation moving between specialists

In a handoff system, each agent has its own instructions and tools, plus a **handoff tool** for each agent it's
allowed to pass control to. Handing off is just a tool call. That's how the OpenAI Agents SDK, Swarm-style
designs and most support-bot frameworks do it, and it's how `Team` does it:

```python
triage  = Agent("triage", "Work out what the customer needs and route them.", handoffs=["billing", "tech"])
billing = Agent("billing", "Handle refunds and invoices.", tools=[refund_tool], handoffs=["triage"])
tech    = Agent("tech", "Fix technical problems.", handoffs=["triage"])

Team(model, [triage, billing, tech]).run("triage", "I was charged twice for order 1042, please refund one.")
```

For each agent, `Team` offers a `transfer_to_<name>` tool for every allowed target, with a required `reason`
argument. When the model calls one, `Team` records the handoff, answers the tool call with "Transferred to
billing.", and swaps in the billing agent's system prompt and tools for the next model call. The run, traced:

```
[ triage] model    transfer_to_billing
[ triage] handoff  -> billing: customer wants a refund for order 1042
[billing] model    refund
[billing] tool     refund({"order_id": "1042"}) -> Refund issued for 1042
[billing] model    Done: your refund for order 1042 is on its way (3-5 business days).
[billing] final    Done: your refund for order 1042 is on its way (3-5 business days).
path ['triage', 'billing'], model calls 3, refunds ['1042']
```

Design details that matter:

- **Only allowed targets are offered.** The triage agent's tool list contains `transfer_to_billing` and
  `transfer_to_tech`, nothing else (`test_handoff_tool_is_offered_only_to_allowed_targets`). If a model invents
  `transfer_to_admin` anyway, `Team` answers "Error: you cannot hand off to admin." and doesn't follow it. The
  handoff graph is enforced in code, not trusted to the prompt.
- **Every tool call gets a result.** If a reply contains a handoff and other calls, the calls after the handoff
  are answered with "Skipped: the conversation was handed off." Providers reject a history with unanswered tool
  calls, the same invariant `repair_history` protects in lesson 39.
- **Unknown targets fail at construction.** `Agent("a", ..., handoffs=["ghost"])` raises `ValueError` when the
  `Team` is built, not halfway through a customer's conversation.
- **Each agent knows its role and its exits.** The system prompt says who it is and who it can hand off to:
  "Hand off only when the request is outside your job." Without that sentence, eager agents hand off at the
  first ambiguity.

**What does the receiving agent see?** `Team(context="full")`, the default, passes the whole conversation, so
billing sees the customer's own words. `context="brief"` passes only the original request plus the handoff
reason. Measured on the triage → billing case: the billing agent's first call carried 4 messages under "full"
(system, the user's request, triage's handoff call and its result) and exactly 2 under "brief" (system, and one
user message carrying the request plus the note). In a long conversation the gap is much bigger. "Brief" is cheaper and keeps unrelated
history out, but whatever the reason didn't mention is gone. Section 5 shows how quickly that adds up.

## 3. Guard rails: stopping runaway teams

Two agents that each think the other should answer will pass the conversation back and forth forever, and each
pass is a paid model call. The demo sets that up deliberately:

```
stopped: 'ping-pong between support and sales' after 3 model calls, path ['support', 'sales', 'support', 'sales']
```

`Team` has three guards:

```python
def _check_handoffs(self, handoffs):
    if len(handoffs) > self.max_handoffs:
        return f"handoff budget ({self.max_handoffs}) exhausted"
    if len(handoffs) >= 3:                                        # A->B, B->A, A->B
        (a1, b1), (a2, b2), (a3, b3) = handoffs[-3:]
        if a1 == b2 == a3 and b1 == a2 == b3:
            return f"ping-pong between {a1} and {b1}"
```

plus `max_turns`, a cap on model calls across *all* agents (`test_ping_pong_and_turn_budget_stop_runaway_teams`
covers both). Every stop sets `TeamResult.stopped` with a reason and keeps the full event trace, so the caller
can show "I couldn't route this, connecting you to a person" instead of nothing, and you can see exactly where
it went wrong. In a real system, a stopped run is also a signal: log it, count it, and turn the worst examples
into eval cases. Usually it means two agents' instructions overlap.

## 4. Supervisor: agents as tools

In the supervisor pattern, one coordinating agent keeps the plan and the conversation. The other agents are
wrapped as tools it can call:

```python
def agent_as_tool(model, agent: Agent, description: str, max_turns: int = 8) -> Tool:
    def call(brief: str) -> str:
        res = run_single(model, agent, brief, max_turns=max_turns)    # a fresh context: system + brief
        return res.final if not res.stopped else f"Error: {agent.name} stopped: {res.stopped}"
    return Tool(f"ask_{agent.name}", description, schema, call, parallel_safe=True)

lead = Agent("lead", "Plan the research and combine the findings.",
             tools=[agent_as_tool(model, w, f"Ask the {w.name} researcher") for w in workers])
supervisor(model, lead).run("lead", "Write a short report comparing vector databases.")
```

Compared with handoffs, control never leaves the supervisor. Workers see only their brief, and only their
answer comes back, which is lesson 11's context separation. The test confirms each worker's context held exactly
2 messages, whatever the supervisor's history contained. Because the workers share nothing, when the supervisor
asks for several in one reply, `Team._prefetch` runs them concurrently (tools marked `parallel_safe`, no handoff
in the same reply). With 0.2 s per model call:

<!-- result: multiagent | simulated -->
> **Simulated.** The workers are a scripted fake model with 0.2 s per call. The call and token counts are what this
> design makes; the timings follow from the assumed latency, not from a real provider.

```
parallel    0.60s, model calls 5, tokens ~513
sequential  1.00s, model calls 5, tokens ~513
```
<!-- /result -->

Parallelism saves wall time. It doesn't change the bill.

### What it costs: compare with one agent

The same research done by **one agent with three plain search tools** instead of three researcher agents:

<!-- result: multiagent | simulated -->
> **Simulated.** The workers are a scripted fake model with 0.2 s per call. The call and token counts are what this
> design makes; the timings follow from the assumed latency, not from a real provider.

```
single agent  0.40s, model calls 2, tokens ~281
supervisor    0.60s, model calls 5, tokens ~513   (parallel workers)
```
<!-- /result -->

With the scripted model, the multi-agent version makes 2.5× the model calls, uses about 1.8× the tokens and takes longer, for the same
result. Here each worker is one model call, so this is the *minimum* overhead. Real workers run several turns
each, and each re-reads its own growing context. Anthropic reported in 2025 that its multi-agent research system
used roughly 15× the tokens of a chat interaction, and justified it with the quality gain on broad research
questions. That's the right way to frame it: **multi-agent buys quality or speed on tasks that genuinely benefit,
at a multiple of the cost.** Measure both sides on your eval before committing.

## 5. Information loss between agents

Every time work passes between agents as a *summary*, some of it is lost. The demo models it directly: 12
facts start with the first agent, and each later agent writes a 60-word handoff note, leading with its own three
new findings, as agents do:

<!-- result: multiagent | simulated -->
> **Simulated.** Each agent's handoff note is modelled as keeping its own new findings first within a 60-word budget.
> The numbers show the mechanism of information loss, not a measurement of real agents.

```
after 1 handoff(s): 8.0 of 12 original facts survive
after 2 handoff(s): 5.0 of 12 original facts survive
after 3 handoff(s): 3.1 of 12 original facts survive
after 4 handoff(s): 1.9 of 12 original facts survive
shared transcript or blackboard: 12 of 12 (nothing is re-summarised)
```
<!-- /result -->

In this simulation, after four hops 84% of the original facts are gone, and no single agent did anything wrong: each kept what it
thought mattered within its budget. This is the "telephone game", and it's one of the main ways multi-agent
systems fail. The customer's account number, a constraint mentioned in passing, the reason a plan was rejected:
all dropped quietly at a handoff. The fixes:

- **Share the transcript** (`context="full"`) when the conversation is the work, as in customer support.
- **Use a structured handoff**, not prose: a schema with required fields (`customer_id`, `goal`, `constraints`,
  `done_so_far`, `open_questions`), validated like any structured output (lesson 14). Required fields can't be
  forgotten.
- **Pass references, not contents**: file paths, document IDs, row keys. The receiving agent reads the original
  instead of a paraphrase.
- **Keep shared facts in shared state** (section 6) that every agent reads directly.

## 6. Shared state: the blackboard

When several agents build one thing (a plan, a report, a codebase), they need a common store. The naive version,
a dict that anyone can write to, has the classic lost-update bug: the planner and the critic both read version 1,
both write, and one write silently erases the other. `Blackboard` uses **optimistic concurrency**, the same idea
as lesson 39's fencing token:

```python
def write(self, key, value, author, expected_version) -> int:
    with self._lock:
        current = self._entries.get(key)
        have = current.version if current else 0
        if have != expected_version:
            raise StaleWrite(f"{author} read v{expected_version} of {key!r}, but it is now v{have} ...")
        self._entries[key] = Entry(value, author, have + 1)
        return have + 1
```

Every writer says which version it read. If someone else has written since, the write is refused and the agent
re-reads, merges and tries again. The test runs 4 threads × 50 read-increment-write cycles and ends at exactly
200. Without the version check, concurrent increments would lose updates. `render()` turns the board into text
for an agent's prompt (`[plan v2 by critic] ...`), so every agent sees the current state *and* who wrote what.

In production the blackboard is a database row with a version column (`UPDATE ... WHERE version = ?`), or a
document store with compare-and-set. The model-facing part is the same: show the current state, require the
version on writes, and turn a conflict into a tool result the agent can react to ("your copy is out of date;
here is the latest").

## 7. Writer/critic loops, and error compounding

A writer agent and a critic agent are lesson 46's evaluator-optimizer with two prompts. The critic returns
structured issues, and the writer revises. The same idea also answers a problem specific to pipelines: errors
compound. If each of k agents in a pipeline is right 95% of the time, the pipeline is right 0.95^k of the time.
Adding a critic that catches 90% of errors after each step, with one redo, simulated over 20,000 runs:

<!-- result: multiagent | simulated -->
> **Simulated.** The 95% step accuracy and the critic's 90% catch rate are set in code; the table is the arithmetic of
> those assumptions.

| Agents in the pipeline | No checks | Critic + one redo per step |
|---|---|---|
| 1 | 0.950 | 0.993 |
| 3 | 0.856 | 0.979 |
| 5 | 0.776 | 0.962 |
| 8 | 0.663 | 0.943 |
<!-- /result -->

Under these assumptions, an 8-agent pipeline without checks fails a third of the time. With a check at each step it
fails 6% of the time.
That's the same lesson as lesson 46's gated chains: **long pipelines need verification between stages**. Each
check is also a model call (or ideally a code check), so this doubles the cost of every step. That's one more
reason to keep pipelines short.

**Debate** (several agents argue and converge) is a related pattern. The evidence is mixed: it can help when the
agents bring different information or different models, and it can just as easily converge on a confident wrong
answer, exactly as majority voting does when the error is the mode (lesson 44). Treat it as an experiment to
measure, not a default.

## 8. How multi-agent systems fail

Researchers who annotated failed runs of popular multi-agent frameworks (Cemri et al., "Why Do Multi-Agent LLM
Systems Fail?", 2025) grouped the failures into three families. Each maps to something in this lesson:

| Family | Examples | Defences |
|---|---|---|
| **specification and design** | unclear roles, agents ignore their instructions, steps repeated, missing termination condition | specific role prompts, enforced handoff graphs, turn and handoff budgets |
| **inter-agent misalignment** | information withheld or lost at handoffs, agents ignore each other's input, conversation drifts from the task | full transcript or structured handoffs, shared state, a coordinator that keeps the goal |
| **verification and termination** | stopping too early, no or incomplete checking, wrong answers accepted | gates and critics between stages, code-based checks, explicit done criteria |

Add the operational ones: **cost blow-ups** (fan-out × turns × context), **loops** (ping-pong), **cascading
injection** (section 9) and **untraceable behaviour** (no per-agent trace). Every pattern here records events per
agent for exactly this reason.

## 9. Security across agents

- **Least privilege per agent.** Only billing gets `refund`. A prompt injection that takes over the triage agent
  can't issue refunds directly. It would have to get billing to do it, which is a narrower path you can guard.
- **Agent output is untrusted input.** If a research worker reads a malicious web page, its "summary" can carry
  the injection to the supervisor, which has more powerful tools. Treat worker outputs like tool results (lesson
  22's spotlighting), not like instructions from the user.
- **Handoffs don't escalate privileges.** The receiving agent's tools are fixed by configuration, not by
  anything in the handoff reason. Approvals for risky actions (lesson 46) apply whichever agent asks.

## 10. Evaluating multi-agent systems

Evaluate end to end like any agent (lesson 20): task success rate over repeated trials, cost and latency per task.
Then add metrics that explain failures:

- **Routing accuracy**: did the request reach the right specialist? Label the expected path for each test case
  and compare `TeamResult.path()`.
- **Path length and stops**: handoffs per task, the fraction stopped by a guard, the ping-pong rate.
- **Per-agent attribution**: which agent's step was wrong in failed runs (from the event trace).
- **Information retention**: for cases with key facts (an order number, a constraint), check whether the agent
  that needed them had them.
- **Against a single-agent baseline, always.** If one agent with all the tools scores the same, the extra agents
  are pure cost. This comparison is the one interviewers most want to hear you'd run.

**Protocols.** MCP (lesson 23) connects agents to *tools and data*. Agent-to-agent protocols such as A2A,
introduced by Google in 2025 and now developed as an open project, connect agents to *other agents*, possibly
built by other companies, with discovery ("agent cards"), task lifecycles and streaming updates. The concepts
underneath are the ones here: a brief, a task that runs elsewhere, a result or a status coming back, and the same
trust rule that another agent's output is untrusted input.

## Common mistakes

- **Multi-agent by default.** One agent with good tools made 2 calls where the supervisor made 5, for the same
  result. Start with one agent and add agents for a named reason.
- **No turn or handoff budget.** Ping-pong costs a model call per bounce, forever.
- **Trusting the prompt to enforce the handoff graph.** Enforce allowed targets in code.
- **Prose handoffs for important facts.** After 4 hops, 84% of facts were gone.
- **Shared state without versions.** Lost updates, silently.
- **Long pipelines without checks.** 8 agents at an assumed 95% each is 66% end to end.
- **Treating another agent's output as trusted.** Injections spread from agent to agent.
- **No single-agent baseline in the evaluation.** You can't tell whether the extra agents help.

## Key takeaways

- Multi-agent patterns: orchestrator-workers, handoffs, supervisor, writer/critic, pipeline, shared state.
  Decide who chooses the next step, what each agent sees, how results return and what stops the run.
- Handoffs are tool calls. Enforce the graph in code, answer every tool call, and choose full or brief context
  deliberately.
- Guard with turn budgets, handoff budgets and ping-pong detection, and keep a per-agent trace.
- Supervisors keep control and give workers fresh contexts. Parallel workers save time, not money.
- Costs are real: 2.5× the calls here at minimum, facts lost at every summary, errors compounding along
  pipelines. Use structured handoffs, shared state and checks between stages.
- Evaluate end to end plus routing, path and attribution metrics, always against a single-agent baseline.

## Interview questions

1. **When would you use multiple agents instead of one?** When there's a concrete benefit: context separation
   (workers read a lot and return a little), different tools or permissions per role, or real parallelism. Not
   because it resembles a team. Check it on an eval against a single agent with the same tools, since
   multi-agent costs more calls and tokens and adds coordination failures.
2. **How do handoffs work in an agent framework?** Each agent gets a tool per allowed target. Calling one switches
   the active agent's instructions and tools for the next model call, with the shared transcript or a brief.
   Enforce the allowed graph in code, answer every tool call, and add handoff budgets and loop detection.
3. **Supervisor vs handoffs: what's the difference?** With a supervisor, control stays with the coordinator, and
   workers run in fresh contexts and return results like tools. Best for decomposable research and analysis.
   With handoffs, control moves to the specialist, which then talks to the user directly. Best for staged
   conversations like support.
4. **How do multi-agent systems lose information, and how do you prevent it?** Each summary drops what doesn't
   fit or doesn't seem important: 12 facts became about 2 after 4 hops here. Prevent it with a shared
   transcript, structured handoffs with required fields, passing references instead of contents, and shared
   state that every agent reads.
5. **Two agents keep handing a conversation back and forth. What do you do?** Immediately: ping-pong detection
   and a handoff budget that stop the run with a clear fallback (a human, or a default agent). Root cause: the two
   roles overlap, so sharpen the instructions and handoff descriptions, and add the transcript as an eval case.
6. **How would you evaluate a multi-agent customer-support system?** Task success over repeated trials, cost and
   latency per task, routing accuracy against labelled expected paths, handoffs per task and guard-stop rate,
   per-agent failure attribution from traces, key-fact retention, and a single-agent baseline.
7. **How does prompt injection behave in multi-agent systems?** It spreads: a worker that reads malicious content
   passes the injection to agents with more privileges through its output. Defences: least privilege per agent,
   treat agent outputs as untrusted data, keep privileges fixed by configuration rather than by handoff
   content, and require approval for risky actions regardless of which agent asks.

## Exercises

1. Replace the free-text handoff `reason` with a structured handoff (a Pydantic model with `customer_id`, `goal`,
   `constraints`, `done_so_far`) validated before the transfer is accepted. Re-run the telephone-game measurement
   with the structured fields carried across: how many facts survive now?
2. Add a "human" agent to the support `Team`: a handoff target whose tool puts the conversation in a lesson 46
   `DurableWorkflow` waiting for a person. Route ping-pong stops to it.
3. Build a writer/critic pair with `evaluate_optimize`, where the critic returns `{"approved": bool, "issues":
   [...]}` as structured output. Count model calls per approved draft.
4. Write an eval for the support team: 20 requests with expected paths (`["triage", "billing"]`, ...). Report
   routing accuracy, handoffs per task and the stop rate. Then build a single agent with all the tools and compare.
5. Put two research workers on a `Blackboard` editing the same outline in parallel, with `StaleWrite` turned into a
   tool result telling the agent to re-read and merge. Show that no section is lost.

Next: [Lesson 48: Prompt engineering and prompt management](48-prompt-engineering.md)

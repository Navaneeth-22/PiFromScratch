# Lesson 66: Agent architectures as graphs

**Code:** [`graph/patterns.py`](../hermes_lite/graph/patterns.py) · **Tests:** `tests/test_graph.py` · **Run:** `uv run python -m hermes_lite.graph`

"Design an agent that does X" is the most common AI engineering system-design question. A strong answer names an
architecture, draws it, and defends it on cost, latency, reliability and how it fails. Lessons 46 and 47 built the
standard patterns as plain Python functions. This lesson rebuilds them as **graphs**, which gives every one of them
checkpoints, interrupts, streaming, tracing and a diagram for free. It also measures what the architectural choices
cost.

Each pattern in `patterns.py` is a function that returns a compiled graph. Read each one next to its diagram: the
code is short, because the engine does the hard parts.

## What you'll learn

- Seven architectures as graphs: ReAct, plan-and-execute, reflection, routing, map-reduce, supervisor and
  handoffs, plus how they nest.
- What each costs in model calls, measured on the same task, and where the extra calls go.
- A decision guide: which architecture for which problem, and which signals tell you to change.
- How to answer "design an agent for X" in an interview: a sequence that works.

## 1. The map

| Architecture | Graph shape | Who decides the next step | Good for | Watch out for |
|---|---|---|---|---|
| Workflow (lesson 46) | fixed edges | your code | known procedures | rigid when inputs vary |
| ReAct (lesson 62) | agent ⇄ tools loop | the model, every step | open-ended tool use | loops, cost variance |
| Plan-and-execute | plan → execute* → replan | the model, at plan and replan time | long tasks with a knowable structure | stale plans, replanning cost |
| Reflection | generate ⇄ critique | the critic | quality-sensitive output | critics that approve everything, or nothing |
| Routing | classify → one of N | a classifier | distinct request types | misroutes, no fallback |
| Map-reduce | split → N workers → combine | the splitter | many independent items | unbounded fan-out, combine quality |
| Supervisor | boss ⇄ workers | a coordinating model, every turn | dynamic multi-skill tasks | coordinator cost, information loss |
| Handoffs | agent → agent | the active agent | conversations that change topic | ping-pong between agents |

These are building blocks, not exclusive choices. A real system is usually a workflow on the outside with an agent
in one or two of its nodes: route the request, run a ReAct agent for the hard category, reflect on the draft, and
interrupt for approval before sending.

## 2. Plan-and-execute, and what replanning costs

ReAct decides one step at a time, so it pays for a full model call (with the whole history) per step and can wander.
**Plan-and-execute** asks the model for a plan once, executes the steps without a model call per step (each step can
be a tool call, a small model or a sub-agent), and calls a **replanner** to decide whether to finish, continue or
change the plan.

```python
g.add_node("planner", planner)       # {"steps": [...]}
g.add_node("executor", executor)     # runs plan[0]; a failure becomes "ERROR: ..." in done
g.add_node("replanner", replanner)   # finish | continue | replan (bounded by max_replans)
g.add_edge(START, "planner")
g.add_edge("planner", "executor")
g.add_conditional_edges("executor", after_execute, ["executor", "replanner"])
g.add_conditional_edges("replanner", after_replan, {"executor": "executor", "done": END})
```

The design question is **when the replanner runs**. The textbook version reviews progress after every step. The
alternative replans only when something surprising happens: a step failed, or the plan ran out. The demo runs a
five-step plan in which step 3 times out once, both ways:

<!-- result: graph | measured -->
```text
plan-and-execute, replan after every step: 7 model calls, 704 tokens, 6 steps run, answer='done'
plan-and-execute, replan only on failure: 3 model calls, 288 tokens, 6 steps run, answer='done'
```
<!-- /result -->

Both runs execute the same 6 steps (five, plus the retried step 3) and give the same answer. Replanning after every
step costs 7 model calls; replanning on failure costs 3 (plan, replan after the failure, finish). Token counts come
from the scripted model's estimate, but the ratio is the point: the review after every step more than doubles the
cost and buys nothing when steps usually succeed. It does pay off when each step's *result* changes what should come
next, as in research where the first search decides the second. Then the replanner is doing real work, and the
architecture is closer to ReAct anyway.

## 3. Reflection

```python
g.add_node("generate", gen)      # generate(task, previous_draft, feedback) -> draft
g.add_node("critique", crit)     # critique(task, draft) -> (approved, feedback)
g.add_edge(START, "generate")
g.add_edge("generate", "critique")
g.add_conditional_edges("critique", lambda s: END if s["approved"] or s["rounds"] >= max_rounds else "generate",
                        ["generate", END])
```

This is lesson 46's evaluator-optimizer as a graph. Lesson 46 measured its diminishing returns per round. As a graph
it gains two useful things: an `interrupt_after=["critique"]` turns a human into the critic, and a checkpoint per
round lets you inspect every draft. The critic is the weak point. A model critiquing its own output with the same
prompt tends to approve, so use a different prompt, a checklist, a stronger model, or best of all a programmatic
check (tests pass, the JSON validates, every citation exists in the sources).

## 4. Routing

```python
g.add_node("classify", classifier)                      # sets route; unknown labels -> default
for name, fn in handlers.items():
    g.add_node(name, lambda s, fn=fn: {"answer": fn(s["query"])})
    g.add_edge(name, END)
g.add_conditional_edges("classify", lambda s: s["route"], list(handlers))
```

Routing is the cheapest way to raise quality: specialised prompts, tools and models per request type, and a small
model for the classifier (lesson 46 has the details and lesson 26 the routing economics). As a graph, a handler can
itself be a subgraph, such as a full ReAct agent for "technical support" next to a single call for "opening hours".
Always have a default route, and log the classifier's confidence so misroutes show up in your evals.

## 5. Map-reduce

Lesson 63 built it: `split → Send per item → combine`. It's the architecture for "summarise these 40 documents",
"check each clause of this contract" or "evaluate every candidate". The combine step is where quality is won or lost:
a model asked to merge 40 summaries in one call loses detail. For large fan-outs, combine hierarchically (map-reduce
over the summaries), or extract structured fields per item and combine in code.

## 6. Supervisor

A coordinating model reads the task and the notes so far, and picks the next worker or finishes:

```python
def boss(s):
    decision = ask_json(model, f"You coordinate workers:\n{roster}\n...", f"Task: ...\nNotes so far:\n{notes}", ...)
    if decision["next"] not in workers:
        return Command(update={"answer": ...}, goto=END)
    return Command(update={...}, goto=Send(decision["next"], {"instruction": ..., "notes": s["notes"]}))

g.add_node("supervisor", boss, destinations=(*workers, END))
for name in workers:
    g.add_node(name, run_worker(name))
    g.add_edge(name, "supervisor")             # every worker reports back
```

Workers receive an instruction and the notes through `Send`, so each sees exactly what the supervisor chose to give
it. That's where lesson 47's **information loss** happens, and it's visible in the code. The cost: the
supervisor calls a model after *every* worker turn, with a context that grows with every note. On a task that needs
the researcher, then the analyst, then the writer:

<!-- result: graph | measured -->
```text
supervisor over 3 workers: 4 coordinator model calls, 474 coordinator tokens; a fixed researcher->analyst->writer graph: 0
```
<!-- /result -->

If the order of the workers is known in advance, those 4 coordinator calls are pure overhead: a fixed graph
`researcher → analyst → writer` does the same job with no coordinator at all. A supervisor earns its cost only when
the next worker really depends on what the last one found: research that sometimes needs a data analyst and
sometimes doesn't, or a bug that needs a different specialist depending on the stack trace. Lesson 47 measured the
same trade-off against a single agent. Use the simplest graph that handles the variation you actually see.

## 7. Handoffs

No coordinator: the active agent answers and may hand the conversation to another agent with
`Command(goto=other_agent)`. This is how the OpenAI Agents SDK's handoffs and "swarm" designs work:

```python
def node(s):
    reply, nxt = fn(s["messages"])
    update = {"messages": [{"role": "assistant", "name": name, "content": reply}], "active": name, "hops": 1}
    if nxt and nxt in agents and nxt != name and s["hops"] + 1 < max_hops:
        return Command(update=update, goto=nxt)
    return Command(update=update, goto=END)
```

Handoffs are cheaper than a supervisor, with no coordinator call per turn, and natural for customer conversations
(triage → billing → refunds). Their failure mode is **ping-pong**: billing thinks it's a technical issue, tech
support thinks it's billing. `max_hops` stops the bouncing. Keep the `active` agent in the state, so the next user
message on the thread goes straight to the agent that was talking.

## 8. Nesting: hierarchical teams

Any node can be a compiled graph (lesson 63's subgraphs), so architectures nest: a supervisor whose "research"
worker is itself a map-reduce graph, whose items are each processed by a ReAct agent. Nesting keeps each diagram
readable and lets teams own subgraphs. The costs multiply, though. A supervisor making 4 calls over workers that
each make 8 calls over sub-agents that each make 6 is nearly 200 calls. Put budgets at every level (lesson 42), and
pass summaries, not full histories, up the hierarchy.

## 9. Choosing an architecture

Start at the top and stop at the first "yes":

1. Can one model call (with retrieval) do it? **Single call.**
2. Can you write the steps down in advance? **Workflow** (chain, route, parallel, map-reduce), with gates.
3. Is the task long, with a structure the model can foresee? **Plan-and-execute**, replanning on surprises.
4. Does each step depend on what the last one found? **ReAct**, with budgets, loop detection and wrap-up.
5. Does it need several distinct skill sets, chosen dynamically? **Supervisor**, or **handoffs** if it's a
   conversation that moves between specialists.

Then add the cross-cutting pieces each product needs: **reflection** where quality matters more than latency,
**interrupts** before irreversible actions, **map-reduce** wherever there are many independent items, and
**checkpoints** on anything that runs longer than a request.

Signals that an architecture is wrong: a supervisor whose worker order is the same 95% of the time (use a fixed
graph), a ReAct agent that always calls the same three tools in the same order (use a workflow), a plan-and-execute
agent that replans on most steps (use ReAct), a router whose "other" bucket keeps growing (add a route, or put an
agent behind the default).

## 10. Answering "design an agent for X" in an interview

A sequence that works, about 30 minutes:

1. **Clarify the job and the constraints.** Inputs and outputs, latency budget, cost per task, how bad a wrong action
   is, and who reviews.
2. **Start simple and say so.** "Version 1 is a workflow: classify, retrieve, draft, check." Draw it as a graph.
3. **Find where the steps can't be known in advance**, and put an agent *inside* that node, with tools, budgets and
   exits (lesson 62).
4. **Mark the risky edges.** Irreversible actions get an interrupt and idempotency (lessons 64-65).
5. **State and durability.** What's in the state, the thread key, what's checkpointed, what happens on a crash.
6. **Parallelism.** Which branches are independent (joins, `Send`), and the fan-out caps.
7. **Evaluation and observability.** Per-node evals, end-to-end evals, traces per node, stop reasons, and cost per
   run (lesson 67).
8. **Scale and failure.** Rate limits, retries per node, fallbacks, queueing long runs (lesson 45).

Drawing the graph early is the single most effective move. It turns a vague discussion into concrete questions about
nodes and edges, which is what interviewers want to see you reason about.

## Common mistakes

- **Starting with a multi-agent architecture.** Supervisors and swarms are the most expensive and hardest to debug.
  Earn them with evidence that simpler graphs fail.
- **Replanning after every step by default.** In the demo it cost 7 model calls instead of 3 for the same result.
  Replan on surprises.
- **Self-critique with the same prompt and model.** It approves too easily. Use programmatic checks or a different
  critic.
- **A supervisor for a fixed sequence.** The coordinator calls add cost and latency and give nothing back.
- **Handoffs without a hop limit.** Users get bounced between agents.
- **Nesting without budgets at each level.** Costs multiply.

## Key takeaways

- The standard architectures are small graphs: ReAct is a loop with a branch, plan-and-execute adds a planner and a
  replanner, reflection is a bounded loop, routing is a branch, map-reduce is `Send` plus a reducer, supervisor and
  handoffs are `Command`s.
- Measure what the architecture costs. Replanning only on failure took 3 model calls against 7. A supervisor added 4
  coordinator calls that a fixed graph doesn't need.
- Choose the simplest architecture that handles the variation you actually see, then add reflection, interrupts,
  map-reduce and checkpoints where the product needs them.
- In interviews, start simple, draw the graph early, and justify every place where a model decides what comes next.

## Interview questions

1. **When is plan-and-execute better than ReAct, and when is it worse?** Better for long tasks whose structure can be
   planned up front: fewer model calls with the full history, and a plan you can show and approve. Worse when each
   step's result changes what comes next, because the plan goes stale and replanning approaches ReAct's cost anyway.
2. **What does a supervisor architecture cost, and when is it worth it?** One coordinator call per worker turn, with a
   growing context, plus information loss between coordinator and workers. It's worth it when the choice of the next
   specialist really depends on intermediate results. If the order is fixed, a static graph is cheaper and more
   reliable.
3. **How do you stop two handoff agents from bouncing a user between them?** A hop limit in the state, the active
   agent recorded so follow-ups go to it, clear handoff criteria in each agent's prompt, and an escalation route (a
   human or a generalist) when the limit is hit. Track hops per conversation as a metric.
4. **Design a contract-review agent.** Split by clause (map-reduce), classify each clause's risk with a small model,
   send high-risk clauses to a ReAct agent with access to the playbook and precedent search, and reflect with a
   checklist critic. Interrupt for a lawyer before anything goes back to the counterparty, combine into a summary
   with citations, checkpoint throughout, and keep an eval set per clause type.
5. **Your reflection loop approves 98% of drafts on the first round, yet users still complain. What's wrong?** The
   critic is too lenient or checks the wrong things, often the same model and prompt grading itself. Calibrate the
   critic against human labels, use a checklist or programmatic checks, and use a different model or prompt.
6. **How do architectures compose?** Any node can be a subgraph: a workflow with an agent in one node, a supervisor
   whose workers are map-reduce graphs. Budgets go at every level, summaries pass between levels, and each subgraph
   gets its own evals.

## Exercises

1. Add a **hierarchical combine** to `map_reduce`: when there are more than 10 results, combine them in groups of 5,
   then combine the group summaries. Count model calls for 40 items against a flat combine.
2. Build a **router whose default route is a ReAct agent**: known categories go to cheap handlers, and everything
   else goes to `react_agent` as a subgraph. Measure the average model calls per request on a mixed set of 20
   scripted queries.
3. Change `plan_execute` so the replanner also runs when a step's result contains a configurable "surprise" marker
   (for example `"NOT FOUND"`). Write a test where that triggers a useful replan.
4. Implement the supervisor demo's task as a fixed graph and as a supervisor, and add a fourth worker that's needed
   only half the time. Measure calls for both designs over 10 runs, and decide which you'd ship.
5. Pick a real product you use (a coding assistant, a support bot, a research tool), draw its likely architecture as
   a graph, and write a one-page design: state, threads, interrupts, budgets, evals. Then compare notes with any
   public engineering write-up about it.

Next: [Lesson 67: Graphs in production, and a deep-research agent](67-production-graphs.md)

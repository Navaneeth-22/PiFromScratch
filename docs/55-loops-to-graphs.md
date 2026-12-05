# Lesson 55: From agent loops to state graphs

**Code:** [`graph/engine.py`](../hermes_lite/graph/engine.py), [`graph/patterns.py`](../hermes_lite/graph/patterns.py) (`react_agent`) · **Tests:** `tests/test_graph.py` · **Run:** `uv run python -m hermes_lite.graph`

Part 10 is about **graph engineering**: building agents and LLM workflows as explicit state graphs, and running
them on an engine that handles parallel steps, crashes, pauses for humans and loops that must end. LangGraph,
Google's ADK, LlamaIndex Workflows, CrewAI Flows, Pydantic AI's graphs and the OpenAI Agents SDK all rest on
these ideas. Job descriptions for agent roles now name LangGraph more often than any other framework, and
system-design interviews increasingly ask you to draw an agent as a graph and defend each edge.

You won't learn a framework's API here. You'll **build the engine** (about 600 lines in
[`hermes_lite/graph/`](../hermes_lite/graph/)) with an API that deliberately mirrors LangGraph's: `StateGraph`,
`START`, `END`, `add_conditional_edges`, `Send`, `Command`, `interrupt`, checkpointers, threads. Once you've
built supersteps, reducers and checkpoints yourself, every framework becomes a set of names for things you
already understand, and you can say *why* a run behaved the way it did. That answer is what interviews
are after.

This first lesson starts from the loop you wrote in lesson 3. It shows what a loop can't express, and it covers
**loop engineering**, the most practical skill in the part: making sure an agent loop ends, ends for a reason
you chose, and tells you which reason that was.

## What you'll learn

- What the plain agent loop can't express, and the four ideas a state graph adds: nodes, edges, state and supersteps.
- Loop engineering: every way an agent loop should be able to stop, and why "the model stopped calling tools"
  isn't enough. Measured on a stuck agent.
- The ReAct agent rebuilt as a graph: two nodes, a branch and a wrap-up node.
- How a graph engine runs: the superstep loop in 30 lines, then the real one.
- Build-time validation: catching unreachable nodes and inescapable cycles before anything runs.
- When *not* to use a graph.

## 1. What the loop can't say

Here's lesson 3's agent, reduced to its skeleton:

```python
while True:
    reply = model.complete(messages, tools=schemas)
    messages.append(reply)
    if not reply.tool_calls:
        return reply.content
    for call in reply.tool_calls:
        messages.append(run_tool(call))
```

It's the right starting point, and for a chat assistant it's often enough. Production agents need more,
and each of these needs ends up bolted onto the loop:

| Need | In a loop | In a graph |
|---|---|---|
| Stop for reasons other than "no tool calls" | `if` statements scattered through the loop | a conditional edge with named exits |
| Run three independent checks at once | threads you manage yourself | three edges out of one node, a join into the next |
| Fan out over N items found at run time | a pool and a gather | `Send` |
| Survive a crash in step 9 of 12 | serialise state yourself, somewhere | a checkpoint after every step, resume by thread id |
| Pause for a human for two days | can't: the loop holds a Python stack | `interrupt()`, then resume from storage |
| See which step is slow or failing | print statements | a span per node, a stream of per-node updates |
| Mix fixed steps with model-chosen ones | nested loops and flags | fixed edges and conditional edges in one diagram |
| Explain the system to a colleague | read the code | `to_mermaid()` draws it |

The common thread is that a loop keeps its control flow in the **Python call stack**. You can't save a call
stack to disk, inspect it from another process, resume it on a different machine or draw it. A graph moves
the control flow into **data**: which node runs next is a value, and the state is a dict. Data can be
checkpointed, inspected, edited, resumed and drawn.

## 2. Four ideas

A state graph has four parts:

- **State**: one dict shared by the whole run, for example `{"messages": [...], "steps": 3, "final": ""}`. Each key
  has a **reducer** that says how updates combine: replace the value, append to a list, add to a counter
  (lesson 56).
- **Nodes**: plain functions `state -> update`. A node reads the state and returns *only the keys it changes*.
  Nodes never mutate the state in place, which is what makes parallel steps and checkpoints safe.
- **Edges**: what runs next. A **fixed edge** always goes from A to B. A **conditional edge** calls a router
  function on the state and goes where it says. A **join** waits for several nodes before running its target.
- **Supersteps**: the execution model. Everything scheduled for a step runs, in parallel. Their updates merge
  through the reducers. Then the edges of the nodes that ran decide the next step. This repeats until nothing
  is scheduled. The idea comes from Google's Pregel system for graph processing (2010), which took it from
  Valiant's *bulk synchronous parallel* model (1990).

In code, using this course's engine:

```python
from typing import Annotated, TypedDict
import operator
from hermes_lite.graph import StateGraph, START, END

class State(TypedDict):
    question: str
    notes: Annotated[list, operator.add]   # reducer: concatenate lists
    answer: str                            # no reducer: last value wins

def research(s: State) -> dict:
    return {"notes": [f"found something about {s['question']}"]}

def write(s: State) -> dict:
    return {"answer": " / ".join(s["notes"])}

g = StateGraph(State)
g.add_node("research", research)
g.add_node("write", write)
g.add_edge(START, "research")
g.add_conditional_edges("research", lambda s: "write" if len(s["notes"]) >= 2 else "research",
                        ["research", "write"])
g.add_edge("write", END)
app = g.compile()
app.invoke({"question": "supersteps", "notes": []})
```

`research` runs twice (the router loops back until there are two notes), then `write` runs once. The
`["research", "write"]` list is the router's **path map**: every place it may send the run. The engine uses
it to validate the graph and draw it, and it raises at run time if the router returns anything else.

## 3. Loop engineering: every loop needs exits you chose

An agent loop ends in one of two ways. Either the model decides it's done, or something you wrote stops it.
Relying on the first alone is the most common way agents burn money. The model may never decide it's done:
it retries a failing search, re-reads the same file, or alternates between two tools forever.

A production loop needs these exits, each one named so you can count them:

| Exit | Condition | What to do |
|---|---|---|
| answered | the model replied with no tool calls | return the answer |
| step budget | `steps >= max_steps` | wrap up: ask for the best answer without tools |
| loop detected | the same tool call (name and arguments) made `repeat_limit` times | wrap up, and log the repeated call |
| no progress | N steps without new information (no new tool output, unchanged plan) | wrap up or escalate |
| cost / token budget | spend so far exceeds the task's budget (lesson 42) | wrap up with a "budget exhausted" note |
| wall-clock deadline | the caller's deadline is close | return what you have |
| error budget | N tool errors in a row | stop and report the error, don't keep guessing |
| human said no | a reviewer rejected an action (lesson 58) | tell the model, let it choose another path or stop |
| safety net | the engine's `recursion_limit` | raise `GraphRecursionError`: this is a bug |

Three rules make these work:

1. **Wrap up, don't cut off.** When a budget runs out, don't return nothing. Route to a `wrap_up` node that
   tells the model to stop calling tools and give its best answer, including what's missing. A partial answer
   with caveats beats a timeout.
2. **Record the stop reason.** Put `stop_reason` in the state and in the trace. "18% of runs end in
   `loop_detected`" is a metric you can act on. "Some runs are slow" isn't.
3. **The recursion limit is a safety net, not control flow.** Every graph engine caps the number of supersteps
   (LangGraph and this engine both default to 25). Hitting the cap means your own exits failed. Treat
   `GraphRecursionError` as a bug report, not as a way to stop.

### Measured: a stuck agent

The demo scripts an agent that calls `search("the same thing")` forever. The demo runs it three ways: with no
working guards (only the engine's safety net), with a step budget, and with loop detection:

<!-- result: graph | measured -->
```text
stuck agent, no guards (max_steps=100, repeat_limit=100): GraphRecursionError at recursion_limit=25, model calls 13
stuck agent, max_steps=6: stop_reason=max_steps, model calls 7
stuck agent, loop detection, repeat_limit=3: stop_reason=loop_detected, model calls 4
```
<!-- /result -->

Without guards, the run burns 13 model calls and ends in an exception, with no answer and no clean state. The
step budget stops it after 7 calls with a best-effort answer: 6 agent turns plus one wrap-up call. Loop detection
notices the third identical call and stops after 4. On a real agent each wasted call costs seconds and money, and
these loops happen in production more often than people expect. Loop detection is a one-function
fix (`repeated_tool_call` in `patterns.py`):

```python
def repeated_tool_call(messages, limit):
    calls = [f'{tc["function"]["name"]}({tc["function"]["arguments"]})'
             for m in messages if m.get("role") == "assistant" for tc in m.get("tool_calls") or []]
    if calls and calls.count(calls[-1]) >= limit:
        return calls[-1]
    return None
```

Exact-match detection misses near-duplicates, such as the same query with a different page size, and A-B-A-B
oscillation. Stronger versions compare normalised arguments, look at the last k calls as a set, or track
whether the *tool outputs* are still changing. Start with exact matches, measure how often each stop reason
fires, and refine the detector that fires least accurately.

## 4. The ReAct agent as a graph

`react_agent(model, tools, max_steps=8, repeat_limit=3, approve=(), checkpointer=None)` is lesson 3's agent with
all of the above built in:

```python
g = StateGraph(AgentState)          # messages (add_messages), steps (+), final, stop_reason
g.add_node("agent", agent)          # one model call; sets final + stop_reason="answered" if no tool calls
g.add_node("tools", tools_node)     # runs the tool calls (in parallel when all are parallel_safe)
g.add_node("wrap_up", wrap_up)      # best answer without tools; stop_reason = max_steps | loop_detected
g.add_edge(START, "agent")
g.add_conditional_edges("agent", route, {"tools": "tools", "wrap_up": "wrap_up", "done": END})
g.add_edge("tools", "agent")
g.add_edge("wrap_up", END)
```

```mermaid
flowchart TD
  START([start]) --> agent
  agent -.->|tools| tools
  agent -.->|wrap_up| wrap_up
  agent -.->|done| END([end])
  tools --> agent
  wrap_up --> END
```

The router is where loop engineering lives:

```python
def route(s):
    if not s["messages"][-1].get("tool_calls"):
        return "done"
    if s["steps"] >= max_steps or repeated_tool_call(s["messages"], repeat_limit):
        return "wrap_up"
    return "tools"
```

A normal run, where the model searches, reads two documents and answers:

<!-- result: graph | measured -->
```text
react graph: 7 supersteps, 7 node runs, 4 model calls, stop_reason=answered
```
<!-- /result -->

That's agent, tools, agent, tools, agent, tools, agent: four model calls and three tool steps. A tool step
counts as one node run even when the model asks for several calls at once. `tools_node` runs them in a thread
pool when every tool is marked `parallel_safe` (lesson 42), and sequentially otherwise.

Tool errors are results, not exceptions. As in lesson 3, a tool that raises returns `{"error": ...}` to the
model, so the model can try something else. Only failures of the engine itself, like a node raising, stop the
run, and lesson 57 shows how a checkpoint makes even those resumable.

## 5. How the engine runs a graph

Strip away checkpoints, interrupts and streaming, and the superstep loop is this:

```python
def run(graph, state, limit=25):
    tasks = graph.successors(START, state)              # nodes scheduled for step 0
    for step in range(limit):
        if not tasks:
            return state                                # nothing scheduled: done
        with ThreadPoolExecutor() as pool:              # 1. run every scheduled node in parallel,
            updates = list(pool.map(lambda n: graph.nodes[n](dict(state)), tasks))  # each on a copy
        state = apply_writes(state, zip(tasks, updates), graph.reducers)            # 2. merge
        tasks = [t for n in tasks for t in graph.successors(n, state)]              # 3. route
        tasks = list(dict.fromkeys(tasks))              # a node scheduled twice runs once
    raise GraphRecursionError(limit)
```

Each node receives a *copy* of the state as it was at the start of the step, so parallel nodes never see each
other's half-finished updates. The merge uses each key's reducer and runs in a fixed order (task order, not
finishing order), so the same inputs always produce the same state. Routing happens *after* the merge, so a
router sees every update from the step.

The real `CompiledGraph._run` in `engine.py` is this loop plus:

- **`Send` and `Command`** targets, collected from what nodes and routers return (lesson 56)
- **join** bookkeeping, so a node with several required predecessors runs once, after all of them (lesson 56)
- a **checkpoint** after every superstep, and *pending writes* for a step that fails part-way (lesson 57)
- **interrupts**, static (`interrupt_before`/`interrupt_after`) and dynamic (`interrupt()`) (lesson 58)
- **retry policies** per node, **streaming** of updates, values, custom events and debug events, and a
  **trace span** per run, step and node (lesson 60)

Read `_run` once from top to bottom after finishing this part. It's about 80 lines, and every line maps to an
idea from one of these lessons.

## 6. Validate at build time

A wiring mistake in a graph shows up as a node that never runs, or as a loop that never ends. Both are
cheap to catch before anything runs, so `compile()` checks the graph:

- every edge refers to a node that exists, `START` is never a target and `END` is never a source
- there's an entry point
- every node is **reachable** from `START`. A router without a path map counts as "could go anywhere", so it
  can't prove a node unreachable. That's a good reason to always pass one.
- every node can **reach `END`**, or a node with no outgoing edges, which ends its branch. A cycle with no exit
  is a guaranteed infinite loop, so it's rejected:

```python
g = StateGraph(S)
g.add_node("a", f); g.add_node("b", f)
g.add_edge(START, "a"); g.add_edge("a", "b"); g.add_edge("b", "a")
g.compile()   # ValueError: node 'a' can never reach END: every path from it loops forever
```

Validation can't prove a loop *will* end. Only your exits and the recursion limit do that. It can prove that
some loops *can't*. Nodes reached only through `Command(goto=...)` have to declare it with
`add_node(..., destinations=(...))`, otherwise they look unreachable. That's on purpose: every possible path
should be visible in the diagram.

## 7. When not to use a graph

A graph engine adds concepts, a dependency (if you use a framework) and a layer between you and your stack
traces. Skip it when:

- **One model call does the job.** Classification, extraction or summarisation with retrieval: write a function.
- **The steps are a fixed sequence with no pauses, branches or fan-out.** That's a plain function that calls
  other functions. Lesson 46's `chain()` is enough.
- **A simple tool loop works** and you don't need durability or human approval. Lesson 3's loop, with the
  exits from §3 added, is under 60 lines and easy to debug.

Reach for a graph when you need two or more of these: durable state across crashes or days, human pauses,
parallel branches that join, loops with several named exits, or a team that needs to see and review the
control flow. Interviewers like the candidate who says "I'd start with a loop and move to a graph when we
need X", and can name X.

## Common mistakes

- **Using the recursion limit as the stop condition.** It raises an exception and leaves no answer. Put
  explicit exits in the state and route to a wrap-up node.
- **No `stop_reason`.** Without it you can't tell "answered" from "gave up after 8 steps" in your metrics, and
  a regression that doubles give-ups goes unnoticed.
- **Mutating the state inside a node.** `s["notes"].append(x)` changes a copy that other parallel nodes may share,
  and bypasses the reducer. Return `{"notes": [x]}` instead.
- **Routers without path maps.** The engine can't validate or draw where they go, and a typo in a returned node
  name only shows up at run time.
- **Detecting loops by step count alone.** A budget of 30 steps lets a stuck agent waste 29 of them. Loop
  detection stops the common stuck case after a few calls.
- **Choosing a graph framework before you need one.** Start with the simplest structure, and move to a graph
  when durability, pauses or parallelism call for it.

## Key takeaways

- A loop keeps control flow in the call stack; a graph keeps it in data. Data can be checkpointed, resumed,
  inspected, edited and drawn.
- A state graph is nodes (state → update), edges (fixed, conditional, joins), state with reducers, and
  supersteps: run everything scheduled in parallel, merge, route, repeat.
- Loop engineering: every loop needs exits you chose (budgets, loop detection, deadlines, error budgets), a wrap-up
  node instead of a hard stop, and a recorded stop reason. The recursion limit is only a safety net.
- On the stuck agent, loop detection stopped the run after 4 model calls. With no working guards it took 13
  calls and ended in an exception.
- Validate graphs at build time: unknown nodes, unreachable nodes and cycles with no exit are all detectable.

## Interview questions

1. **When would you build an agent as a graph instead of a loop?** When I need durability (resume after a crash or
   a multi-day pause), human approval mid-run, parallel branches that join, or several named exits from a loop,
   or when the team needs to review the control flow. Otherwise a loop with explicit exits is simpler to build
   and debug.
2. **An agent sometimes runs for 40 steps and costs $3. How do you fix it?** Add named exits: a step budget, loop
   detection on repeated tool calls, a no-progress check and a cost budget, each routing to a wrap-up node that
   returns the best answer so far. Record `stop_reason`, look at the distribution, and fix the most common cause
   (often a tool that keeps failing the same way).
3. **What is a superstep, and why do graph engines use them?** One round in which every scheduled node runs in
   parallel on the same snapshot of state. Their updates then merge through reducers, and the edges pick the next
   round. It makes parallelism safe (no node sees another's partial update), makes merges deterministic, and gives
   natural checkpoint boundaries.
4. **What does the recursion limit protect against, and what does it mean when you hit it?** It's a safety net
   against unbounded loops. Hitting it means the graph's own exit conditions failed. That's a bug: raise, alert,
   and fix the exit logic instead of raising the limit.
5. **How would you detect that an agent is stuck?** Repeated identical tool calls (exact, then normalised
   arguments), A-B-A-B oscillation, tool outputs that stop changing, no new facts in the state for N steps, or the
   same error several times in a row. Count each detector's hits and false positives.
6. **What can graph validation catch at build time, and what can't it?** It catches references to unknown nodes,
   unreachable nodes, a missing entry point and cycles with no exit. It can't prove that a loop with an exit will
   actually take it: that depends on the state at run time, which is why exits and limits still matter.

## Exercises

1. Add a **no-progress** exit to `react_agent`: if the last three tool results are identical strings, route to
   `wrap_up` with `stop_reason="no_progress"`. Write a test with a `FunctionModel` whose tool returns the same
   output for different queries.
2. Extend `repeated_tool_call` to detect A-B-A-B oscillation between two calls. Write tests for one case it
   should catch and one it shouldn't (A-B-C-A).
3. Add a **cost budget**: count the tokens of each model reply (`FunctionModel.tokens`), keep a running total in
   the state with an `operator.add` reducer, and route to `wrap_up` when it exceeds a limit.
4. Write `run()` from §5 yourself, about 30 lines, and check that it gives the same final state as
   `CompiledGraph.invoke` on the example in §2.
5. Make `compile()` also reject a node that has a conditional edge *and* a fixed edge to the same target, and
   explain in a docstring why that combination is almost always a mistake.

Next: [Lesson 56: State, reducers and supersteps](56-state-and-supersteps.md)

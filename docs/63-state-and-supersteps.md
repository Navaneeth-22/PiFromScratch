# Lesson 63: State, reducers and supersteps

**Code:** [`graph/state.py`](../hermes_lite/graph/state.py), [`graph/engine.py`](../hermes_lite/graph/engine.py) (`Send`, `Command`, joins, subgraphs) · **Tests:** `tests/test_graph.py` · **Run:** `uv run python -m hermes_lite.graph`

Lesson 62 said a graph's state is one dict, nodes return updates, and a superstep runs every scheduled node in
parallel. This lesson is about the details that decide whether a real graph behaves: how updates merge, what
happens when two parallel nodes write the same key, how to wait for several branches, how to fan out over a list
whose length you only learn at run time, and how to let a node choose where the run goes next.

These questions get asked in interviews ("two parallel nodes append to the same list, what happens?"), and they
cause real production bugs ("the summary node ran twice and we sent two emails"). Every answer comes down to
a mechanism you can read in `state.py` and `engine.py`.

## What you'll learn

- Designing the state: channels, reducers, and what belongs in the state at all.
- The reducers you'll use (last value, `operator.add`, `add_messages`, `merge_dict`) and how to write your own.
- Why two parallel writes to a last-value key must be an error, not a race.
- Parallel branches, and **joins**: why separate edges into one node can run it twice, and how a join fixes it.
- `Send`: map-reduce over items discovered at run time, with deterministic ordering.
- `Command`: a node that updates the state *and* picks the next node.
- Subgraphs: composing graphs, and the duplicated-history bug they invite.

## 1. The state is a set of channels

Declare the state as a `TypedDict`. Each key is a **channel**, and `Annotated` attaches a **reducer** to it. This
is the same convention LangGraph uses:

```python
from typing import Annotated, TypedDict
import operator
from hermes_lite.graph import add_messages

class State(TypedDict):
    question: str                                   # last value wins
    messages: Annotated[list[dict], add_messages]   # append; replace by id
    findings: Annotated[list[dict], operator.add]   # concatenate: safe for parallel writers
    steps: Annotated[int, operator.add]             # a counter: each node returns {"steps": 1}
    report: str
```

`channels_from_schema` reads the reducers with `typing.get_type_hints(..., include_extras=True)`. P14 covers
how `Annotated` metadata works. A plain dict, `StateGraph({"notes": operator.add, "summary": None})`, works too.

A node returns only what it changed. `apply_writes(state, writes, channels)` merges one superstep's writes into
a **new** dict, which two rules keep honest:

- **Unknown keys are errors.** A node that returns `{"sumary": ...}` (a typo) raises `InvalidUpdateError`. It isn't
  silently stored where nothing reads it.
- **Writes merge in task order**, the order in which the tasks were scheduled, not the order in which their threads
  finished. The same inputs always produce the same state, however the threads were timed.

## 2. Reducers

| Reducer | Merge | Use it for |
|---|---|---|
| none (last value) | the update replaces the value; **one writer per superstep** | scalars a single node owns: `plan`, `report`, `route` |
| `operator.add` | `old + new` | lists that parallel nodes append to; counters |
| `append` | like `operator.add`, but also accepts a single item | event logs |
| `add_messages` | append; a message with an existing `id` replaces it; `{"id": X, "role": "__remove__"}` deletes X | chat histories |
| `merge_dict` | `{**old, **new}` | per-key results: `{"legal": ..., "finance": ...}` |
| your own | any `f(old, new) -> value` | dedupe, keep the max, a bounded window |

`add_messages` deserves a closer look, because chat state is the most common state there is. Appending is the
obvious part. Replacing by id is what lets a node *edit* history: redact a message after a guardrail fires, swap a
long tool output for a summary (lesson 55's offloading), or let a human correct the last assistant turn.
Removing by id is how you trim history without rewriting the whole list. Both only work if every message has an
`id`, so `react_agent` gives each message one when it's created.

Writing your own reducer takes one function:

```python
def keep_last(n):
    def reducer(old, new):
        return (list(old or []) + list(new))[-n:]
    return reducer

def dedupe_by_url(old, new):
    seen = {d["url"] for d in old or []}
    return list(old or []) + [d for d in new if d["url"] not in seen and not seen.add(d["url"])]

class ResearchState(TypedDict):
    sources: Annotated[list[dict], dedupe_by_url]
    recent_errors: Annotated[list[str], keep_last(5)]
```

A good reducer is **deterministic** and doesn't depend on wall-clock time or randomness. Ideally it's
also **order-insensitive** for parallel writers (a set union, a max, a sum). Otherwise make sure the
order it sees is the deterministic task order, which this engine guarantees.

### Two parallel writes to a last-value key

What should happen when two nodes in the same superstep both return `{"summary": ...}`? A naive engine applies
whichever finishes last. Then the result depends on thread timing, and the bug shows up once in a hundred runs.
This engine, like LangGraph, refuses:

<!-- result: graph | measured -->
```text
two parallel writes to a last-value key: InvalidUpdateError (a and b both wrote 'summary' in the same super...)
```
<!-- /result -->

There are two fixes, depending on what you meant. Either the key should collect both values, so give it a
reducer (`Annotated[list, operator.add]` or `merge_dict`), or only one node should own it, so change the routing.
Writes to the same key in *different* supersteps are fine: the later step wins, as you'd expect.

## 3. What belongs in the state

The state is checkpointed after every superstep (lesson 64), sent to every node, and shown in debugging tools.
Design it like a database schema:

- **Small and serialisable.** Put JSON-able values only: strings, numbers, lists, dicts. Store a reference to large
  things, such as a 40-page PDF or a 2 MB tool output, not the bytes: an object-store key, a document id, a
  file path in the sandbox. A state that grows by megabytes per step makes every checkpoint slow and expensive.
- **No live objects.** Database connections, model clients and file handles go in the node's closure or a
  context object, never in the state. `SQLiteSaver` raises `TypeError` the moment you try, which is better than
  finding out at resume time.
- **Counters for every loop.** If the graph can loop, the state needs the number that ends the loop: `steps`,
  `revisions`, `replans`, `hops`. All of these are `operator.add` counters that nodes increment with `{"x": 1}`.
- **Explicit outcomes.** Store values like `stop_reason`, `approved` and `route`, so routers read a value instead
  of re-parsing text, and traces show why the run went where it did.
- **Stable ids on list items.** Messages, findings and tasks get ids, so reducers can replace and remove items, and
  map-reduce results can be put back in order.
- **Avoid derived values.** Don't store `num_findings` next to `findings`, because they will drift apart.

## 4. Parallel branches and joins

Several edges out of one node start parallel branches. The demo runs three reviewers, each sleeping
0.2 s to stand in for a model call, then a `decide` node:

```python
g.add_node("split", lambda s: {})
for n in ("legal", "finance", "security"):
    g.add_node(n, review(n))          # each returns {"notes": [n]}; notes uses operator.add
    g.add_edge("split", n)
g.add_node("decide", decide)
g.add_edge(["legal", "finance", "security"], "decide")   # a JOIN: wait for all three
```

<!-- result: graph | measured -->
```text
3 reviews of 0.2 s each: 0.21s in parallel (0.60s one after another); 3 supersteps, join ran 1 time: 3 reviews
```
<!-- /result -->

The three reviews share one superstep, so the step takes as long as the slowest branch. That's the
same arithmetic as lesson 46's `parallel()` and lesson 42's parallel tools. `notes` has a reducer, so the three
appends merge without a conflict.

**Why a join, and not three edges?** With `add_edge("legal", "decide")` and so on, `decide` runs once *when all
three branches finish in the same superstep*, because a node scheduled several times in one step runs once.
Branches of different lengths break this. Suppose `security` has two steps (`security_scan` → `security_review`):

| Superstep | Separate edges | Join `add_edge([...], "decide")` |
|---|---|---|
| 1 | legal, finance, security_scan | legal, finance, security_scan |
| 2 | **decide** (triggered by legal and finance), security_review | security_review |
| 3 | **decide again** (triggered by security_review) | decide, once, with all three reviews |

With separate edges, `decide` runs twice, the first time without the security review. If `decide` sends an
email, you've sent two, and the first one was wrong. A join keeps track of which sources have finished
(that's the `joins` field of a checkpoint) and fires once, when the last one does. Use a join whenever a node
needs *all* of its inputs.

## 5. `Send`: fan out over items found at run time

Edges are fixed when you build the graph. Often the number of parallel tasks isn't known until run time:
a planner produces five sub-questions, a document splits into 37 chunks, a search returns 12 candidates. A router
can return a list of `Send(node, arg)` objects. Each one schedules `node` in the next superstep with `arg` as its
input, instead of the whole state:

```python
def fan_out(s):
    if not s["items"]:
        return "combine"
    return [Send("work", {"i": i, "item": it}) for i, it in enumerate(s["items"])]

def worker(arg):                               # receives the Send payload, not the state
    return {"results": [{"i": arg["i"], "result": work(arg["item"])}]}

def combiner(s):
    ordered = [r["result"] for r in sorted(s["results"], key=lambda r: r["i"])]
    return {"answer": combine(s["task"], ordered)}

g.add_conditional_edges("split", fan_out, ["work", "combine"])   # list Send targets in the path map
g.add_edge("work", "combine")
```

This is `map_reduce()` in `patterns.py`. On 8 items, each taking 0.1 s:

<!-- result: graph | measured -->
```text
map-reduce over 8 items (0.1 s each): 0.11s, 3 supersteps, 10 node runs, answer starts 'ONE TWO THREE'
```
<!-- /result -->

That's 3 supersteps (split, 8 workers at once, combine) and 10 node runs. The 8 workers run in one parallel
step, which is why the run takes about one worker's time. Three details matter in production:

- **Carry an index and sort by it.** `results` is merged in task order here, but many systems (and retries) don't
  promise that, so sort by `i` and the combine step never depends on which worker finished first.
- **Cap the fan-out.** `split` is often a model call, and a model can return 200 items. `map_reduce(max_items=20)`
  caps it, and the engine's `max_workers` bounds the threads. Apply lesson 42's budgets to fan-out too.
- **Give the flaky step a retry policy.** `add_node("work", worker, retry=RetryPolicy(max_attempts=3))` retries
  one failed item without redoing the others (lesson 67).

`combine` runs **once**, even though eight `work` tasks ran. The engine evaluates a node's outgoing edges once per
superstep, however many times the node ran in it.

## 6. `Command`: update and go

Conditional edges keep routing separate from work: a node computes, and a router reads the state and picks the
next node. Sometimes the decision is made *inside* the work, for example when a supervisor model replies "next:
analyst" or an agent decides to hand the conversation to billing. Splitting that into a node that writes `route`
and a router that reads it works, but it's roundabout. A node can return a `Command` instead:

```python
def supervisor(s):
    decision = ask_json(model, ...)            # {"next": "analyst", "instruction": "..."}
    if decision["next"] == "FINISH":
        return Command(update={"answer": decision["answer"]}, goto=END)
    return Command(update={"turns": 1}, goto=decision["next"])

g.add_node("supervisor", supervisor, destinations=("researcher", "analyst", "writer", END))
```

`goto` takes a node name, `END`, a `Send`, or a list of them. `destinations` declares where the node may go, so
validation knows those nodes are reachable and `to_mermaid()` can draw the edges. As a rule of thumb, use
conditional edges when the decision is a pure function of the state, because it's easier to test as a table of
`state → route`. Use `Command` when the decision comes out of the node's own model call. Lesson 66 builds the
supervisor and handoff patterns this way.

`Command` is also how a caller **resumes** a paused run: `invoke(Command(resume=answer), config)` (lesson 65).

## 7. Subgraphs

A compiled graph can be a node in another graph: `parent.add_node("research", research_graph)`. Subgraphs give you
encapsulation (the research team owns its graph), reuse (the same retrieval subgraph in three products) and
diagrams that stay readable. The subgraph receives the keys the two schemas share, and its private keys stay
inside.

The subtle part is **what the subgraph returns**. Suppose both schemas have `notes: Annotated[list, operator.add]`.
The parent passes in `notes = ["a"]`, and the subgraph appends `"b"`, finishing with `["a", "b"]`. If the subgraph
node returned its whole final state, the parent's reducer would compute `["a"] + ["a", "b"]`, duplicating history.
`_subgraph_node` returns only the **delta**: changed last-value keys, and for list keys with reducers only the
newly appended items. `tests/test_graph.py::test_subgraph_returns_only_its_changes` pins this behaviour. Frameworks
handle this in different ways, and duplicated message histories after adding a subgraph are a classic bug
report. Now you know where to look.

## Common mistakes

- **No reducer on a key that parallel nodes write.** You get `InvalidUpdateError` here. In a framework that lets
  the last write win, you get a silent race.
- **Separate edges into a node that needs all its inputs.** It works until one branch gets an extra step, and then
  the node runs twice. Use a join.
- **Fan-out without a cap.** One planner reply with 200 items gives you 200 parallel model calls. Cap the items and
  bound the workers.
- **Combining results in completion order.** Carry an index from the `Send` and sort by it.
- **Huge blobs in the state.** Every superstep checkpoints the whole state. Store references.
- **`Command(goto=...)` without `destinations`.** Validation flags the target as unreachable, and the diagram hides
  the edge.
- **Returning a subgraph's full state into a parent with list reducers.** The history duplicates. Return deltas.

## Key takeaways

- State is a set of channels, each with a reducer. Nodes return updates, and the engine merges them in task order
  into a new dict.
- A last-value key may have one writer per superstep. Two writers is an error, because the alternative is a
  race.
- Parallel branches share a superstep, so their time is the slowest branch: 3 reviews took 0.21 s, not 0.60 s.
  Use a join when a node needs all its inputs, or uneven branches will run it twice.
- `Send` fans out over run-time items. Carry an index, cap the count, and retry per item. The 8 items ran in one
  superstep.
- `Command` lets a node update the state and choose the next node. Declare its destinations.
- Subgraphs must return deltas, or list reducers duplicate history.

## Interview questions

1. **Two parallel nodes both append to `results`. What happens?** If `results` has a list reducer such as
   `operator.add`, both appends merge, in a deterministic order. If it's a last-value key, a correct engine raises
   (two writers in one superstep). A careless one keeps whichever write finished last, which is a race.
2. **A node with three incoming edges sometimes runs twice. Why?** Its predecessors finished in different
   supersteps, so each one scheduled it. Fix it with a join edge, which fires once after all sources finish, or
   by restructuring the branches so they have equal length.
3. **How do you implement map-reduce over a list whose length is known only at run time?** A router returns one
   `Send(worker, {"i": i, "item": x})` per item. All the workers run in one superstep and append to a reducer key,
   and a combine node sorts by `i` and merges. Cap the fan-out, add retries per item, and bound the concurrency.
4. **Conditional edge or `Command`: when do you use each?** A conditional edge when routing is a pure function of
   the state: it's easy to test and draw. `Command` when the routing decision comes out of the node's own work,
   such as a model choosing the next agent. Declare the node's possible destinations.
5. **What would you keep out of graph state, and why?** Live objects (clients, connections), large blobs (store
   references instead), derived values, and secrets. The state is checkpointed every step, shown in tools and
   possibly kept for a long time, so it should be small, serialisable and safe to store.
6. **Why must writes merge in task order instead of completion order?** So the same inputs always give the same
   state. Completion order depends on thread timing, which makes runs impossible to reproduce and bugs
   intermittent.

## Exercises

1. Write a reducer `top_k(k, key)` that keeps the k items with the highest `key` value. Use it for a `candidates`
   channel written by three parallel retrievers, and test that the result doesn't depend on which retriever's
   write is applied first.
2. Build the uneven-branches graph from §4 twice, once with separate edges and once with a join. Assert that
   `decide` runs twice in the first and once in the second, by counting calls.
3. Extend `map_reduce` with `max_concurrency`: process items in waves of at most N `Send`s per superstep, so that
   8 items with N=3 take 3 worker supersteps. Explain the trade-off against a semaphore inside `work`.
4. Write a `trim_messages` node that removes all but the system message and the last 10 messages, using
   `add_messages`' remove-by-id. Test it on a 30-message history.
5. Build a two-level graph: a parent with a `research` subgraph that appends to `notes` and has a private `scratch`
   key. Assert that the parent never sees `scratch`, and that `notes` isn't duplicated.

Next: [Lesson 64: Checkpoints and durable execution](64-checkpoints-and-durability.md)

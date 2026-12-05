# Lesson 57: Checkpoints and durable execution

**Code:** [`graph/checkpoint.py`](../hermes_lite/graph/checkpoint.py), [`graph/engine.py`](../hermes_lite/graph/engine.py) (`_run`, `get_state_history`, `update_state`) · **Tests:** `tests/test_graph.py` · **Run:** `uv run python -m hermes_lite.graph`

An agent run that takes four minutes and makes 30 model calls will, at some point, be interrupted halfway. The
provider returns 503, the pod is replaced by a deploy, the machine runs out of memory, or a human reviewer goes
home for the weekend. **Durable execution** means a run can stop at any point and continue later, on another
machine, without redoing finished work and without losing its state.

Lesson 46 built durability for a fixed workflow by hand. Lesson 45 built a durable job queue. This lesson does it
for arbitrary graphs: a **checkpoint after every superstep**, saved by a pluggable checkpointer, and a run loop
that can start from any checkpoint. The same mechanism gives you crash recovery, human-in-the-loop pauses (lesson
65), an audit trail, and **time travel**: going back to any earlier step, changing something and running forward
on a new branch.

## What you'll learn

- What a checkpoint must contain to resume a run exactly, including writes from a step that failed part-way.
- Resume semantics: which work is redone after a crash (the step in flight), and why side effects therefore need
  idempotency keys.
- Threads: one id per conversation or job, so a new input continues the old state.
- History, time travel and forking with `get_state_history` and `update_state`.
- Running checkpointed graphs in production: storage, size, retention, privacy, and deploying new graph code while
  old runs are still in flight.
- Snapshot checkpoints vs event-sourced replay (Temporal and similar engines), and when each fits.

## 1. Measured: restart vs resume

The demo runs a six-step pipeline in which every step stands for one model call. Step 5 fails once with a
`ConnectionError("provider 503")`. Without a checkpointer the only recovery is to run everything again. With one,
the run continues from step 5:

```python
saver = MemorySaver()                    # SQLiteSaver("runs.db") survives a process restart
app = build().compile(checkpointer=saver)
try:
    app.invoke({"done": []}, {"thread_id": "job"})
except ConnectionError:
    pass                                 # crashed in s5; s1-s4 are saved
app.get_state({"thread_id": "job"}).next # ('s5',)
app.invoke(None, {"thread_id": "job"})   # None = continue from the latest checkpoint
```

<!-- result: graph | measured -->
```text
6-step pipeline, crash in step 5: restart from scratch = 11 model calls; resume from checkpoint = 7 (next was ('s5',), finished True)
checkpoints on the thread: 8 (sources: error, input, loop)
```
<!-- /result -->

Restarting costs 11 calls (5 before the crash, then all 6 again). Resuming costs 7 (5, then s5 and s6). On a
30-step research agent that fails on step 28, the difference is 58 calls against 31, plus the minutes the user
spent waiting. The thread holds 8 checkpoints: one for the input, one after each completed step, and one recording
the failed step.

`tests/test_graph.py::test_resume_after_a_crash_does_not_redo_finished_work` does the same with `SQLiteSaver` and
a brand-new `CompiledGraph` object for the resume, which is what a restarted process looks like.

## 2. What a checkpoint contains

```python
@dataclass
class Checkpoint:
    thread_id: str
    id: str                      # sortable: zero-padded step + random suffix
    parent_id: str | None        # checkpoints form a tree per thread
    step: int
    state: dict                  # the full state after this superstep
    next_tasks: list[dict]       # what runs next: [{"id", "node", "input" (Send payload)}]
    pending_writes: dict         # task id -> update, for tasks that finished in a step that didn't
    joins: dict                  # join progress: which sources have finished
    interrupts: list[dict]       # pending questions for a human (lesson 58)
    resume: dict                 # answers to them
    skip_interrupt_before: bool
    metadata: dict               # source: input | loop | error | interrupt | update; the writes; created_at
```

Each field is there because resuming goes wrong without it:

- **`next_tasks`**, not just the state. Which node runs next isn't always derivable from the state. Routers may
  have run already, and `Send` payloads aren't stored anywhere else. Saving the scheduled tasks makes resume exact.
- **`pending_writes`.** Suppose a superstep runs three research tasks in parallel, and two succeed while one
  times out. Without pending writes, resume re-runs all three and pays for two model calls a second time.
  With them, it runs only the failed one and merges all three updates as if nothing had happened.
- **`joins`.** A join that has seen two of its three sources finish has to remember that across a crash.
- **`parent_id`.** Every checkpoint points to the one before it, so the thread's history is a tree. Resuming from
  an old checkpoint adds a branch instead of overwriting the history (§5).

The checkpointer interface has four methods (`put`, `get`, `list`, `threads`), so a Postgres, Redis or DynamoDB
saver is a page of code. `SQLiteSaver` stores one row per checkpoint, with the data as JSON, in WAL mode, and each
`put` is its own transaction. A crash between supersteps loses at most the step in flight, never half a checkpoint.

## 3. Resume semantics: at-least-once, so make side effects idempotent

Checkpoints happen **between** supersteps. A node that crashes, or whose process dies, mid-step will run again
on resume, and so will any node of that step that didn't finish. Some code therefore runs more than once. This is
**at-least-once execution**, and every durable-execution system has it in some form. For model calls and reads,
running twice costs only money. For **side effects**, such as sending an email, charging a card or opening a PR,
it's a bug.

The defences, from simplest to strongest:

1. **Put each side effect in its own node, last.** A node that drafts an email and then sends it will redraft
   *and* resend if it crashes after sending. Split it: `draft` → `send`. The draft is checkpointed, and a crash
   in `send` redoes only the send.
2. **Idempotency keys.** Derive a key that's stable across retries from ids in the state (an order id, a refund
   id created by an earlier node), or from the thread id and the task id, since task ids like `"7:send"` are
   deterministic. Pass it to APIs that support it
   (Stripe, most payment and messaging APIs do) or store it with the side effect:
   ```python
   def send(s):                                          # nodes see only the state: keep the ids you need in it
       key = f"refund:{s['order_id']}:{s['refund_id']}"
       if db.exists("sent_refunds", key):                # already done on a previous attempt
           return {"status": "refunded"}
       payments.refund(s["order_id"], s["amount"], idempotency_key=key)
       db.insert("sent_refunds", key)
       return {"status": "refunded"}
   ```
3. **Check, then act.** Before acting, ask the external system whether it has already happened: does the PR
   exist, does the ticket have this comment? This is slower, but it works with APIs that have no idempotency
   support.
4. **The outbox pattern.** The node only *records* the intended action in the state. A separate, idempotent
   dispatcher reads the action from the checkpoint and performs it. This is the most robust option, and the
   most work.

Interviewers ask "what happens if your agent crashes right after sending the email?" because it separates
people who have run agents in production from people who have demoed them. The answer is these four
defences, plus the fact that a crash during the step means that step runs again.

## 4. Threads

A **thread** is one durable run history: one conversation, one job, one document being processed. Every call
passes `{"thread_id": ...}`. With a checkpointer it's required, because without it the engine wouldn't know
where to save.

- `invoke(input, {"thread_id": "t"})` with a **new input** on an existing thread starts a new run that **keeps
  the thread's state**. The input is merged through the reducers. For a chat agent, this is conversation memory:
  each user message is a new run on the same thread, and `add_messages` appends it to the history.
- `invoke(None, {"thread_id": "t"})` **continues** the latest checkpoint, after a crash or a pause.
- `invoke(None, {"thread_id": "t", "checkpoint_id": "..."})` continues from a specific checkpoint (§5).

Choosing the thread key is a design decision: per user (one long memory), per conversation (the usual one),
per task (a background job), or per document (an intake pipeline). The key decides what state is shared, what
gets deleted together, and how big each thread grows.

## 5. History, time travel and forking

`get_state_history(config)` returns every checkpoint of a thread, newest first, each as a `StateSnapshot`
(values, next, step, metadata, config). That's the audit trail ("what did the agent know when it decided
this?") and the menu for time travel.

`update_state(config, values, as_node=None)` writes to the state of any checkpoint, as if a node had returned
`values`, and saves the result as a **new** checkpoint whose parent is the one you edited. History is never
rewritten. Run forward from the new checkpoint and you get a **fork**: a second branch of the same thread.

The demo goes back to the checkpoint after step 3, adds an item, and runs forward:

```python
history = app.get_state_history({"thread_id": "job"})
after_s3 = next(h for h in history if h.next == ("s4",))
fork = app.update_state(after_s3.config, {"done": [99]})   # new checkpoint, parent = after_s3
app.invoke(None, fork)                                     # runs s4, s5, s6 on the new branch
```

<!-- result: graph | measured -->
```text
time travel: fork after s3 with an extra item -> [1, 2, 3, 99, 4, 5, 6]; the original branch still ends with [1, 2, 3, 4, 5, 6]
```
<!-- /result -->

What this is good for in practice:

- **Debugging.** A run went wrong at step 12. Fork from step 11, swap in a new prompt or model, run forward, and
  compare. You reproduce the failure *exactly*, with the same state and the same history, without replaying the
  first 11 steps.
- **Human correction.** A reviewer edits a wrong field and the run continues from the correction (lesson 58).
- **What-if and evals.** Fork one checkpoint into five branches with five candidate prompts, and compare the
  outcomes on identical inputs.
- **Recovering from bad tool output.** Fork from before the tool call, patch the state, continue.

With `as_node="X"`, `update_state` also recomputes the next tasks as if node X had just returned those values. Use
it when you want the edit to *route*, for example to mark a review as approved so the graph moves on to `publish`.

## 6. Durability in production

**Storage.** Use Postgres for most teams: transactional, queryable, and already running. Redis for short-lived,
high-throughput threads. A managed platform (LangGraph Platform, Temporal Cloud and similar) if you'd rather not
run it. One row per checkpoint with a JSON column is fine up to millions of checkpoints. Index on
`(thread_id, created_at)`.

**Size.** Every superstep writes the full state. A chat thread with 200 messages and tool outputs can reach
hundreds of kilobytes per checkpoint, and a long agent run writes dozens of them. Keep large blobs out of the state
(lesson 56). Consider storing only the diff per checkpoint (LangGraph's newer checkpointers store channel values
separately and only rewrite the channels that changed), and compress.

**Retention.** Decide how long checkpoints live, for example 30 days after a thread's last activity. Keep the final
checkpoint (or a summary) longer if you need an audit trail. Prune intermediate checkpoints of finished threads.

**Privacy.** Checkpoints contain everything the agent saw: user messages, retrieved documents, tool outputs, often
PII. They're a database of sensitive data and need the same controls: encryption at rest, access control,
deletion per thread (a GDPR erasure request means deleting every checkpoint of that user's threads) and redaction
before storage where it fits (lesson 49).

**Concurrency.** Two workers resuming the same thread at once would both run the next step, and both write a child
of the same parent. Prevent it with a lease (a row lock or a Redis lock per thread while a worker runs it), or
with optimistic concurrency: `put` fails if the parent is no longer the latest checkpoint of the thread. Lesson 45's
job queue gives you leases for free if each resume is a job.

**Deploying new graph code while runs are in flight.** This is the problem teams discover in their first month. A
checkpoint saved by version 1 says the next task is `"summarise"`. Version 2 renamed that node to `"summarize"`, so
every paused run fails to resume. Some strategies:

- Treat node names and state keys as a **public API**. Add new ones, deprecate old ones, and remove them only
  after no checkpoint references them.
- Put a `graph_version` in the checkpoint metadata. Route old runs to old workers, or drain them before deploying a
  breaking change.
- Write **checkpoint migrations** like database migrations: a script that rewrites `next_tasks` and renames state
  keys in stored checkpoints.
- Make new state keys optional, with defaults, so old checkpoints load as they are.

## 7. Snapshots vs event-sourced replay

There are two families of durable execution, and interviewers like to ask which one you'd pick:

| | Snapshot checkpoints (this engine, LangGraph) | Event-sourced replay (Temporal, Restate, Azure Durable Functions) |
|---|---|---|
| What's stored | the state after each step | an event history: every activity call and its result |
| How resume works | load the last snapshot, run the scheduled tasks | re-run the workflow function from the top, feeding it recorded results until it catches up |
| Rule for your code | nodes return updates; side effects need idempotency | workflow code must be **deterministic** (no `time.now()`, randomness or I/O outside activities) |
| Unit of retry | a node (a superstep) | an activity (one call), with per-activity timeouts and retries |
| Edit the state mid-run | easy: `update_state`, forks | hard: history is append-only, so you send signals instead |
| Long waits (days) | the run is just a row in a table | built in: timers, signals, durable sleeps |
| Good for | agents: dynamic control flow, human edits, inspection, time travel | business processes: payments, provisioning, very long sagas, strict exactly-once-ish orchestration |

They aren't mutually exclusive. A common production design runs each agent turn (a whole graph run) as a Temporal
activity or a lesson-45 job, and uses graph checkpoints inside the turn. You get the workflow engine's timers,
retries and visibility for the business process, and the graph's inspectable state for the agent.

## Common mistakes

- **A side effect and the work before it in one node.** A crash after the side effect redoes both. Give each side
  effect its own node, and an idempotency key.
- **Assuming exactly-once.** Checkpoints are between steps, so the step in flight runs again. Design for
  at-least-once.
- **Non-serialisable state.** It works with an in-memory saver in tests and fails in production. `MemorySaver`
  here copies state through JSON for exactly this reason: it rejects what `SQLiteSaver` would reject.
- **Renaming nodes with runs in flight.** Paused runs can't resume. Version graphs, and migrate or drain.
- **No retention policy.** The checkpoint table becomes the largest table in the database, full of PII.
- **Thread ids that collide.** Two users who share a thread id share state. Derive thread ids from authenticated
  identifiers, and check ownership when resuming.

## Key takeaways

- A checkpoint after every superstep, holding the state, the next tasks, pending writes and join progress, lets a run
  resume exactly. Restarting the six-step pipeline cost 11 calls; resuming cost 7.
- Resume is at-least-once for the step in flight. Isolate side effects in their own nodes and make them idempotent.
- Threads key durable state. A new input continues the thread's state, and `None` continues its latest checkpoint.
- History is a tree. `update_state` adds a child checkpoint, and running from it forks. Use it for debugging, human
  corrections and what-if evals.
- In production, plan for storage size, retention, privacy, concurrency control and graph versioning.
- Snapshot checkpoints suit agents (inspectable, editable). Event-sourced replay suits long business processes
  (deterministic code, timers, signals). Large systems often combine them.

## Interview questions

1. **Your agent crashes after sending an email but before the checkpoint. What happens on resume, and how do you
   prevent a second email?** The node runs again, because checkpoints happen between steps. Put the send in its own
   node with an idempotency key derived from the thread and task (or order) id, and check or pass that key so the
   repeat is a no-op. The outbox pattern is the most robust version.
2. **What's in a checkpoint, and why isn't the state enough?** The state, the scheduled next tasks (including `Send`
   payloads), writes from tasks that finished in a failed step, join progress, pending interrupts and their answers,
   and a parent pointer. Without the next tasks, resume can't know where to continue. Without pending writes, it
   redoes finished parallel work.
3. **How does time travel work, and what would you use it for?** Every checkpoint is kept, with a parent pointer.
   Editing an old checkpoint creates a child, and running from it forks a new branch without touching history.
   I'd use it to debug (reproduce a failure from the step before it, with a new prompt), to apply human corrections,
   and to compare prompt variants from identical states.
4. **LangGraph-style checkpoints or Temporal? Defend a choice for a customer-support agent that can issue
   refunds.** Graph checkpoints for the agent's reasoning, because control flow is dynamic, humans edit state and I
   want to inspect and fork runs. The refund itself goes through an idempotent activity, possibly in a workflow
   engine if it involves several systems, retries over days, or compensation. The two combine well.
5. **You need to rename a node, and 3,000 runs are paused waiting for human approval. What do you do?** Don't break
   them. Keep the old name as an alias until it drains, or migrate the stored checkpoints (rewrite `next_tasks`),
   or route runs with the old `graph_version` to the old code. Treat node names as a public API.
6. **Two workers pick up the same thread. What goes wrong, and how do you prevent it?** Both run the next step, which
   duplicates side effects and creates two children of one checkpoint. Use a per-thread lease or lock, or
   optimistic concurrency: a write fails if its parent checkpoint isn't the thread's latest.

## Exercises

1. Write a `PostgresSaver` (or a second SQLite saver with a different table layout) that passes the same tests as
   `SQLiteSaver`: run `test_resume_after_a_crash_does_not_redo_finished_work` against it.
2. Add **optimistic concurrency** to `SQLiteSaver.put`: reject a checkpoint whose parent isn't the thread's latest.
   Write a test with two `CompiledGraph` objects resuming the same thread.
3. Add `prune(thread_id, keep_last=3)`, which deletes intermediate checkpoints of a finished thread but keeps the
   input checkpoint and the last three. Make sure `get_state` still works afterwards.
4. Make the demo's step 5 a side effect: append to a file. Show that a crash after the write and before the
   checkpoint duplicates the line. Fix it with an idempotency key, and add a test.
5. Write `migrate(saver, rename={"summarise": "summarize"})`, which rewrites `next_tasks` in every stored checkpoint.
   Test that a run paused before the rename resumes on the renamed graph.

Next: [Lesson 58: Human in the loop](58-human-in-the-loop.md)

# Lesson 72: Human in the loop

**Code:** [`graph/engine.py`](../hermes_lite/graph/engine.py) (`interrupt`, `interrupt_before`/`interrupt_after`, `Command(resume=...)`), [`graph/patterns.py`](../hermes_lite/graph/patterns.py) (`react_agent(approve=...)`, `deep_research`) · **Tests:** `tests/test_graph.py` · **Run:** `uv run python -m hermes_lite.graph`

The agents companies actually ship are rarely fully autonomous. A refund above $100 needs a person to approve
it. A generated contract clause gets a lawyer's edit. A research plan is shown to the user before the agent spends
ten minutes on it. A coding agent asks before running `rm -rf`. **Human-in-the-loop** (HITL) is the design of
these pauses: where the run stops, what the human sees, what they can do, and how the run continues hours or
days later.

With durable checkpoints (lesson 71), a pause costs nothing: the run is a row in a table until someone answers.
This lesson covers the two kinds of pause a graph engine offers, the one semantic rule that catches everyone,
and the API and product design around them. Interviewers ask about all three.

## What you'll learn

- Static interrupts (`interrupt_before` and `interrupt_after` a node) and dynamic ones (`interrupt(value)` inside a
  node), and when to use each.
- The re-run rule: a resumed node runs again **from the start**. What that means for code before the interrupt,
  measured.
- The standard HITL patterns: approve or reject, edit the state, review a tool call, answer a question, and
  several reviewers in parallel.
- Approval for risky tools in the ReAct agent, placed *before* any side effect.
- Designing the system around the pause: notifications, timeouts and escalation, authorization on resume, audit
  trails, and what the reviewer's screen should show.

## 1. Static interrupts: pause around a node

`compile(checkpointer=..., interrupt_before=["send"])` stops the run just before `send` would run, every time:

```python
app = g.compile(checkpointer=MemorySaver(), interrupt_before=["send"])
out = app.invoke({"topic": "x"}, {"thread_id": "h"})
out["__interrupt__"]        # [{"node": "send", "when": "before", ...}]
app.update_state({"thread_id": "h"}, {"summary": "draft v2 (edited by a human)"})   # optional edit
app.invoke(None, {"thread_id": "h"})                                                 # continue: send runs
```

`interrupt_after=["draft"]` stops after `draft` has run and its update has been saved. That's the moment to show
the draft. Static interrupts need no changes to node code, which makes them good for:

- **Debugging and stepping through a graph**, one node at a time, by interrupting before every node.
- **Blanket review policies**, such as "a human sees every email before it's sent".

They're blunt, though. They pause *every* time, with nothing to say about *why*. Most product needs are
conditional ("only refunds over $100") and carry a question ("approve this refund of $250 to customer c-42?").
That's what dynamic interrupts are for.

Interrupts need a checkpointer, and `compile()` refuses without one. A paused run has to be saved, or there's
nothing to resume.

## 2. Dynamic interrupts: `interrupt(value)` inside a node

```python
def approve(s):
    if s["amount"] <= 100:
        return {"status": "auto-approved"}
    decision = interrupt({"question": f"Refund ${s['amount']}?"})   # pauses the run here
    return {"status": "refunded" if decision.get("approved") else "declined"}

app.invoke({"amount": 250, "status": ""}, {"thread_id": "r2"})
# {..., "__interrupt__": [{"task_id": "0:approve", "node": "approve", "value": {"question": "Refund $250?"}}]}
app.invoke(Command(resume={"approved": True}), {"thread_id": "r2"})
```

The first time, `interrupt()` raises a `GraphInterrupt`. The engine catches it, saves a checkpoint with the
pending interrupt and its value, and returns. The caller shows the value to a human. When the human answers,
`invoke(Command(resume=answer), config)` continues the run, and **this time `interrupt()` returns the answer**.

### The re-run rule

How does `interrupt()` "return" in a process that may have restarted in between? A Python stack frame can't be
saved, so the engine does the only thing it can: it **runs the node again from the top**, and this time the
`interrupt()` call finds its answer waiting and returns it. The demo counts executions:

<!-- result: graph | measured -->
```text
$40: auto-approved (no pause);  $250: paused with {'question': 'Refund $250?'}
resumed: refunded; code before interrupt() ran 2 times for the $250 refund, after it 1 time
```
<!-- /result -->

Everything **before** `interrupt()` runs twice: once before the pause, once on resume. LangGraph behaves the same
way, and it's the most common HITL bug in production code. The consequences:

- **No side effects before `interrupt()`.** If the node sends a "your refund is being reviewed" email and then
  interrupts, the customer gets two emails. Put side effects after the interrupt, or in a later node.
- **Expensive work before `interrupt()` runs twice too.** If you generate a draft and then ask for approval in the
  same node, you pay for two drafts, and the second may differ from the one the human approved. Generate in one
  node and interrupt in the next, so the draft is checkpointed and the human approves exactly what will be used.
- **Several `interrupt()` calls in one node are matched to answers by order.** A node that asks for a name and then
  an email pauses twice. On the second resume it replays the first answer and returns the second. Don't put
  `interrupt()` inside conditionals whose outcome can change between runs, or the answers will line up with the
  wrong questions.

The rule of thumb: **interrupt at the top of a node, or in a node of its own.**

## 3. The patterns

| Pattern | How | Example |
|---|---|---|
| Approve / reject | `interrupt({"action": ..., "details": ...})`, then branch on the answer | refunds, sending email, merging a PR |
| Edit the state | `interrupt_after` the producing node, `update_state(...)`, resume with `None` | fix an extracted field, rewrite a paragraph of a draft |
| Review a tool call | interrupt in the tools node before running it; approve, reject with a note, or edit the arguments | an agent wants to run a shell command or call a paid API |
| Ask for input | `answer = interrupt("Which account do you mean?")` | clarifying an ambiguous request mid-run |
| Multi-step form | several `interrupt()` calls in order | collecting name, then email, then consent |
| Parallel reviewers | interrupts in parallel nodes; resume with `{task_id: answer}` | legal and finance both sign off |
| Review the plan | interrupt after planning, before the expensive part | deep research (lesson 74): approve or edit the sub-questions |

**Parallel interrupts.** When two nodes in the same superstep both interrupt, the run pauses with two pending
interrupts, each with its own `task_id`. A bare `Command(resume="yes")` is ambiguous, so the engine raises.
Resume with a mapping instead:

```python
pending = app.invoke(inp, cfg)["__interrupt__"]            # two interrupts: legal and finance
app.invoke(Command(resume={i["task_id"]: "yes" for i in pending}), cfg)
```

**Rejection is information, not failure.** When a human rejects a tool call, tell the model why and let it continue.
It may choose a cheaper option, ask a clarifying question, or explain that it can't help. `react_agent` turns a
rejection into a tool result: `{"error": "a human declined this call. over the limit"}`.

## 4. Approving risky tools in the ReAct agent

`react_agent(model, tools, approve=["refund", "send_email"], checkpointer=...)` pauses before any tool named in
`approve`:

```python
def tools_node(s):
    calls = s["messages"][-1].get("tool_calls") or []
    denied = {}
    for tc in calls:                                   # approvals FIRST, before any tool runs
        if tc["function"]["name"] in approve:
            answer = interrupt({"tool": tc["function"]["name"], "arguments": tc["function"]["arguments"]})
            if not (answer is True or (isinstance(answer, dict) and answer.get("approved"))):
                denied[tc["id"]] = (answer or {}).get("note", "") if isinstance(answer, dict) else ""
    ...                                                # then run the approved calls
```

The ordering matters because of the re-run rule. If the node ran the safe tools first and then interrupted for
the risky one, resuming would run the safe tools *again*. Collecting every approval before running anything makes
the re-run harmless. `tests/test_graph.py::test_react_agent_human_approval` checks both paths: a rejected refund
never touches the refund function, and an approved one runs exactly once.

Which tools need approval is a policy decision, and lesson 65 (sandboxing) and lesson 22 (security) give the
criteria: irreversible actions, spending money, sending anything to a third party, and actions an injected
instruction could abuse. Read-only tools almost never need it. Asking too often trains reviewers to click "approve"
without reading, which is worse than not asking.

## 5. The system around the pause

The engine part is small. Most of the work in a real HITL feature is the product and the infrastructure around
the pause:

**Notification.** A paused run is invisible unless someone is told. When `invoke` returns with `__interrupt__`, write
a row to a review queue (thread id, interrupt value, created time, assigned team) and notify the reviewer by
Slack, email or a dashboard badge.

**The reviewer's screen.** Show what's needed to decide, not the raw state: the proposed action, its arguments in
plain language, the evidence the agent used (retrieved passages, tool outputs), the agent's stated reason, and the
cost or risk. Offer the actions the graph supports: approve, reject with a note, edit, and sometimes "take over".
A reviewer who can't see why the agent wants to refund $250 approves either everything or nothing.

**Timeouts and escalation.** People go on holiday. A scheduled job looks for runs paused longer than the SLA and
escalates to a second reviewer, reminds the first, or resumes with a default (usually "reject"). Lesson 46's durable
workflow has the same escalation logic. Here, the pending interrupts in each thread's latest checkpoint are what
the job queries.

**Authorization on resume.** `Command(resume=...)` is an API call that can approve a refund. Check that the
caller may answer *this* interrupt: the right role, the right tenant, not the person who made the request (the
four-eyes principle). Never accept a thread id from the client without checking that it belongs to them.

**Audit.** Record who answered what, and when. The checkpoint history already holds the resume values and the
state before and after, so add the reviewer's identity to the metadata. Regulated industries require this, and
it's also your data for improving the agent (lesson 52's flywheel): every edit a reviewer makes is a labelled
example of what the model should have produced.

**Measuring HITL.** Track the approval rate per action (an action approved 99.5% of the time may not need review),
the edit rate and distance (how much reviewers change drafts), time to decision, and timeouts. These numbers
decide when an action can move to auto-approval and when the model needs work.

## Common mistakes

- **Side effects or expensive generation before `interrupt()`.** The node re-runs on resume, so they happen twice.
  Interrupt first, or in a node of its own.
- **Running safe tools before asking about the risky one in the same node.** The safe tools run again on resume.
  Collect all approvals first.
- **Static interrupts for conditional policies.** `interrupt_before=["refund"]` pauses even for $5. Use
  `interrupt()` with the condition in code.
- **No timeout.** Paused runs pile up forever, and customers wait. Escalate, remind, or default to reject.
- **Unauthenticated resume.** Anyone who can call the API with a thread id can approve. Check role, tenant and
  four-eyes rules.
- **Showing reviewers raw JSON.** They approve without understanding. Show the action, the evidence and the risk.
- **Reviewing everything.** Approval fatigue makes reviews meaningless. Review what's irreversible or risky, and
  measure approval rates to reduce the load over time.

## Key takeaways

- Static interrupts (`interrupt_before` and `interrupt_after`) pause around a node every time. Dynamic `interrupt(value)`
  pauses conditionally and carries a question.
- A resumed node runs again from the top. In the demo, the code before `interrupt()` ran 2 times and the code after it
  once. Keep code before the interrupt free of side effects and cheap.
- Parallel interrupts are resumed by task id. Rejections go back to the model as information.
- In a tools node, collect every approval before running any tool.
- The surrounding system matters as much as the engine: notifications, a reviewer screen with evidence, timeouts
  and escalation, authorization on resume, audit, and metrics that let you reduce review over time.

## Interview questions

1. **How does a graph engine resume a node that called `interrupt()`, and what bug does that cause?** It can't save the
   Python stack, so it re-runs the node from the top, and `interrupt()` returns the stored answer the second time.
   Code before the interrupt runs twice, so side effects there happen twice and generated content can change between
   runs. Interrupt at the top of a node, or in a separate node after a checkpointed generation step.
2. **Design approval for an agent that can issue refunds.** Use a dynamic interrupt for refunds over a threshold, with
   the amount, the customer, the reason and the evidence. Write a review queue row and send a notification. Check
   role and four-eyes on resume, record who approved, and escalate after an SLA, defaulting to reject. The refund
   call itself goes after the interrupt, with an idempotency key. Track approval rates to tune the threshold.
3. **Static or dynamic interrupts?** Static for blanket policies and stepping through a graph while debugging, because
   they need no node changes. Dynamic for conditional pauses that carry context, which covers most product cases.
4. **Two reviewers must both approve in parallel. How does resume work?** Both nodes interrupt in the same superstep,
   so the run has two pending interrupts with different task ids. Resume with `{task_id: answer}` for each. The run
   continues when every pending interrupt has an answer.
5. **A reviewer rejects a tool call. What should the agent do?** Get the rejection as a tool result that includes the
   reviewer's note, then decide: try an alternative, ask the user, or explain that it can't proceed. Don't crash, and
   don't retry the same call.
6. **How would you decide which actions need human approval, and how would you reduce review load over time?**
   Irreversible, costly, externally visible or injection-prone actions need approval. Measure approval and edit rates
   per action. Move consistently approved actions to auto-approval with sampling, and feed edits back as training and
   eval data.

## Exercises

1. Add an **edit** option to `react_agent`'s approval: when the resume value has `{"arguments": {...}}`, run the tool
   with the edited arguments and record the edit in the tool result. Test it.
2. Write `pending_reviews(saver, older_than_s)`, which lists threads whose latest checkpoint has pending interrupts
   older than a cutoff, and `escalate(app, thread_id)`, which resumes them with a default rejection. Test both
   with `MemorySaver`.
3. Demonstrate the re-run bug: write a node that appends to a list (a stand-in for sending an email) and then calls
   `interrupt()`. Show the list gets two entries after resume, then fix it by splitting the node, and add a test.
4. Build a two-reviewer graph (legal and finance in parallel, both interrupting), then a `decide` node joined on both.
   Resume with answers for each task id, and assert `decide` sees both answers.
5. Add authorization: a `resume_as(user, thread_id, answer)` wrapper that checks a policy function (role, tenant,
   not the requester) before calling `invoke(Command(resume=...))`, and records the reviewer in a separate audit
   table. Write tests for each rejection reason.

Next: [Lesson 73: Agent architectures as graphs](73-architectures-as-graphs.md)

# Lesson 46: Workflow patterns: chains, routers, parallel steps and human approval

**Code:** [`workflows.py`](../hermes_lite/workflows.py), [`fakes.py`](../hermes_lite/fakes.py) · **Tests:** `tests/test_workflows.py` · **Run:** `uv run python -m hermes_lite.workflows`

Parts 1-8 built an *agent*: a model in a loop that decides its own next step. Most LLM features in production
aren't agents, though. They're **workflows**: the steps are fixed in code, and the model does the work *inside*
each step. "Summarise this ticket, classify it, draft a reply, check the draft, send it for approval" is a
workflow. Nothing about it needs the model to decide what happens next.

AI engineering interviews test this distinction directly. "Would you build this as an agent?" is a common
design question, and the strong answer is often *no*. This lesson builds the five standard patterns
(Anthropic's "Building effective agents" names them: prompt chaining, routing, parallelisation,
orchestrator-workers and evaluator-optimizer), plus the one that turns a script into a product: a durable
workflow that pauses for a human and resumes days later. Every number below comes from running
`python -m hermes_lite.workflows`.

## What you'll learn

- Workflows vs agents: what each costs, and how to choose.
- Prompt chaining with gates, and why a gate's main job is to stop silent failures, measured.
- Routing, parallel sectioning and voting, orchestrator-workers, and when each fits.
- Evaluator-optimizer loops: what extra rounds buy, and where it stops paying off.
- Durable workflows with human approval: persisted state, idempotent steps, resuming after a restart, and
  escalating stalled approvals.
- How to test workflows without an API key, using `FunctionModel`.

## 1. Workflows vs agents

| | Workflow | Agent |
|---|---|---|
| Who decides the next step | your code | the model |
| Model calls per task | fixed, known in advance | varies: 3 one time, 40 the next |
| Cost and latency | predictable, easy to budget | variable, needs budgets (lesson 42) |
| Testing | each step separately, like normal functions | end to end, statistically (lesson 20) |
| Failure modes | a step fails: you know which one | loops, wrong tool, gives up early |
| Good for | known procedures: extract → classify → draft → check | open-ended tasks: "fix this bug", "research X" |

The rule of thumb: **use the simplest thing that works**. A single well-prompted call with retrieval beats a
workflow when it's good enough. A workflow beats an agent when you can write the steps down. Use an agent when
the steps genuinely depend on what the model discovers along the way, as with a coding task, where nobody knows
in advance which files need reading.

The two also combine. A workflow step can *be* an agent ("step 3: investigate with tools, at most 10 turns"),
and an agent's tool can *be* a workflow. Hermes Lite's background review (lesson 9) is a small workflow: decide
whether to review, run the review, apply the edits.

Every pattern below takes plain functions, so a step can be a model call, a regex or a database query.
`ask(model, system, user)` turns any model with a `complete()` method into one such function:

```python
def ask(model, system: str, user: str) -> str:
    return model.complete([{"role": "system", "content": system}, {"role": "user", "content": user}]).content
```

`ResilientLLM` has `complete()`, and so does `FunctionModel` (in `fakes.py`), a stand-in whose reply is
computed by a Python function. Tests and demos use it to get exact, repeatable behaviour without an API key.

## 2. Prompt chaining, with gates

Split a task into steps where each output feeds the next: outline → draft → polish, or extract fields →
validate → write to the database. Each step gets a simpler prompt, which makes it more reliable and easier to
debug than one prompt doing everything. Between steps, a **gate** checks the output in code:

```python
def chain(steps: list[tuple[str, Step, Gate | None]], x: str, retries: int = 1) -> ChainResult:
    for name, step, gate in steps:
        for attempt in range(1, retries + 2):
            out = step(x)
            reason = gate(out) if gate else None      # None means the output passed
            if reason is None:
                break
        records.append(StepRecord(name, attempt, reason is None, out, reason))
        if reason is not None:
            return ChainResult(out, False, name, records)   # stop: don't feed bad output downstream
        x = out
    return ChainResult(x, True, None, records)
```

A gate is anything you can check without a model, or with a cheap one: valid JSON, matches the schema (lesson
14), every cited ID exists, under the length limit, contains the required sections, the SQL parses.

A simulated 5-step chain where each step is right 90% of the time, and a gate that catches 90% of bad outputs,
10,000 runs of each:

<!-- result: workflows | simulated -->
> **Simulated.** Step accuracy (90%) and gate catch rate (90%) are set in code. The table shows how gates and retries
> behave under those assumptions, not how a real model performs. Measure your own steps to get real rates.

| Setup | Correct | Reported OK | Wrong but reported OK |
|---|---|---|---|
| no gates | 0.592 | 1.000 | **0.408** |
| gates, no retry | 0.588 | 0.623 | 0.034 |
| gates + 1 retry | **0.901** | 0.956 | 0.055 |
<!-- /result -->

Read it carefully, because it's counterintuitive:

- **Without gates, 41% of runs are wrong and every one says it succeeded.** 0.9^5 = 0.59, and nothing notices
  the other 41%. These are the dangerous failures: wrong output shipped with confidence.
- **Gates alone don't make the output more correct** (0.588 vs 0.592 in the simulation). What they do is turn silent failures into
  loud ones: wrong-but-OK falls from 41% to 3.4%. A failure you know about can be retried, escalated to a human,
  or shown as "couldn't do this", and that's worth a lot.
- **Gates plus a retry** fix most errors at the step where they happened: simulated correctness goes from 0.59 to 0.90.
  Retries without a gate would be pointless, since you wouldn't know which step to retry.

The rule: **put a check after any step whose output you can check**, especially before irreversible actions and
expensive later steps.

## 3. Routing

Classify the input first, then send it to a handler specialised for that kind of input:

```python
def route(x, classify, handlers, default) -> Routed:
    label = classify(x)
    if label not in handlers:
        label = default          # the classifier is a model: it will sometimes invent a label
    return Routed(label, handlers[label](x))
```

Routing lets each handler have a focused prompt, its own tools and its own model. Refunds get the billing tools.
Simple FAQ questions go to a small, cheap model (lesson 26's router is this pattern applied to cost). Abuse goes
straight to a refusal.

Things to get right:

- **Always have a default**, and decide what it is on purpose: a general handler, a human queue, or a clarifying
  question.
- **The router's accuracy caps the system.** If 8% of refund requests are routed to FAQ, those 8% fail however
  good the billing handler is. Evaluate the classifier on its own, with a confusion matrix (lesson 53) showing
  which classes get confused.
- **Classify with the cheapest thing that works.** Keywords or a small classifier (lesson 53) are often enough,
  and they're faster and more predictable than a large model.

## 4. Parallelisation: sectioning and voting

**Sectioning**: independent subtasks run at the same time. One call checks the answer for safety while another
writes it. A long document is summarised by section. A code change is reviewed for security, performance and
style by three separate prompts. The same four 0.2 s calls, measured:

<!-- result: workflows | measured -->
```
sequential 0.80s   parallel 0.20s
```
<!-- /result -->

`parallel()` runs the branches in a thread pool and returns results in branch order. It's the same idea as the
agent's parallel read-only tools (lesson 42).

**Voting**: run the *same* step n times and take the most common answer. `vote()` returns the winner and the
counts. Lesson 44 measured exactly when this helps: only when the right answer is the model's single most likely
answer. Voting also works as a confidence signal. A 5-0 vote can go straight through, while a 3-2 split goes to a
human or a stronger model.

A useful variant for safety: **run a guardrail check in parallel with generation** (lesson 49). The user doesn't
wait extra for the check, and if it fails, the answer is withheld.

## 5. Orchestrator-workers

Like sectioning, except **the subtasks aren't known in advance**. A planner model decides them at run time, workers
handle them in parallel, and a synthesiser combines the results:

```python
def orchestrate(task, plan, work, synthesize, max_workers=4, max_subtasks=8) -> Orchestrated:
    subtasks = plan(task)[:max_subtasks]     # cap the fan-out: the planner is a model and can overdo it
    with ThreadPoolExecutor(max_workers=...) as pool:
        outputs = list(pool.map(work, subtasks))
    results = list(zip(subtasks, outputs, strict=True))
    return Orchestrated(subtasks, results, synthesize(task, results))
```

Research ("compare these five vendors"), multi-file code changes ("update every caller of this function") and
large document analysis fit this pattern. Lesson 11's `delegate_task` is the agent version of it, where the
model decides when to fan out.

The cap on subtasks matters. A planner asked to "research thoroughly" will happily produce 40 subtasks, and
because each worker is a model call (or a whole agent), cost grows with the fan-out. The test
`test_orchestrate_caps_fanout_and_synthesises` checks that a planner proposing 20 subtasks gets 3.

## 6. Evaluator-optimizer

One step generates, another evaluates and gives feedback, and the generator revises until the evaluator approves
or the round budget runs out:

```python
def evaluate_optimize(task, generate, evaluate, max_rounds=3) -> Optimized:
    feedback = None
    for rnd in range(1, max_rounds + 1):
        draft = generate(task, feedback)            # the first draft has no feedback
        approved, feedback = evaluate(task, draft)
        if approved:
            return Optimized(draft, True, rnd, history)
    return Optimized(draft, False, max_rounds, history)   # return the last draft, flagged as not approved
```

Simulated, with first drafts right 40% of the time and revisions after feedback right 70% (and an evaluator that
judges correctly):

<!-- result: workflows | simulated -->
> **Simulated.** The 40% and 70% success rates are set in code, so these numbers are arithmetic on those assumptions.
> They show the shape (diminishing returns per round), not what any real model achieves.

| max_rounds | Approved | Model calls per task (generate + evaluate) |
|---|---|---|
| 1 | 0.405 | 2.00 |
| 2 | 0.825 | 3.18 |
| 3 | 0.941 | 3.58 |
| 5 | 0.995 | 3.70 |
<!-- /result -->

In this simulation, the second round doubles the approval rate. The third adds 12 points. After that, rounds are cheap because few
tasks still need them (the average only rises from 3.58 to 3.70 calls), but they add little. Two to three rounds
is the usual setting.

Two things make this pattern work in practice:

- **Specific feedback.** "Fix the second paragraph: it claims 40% but the source says 14%" lets the generator fix
  the problem. "Not good enough" doesn't. Have the evaluator return a structured verdict:
  `{"approved": false, "issues": [...]}`.
- **An evaluator that's actually reliable.** This simulation assumed a correct evaluator. Lesson 44 showed that
  an imperfect one caps the gain at its precision, and an evaluator with a high false-positive rate approves bad
  drafts in round 1. Where possible, evaluate with code: run the tests, validate the schema, check every
  citation.

## 7. Durable workflows with human approval

Real workflows touch the world: they send emails, issue refunds, merge code, delete data. For risky steps, a
person has to approve, and people take hours or days to respond. In the meantime the server restarts, gets
deployed, crashes. So the workflow's state has to live outside the process. `DurableWorkflow` saves its state
after every step:

```python
class DurableWorkflow:
    def __init__(self, name, steps: list[tuple[str, Callable[[dict, Context], None]]], store: Path): ...
    def start(self, inputs: dict) -> WorkflowRun
    def decide(self, run_id: str, approved: bool, by: str, note: str = "") -> WorkflowRun
    def retry(self, run_id: str) -> WorkflowRun
    def waiting_longer_than(self, seconds: float) -> list[WorkflowRun]
```

A step asks for approval with `ctx.approve(key, summary)`. With no decision recorded yet, that raises
`ApprovalNeeded`. The runner catches it, saves the run with status `waiting` and a summary for the approver, and
returns. Later, `decide()` records the decision, and the run continues from where it stopped. The refund demo:

```
$40:  done, steps ['draft', 'approval', 'send']                    (under the threshold: no approval needed)
$450: waiting, waiting on 'Refund $450 to Raj', steps ['draft']    (paused; nothing sent)
after approval: done, steps ['draft', 'approval', 'send'], emails sent 2
```

The details are what make it durable:

- **State is saved after every step, atomically.** `_save` writes a temporary file and renames it over the old
  one. A crash in the middle of a write leaves the previous complete file, never half of one.
- **Completed steps never run again.** `done_steps` is checked on resume. `test_failed_step_is_retried_from_where_it_stopped`
  checks that after a provider timeout in step b, `retry()` re-runs b but not a.
- **A step that crashed partway *does* run again, so steps must be idempotent.** That's lesson 39's at-least-once
  rule. The demo's `send` step checks `state.get("sent_id")` before sending, so a crash after sending but before
  saving can't send the email twice.
- **Any process can resume a run.** The test creates a second `DurableWorkflow` over the same directory and
  approves from there, just as an approval from a web UI would be handled by whichever server receives it.
- **Decisions are recorded with who and when** (`by`, `note`, `at`). That's your audit log: "who approved the
  $450 refund?" has an answer.
- **Rejection is a normal outcome**, not an error: status `rejected`, with the reason.
- **Stalled approvals get escalated.** `waiting_longer_than(1800)` finds runs that have waited more than 30
  minutes, so you can remind someone, escalate to a manager, or auto-reject.

What to require approval for: anything irreversible (deleting, sending, paying, merging), anything above a
threshold (money, number of affected records), and anything the model is unsure about (a low vote margin, the
evaluator failed). Show the approver *exactly* what will happen, with the concrete values, not "the agent wants
to proceed".

At scale, this is what durable execution engines (Temporal, Restate, DBOS, Inngest) and graph frameworks with
checkpointing (LangGraph's interrupts) provide, with a database instead of JSON files, timers, retries and a UI.
The concepts are the same ones you just built: persisted state per step, idempotent steps, resume after a pause.
Lesson 54 covers how to choose between them.

## 8. Testing workflows

Workflows are easier to test than agents because each step is a function:

- **Unit-test each step and gate** with fixed inputs. Gates especially: they're plain code and should be tested
  like any validator.
- **Test the wiring with `FunctionModel`**, which returns scripted replies so the test checks the workflow's logic
  (routing, retries, stopping on a failed gate, resuming after approval) deterministically.
  `tests/test_workflows.py` does exactly this and runs in under half a second.
- **Evaluate the whole thing on a dataset** (lesson 20), and also measure each step: the router's accuracy, each
  gate's catch rate, the approval rate. When the end-to-end score drops, per-step metrics tell you which step to
  look at.

## Common mistakes

- **Building an agent for a fixed procedure.** You pay variable cost and latency for flexibility you don't need.
- **Chains without gates.** In the simulated chain, 41% of runs were wrong and *all* of them reported success.
- **Retrying without knowing what failed.** Without a gate, there's nothing to retry against.
- **Routers with no default**, or no evaluation of the router itself.
- **Uncapped fan-out** in orchestrator-workers.
- **Vague evaluator feedback** ("improve it"), or an evaluator nobody has validated.
- **Approval flows that keep state in memory.** The first deploy loses every pending approval.
- **Non-idempotent side effects in resumable steps.** A crash leads to two emails or two refunds.

## Key takeaways

- Workflows fix the steps in code. Agents let the model choose. Prefer the simplest design that works, and
  combine them where useful.
- Gates turn silent failures into visible ones. In the simulation (90%-accurate steps), gates plus retries took a
  5-step chain from 59% to 90% correct.
- Routing needs a default and its own evaluation. Parallel sections cut latency (0.8 s → 0.2 s). Voting doubles
  as a confidence signal.
- Orchestrator-workers is for subtasks discovered at run time. Cap the fan-out.
- Evaluator-optimizer: 2-3 rounds capture most of the gain (0.41 → 0.83 → 0.94 in a simulation with assumed
  success rates), if feedback is specific and the evaluator is reliable.
- Human approval needs durable state, idempotent steps, an audit trail and escalation for stalled requests.

## Interview questions

1. **When would you build a workflow instead of an agent?** When the steps are known in advance: workflows are
   cheaper, more predictable, easier to test and easier to debug. Use an agent when the next step depends on what
   is discovered (exploring a codebase, open research). You can mix them: an agent as one step of a workflow.
2. **What is a gate in a prompt chain, and what does it actually improve?** A programmatic check between steps
   (schema, citations, length, parses). On its own it barely changes correctness. It converts silent failures
   into detected ones (41% → 3% in the lesson's simulation), which makes retries, escalation and honest error messages possible.
   Gates plus retries improve correctness.
3. **Sectioning vs voting vs orchestrator-workers?** Sectioning runs different fixed subtasks in parallel. Voting
   runs the same task n times and takes the mode (only helps when the right answer is the most likely one).
   Orchestrator-workers lets a planner choose the subtasks at run time.
4. **How many evaluator-optimizer rounds would you allow?** Measure, but usually 2-3. In the lesson's simulation (assumed 40%/70%
   success rates) round 2 took approval from 0.41 to 0.83 and round 3 to 0.94, with little gain after. The evaluator's false-positive rate caps the
   benefit.
5. **Design an approval step for an agent that can issue refunds.** Threshold-based approval. Durable state
   saved per step. The approver sees the exact amount, customer and reason. Decisions recorded with who and
   when. Idempotent refund call (keyed by run id). Rejection as a normal outcome. Escalation after N minutes. Any
   server can resume.
6. **How do you test a workflow that calls an LLM?** Unit-test steps and gates. Test the control flow with a
   scripted fake model. Evaluate the whole on a dataset with per-step metrics (router accuracy, gate catch rate)
   so regressions can be traced to a step.

## Exercises

1. Build a support-ticket workflow with these patterns: route by intent, draft with the handler's prompt, gate on
   "mentions the order number and a next step", and require approval for refunds over $100. Test it with
   `FunctionModel`.
2. Change `chain` so a retry passes the gate's reason back to the step as feedback (`step(x, feedback)`). Measure
   whether "retry with feedback" beats "retry blind" in the simulation, if feedback raises the retry's success
   rate to 95%.
3. Add `expire_after_s` to `ctx.approve`: when a decision hasn't arrived in time, the run takes a default path
   (auto-reject, or escalate to a second approver). Test it with a fake clock.
4. Implement an "agent as a workflow step": a step that runs `AIAgent` with a `RunBudget` and a restricted toolset,
   and a gate that checks its answer.
5. Rewrite one real feature you've used (an email triage tool, a PR reviewer) as a diagram of these patterns.
   Which steps would you gate, and where does a human approve?

Next: [Lesson 47: Multi-agent systems](47-multi-agent-systems.md)

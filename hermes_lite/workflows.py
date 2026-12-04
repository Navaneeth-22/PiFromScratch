"""Workflow patterns: composing model calls with code (lesson 46).

An *agent* lets the model decide the next step in a loop. A *workflow* fixes
the steps in code and uses the model inside each one. Most production LLM
features are workflows, or workflows with a small agent inside, because fixed
steps are cheaper, faster, easier to test and easier to explain. The patterns:

    chain            step 1 -> gate -> step 2 -> gate -> ...   (prompt chaining)
    route            classify, then send to a specialised handler
    parallel / vote  independent sections at once; or n samples and a vote
    orchestrate      a planner splits the task, workers run in parallel, a synthesiser merges
    evaluate_optimize  generate -> critique -> revise, until approved or out of rounds
    DurableWorkflow  steps with persisted state that can pause for a human and resume later

Every function takes plain callables, so a step can be a model call
(``ask(model, system, user)``), a tool, a database query or a regex: the
pattern doesn't care.

    uv run python -m hermes_lite.workflows      # measured demos of each pattern
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

Step = Callable[[str], str]
Gate = Callable[[str], "str | None"]  # None = output is fine; otherwise a reason it isn't


def ask(model: Any, system: str, user: str) -> str:
    """One model call as a function: the building block of every step below."""
    return model.complete([{"role": "system", "content": system}, {"role": "user", "content": user}]).content


# ---- 1. prompt chaining with gates ------------------------------------------------------------
@dataclass
class StepRecord:
    name: str
    attempts: int
    ok: bool
    output: str
    reason: str | None = None


@dataclass
class ChainResult:
    output: str
    ok: bool
    failed_at: str | None
    records: list[StepRecord]


def chain(steps: list[tuple[str, Step, Gate | None]], x: str, retries: int = 1) -> ChainResult:
    """Run steps in order. After each step a gate (if any) checks the output; a failing step is
    retried, and if it still fails the chain stops instead of passing bad output downstream."""
    records: list[StepRecord] = []
    for name, step, gate in steps:
        for attempt in range(1, retries + 2):  # noqa: B007 (read after the loop)
            out = step(x)
            reason = gate(out) if gate else None
            if reason is None:
                break
        records.append(StepRecord(name, attempt, reason is None, out, reason))
        if reason is not None:
            return ChainResult(out, False, name, records)
        x = out
    return ChainResult(x, True, None, records)


# ---- 2. routing ------------------------------------------------------------------------------
@dataclass
class Routed:
    label: str
    output: str


def route(x: str, classify: Callable[[str], str], handlers: dict[str, Step], default: str) -> Routed:
    """Classify the input, then hand it to one specialised handler (unknown labels go to default)."""
    label = classify(x)
    if label not in handlers:
        label = default
    return Routed(label, handlers[label](x))


# ---- 3. parallelisation: sectioning and voting ----------------------------------------------
def parallel(x: str, branches: dict[str, Step], max_workers: int = 8) -> dict[str, str]:
    """Run independent branches on the same input at the same time. Results keep branch order."""
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(branches)))) as pool:
        futures = {name: pool.submit(fn, x) for name, fn in branches.items()}
        return {name: f.result() for name, f in futures.items()}


def vote(x: str, step: Step, n: int, normalize: Callable[[str], str] = str.strip, max_workers: int = 8) -> tuple[str, Counter]:
    """Sample the same step n times and return the most common (normalised) answer."""
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, n))) as pool:
        answers = [normalize(a) for a in pool.map(lambda _: step(x), range(n))]
    counts = Counter(answers)
    return counts.most_common(1)[0][0], counts


# ---- 4. orchestrator-workers ----------------------------------------------------------------
@dataclass
class Orchestrated:
    subtasks: list[str]
    results: list[tuple[str, str]]
    output: str


def orchestrate(task: str, plan: Callable[[str], list[str]], work: Step,
                synthesize: Callable[[str, list[tuple[str, str]]], str], max_workers: int = 4, max_subtasks: int = 8) -> Orchestrated:
    """A planner decides the subtasks at run time (unlike `parallel`, whose branches are fixed in code),
    workers run them concurrently, and a synthesiser combines the results."""
    subtasks = plan(task)[:max_subtasks]  # cap the fan-out: the planner is a model and can overdo it
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(subtasks) or 1))) as pool:
        outputs = list(pool.map(work, subtasks))
    results = list(zip(subtasks, outputs, strict=True))
    return Orchestrated(subtasks, results, synthesize(task, results))


# ---- 5. evaluator-optimizer -----------------------------------------------------------------
@dataclass
class Optimized:
    output: str
    approved: bool
    rounds: int
    history: list[tuple[str, str]] = field(default_factory=list)  # (draft, feedback)


def evaluate_optimize(task: str, generate: Callable[[str, str | None], str],
                      evaluate: Callable[[str, str], tuple[bool, str]], max_rounds: int = 3) -> Optimized:
    """generate(task, feedback) -> draft; evaluate(task, draft) -> (approved, feedback).
    Loop until the evaluator approves or the round budget is spent; return the last draft either way."""
    feedback: str | None = None
    history: list[tuple[str, str]] = []
    draft = ""
    for rnd in range(1, max_rounds + 1):
        draft = generate(task, feedback)
        approved, feedback = evaluate(task, draft)
        history.append((draft, feedback))
        if approved:
            return Optimized(draft, True, rnd, history)
    return Optimized(draft, False, max_rounds, history)


# ---- 6. durable workflows with human approval -----------------------------------------------
class ApprovalNeeded(Exception):
    def __init__(self, key: str, summary: str) -> None:
        super().__init__(f"approval needed: {key}")
        self.key, self.summary = key, summary


class Rejected(Exception):
    pass


@dataclass
class WorkflowRun:
    id: str
    workflow: str
    status: str  # running | waiting | done | rejected | failed
    state: dict
    done_steps: list[str] = field(default_factory=list)
    waiting: dict | None = None  # {"key", "summary", "since"} while status == "waiting"
    decisions: dict = field(default_factory=dict)  # approval key -> {"approved": bool, "by": str, "note": str}
    error: str | None = None


class Context:
    """What a step can do besides reading and writing state: ask a human."""

    def __init__(self, run: WorkflowRun) -> None:
        self.run = run

    def approve(self, key: str, summary: str) -> None:
        """Pause here until a human decides. Returns if approved, raises Rejected if not."""
        decision = self.run.decisions.get(key)
        if decision is None:
            raise ApprovalNeeded(key, summary)
        if not decision["approved"]:
            raise Rejected(f"{key} rejected by {decision.get('by', '?')}: {decision.get('note', '')}")


class DurableWorkflow:
    """Fixed steps over a JSON state, saved after every step, so a run survives restarts and can wait
    days for a human. Completed steps never re-run on resume; a step that crashed half-way does re-run,
    so steps must be idempotent (lesson 39's at-least-once rule)."""

    def __init__(self, name: str, steps: list[tuple[str, Callable[[dict, Context], None]]], store: Path,
                 clock: Callable[[], float] = time.time) -> None:
        self.name, self.steps, self.store, self.clock = name, steps, store, clock
        store.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id: str) -> Path:
        return self.store / f"{run_id}.json"

    def _save(self, run: WorkflowRun) -> None:
        tmp = self._path(run.id).with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(run), indent=1))
        tmp.replace(self._path(run.id))  # atomic rename: a crash never leaves half a file

    def get(self, run_id: str) -> WorkflowRun:
        return WorkflowRun(**json.loads(self._path(run_id).read_text()))

    def start(self, inputs: dict) -> WorkflowRun:
        run = WorkflowRun(uuid.uuid4().hex[:12], self.name, "running", dict(inputs))
        self._save(run)
        return self._advance(run)

    def decide(self, run_id: str, approved: bool, by: str, note: str = "") -> WorkflowRun:
        run = self.get(run_id)
        if run.status != "waiting" or not run.waiting:
            raise ValueError(f"run {run_id} is not waiting for a decision (status {run.status})")
        run.decisions[run.waiting["key"]] = {"approved": approved, "by": by, "note": note, "at": self.clock()}
        run.status, run.waiting = "running", None
        self._save(run)
        return self._advance(run)

    def _advance(self, run: WorkflowRun) -> WorkflowRun:
        ctx = Context(run)
        for name, fn in self.steps:
            if name in run.done_steps:
                continue
            try:
                fn(run.state, ctx)
            except ApprovalNeeded as need:
                run.status = "waiting"
                run.waiting = {"key": need.key, "summary": need.summary, "since": self.clock(), "step": name}
                self._save(run)
                return run
            except Rejected as exc:
                run.status, run.error = "rejected", str(exc)
                self._save(run)
                return run
            except Exception as exc:  # noqa: BLE001 - record and stop; resume() can retry later
                run.status, run.error = "failed", f"{name}: {type(exc).__name__}: {exc}"
                self._save(run)
                return run
            run.done_steps.append(name)
            self._save(run)
        run.status = "done"
        self._save(run)
        return run

    def retry(self, run_id: str) -> WorkflowRun:
        """Resume a failed run from the step that failed."""
        run = self.get(run_id)
        if run.status != "failed":
            raise ValueError(f"run {run_id} has status {run.status}")
        run.status, run.error = "running", None
        return self._advance(run)

    def waiting_longer_than(self, seconds: float) -> list[WorkflowRun]:
        """Runs stuck on a human for too long: remind someone, escalate, or auto-reject."""
        now = self.clock()
        runs = [self.get(p.stem) for p in self.store.glob("*.json")]
        return [r for r in runs if r.status == "waiting" and r.waiting and now - r.waiting["since"] > seconds]


# ---- demo -------------------------------------------------------------------------------------
def _demo() -> None:  # pragma: no cover - exercised by hand and in the lesson
    import random
    import tempfile

    rng = random.Random(0)

    print("== chain: 5 steps, each right 90% of the time; a gate catches 90% of bad outputs")

    def flaky(p: float) -> Step:
        return lambda x: x + (".ok" if rng.random() < p else ".BAD")

    def gate(out: str) -> str | None:
        return "bad step output" if out.endswith(".BAD") and rng.random() < 0.9 else None

    for label, g, retries in (("no gates", None, 0), ("gates, no retry", gate, 0), ("gates + 1 retry", gate, 1)):
        trials, correct, reported_ok, silent = 10_000, 0, 0, 0
        for _ in range(trials):
            res = chain([(f"s{i}", flaky(0.9), g) for i in range(5)], "in", retries=retries)
            good = res.ok and ".BAD" not in res.output
            correct += good
            reported_ok += res.ok
            silent += res.ok and not good
        print(f"  {label:<16} correct {correct / trials:.3f}   reported ok {reported_ok / trials:.3f}   "
              f"wrong but reported ok {silent / trials:.3f}")

    print("== parallel vs sequential: 4 independent 0.2 s calls")
    def slow_call(x: str) -> str:
        time.sleep(0.2)
        return x

    slow: dict[str, Step] = {f"section{i}": slow_call for i in range(4)}
    t = time.perf_counter()
    for fn in slow.values():
        fn("x")
    seq = time.perf_counter() - t
    t = time.perf_counter()
    parallel("x", slow)
    print(f"  sequential {seq:.2f}s   parallel {time.perf_counter() - t:.2f}s")

    print("== evaluator-optimizer: drafts right 40% of the time; revisions after feedback 70%")
    for rounds in (1, 2, 3, 5):
        ok = calls = 0
        for _ in range(10_000):
            def gen(task: str, fb: str | None) -> str:
                return "good" if rng.random() < (0.7 if fb else 0.4) else "bad"

            def ev(task: str, d: str) -> tuple[bool, str]:
                return (d == "good", "" if d == "good" else "fix the second paragraph")

            r = evaluate_optimize("t", gen, ev, max_rounds=rounds)
            ok += r.approved
            calls += 2 * r.rounds
        print(f"  max_rounds={rounds}: approved {ok / 10_000:.3f}, model calls per task {calls / 10_000:.2f}")

    print("== durable workflow with a human approval")
    store = Path(tempfile.mkdtemp())
    sent: list[str] = []

    def draft(state: dict, ctx: Context) -> None:
        state["email"] = f"Hi {state['customer']}, your refund of ${state['amount']} is approved."

    def approval(state: dict, ctx: Context) -> None:
        if state["amount"] > 100:
            ctx.approve("refund", f"Refund ${state['amount']} to {state['customer']}")

    def send(state: dict, ctx: Context) -> None:
        if state.get("sent_id") is None:  # idempotent: a re-run after a crash must not send twice
            sent.append(state["email"])
            state["sent_id"] = f"msg-{len(sent)}"

    wf = DurableWorkflow("refund", [("draft", draft), ("approval", approval), ("send", send)], store)
    small = wf.start({"customer": "Ana", "amount": 40})
    big = wf.start({"customer": "Raj", "amount": 450})
    print(f"  $40:  {small.status}, steps {small.done_steps}")
    print(f"  $450: {big.status}, waiting on {big.waiting['summary'] if big.waiting else None!r}, steps {big.done_steps}")
    big = wf.decide(big.id, approved=True, by="ops@example", note="verified order")
    print(f"  after approval: {big.status}, steps {big.done_steps}, emails sent {len(sent)}")


if __name__ == "__main__":  # pragma: no cover
    _demo()

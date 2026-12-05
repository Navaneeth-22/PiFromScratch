"""Lesson 46: workflow patterns."""

from __future__ import annotations

import time

from hermes_lite.fakes import FunctionModel, last_user
from hermes_lite.workflows import (
    Context,
    DurableWorkflow,
    ask,
    chain,
    evaluate_optimize,
    orchestrate,
    parallel,
    route,
    vote,
)


def test_chain_stops_at_a_failing_gate_and_retries():
    good = chain([("outline", lambda x: x + "+outline", None), ("write", lambda x: x + "+text", None)], "topic")
    assert good.ok and good.output == "topic+outline+text" and good.failed_at is None
    flaky = iter(["BAD", "fixed"])
    retried = chain([("write", lambda x: next(flaky), lambda o: "bad" if o == "BAD" else None)], "t", retries=1)
    assert retried.ok and retried.records[0].attempts == 2
    outputs = iter(["BAD", "BAD"])
    res = chain([("write", lambda x: next(outputs), lambda o: "bad" if o == "BAD" else None),
                 ("polish", lambda x: "should not run", None)], "t", retries=1)
    assert not res.ok and res.failed_at == "write" and res.records[0].attempts == 2
    assert len(res.records) == 1  # the bad output never reached the next step


def test_route_falls_back_to_default():
    handlers = {"billing": lambda x: "billing:" + x, "general": lambda x: "general:" + x}
    assert route("refund me", lambda x: "billing", handlers, "general").output == "billing:refund me"
    assert route("hi", lambda x: "astrology", handlers, "general").label == "general"


def test_parallel_runs_concurrently_and_keeps_order():
    branches = {f"b{i}": (lambda x, i=i: (time.sleep(0.2), f"{x}{i}")[1]) for i in range(4)}
    t = time.perf_counter()
    out = parallel("x", branches)
    assert time.perf_counter() - t < 0.6
    assert list(out) == ["b0", "b1", "b2", "b3"] and out["b2"] == "x2"


def test_vote_returns_the_mode():
    answers = iter(["42", " 42", "41", "42 ", "7"])
    best, counts = vote("q", lambda x: next(answers), n=5, max_workers=1)
    assert best == "42" and counts["42"] == 3


def test_orchestrate_caps_fanout_and_synthesises():
    res = orchestrate("research", plan=lambda t: [f"q{i}" for i in range(20)], work=str.upper,
                      synthesize=lambda t, rs: "|".join(r for _, r in rs), max_subtasks=3)
    assert res.subtasks == ["q0", "q1", "q2"] and res.output == "Q0|Q1|Q2"


def test_evaluate_optimize_uses_feedback_until_approved():
    seen = []

    def gen(task, fb):
        seen.append(fb)
        return "v2" if fb else "v1"

    res = evaluate_optimize("t", gen, lambda t, d: (d == "v2", "too long"), max_rounds=3)
    assert res.approved and res.rounds == 2 and seen == [None, "too long"]
    stuck = evaluate_optimize("t", lambda t, fb: "v1", lambda t, d: (False, "no"), max_rounds=2)
    assert not stuck.approved and stuck.rounds == 2 and stuck.output == "v1"


def test_ask_works_with_any_model():
    model = FunctionModel(lambda msgs, tools: last_user(msgs).upper())
    assert ask(model, "be loud", "hello") == "HELLO" and model.calls == 1


def test_durable_workflow_pauses_for_approval_and_resumes(tmp_path):
    effects = []

    def prepare(state, ctx: Context):
        state["plan"] = f"delete {state['n']} rows"

    def gate(state, ctx: Context):
        ctx.approve("delete", state["plan"])

    def act(state, ctx: Context):
        effects.append(state["plan"])

    wf = DurableWorkflow("cleanup", [("prepare", prepare), ("gate", gate), ("act", act)], tmp_path)
    run = wf.start({"n": 500})
    assert run.status == "waiting" and run.done_steps == ["prepare"] and effects == []
    # A different process (a new DurableWorkflow over the same store) picks it up later.
    wf2 = DurableWorkflow("cleanup", [("prepare", prepare), ("gate", gate), ("act", act)], tmp_path)
    run = wf2.decide(run.id, approved=True, by="alice")
    assert run.status == "done" and effects == ["delete 500 rows"]
    rejected = wf.decide(wf.start({"n": 9}).id, approved=False, by="bob", note="too risky")
    assert rejected.status == "rejected" and "too risky" in rejected.error and len(effects) == 1


def test_failed_step_is_retried_from_where_it_stopped(tmp_path):
    calls = {"a": 0, "b": 0}

    def a(state, ctx):
        calls["a"] += 1

    def b(state, ctx):
        calls["b"] += 1
        if calls["b"] == 1:
            raise TimeoutError("provider timeout")

    wf = DurableWorkflow("w", [("a", a), ("b", b)], tmp_path)
    run = wf.start({})
    assert run.status == "failed" and "TimeoutError" in run.error
    assert wf.retry(run.id).status == "done" and calls == {"a": 1, "b": 2}  # a did not re-run


def test_waiting_runs_are_found_for_escalation(tmp_path):
    clock = [1000.0]
    wf = DurableWorkflow("w", [("g", lambda s, c: c.approve("k", "ok?"))], tmp_path, clock=lambda: clock[0])
    run = wf.start({})
    clock[0] += 3600
    assert [r.id for r in wf.waiting_longer_than(1800)] == [run.id]
    assert wf.waiting_longer_than(7200) == []

"""Measured demos for Part 11 (lessons 62-67). Every number the lessons quote comes from this output.

    uv run python -m hermes_lite.graph

Models are scripted FunctionModels, so counts (model calls, supersteps, tokens) are exact and repeatable;
wall-clock times come from sleeps standing in for model latency.
"""

from __future__ import annotations

import json
import operator
import time
from collections.abc import Callable, Iterator
from typing import Annotated, Any, TypedDict

from hermes_lite.fakes import FunctionModel, last_user, system_text, tool_call
from hermes_lite.graph import (
    START,
    Command,
    GraphRecursionError,
    InvalidUpdateError,
    MemorySaver,
    StateGraph,
    interrupt,
)
from hermes_lite.graph import patterns as P
from hermes_lite.multiagent import simple_tool


def _supersteps(app: Any, inp: dict[str, Any], config: dict[str, Any] | None = None) -> tuple[int, int, dict[str, Any]]:
    """(supersteps, node runs, final state) from the debug stream."""
    steps = tasks = 0
    final: dict[str, Any] = {}
    for mode, payload in app.stream(inp, config, mode=["debug", "values"]):
        if mode == "debug" and payload["type"] == "checkpoint" and payload["step"] >= 0:
            steps += 1
        elif mode == "debug" and payload["type"] == "task":
            tasks += 1
        elif mode == "values":
            final = payload
    return steps, tasks, final


def demo_loop() -> None:
    print("== lesson 62: the agent loop as a graph")
    script: Iterator[Any] = iter([
        {"tool_calls": [tool_call("search", q="graph engines")]},
        {"tool_calls": [tool_call("read", url="doc-1")]},
        {"tool_calls": [tool_call("read", url="doc-2")]},
        "Graph engines run nodes in supersteps.",
    ])
    model = FunctionModel(lambda m, t: next(script))
    tools = [simple_tool("search", "search", lambda q: "doc-1, doc-2", q="query"),
             simple_tool("read", "read a doc", lambda url: f"text of {url}", url="url")]
    steps, tasks, final = _supersteps(P.react_agent(model, tools), {"messages": [{"role": "user", "content": "explain"}]})
    print(f"  react graph: {steps} supersteps, {tasks} node runs, {model.calls} model calls, stop_reason={final['stop_reason']}")

    def stubborn(m: list[dict], t: Any) -> Any:
        return "best effort" if t is None else {"tool_calls": [tool_call("search", q="the same thing")]}

    search = [simple_tool("search", "search", lambda q: "no results", q="query")]
    cases: list[tuple[str, dict[str, Any]]] = [
        ("no guards (max_steps=100, repeat_limit=100)", {"max_steps": 100, "repeat_limit": 100}),
        ("max_steps=6", {"max_steps": 6, "repeat_limit": 100}),
        ("loop detection, repeat_limit=3", {"max_steps": 100, "repeat_limit": 3}),
    ]
    for label, kwargs in cases:
        m = FunctionModel(stubborn)
        try:
            out = P.react_agent(m, search, **kwargs).invoke({"messages": [{"role": "user", "content": "x"}]})
            print(f"  stuck agent, {label}: stop_reason={out['stop_reason']}, model calls {m.calls}")
        except GraphRecursionError:
            print(f"  stuck agent, {label}: GraphRecursionError at recursion_limit=25, model calls {m.calls}")


class S(TypedDict):
    notes: Annotated[list, operator.add]
    summary: str


def demo_supersteps() -> None:
    print("== lesson 63: supersteps, joins and reducers")
    join_runs: list[int] = []

    def branch(name: str):
        def fn(s: S) -> dict:
            time.sleep(0.2)
            return {"notes": [name]}
        return fn

    g = StateGraph(S)
    g.add_node("split", lambda s: {})
    for n in ("legal", "finance", "security"):
        g.add_node(n, branch(n))
        g.add_edge("split", n)
    def decide(s: S) -> dict:
        join_runs.append(1)
        return {"summary": f"{len(s['notes'])} reviews"}

    g.add_node("decide", decide)
    g.add_edge(START, "split")
    g.add_edge(["legal", "finance", "security"], "decide")
    t = time.perf_counter()
    steps, tasks, out = _supersteps(g.compile(), {"notes": []})
    print(f"  3 reviews of 0.2 s each: {time.perf_counter() - t:.2f}s in parallel (0.60s one after another); "
          f"{steps} supersteps, join ran {len(join_runs)} time: {out['summary']}")

    bad = StateGraph(S)
    bad.add_node("a", lambda s: {"summary": "a"})
    bad.add_node("b", lambda s: {"summary": "b"})
    bad.add_edge(START, "a")
    bad.add_edge(START, "b")
    try:
        bad.compile().invoke({})
    except InvalidUpdateError as exc:
        print(f"  two parallel writes to a last-value key: InvalidUpdateError ({str(exc)[:46]}...)")

    def work(item: str) -> str:
        time.sleep(0.1)
        return item.upper()

    mr = P.map_reduce(lambda t: t.split(), work, lambda t, rs: " ".join(rs))
    t = time.perf_counter()
    steps, tasks, out = _supersteps(mr, {"task": "one two three four five six seven eight"})
    print(f"  map-reduce over 8 items (0.1 s each): {time.perf_counter() - t:.2f}s, {steps} supersteps, "
          f"{tasks} node runs, answer starts {out['answer'][:13]!r}")


def demo_durability() -> None:
    print("== lesson 64: checkpoints and durable execution")
    calls = {"n": 0, "crash": True}

    class Pipe(TypedDict):
        done: Annotated[list, operator.add]

    def step(i: int):
        def fn(s: Pipe) -> dict:
            calls["n"] += 1  # one model call per step
            if i == 5 and calls["crash"]:
                calls["crash"] = False
                raise ConnectionError("provider 503")
            return {"done": [i]}
        return fn

    def build() -> StateGraph:
        g = StateGraph(Pipe)
        for i in range(1, 7):
            g.add_node(f"s{i}", step(i))
            g.add_edge(START if i == 1 else f"s{i - 1}", f"s{i}")
        return g

    # Without a checkpointer the only recovery is to start again.
    try:
        build().compile().invoke({"done": []})
    except ConnectionError:
        build().compile().invoke({"done": []})
    no_cp = calls["n"]
    calls.update(n=0, crash=True)
    saver = MemorySaver()
    app = build().compile(checkpointer=saver)
    try:
        app.invoke({"done": []}, {"thread_id": "job"})
    except ConnectionError:
        pass
    waiting = app.get_state({"thread_id": "job"})
    out = app.invoke(None, {"thread_id": "job"})
    print(f"  6-step pipeline, crash in step 5: restart from scratch = {no_cp} model calls; "
          f"resume from checkpoint = {calls['n']} (next was {waiting.next}, finished {out['done'] == [1, 2, 3, 4, 5, 6]})")
    history = app.get_state_history({"thread_id": "job"})
    print(f"  checkpoints on the thread: {len(history)} (sources: {', '.join(sorted({h.metadata['source'] for h in history}))})")

    after_s3 = next(h for h in history if h.next == ("s4",))
    fork = app.update_state(after_s3.config, {"done": [99]})
    forked = app.invoke(None, fork)
    print(f"  time travel: fork after s3 with an extra item -> {forked['done']}; the original branch still ends with "
          f"{app.get_state({'thread_id': 'job', 'checkpoint_id': out and history[0].config['checkpoint_id']}).values['done']}")


def demo_hitl() -> None:
    print("== lesson 65: human in the loop")
    runs = {"before": 0, "after": 0}

    class R(TypedDict):
        amount: int
        status: str

    def approve(s: R) -> dict:
        runs["before"] += 1
        if s["amount"] <= 100:
            return {"status": "auto-approved"}
        decision = interrupt({"question": f"Refund ${s['amount']}?"})
        runs["after"] += 1
        return {"status": "refunded" if decision.get("approved") else "declined"}

    app = StateGraph(R).add_node("approve", approve).add_edge(START, "approve").compile(checkpointer=MemorySaver())
    small = app.invoke({"amount": 40, "status": ""}, {"thread_id": "r1"})
    paused = app.invoke({"amount": 250, "status": ""}, {"thread_id": "r2"})
    print(f"  $40: {small['status']} (no pause);  $250: paused with {paused['__interrupt__'][0]['value']}")
    out = app.invoke(Command(resume={"approved": True}), {"thread_id": "r2"})
    print(f"  resumed: {out['status']}; code before interrupt() ran {runs['before'] - 1} times for the $250 refund, "
          f"after it {runs['after']} time")


def demo_architectures() -> None:
    print("== lesson 66: the same work, different architectures")

    def planner_fn(messages: list[dict], tools: Any) -> str:
        if "plan tasks" in system_text(messages):
            return json.dumps({"steps": [f"step {i}" for i in range(1, 6)]})
        u = last_user(messages)
        if "Remaining plan: []" in u:
            return json.dumps({"action": "finish", "answer": "done"})
        if "ERROR" in u.splitlines()[-2]:
            return json.dumps({"action": "replan", "steps": ["step 3 (retry)", "step 4", "step 5"]})
        return json.dumps({"action": "continue"})

    for every in (True, False):
        failed = {"once": True}

        def execute(step: str, done: list[dict], failed: dict = failed) -> str:
            if step == "step 3" and failed["once"]:
                failed["once"] = False
                raise TimeoutError("tool timeout")
            return f"ok {step}"

        m = FunctionModel(planner_fn)
        out = P.plan_execute(m, execute, replan_every_step=every).invoke({"task": "five-step job"})
        label = "replan after every step" if every else "replan only on failure"
        print(f"  plan-and-execute, {label}: {m.calls} model calls, {m.tokens} tokens, "
              f"{len(out['done'])} steps run, answer={out['answer']!r}")

    def boss(messages: list[dict], tools: Any) -> str:
        notes = last_user(messages)
        for w in ("researcher", "analyst", "writer"):
            if f"[{w}]" not in notes:
                return json.dumps({"next": w, "instruction": f"do the {w} part"})
        return json.dumps({"next": "FINISH", "answer": "report"})

    m = FunctionModel(boss)
    def worker(name: str) -> Callable[[str, list[dict]], str]:
        return lambda instruction, notes: f"{name} output"

    workers = {w: (f"the {w}", worker(w)) for w in ("researcher", "analyst", "writer")}
    P.supervisor(m, workers).invoke({"task": "write a report"})
    print(f"  supervisor over 3 workers: {m.calls} coordinator model calls, {m.tokens} coordinator tokens; "
          f"a fixed researcher->analyst->writer graph: 0")


def demo_mermaid() -> None:
    print("== lesson 67: the deep-research graph, drawn")
    app = P.deep_research(FunctionModel(lambda m, t: "{}"), lambda q: [], checkpointer=MemorySaver())
    print(app.to_mermaid())


if __name__ == "__main__":
    demo_loop()
    demo_supersteps()
    demo_durability()
    demo_hitl()
    demo_architectures()
    demo_mermaid()

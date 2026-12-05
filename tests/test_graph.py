"""Part 10: graph engineering. The engine (supersteps, reducers, joins, Send, Command, checkpoints, interrupts,
retries, streaming) and the architectures built on it. No network: models are scripted FunctionModels."""

from __future__ import annotations

import json
import operator
import threading
import time
from typing import Annotated, TypedDict

import pytest

from hermes_lite.fakes import FunctionModel, last_user, system_text, tool_call
from hermes_lite.graph import (
    END,
    START,
    Command,
    GraphRecursionError,
    InvalidUpdateError,
    MemorySaver,
    RetryPolicy,
    SQLiteSaver,
    StateGraph,
    add_messages,
    emit,
    interrupt,
)
from hermes_lite.graph import patterns as P
from hermes_lite.multiagent import Tool, simple_tool
from hermes_lite.tracing import InMemoryExporter, get_tracer


class S(TypedDict):
    topic: str
    notes: Annotated[list, operator.add]
    summary: str
    count: Annotated[int, operator.add]


def cfg(t: str) -> dict:
    return {"thread_id": t}


# ---- lesson 55: nodes, edges, loops and termination ---------------------------------------------
def test_conditional_loop_exits_and_recursion_limit_catches_runaways():
    g = StateGraph(S)
    g.add_node("step", lambda s: {"count": 1, "notes": [f"round {s.get('count', 0) + 1}"]})
    g.add_edge(START, "step")
    g.add_conditional_edges("step", lambda s: END if s["count"] >= 3 else "step", ["step", END])
    out = g.compile().invoke({"topic": "x"})
    assert out["count"] == 3 and out["notes"] == ["round 1", "round 2", "round 3"]

    with pytest.raises(GraphRecursionError):
        g.compile().invoke({"topic": "x"}, {"recursion_limit": 2})


def test_build_time_validation():
    g = StateGraph(S)
    g.add_node("a", lambda s: {})
    with pytest.raises(ValueError, match="no entry point"):
        g.compile()
    g.add_edge(START, "a")
    g.add_edge("a", "missing")
    with pytest.raises(ValueError, match="unknown node"):
        g.compile()

    loop = StateGraph(S)
    loop.add_node("a", lambda s: {})
    loop.add_node("b", lambda s: {})
    loop.add_edge(START, "a")
    loop.add_edge("a", "b")
    loop.add_edge("b", "a")  # no way out at all
    with pytest.raises(ValueError, match="never reach END"):
        loop.compile()

    orphan = StateGraph(S)
    orphan.add_node("a", lambda s: {})
    orphan.add_node("lonely", lambda s: {})
    orphan.add_edge(START, "a")
    with pytest.raises(ValueError, match="unreachable"):
        orphan.compile()

    with pytest.raises(ValueError, match="checkpointer"):
        StateGraph(S).add_node("a", lambda s: {}).add_edge(START, "a").compile(interrupt_before=["a"])


def test_node_must_return_an_update():
    g = StateGraph(S).add_node("a", lambda s: 42).add_edge(START, "a")
    with pytest.raises(TypeError, match="dict of state updates"):
        g.compile().invoke({"topic": "x"})


# ---- lesson 56: state, reducers, supersteps -----------------------------------------------------
def test_parallel_branches_run_concurrently_and_join_waits_for_all():
    seen_by_join = []

    def slow(name, delay):
        def fn(s):
            time.sleep(delay)
            return {"notes": [name]}
        return fn

    g = StateGraph(S)
    g.add_node("fanout", lambda s: {})
    g.add_node("a", slow("a", 0.2))
    g.add_node("b", slow("b", 0.2))
    g.add_node("b2", slow("b2", 0.0))  # b's branch has an extra step
    g.add_node("join", lambda s: seen_by_join.append(list(s["notes"])) or {"summary": "+".join(s["notes"])})
    g.add_edge(START, "fanout")
    g.add_edge("fanout", "a")
    g.add_edge("fanout", "b")
    g.add_edge("b", "b2")
    g.add_edge(["a", "b2"], "join")
    g.add_edge("join", END)
    t0 = time.perf_counter()
    out = g.compile().invoke({"topic": "x"})
    assert time.perf_counter() - t0 < 0.38  # a and b overlapped
    assert seen_by_join == [["a", "b", "b2"]]  # join ran once, after BOTH branches, with every note
    assert out["summary"] == "a+b+b2"


def test_two_writers_of_a_last_value_key_is_an_error():
    g = StateGraph(S)
    g.add_node("a", lambda s: {"summary": "from a"})
    g.add_node("b", lambda s: {"summary": "from b"})
    g.add_edge(START, "a")
    g.add_edge(START, "b")
    with pytest.raises(InvalidUpdateError, match="both wrote 'summary'"):
        g.compile().invoke({"topic": "x"})
    bad = StateGraph(S).add_node("a", lambda s: {"nope": 1}).add_edge(START, "a")
    with pytest.raises(InvalidUpdateError, match="unknown key"):
        bad.compile().invoke({"topic": "x"})


def test_add_messages_appends_replaces_and_removes():
    msgs = add_messages([], [{"id": "1", "role": "user", "content": "hi"}, {"id": "2", "role": "assistant", "content": "draft"}])
    msgs = add_messages(msgs, [{"id": "2", "role": "assistant", "content": "final"}, {"role": "user", "content": "thanks"}])
    assert [m["content"] for m in msgs] == ["hi", "final", "thanks"]
    msgs = add_messages(msgs, {"id": "1", "role": "__remove__"})
    assert [m["content"] for m in msgs] == ["final", "thanks"]


def test_send_map_reduce_keeps_order_and_handles_zero_items():
    graph = P.map_reduce(split=lambda t: t.split(), work=lambda w: w.upper(), combine=lambda t, rs: " ".join(rs))
    assert graph.invoke({"task": "map reduce with send"})["answer"] == "MAP REDUCE WITH SEND"
    assert graph.invoke({"task": ""})["answer"] == ""


def test_send_fanout_runs_in_one_superstep():
    events = list(P.map_reduce(lambda t: list("abcd"), lambda x: x, lambda t, r: "".join(r)).stream({"task": "x"}, mode="updates"))
    assert [list(e) for e in events] == [["split"], ["work"], ["combine"]]  # all four workers in ONE step


def test_command_updates_and_routes():
    class C(TypedDict):
        n: int
        path: Annotated[list, operator.add]

    g = StateGraph(C)
    g.add_node("triage", lambda s: Command(update={"path": ["triage"]}, goto="big" if s["n"] > 10 else "small"),
               destinations=("big", "small"))
    g.add_node("big", lambda s: {"path": ["big"]})
    g.add_node("small", lambda s: {"path": ["small"]})
    g.add_edge(START, "triage")
    app = g.compile()
    assert app.invoke({"n": 50})["path"] == ["triage", "big"]
    assert app.invoke({"n": 1})["path"] == ["triage", "small"]


def test_subgraph_returns_only_its_changes():
    class Inner(TypedDict):
        notes: Annotated[list, operator.add]
        summary: str

    inner = StateGraph(Inner)
    inner.add_node("think", lambda s: {"notes": ["inner thought"], "summary": f"{len(s['notes'])} notes seen"})
    inner.add_edge(START, "think")
    outer = StateGraph(S)
    outer.add_node("first", lambda s: {"notes": ["outer"]})
    outer.add_node("sub", inner.compile(name="inner"))
    outer.add_edge(START, "first")
    outer.add_edge("first", "sub")
    out = outer.compile().invoke({"topic": "t", "notes": ["given"]})
    assert out["notes"] == ["given", "outer", "inner thought"]  # not duplicated by the parent's reducer
    assert out["summary"] == "2 notes seen"


# ---- lesson 57: checkpoints, durable execution, time travel ---------------------------------------
def _counting_graph(calls, fail_once):
    g = StateGraph(S)

    def a(s):
        calls["a"] += 1
        return {"notes": ["a"]}

    def b(s):
        calls["b"] += 1
        if fail_once and calls["b"] == 1:
            raise ConnectionError("provider down")
        return {"notes": ["b"]}

    def done(s):
        calls["done"] += 1
        return {"summary": ",".join(sorted(s["notes"]))}

    g.add_node("a", a)
    g.add_node("b", b)
    g.add_node("done", done)
    g.add_edge(START, "a")
    g.add_edge(START, "b")
    g.add_edge(["a", "b"], "done")
    return g


def test_resume_after_a_crash_does_not_redo_finished_work(tmp_path):
    calls = {"a": 0, "b": 0, "done": 0}
    saver = SQLiteSaver(tmp_path / "cp.db")
    app = _counting_graph(calls, fail_once=True).compile(checkpointer=saver)
    with pytest.raises(ConnectionError):
        app.invoke({"topic": "x"}, cfg("job-1"))
    snap = app.get_state(cfg("job-1"))
    assert snap.next == ("b",)  # a's write was kept as a pending write; only b is left

    # "Restart the process": a brand-new graph object over the same database.
    app2 = _counting_graph(calls, fail_once=True).compile(checkpointer=SQLiteSaver(tmp_path / "cp.db"))
    out = app2.invoke(None, cfg("job-1"))
    assert out["summary"] == "a,b"
    assert calls == {"a": 1, "b": 2, "done": 1}  # a never re-ran


def test_history_time_travel_and_forking():
    class T(TypedDict):
        draft: str
        log: Annotated[list, operator.add]

    g = StateGraph(T)
    g.add_node("write", lambda s: {"draft": s["draft"] + "!", "log": ["write"]})
    g.add_node("polish", lambda s: {"draft": s["draft"].upper(), "log": ["polish"]})
    g.add_edge(START, "write")
    g.add_edge("write", "polish")
    g.add_edge("polish", END)
    app = g.compile(checkpointer=MemorySaver())
    assert app.invoke({"draft": "hello"}, cfg("t"))["draft"] == "HELLO!"

    history = app.get_state_history(cfg("t"))
    assert [h.metadata["source"] for h in history] == ["loop", "loop", "input"]
    after_write = next(h for h in history if h.next == ("polish",))
    # Fork: change the draft at that point and replay from there. The original branch is untouched.
    fork = app.update_state(after_write.config, {"draft": "bonjour!"})
    assert app.invoke(None, fork)["draft"] == "BONJOUR!"
    original = app.get_state({"thread_id": "t", "checkpoint_id": history[0].config["checkpoint_id"]})
    assert original.values["draft"] == "HELLO!"
    assert app.get_state(cfg("t")).parent_config is not None


def test_new_input_continues_the_thread_state():
    class Chat(TypedDict):
        messages: Annotated[list, add_messages]

    g = StateGraph(Chat)
    g.add_node("bot", lambda s: {"messages": [{"role": "assistant", "content": f"seen {len(s['messages'])}"}]})
    g.add_edge(START, "bot")
    app = g.compile(checkpointer=MemorySaver())
    app.invoke({"messages": [{"role": "user", "content": "hi"}]}, cfg("c"))
    out = app.invoke({"messages": [{"role": "user", "content": "again"}]}, cfg("c"))
    assert [m["content"] for m in out["messages"]] == ["hi", "seen 1", "again", "seen 3"]


def test_state_must_be_serialisable_for_sqlite(tmp_path):
    g = StateGraph({"x": None}).add_node("a", lambda s: {"x": object()}).add_edge(START, "a")
    with pytest.raises(TypeError):
        g.compile(checkpointer=SQLiteSaver(tmp_path / "x.db")).invoke({"x": 1}, cfg("t"))


# ---- lesson 58: human in the loop ------------------------------------------------------------------
def test_interrupt_before_pauses_and_resumes():
    g = StateGraph(S)
    g.add_node("draft", lambda s: {"summary": "draft v1"})
    g.add_node("send", lambda s: {"notes": [f"sent: {s['summary']}"]})
    g.add_edge(START, "draft")
    g.add_edge("draft", "send")
    app = g.compile(checkpointer=MemorySaver(), interrupt_before=["send"])
    out = app.invoke({"topic": "x"}, cfg("h"))
    assert out["__interrupt__"][0]["node"] == "send" and "notes" not in out
    app.update_state(cfg("h"), {"summary": "draft v2 (edited by a human)"})
    out = app.invoke(None, cfg("h"))
    assert out["notes"] == ["sent: draft v2 (edited by a human)"]


def test_interrupt_after():
    g = StateGraph(S)
    g.add_node("a", lambda s: {"notes": ["a"]})
    g.add_node("b", lambda s: {"notes": ["b"]})
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    app = g.compile(checkpointer=MemorySaver(), interrupt_after=["a"])
    assert app.invoke({"topic": "x"}, cfg("i"))["__interrupt__"][0]["when"] == "after"
    assert app.invoke(None, cfg("i"))["notes"] == ["a", "b"]


def test_dynamic_interrupt_reruns_the_node_and_returns_the_answer():
    runs = {"before": 0, "after": 0}

    def approve_refund(s):
        runs["before"] += 1  # runs again on resume: must be side-effect free
        decision = interrupt({"refund": 120, "customer": s["topic"]})
        runs["after"] += 1
        return {"summary": "refunded" if decision["approved"] else "declined"}

    g = StateGraph(S).add_node("approve", approve_refund).add_edge(START, "approve")
    app = g.compile(checkpointer=MemorySaver())
    out = app.invoke({"topic": "c-42"}, cfg("r"))
    assert out["__interrupt__"][0]["value"] == {"refund": 120, "customer": "c-42"}
    assert app.get_state(cfg("r")).interrupts[0]["node"] == "approve"
    out = app.invoke(Command(resume={"approved": True}), cfg("r"))
    assert out["summary"] == "refunded" and runs == {"before": 2, "after": 1}
    with pytest.raises(ValueError, match="isn't waiting"):
        app.invoke(Command(resume=True), cfg("r"))


def test_several_interrupts_in_one_node_and_in_parallel_nodes():
    def form(s):
        name = interrupt("name?")
        email = interrupt("email?")
        return {"summary": f"{name} <{email}>"}

    app = StateGraph(S).add_node("form", form).add_edge(START, "form").compile(checkpointer=MemorySaver())
    assert app.invoke({"topic": "x"}, cfg("f"))["__interrupt__"][0]["value"] == "name?"
    assert app.invoke(Command(resume="Ada"), cfg("f"))["__interrupt__"][0]["value"] == "email?"
    assert app.invoke(Command(resume="ada@example.com"), cfg("f"))["summary"] == "Ada <ada@example.com>"

    g = StateGraph(S)
    g.add_node("legal", lambda s: {"notes": [f"legal: {interrupt('ok?')}"]})
    g.add_node("finance", lambda s: {"notes": [f"finance: {interrupt('ok?')}"]})
    g.add_edge(START, "legal")
    g.add_edge(START, "finance")
    app = g.compile(checkpointer=MemorySaver())
    pending = app.invoke({"topic": "x"}, cfg("p"))["__interrupt__"]
    assert len(pending) == 2
    with pytest.raises(ValueError, match="2 interrupts are pending"):
        app.invoke(Command(resume="yes"), cfg("p"))
    out = app.invoke(Command(resume={i["task_id"]: f"yes from {i['node']}" for i in pending}), cfg("p"))
    assert sorted(out["notes"]) == ["finance: yes from finance", "legal: yes from legal"]


# ---- lesson 60: production concerns ------------------------------------------------------------------
def test_retry_policy_retries_only_what_it_should():
    attempts = []

    def flaky(s):
        attempts.append(1)
        if len(attempts) < 3:
            raise TimeoutError("slow provider")
        return {"summary": "ok"}

    slept = []
    pol = RetryPolicy(max_attempts=3, initial_interval=0.1, jitter=False, retry_on=(TimeoutError,), sleep=slept.append)
    app = StateGraph(S).add_node("call", flaky, retry=pol).add_edge(START, "call").compile()
    assert app.invoke({"topic": "x"})["summary"] == "ok" and slept == [0.1, 0.2]

    def bad_input(s):
        attempts.append(1)
        raise ValueError("bad request")

    attempts.clear()
    app = StateGraph(S).add_node("call", bad_input, retry=pol).add_edge(START, "call").compile()
    with pytest.raises(ValueError):
        app.invoke({"topic": "x"})
    assert len(attempts) == 1


def test_stream_modes_and_live_custom_events():
    gate = threading.Event()

    def worker(s):
        emit("started")
        gate.wait(2)
        return {"summary": "done"}

    app = StateGraph(S).add_node("work", worker).add_edge(START, "work").compile()
    stream = app.stream({"topic": "x"}, mode=["custom", "updates", "values"])
    assert next(stream) == ("values", {"topic": "x"})  # the input state
    mode, payload = next(stream)
    assert (mode, payload) == ("custom", {"node": "work", "event": "started"})
    assert not gate.is_set()  # it arrived while the node was still running
    gate.set()
    rest = list(stream)
    assert ("updates", {"work": {"summary": "done"}}) in rest
    assert rest[-1] == ("values", {"topic": "x", "summary": "done"})


def test_tracing_nests_nodes_under_steps_under_the_run():
    exporter = InMemoryExporter()
    get_tracer().add_exporter(exporter)
    try:
        P.map_reduce(lambda t: ["a", "b"], str.upper, lambda t, r: "".join(r)).invoke({"task": "x"})
    finally:
        get_tracer().exporters.remove(exporter)
    run = exporter.by_name("graph.run")[-1]
    steps = [s for s in exporter.by_name("graph.step") if s.parent_id == run.span_id]
    workers = [s for s in exporter.by_name("graph.node.work") if s.trace_id == run.trace_id]
    assert len(steps) == 3 and len(workers) == 2
    assert {w.parent_id for w in workers} <= {s.span_id for s in steps}


def test_mermaid():
    m = P.map_reduce(lambda t: [], str, lambda t, r: "").to_mermaid()
    assert m.startswith("flowchart TD") and "START --> split" in m and "work --> combine" in m


# ---- lesson 59: architectures ----------------------------------------------------------------------
def _tools_called(model: FunctionModel) -> int:
    return model.calls


def test_react_agent_uses_tools_then_answers():
    def fn(messages, tools):
        if not any(m["role"] == "tool" for m in messages):
            return {"tool_calls": [tool_call("lookup", city="Paris"), tool_call("lookup", city="Rome")]}
        results = [m["content"] for m in messages if m["role"] == "tool"]
        return f"Weather: {'; '.join(results)}"

    lookup = simple_tool("lookup", "weather for a city", lambda city: f"{city} sunny", city="city name")
    lookup.parallel_safe = True
    out = P.react_agent(FunctionModel(fn), [lookup]).invoke({"messages": [{"role": "user", "content": "weather?"}]})
    assert out["final"] == "Weather: Paris sunny; Rome sunny" and out["stop_reason"] == "answered"
    assert [m["role"] for m in out["messages"]] == ["user", "assistant", "tool", "tool", "assistant"]


def test_react_agent_step_budget_and_loop_detection():
    def stubborn(messages, tools):
        if tools is None:
            return "best effort answer"
        return {"tool_calls": [tool_call("search", q="same query")]}

    search = simple_tool("search", "search", lambda q: "nothing found", q="query")
    out = P.react_agent(FunctionModel(stubborn), [search], max_steps=10, repeat_limit=3).invoke(
        {"messages": [{"role": "user", "content": "find it"}]})
    assert out["stop_reason"] == "loop_detected" and out["final"] == "best effort answer" and out["steps"] == 3

    counter = iter(range(100))

    def wanderer(messages, tools):
        if tools is None:
            return "partial"
        return {"tool_calls": [tool_call("search", q=f"query {next(counter)}")]}

    out = P.react_agent(FunctionModel(wanderer), [search], max_steps=4).invoke({"messages": [{"role": "user", "content": "x"}]})
    assert out["stop_reason"] == "max_steps" and out["steps"] == 4


def test_react_agent_human_approval():
    refunds = []

    def fn(messages, tools):
        if messages[-1]["role"] == "tool":
            return f"Done: {messages[-1]['content']}"
        return {"tool_calls": [tool_call("refund", order_id="A1")]}

    refund = simple_tool("refund", "refund an order", lambda order_id: refunds.append(order_id) or f"refunded {order_id}", order_id="id")
    app = P.react_agent(FunctionModel(fn), [refund], approve=["refund"], checkpointer=MemorySaver())
    paused = app.invoke({"messages": [{"role": "user", "content": "refund A1"}]}, cfg("a"))
    assert paused["__interrupt__"][0]["value"]["tool"] == "refund" and refunds == []
    out = app.invoke(Command(resume={"approved": False, "note": "over the limit"}), cfg("a"))
    assert refunds == [] and "declined" in out["final"]

    app.invoke({"messages": [{"role": "user", "content": "refund A1 again"}]}, cfg("b"))
    out = app.invoke(Command(resume=True), cfg("b"))
    assert refunds == ["A1"] and out["final"] == "Done: refunded A1"


def test_plan_execute_replans_only_on_failure():
    def fn(messages, tools):
        sys_ = system_text(messages)
        if "plan tasks" in sys_:
            return json.dumps({"steps": ["fetch data", "analyse", "write"]})
        if "Remaining plan: []" in last_user(messages):
            return json.dumps({"action": "finish", "answer": "report written"})
        return json.dumps({"action": "replan", "steps": ["fetch data from backup", "analyse", "write"]})

    def execute(step, done):
        if step == "fetch data":
            raise ConnectionError("primary down")
        return f"ok: {step}"

    model = FunctionModel(fn)
    out = P.plan_execute(model, execute).invoke({"task": "quarterly report"})
    assert out["answer"] == "report written" and out["replans"] == 1
    assert [d["step"] for d in out["done"]] == ["fetch data", "fetch data from backup", "analyse", "write"]
    assert model.calls == 3  # plan, replan after the failure, finish: not one review per step


def test_reflection_routed_supervisor_and_handoffs():
    out = P.reflection(lambda t, d, f: (d + "x") if d else "x", lambda t, d: (len(d) >= 3, "longer"), max_rounds=5).invoke({"task": "t"})
    assert out["draft"] == "xxx" and out["rounds"] == 3
    capped = P.reflection(lambda t, d, f: "x", lambda t, d: (False, "never good"), max_rounds=2).invoke({"task": "t"})
    assert capped["rounds"] == 2 and capped["approved"] is False

    r = P.routed(lambda q: "billing" if "refund" in q else "???", {"billing": lambda q: "billing team",
                                                                     "general": lambda q: "general team"}, default="general")
    assert r.invoke({"query": "refund me"})["answer"] == "billing team"
    assert r.invoke({"query": "hello"})["answer"] == "general team"

    def boss(messages, tools):
        notes = last_user(messages)
        if "[researcher]" not in notes:
            return json.dumps({"next": "researcher", "instruction": "find facts"})
        if "[writer]" not in notes:
            return json.dumps({"next": "writer", "instruction": "write it up"})
        return json.dumps({"next": "FINISH", "answer": "final report"})

    team = P.supervisor(FunctionModel(boss), {"researcher": ("finds facts", lambda i, n: "facts"),
                                              "writer": ("writes", lambda i, n: f"report from {len(n)} notes")})
    out = team.invoke({"task": "t"})
    assert out["answer"] == "final report" and out["turns"] == 2
    assert [n["worker"] for n in out["notes"]] == ["supervisor", "researcher", "supervisor", "writer"]

    ping = P.handoffs({"a": lambda m: ("to b", "b"), "b": lambda m: ("to a", "a")}, entry="a", max_hops=4)
    out = ping.invoke({"messages": [{"role": "user", "content": "help"}]})
    assert out["hops"] == 4 and [m.get("name") for m in out["messages"][1:]] == ["a", "b", "a", "b"]


def test_deep_research_end_to_end_with_human_edit_and_flaky_search():
    flaky = {"n": 0}

    def search(q):
        flaky["n"] += 1
        if flaky["n"] == 2:
            raise TimeoutError("search API timeout")
        return [f"source about {q}"]

    def fn(messages, tools):
        sys_ = system_text(messages)
        if "sub-questions" in sys_:
            return json.dumps({"questions": ["costs", "risks", "benefits"]})
        if "Summarise" in sys_:
            return "summary [1]"
        if "Write" in sys_:
            return "report v2" if "feedback" in last_user(messages) else "report v1"
        if "Review" in sys_:
            return json.dumps({"ok": "v2" in last_user(messages), "feedback": "cite risks"})
        raise AssertionError(sys_)

    app = P.deep_research(FunctionModel(fn), search, checkpointer=MemorySaver())
    paused = app.invoke({"question": "should we adopt X?"}, cfg("dr"))
    assert paused["__interrupt__"][0]["value"]["plan"] == ["costs", "risks", "benefits"]
    out = app.invoke(Command(resume={"questions": ["costs", "risks"]}), cfg("dr"))  # the human trims the plan
    assert out["report"] == "report v2" and out["revisions"] == 2
    assert sorted(f["question"] for f in out["findings"]) == ["costs", "risks"]
    assert flaky["n"] == 3  # one timeout, retried by the node's RetryPolicy


def test_parallel_safe_flag_default():
    assert Tool("x", "", {}, str).parallel_safe is False

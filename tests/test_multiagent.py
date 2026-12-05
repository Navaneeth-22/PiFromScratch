"""Lesson 47: multi-agent systems."""

from __future__ import annotations

import threading
import time

import pytest
from openai import OpenAI

from hermes_lite.fakes import FunctionModel, system_text, tool_call
from hermes_lite.multiagent import (
    Agent,
    Blackboard,
    StaleWrite,
    Team,
    agent_as_tool,
    extractive_summary,
    simple_tool,
    supervisor,
)
from hermes_lite.resilience import Endpoint, ResilientLLM


def _support_team(model, context="full"):
    issued = []
    refund = simple_tool("refund", "Refund an order", lambda order_id: (issued.append(order_id), f"Refund issued for {order_id}")[1],
                         order_id="order number")
    agents = [Agent("triage", "Route the customer.", handoffs=["billing"]),
              Agent("billing", "Handle refunds.", tools=[refund], handoffs=["triage"])]
    return Team(model, agents, context=context), issued


def _support_model(messages, tools):
    sys, last = system_text(messages), messages[-1]
    if sys.startswith("You are the triage agent"):
        return {"tool_calls": [tool_call("transfer_to_billing", reason="refund for order 77")]}
    if last["role"] == "tool" and last["content"].startswith("Refund issued"):
        return "Refunded order 77."
    return {"tool_calls": [tool_call("refund", order_id="77")]}


def test_handoff_switches_agent_and_keeps_the_conversation():
    model = FunctionModel(_support_model)
    team, issued = _support_team(model)
    res = team.run("triage", "Refund order 77 please")
    assert res.final == "Refunded order 77." and res.agent == "billing"
    assert res.handoffs == [("triage", "billing")] and res.path() == ["triage", "billing"]
    assert issued == ["77"] and res.model_calls == 3 and res.stopped is None


def test_handoff_tool_is_offered_only_to_allowed_targets():
    seen_tools = []

    def model_fn(messages, tools):
        seen_tools.append(sorted(t["function"]["name"] for t in tools))
        return "hi"

    team, _ = _support_team(FunctionModel(model_fn))
    team.run("triage", "hello")
    assert seen_tools == [["transfer_to_billing"]]


def test_illegal_handoff_is_refused_not_followed():
    calls = iter([{"tool_calls": [tool_call("transfer_to_tech", reason="x")]}, "I'll handle it myself."])
    team, _ = _support_team(FunctionModel(lambda m, t: next(calls)))
    res = team.run("triage", "help")
    assert res.handoffs == [] and res.final == "I'll handle it myself."


def test_unknown_handoff_target_fails_at_construction():
    with pytest.raises(ValueError):
        Team(FunctionModel(lambda m, t: "x"), [Agent("a", "x", handoffs=["ghost"])])


def test_ping_pong_and_turn_budget_stop_runaway_teams():
    bounce = FunctionModel(lambda m, t: {"tool_calls": [tool_call(
        "transfer_to_" + ("b" if system_text(m).startswith("You are the a agent") else "a"), reason="not mine")]})
    res = Team(bounce, [Agent("a", "A.", handoffs=["b"]), Agent("b", "B.", handoffs=["a"])]).run("a", "q")
    assert res.stopped and "ping-pong" in res.stopped and res.model_calls == 3
    looping = FunctionModel(lambda m, t: {"tool_calls": [tool_call("noop")]})
    res = Team(looping, [Agent("a", "A.", tools=[simple_tool("noop", "nothing", lambda: "ok")])], max_turns=4).run("a", "q")
    assert res.stopped and "turn budget" in res.stopped and res.model_calls == 4


def test_calls_after_a_handoff_still_get_results():
    replies = iter([{"tool_calls": [tool_call("transfer_to_billing", reason="r"), tool_call("transfer_to_billing", reason="again")]},
                    "billing here"])
    model = FunctionModel(lambda m, t: next(replies))
    team, _ = _support_team(model)
    res = team.run("triage", "x")
    assert res.final == "billing here" and len(res.handoffs) == 1


def test_brief_context_drops_history_full_context_keeps_it():
    seen = []

    def model_fn(messages, tools):
        if system_text(messages).startswith("You are the billing agent"):
            seen.append(len(messages))
            return "ok"
        return {"tool_calls": [tool_call("transfer_to_billing", reason="refund for order 77")]}

    for ctx in ("full", "brief"):
        team, _ = _support_team(FunctionModel(model_fn), context=ctx)
        team.run("triage", "Refund order 77")
    assert seen[0] > seen[1] == 2  # brief: system + one user message carrying the handoff note


def test_supervisor_runs_workers_in_parallel_with_fresh_contexts():
    contexts = []

    def model_fn(messages, tools):
        sys, last = system_text(messages), messages[-1]
        if sys.startswith("You are the lead agent"):
            if last["role"] == "tool":
                return " + ".join(m["content"] for m in messages if m["role"] == "tool")
            return {"tool_calls": [tool_call(f"ask_{w}", brief=f"do {w}") for w in ("x", "y", "z")]}
        contexts.append(len(messages))
        return sys.split("You are the ")[1].split(" agent")[0].upper()

    model = FunctionModel(model_fn, delay=0.2)
    lead = Agent("lead", "Coordinate.", tools=[agent_as_tool(model, Agent(w, f"Do {w}."), f"ask {w}") for w in ("x", "y", "z")])
    t = time.perf_counter()
    res = supervisor(model, lead).run("lead", "go")
    assert time.perf_counter() - t < 0.75  # 3 workers x 0.2 s overlapped, plus 2 lead calls
    assert res.final == "X + Y + Z" and contexts == [2, 2, 2]  # each worker saw only system + brief


def test_team_runs_on_a_real_openai_compatible_endpoint(fake_llm):
    fake_llm.add({"tool_calls": [{"name": "transfer_to_billing", "arguments": {"reason": "refund"}}]},
                 {"tool_calls": [{"name": "refund", "arguments": {"order_id": "77"}}]},
                 {"content": "Refunded."})
    llm = ResilientLLM([Endpoint("fake", OpenAI(base_url=fake_llm.base_url, api_key="x", max_retries=0), "m")])
    team, issued = _support_team(llm)
    res = team.run("triage", "refund 77")
    assert res.final == "Refunded." and issued == ["77"]
    assert any(t["function"]["name"] == "transfer_to_billing" for t in fake_llm.requests[0]["tools"])


def test_blackboard_rejects_stale_writes():
    board = Blackboard()
    v1 = board.write("plan", "draft", "planner", expected_version=0)
    with pytest.raises(StaleWrite):
        board.write("plan", "other draft", "critic", expected_version=0)  # read before the planner wrote
    board.write("plan", "draft + review", "critic", expected_version=v1)
    assert board.read("plan").version == 2 and "[plan v2 by critic]" in board.render()


def test_blackboard_concurrent_increments_never_lose_updates():
    board = Blackboard()
    board.write("n", "0", "init", 0)

    def bump():
        for _ in range(50):
            while True:
                e = board.read("n")
                try:
                    board.write("n", str(int(e.value) + 1), "w", e.version)
                    break
                except StaleWrite:
                    continue

    threads = [threading.Thread(target=bump) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert board.read("n").value == "200"


def test_extractive_summary_respects_the_budget():
    text = "One two three. Four five six seven. Eight nine."
    assert extractive_summary(text, 5) == "One two three. Eight nine."
    assert len(extractive_summary(text * 10, 12).split()) <= 12

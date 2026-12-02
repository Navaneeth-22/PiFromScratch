"""Lessons 5 and 8-11: the agent loop end to end, against the fake LLM server."""

import json

import pytest

from hermes_lite.agent import AgentCallbacks
from hermes_lite.compression import ContextCompressor
from hermes_lite.security import unwrap


@pytest.mark.parametrize("stream", [True, False])
def test_agent_loop_runs_tools_and_returns_answer(fake_llm, make_agent, workdir, stream):
    fake_llm.add(
        {"tool_calls": [{"name": "write_file", "arguments": {"path": "hello.py", "content": "print('hi')\n"}}]},
        {"tool_calls": [{"name": "terminal", "arguments": {"command": "python3 hello.py"}}]},
        {"content": "Created hello.py and it prints hi."},
    )
    seen = []
    agent = make_agent(stream=stream, callbacks=AgentCallbacks(on_tool_start=lambda n, a: seen.append(n)), enable_review=False)

    answer = agent.run_conversation("make a hello world script and run it")

    assert answer == "Created hello.py and it prints hi."
    assert (workdir / "hello.py").exists()
    assert seen == ["write_file", "terminal"]

    # The 3rd request carried both tool results, each linked to its call id.
    third = fake_llm.requests[2]["messages"]
    calls = [m for m in third if m["role"] == "assistant" and m.get("tool_calls")]
    results = [m for m in third if m["role"] == "tool"]
    assert [c["tool_calls"][0]["id"] for c in calls] == [r["tool_call_id"] for r in results]
    assert "hi" in json.loads(unwrap(results[1]["content"]))["output"]
    assert results[1]["content"].startswith("<untrusted_data")  # spotlighted (lesson 22)
    assert fake_llm.requests[0]["tools"]  # tool schemas were sent


def test_streaming_text_and_reasoning_reach_callbacks(fake_llm, make_agent):
    fake_llm.add({"reasoning": "user wants a greeting", "content": "Hello there, friend!"})
    text, thoughts = [], []
    agent = make_agent(callbacks=AgentCallbacks(on_text=text.append, on_reasoning=thoughts.append), enable_review=False)
    agent.run_conversation("hi")
    assert "".join(text) == "Hello there, friend!" and len(text) > 1  # arrived in pieces
    assert "".join(thoughts) == "user wants a greeting"


def test_tool_errors_go_back_to_the_model(fake_llm, make_agent):
    fake_llm.add(
        {"tool_calls": [{"name": "read_file", "arguments": {"path": "nope.txt"}}]},
        {"content": "That file doesn't exist."},
    )
    make_agent(enable_review=False).run_conversation("read nope.txt")
    tool_msg = [m for m in fake_llm.requests[1]["messages"] if m["role"] == "tool"][0]
    assert "FileNotFoundError" in tool_msg["content"]


def test_iteration_limit_asks_for_a_summary(fake_llm, make_agent, cfg):
    cfg.max_iterations = 2
    fake_llm.add(
        {"tool_calls": [{"name": "terminal", "arguments": {"command": "echo 1"}}]},
        {"tool_calls": [{"name": "terminal", "arguments": {"command": "echo 2"}}]},
        {"content": "Ran out of steps; here's where I got to."},
    )
    answer = make_agent(enable_review=False).run_conversation("loop forever")
    assert answer.startswith("Ran out of steps")
    assert "tools" not in fake_llm.requests[-1]  # the summary call has no tools


def test_system_prompt_has_frozen_memory_and_skills_index(fake_llm, make_agent, stores, workdir):
    memory, skills, _ = stores
    memory.add("user", "User's name is Ada")
    skills.create("deploy", "Deploy the app", "steps")
    (workdir / "AGENTS.md").write_text("Always use tabs.")
    fake_llm.add(
        {"tool_calls": [{"name": "memory", "arguments": {"action": "add", "target": "user", "content": "Ada likes Rust"}}]},
        {"content": "Saved."},
    )
    agent = make_agent(enable_review=False)
    agent.run_conversation("remember I like Rust")

    system = fake_llm.requests[0]["messages"][0]["content"]
    assert "User's name is Ada" in system and "- deploy: Deploy the app" in system and "Always use tabs." in system
    # Frozen: the new memory is on disk, but the system prompt is byte-identical on the next request.
    assert "Ada likes Rust" in memory.entries("user")
    assert fake_llm.requests[1]["messages"][0]["content"] == system
    # ...and a new session picks it up.
    assert "Ada likes Rust" in make_agent().system_prompt


def test_sessions_are_persisted_and_resumable(fake_llm, make_agent, stores):
    _, _, sessions = stores
    fake_llm.add({"content": "The capital of France is Paris."})
    first = make_agent(enable_review=False)
    first.run_conversation("capital of France?")

    fake_llm.add({"content": "You asked about France."})
    second = make_agent(enable_review=False)
    second.resume(first.session_id)
    second.run_conversation("what did I ask?")
    sent = fake_llm.requests[-1]["messages"]
    assert [m["content"] for m in sent if m["role"] == "user"] == ["capital of France?", "what did I ask?"]
    assert len(sessions.load_messages(first.session_id)) == 4


def test_repair_history_answers_dangling_tool_calls(make_agent):
    agent = make_agent()
    agent.messages.append({"role": "assistant", "content": None, "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]})
    agent.repair_history()
    assert agent.messages[-1] == {"role": "tool", "tool_call_id": "a", "content": '{"error": "Interrupted by the user before this tool ran."}'}


def test_compression_keeps_tool_pairs_and_recent_turns(fake_llm, cfg):
    fake_llm.add({"content": "- user is building a todo app\n- created todo.py"})
    from openai import OpenAI

    from hermes_lite.resilience import Endpoint, ResilientLLM

    llm = ResilientLLM([Endpoint("fake", OpenAI(base_url=fake_llm.base_url, api_key="x", max_retries=0), "m")])
    comp = ContextCompressor(llm, context_limit=1000, keep_recent=4)
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "build a todo app"}]
    for i in range(6):
        msgs += [
            {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 2000},
            {"role": "user", "content": f"next step {i}"},
        ]
    assert comp.should_compress(msgs)
    out = comp.compress(msgs)
    assert out[0]["content"] == "sys"
    assert "CONTEXT SUMMARY" in out[1]["content"] and "todo app" in out[1]["content"]
    tail = out[3:]
    assert tail[0]["role"] == "user"  # the kept tail starts at a user turn...
    call_ids = {tc["id"] for m in tail for tc in m.get("tool_calls") or []}
    result_ids = {m["tool_call_id"] for m in tail if m["role"] == "tool"}
    assert result_ids <= call_ids  # ...so no tool result lost its call
    assert len(out) < len(msgs)


def test_learning_loop_review_saves_memory_and_skill(fake_llm, make_agent, stores):
    memory, skills, _ = stores
    # The main turn uses 5 tools (a "complex task"), which triggers a review.
    fake_llm.add(*[{"tool_calls": [{"name": "terminal", "arguments": {"command": f"echo step{i}"}}]} for i in range(5)])
    fake_llm.add({"content": "Deployed."})
    # The review fork's replies:
    fake_llm.add(
        {"tool_calls": [
            {"name": "memory", "arguments": {"action": "add", "target": "user", "content": "Deploys go to staging first"}},
            {"name": "skill_manage", "arguments": {"action": "create", "name": "deploy-app", "description": "Deploy in 5 steps", "content": "1. echo step0 ..."}},
            {"name": "terminal", "arguments": {"command": "echo sneaky"}},  # not allowed in the review
        ]},
        {"content": "Saved one memory and one skill."},
    )
    notices = []
    agent = make_agent(callbacks=AgentCallbacks(on_notice=notices.append))
    agent.run_conversation("deploy the app")

    assert "Deploys go to staging first" in memory.entries("user")
    assert "deploy-app" in [s.name for s in skills.list()]
    assert any("Skill 'deploy-app'" in n for n in notices) and any("User profile" in n for n in notices)

    review_request = fake_llm.requests[6]
    assert "BACKGROUND REVIEW" in review_request["messages"][-1]["content"]
    assert review_request["messages"][0] == fake_llm.requests[0]["messages"][0]  # same system prompt (cache-friendly)
    assert review_request["tools"] == fake_llm.requests[0]["tools"]  # same tool schemas
    refused = [m for m in fake_llm.requests[7]["messages"] if m["role"] == "tool" and "Unknown tool 'terminal'" in m["content"]]
    assert refused  # ...but terminal was refused at runtime


def test_delegate_task_runs_subagents_with_fresh_context(fake_llm, make_agent, stores):
    _, _, sessions = stores

    def parent_or_child(body):
        first_user = next(m["content"] for m in body["messages"] if m["role"] == "user")
        if first_user.startswith("You are a subagent"):
            return {"content": f"report for: {first_user.split('Task: ')[1][:12]}"}
        if any(m["role"] == "tool" for m in body["messages"]):
            return {"content": "Both subagents reported back."}
        return {"tool_calls": [{"name": "delegate_task", "arguments": {"tasks": [{"goal": "count files"}, {"goal": "read readme"}]}}]}

    fake_llm.add(*[parent_or_child] * 4)
    agent = make_agent(enable_review=False)
    answer = agent.run_conversation("investigate the repo")

    assert answer == "Both subagents reported back."
    result = json.loads([m for m in agent.messages if m["role"] == "tool"][0]["content"])
    assert {r["report"] for r in result["results"]} == {"report for: count files", "report for: read readme"}
    child_requests = [r for r in fake_llm.requests if r["messages"][1]["content"].startswith("You are a subagent")]
    assert all(len(r["messages"]) == 2 for r in child_requests)  # children start with an empty context
    assert all("delegate_task" not in json.dumps(r.get("tools", [])) for r in child_requests)  # no recursion
    assert len(sessions.list_sessions(source="subagent")) == 2

"""Lessons 23-26: MCP, the HTTP server, training data export, routing and caching."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from hermes_lite.internals.lora import LoRALinear, lora_params, train_demo
from hermes_lite.mcp_client import MCPClient, MCPError, register_mcp_tools
from hermes_lite.rag.embeddings import HashingEmbedder
from hermes_lite.routing import (
    ExactCache,
    ModelRouter,
    SemanticCache,
    cascade,
    heuristic_difficulty,
    request_key,
)
from hermes_lite.security import unwrap
from hermes_lite.tools.registry import ToolContext, registry
from hermes_lite.trajectories import (
    dpo_pairs,
    from_eval_report,
    from_sessions,
    to_sharegpt,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO_SERVER = [str(ROOT / "examples/mcp_demo_server.py")]


# ---- lesson 23: MCP ---------------------------------------------------------------------
@pytest.fixture
def mcp():
    client = MCPClient("demo", sys.executable, DEMO_SERVER).initialize()
    names = register_mcp_tools(client)
    yield client
    for n in names:
        registry.unregister(n)
    client.close()


def test_mcp_handshake_and_tools(mcp):
    assert mcp.server_info["name"] == "demo"
    assert {t["name"] for t in mcp.tools} == {"add", "word_count", "utc_now"}
    assert mcp.call_tool("add", {"a": 2, "b": 3}) == "5"
    assert "error" in json.loads(mcp.call_tool("nope", {}))  # tool errors come back as isError results


def test_mcp_tools_work_through_the_registry(mcp):
    assert registry.dispatch("mcp__demo__word_count", '{"text": "a b c"}', ToolContext()) == '{"words": 3, "lines": 1, "chars": 5}'
    assert "mcp__demo__add" in registry.names(["mcp"])


def test_agent_uses_mcp_tool_and_treats_output_as_untrusted(fake_llm, make_agent, mcp):
    fake_llm.add({"tool_calls": [{"name": "mcp__demo__add", "arguments": {"a": 20, "b": 22}}]}, {"content": "42"})
    agent = make_agent(toolsets=["mcp"], enable_review=False)
    assert agent.run_conversation("add 20 and 22") == "42"
    tool_msg = [m for m in agent.messages if m["role"] == "tool"][0]["content"]
    assert tool_msg.startswith("<untrusted_data") and unwrap(tool_msg) == "42"


def test_mcp_server_failure_is_an_error_not_a_hang(tmp_path):
    with pytest.raises(MCPError):
        MCPClient("dead", sys.executable, ["-c", "import sys; sys.exit(0)"], timeout=5).initialize()


# ---- lesson 24: HTTP server ---------------------------------------------------------------
def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((lines["event"], json.loads(lines["data"])))
    return events


@pytest.fixture
def api(cfg, workdir):
    from fastapi.testclient import TestClient

    from hermes_lite.server import ServerState, create_app

    state = ServerState(replace(cfg, stream=True), workspace=workdir, token="secret", max_concurrent=1,
                        agent_kwargs={"enable_review": False})
    client = TestClient(create_app(state))
    client.headers["Authorization"] = "Bearer secret"
    return client, state


def test_server_streams_a_turn_as_sse(fake_llm, api, workdir):
    client, state = api
    fake_llm.add({"tool_calls": [{"name": "write_file", "arguments": {"path": "a.txt", "content": "hi"}}]}, {"content": "Wrote a.txt."})
    sid = client.post("/v1/sessions").json()["session_id"]
    r = client.post(f"/v1/sessions/{sid}/messages", json={"content": "write a.txt"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    kinds = [e for e, _ in events]
    assert kinds[0] == "tool_start" and "tool_end" in kinds and kinds[-1] == "done"
    assert events[-1][1]["answer"] == "Wrote a.txt." and (workdir / "a.txt").read_text() == "hi"
    history = client.get(f"/v1/sessions/{sid}/messages").json()["messages"]
    assert [m["role"] for m in history] == ["user", "assistant", "assistant"]


def test_server_auth_and_unknown_session(api):
    client, _ = api
    assert client.post("/v1/sessions", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/v1/sessions/nope/messages", json={"content": "hi"}).status_code == 404
    assert client.get("/health").json()["status"] == "ok"


def test_server_resumes_evicted_sessions_from_the_database(fake_llm, api):
    client, state = api
    fake_llm.add({"content": "first"}, {"content": "second"})
    sid = client.post("/v1/sessions").json()["session_id"]
    client.post(f"/v1/sessions/{sid}/messages", json={"content": "one"})
    state.agents.clear()  # simulate eviction / a different replica
    r = client.post(f"/v1/sessions/{sid}/messages", json={"content": "two"})
    assert parse_sse(r.text)[-1][1]["answer"] == "second"
    sent = fake_llm.requests[-1]["messages"]
    assert [m["content"] for m in sent if m["role"] == "user"] == ["one", "two"]  # history came from the DB


def test_server_rejects_concurrent_turns_on_one_session(api):
    client, state = api
    sid = client.post("/v1/sessions").json()["session_id"]
    state.session_lock(sid).acquire()  # a turn is "in progress"
    assert client.post(f"/v1/sessions/{sid}/messages", json={"content": "hi"}).status_code == 409
    state.session_lock(sid).release()
    state.slots.acquire()  # the server is "at capacity"
    r = client.post(f"/v1/sessions/{sid}/messages", json={"content": "hi"})
    assert r.status_code == 429 and r.headers["retry-after"] == "5"
    state.slots.release()


# ---- lesson 25: training data ----------------------------------------------------------------
def test_export_sessions_and_eval_runs(fake_llm, make_agent, stores, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "k" * 20)
    _, _, sessions = stores
    fake_llm.add({"tool_calls": [{"name": "terminal", "arguments": {"command": "echo " + "k" * 20}}]}, {"content": "done"})
    make_agent(enable_review=False).run_conversation("echo my key")
    [traj] = list(from_sessions(sessions))
    assert traj[0]["content"].startswith("You are a helpful AI agent")  # private system prompt replaced
    assert "k" * 20 not in json.dumps(traj) and "<untrusted_data" not in json.dumps(traj)
    convo = to_sharegpt(traj)["conversations"]
    assert [c["from"] for c in convo] == ["system", "human", "function_call", "observation", "gpt"]

    report = {"results": [
        {"task_id": "t", "passed": True, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "right"}]},
        {"task_id": "t", "passed": False, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "wrong"}]},
    ]}
    assert len(list(from_eval_report(report))) == 1  # only passing trajectories are kept
    [pair] = list(dpo_pairs(report))
    assert pair["chosen"][0]["content"] == "right" and pair["rejected"][0]["content"] == "wrong"


def test_lora():
    import numpy as np

    W = np.random.default_rng(0).normal(size=(8, 8))
    layer = LoRALinear(W, r=2)
    x = np.ones((1, 8))
    assert np.allclose(layer(x), x @ W.T)  # B = 0: starts as the base model
    assert lora_params(4096, 4096, 16) == 131_072
    before, after = train_demo()
    assert after < before / 10


# ---- lesson 26: caching and routing ------------------------------------------------------------
def test_exact_cache(tmp_path):
    now = [0.0]
    cache = ExactCache(tmp_path / "c.db", ttl_s=10, clock=lambda: now[0])
    k1 = request_key("m", [{"role": "user", "content": "hi"}], temperature=0)
    assert k1 == request_key("m", [{"content": "hi", "role": "user"}], temperature=0)  # key order doesn't matter
    assert cache.get(k1) is None
    cache.put(k1, "hello")
    assert cache.get(k1) == "hello"
    now[0] = 11
    assert cache.get(k1) is None  # expired


def test_semantic_cache_threshold_and_scoping():
    cache = SemanticCache(HashingEmbedder(512), threshold=0.6)
    cache.store("how do I reset my password", "Go to Settings > Security.", scope="tenant-a")
    hit = cache.lookup("how can I reset my password?", scope="tenant-a")
    assert hit and hit.answer.startswith("Go to Settings")
    assert cache.lookup("how do I delete my account", scope="tenant-a") is None  # different question
    assert cache.lookup("how do I reset my password", scope="tenant-b") is None  # never leak across tenants


def test_router_and_cascade():
    assert heuristic_difficulty("what's the capital of France?") == "easy"
    assert heuristic_difficulty("Debug this race condition:\n```def f(): ...```") == "hard"
    router = ModelRouter("small", "large")
    assert router.route("hi").model == "small" and router.counts == {"cheap": 1, "strong": 0}

    answers = {"small": "maybe", "large": "42"}
    res = cascade("q", ["small", "large"], lambda m, q: answers[m], accept=lambda q, a: a.isdigit())
    assert res.answer == "42" and res.escalated and res.attempts == ["small", "large"]
    res = cascade("q", ["small", "large"], lambda m, q: "7", accept=lambda q, a: a.isdigit())
    assert res.model == "small" and not res.escalated

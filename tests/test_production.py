"""Lessons 14-16: structured outputs, resilience, tracing."""

import json

import openai
import pytest
from pydantic import BaseModel, Field

from hermes_lite.resilience import (
    AllEndpointsFailed,
    CircuitBreaker,
    Endpoint,
    ResilientLLM,
    RetryPolicy,
    TokenBucket,
)
from hermes_lite.structured import (
    StructuredOutputError,
    extract_json,
    generate_structured,
)
from hermes_lite.tracing import InMemoryExporter, Tracer, render_trace


class Ticket(BaseModel):
    category: str = Field(pattern="^(bug|feature|question)$")
    priority: int = Field(ge=1, le=5)
    summary: str


def client_for(fake):
    return openai.OpenAI(base_url=fake.base_url, api_key="x", max_retries=0)


# ---- lesson 14 ------------------------------------------------------------------
def test_extract_json_handles_fences_and_prose():
    assert extract_json('Sure! ```json\n{"a": 1}\n``` hope that helps') == '{"a": 1}'
    assert extract_json('Result: {"a": {"b": "}"}} trailing') == '{"a": {"b": "}"}}'


def test_structured_output_repairs_invalid_json(fake_llm):
    fake_llm.add(
        {"content": '{"category": "crash", "priority": 9, "summary": "app dies"}'},  # 2 schema errors
        {"content": '```json\n{"category": "bug", "priority": 5, "summary": "app dies"}\n```'},
    )
    ticket = generate_structured(client_for(fake_llm), "m", [{"role": "user", "content": "The app crashes"}], Ticket)
    assert ticket == Ticket(category="bug", priority=5, summary="app dies")
    repair = fake_llm.requests[1]["messages"][-1]["content"]
    assert "category" in repair and "priority" in repair  # the model was told exactly what was wrong
    assert fake_llm.requests[0]["response_format"] == {"type": "json_object"}


def test_structured_output_degrades_when_json_mode_unsupported(fake_llm):
    fake_llm.add({"error": 400, "message": "response_format not supported"}, {"content": '{"category": "question", "priority": 1, "summary": "how?"}'})
    ticket = generate_structured(client_for(fake_llm), "m", [{"role": "user", "content": "how?"}], Ticket)
    assert ticket.category == "question" and "response_format" not in fake_llm.requests[1]


def test_structured_output_gives_up_after_max_attempts(fake_llm):
    fake_llm.add(*[{"content": "not json"}] * 3)
    with pytest.raises(StructuredOutputError) as err:
        generate_structured(client_for(fake_llm), "m", [{"role": "user", "content": "x"}], Ticket, max_attempts=3)
    assert len(err.value.attempts) == 3


# ---- lesson 15 ------------------------------------------------------------------
def test_retries_rate_limits_honouring_retry_after(fake_llm):
    waits = []
    fake_llm.add({"error": 429, "retry_after": 0.25}, {"error": 503}, {"content": "ok"})
    llm = ResilientLLM([Endpoint("fake", client_for(fake_llm), "m")], RetryPolicy(sleep=waits.append))
    assert llm.complete([{"role": "user", "content": "hi"}]).content == "ok"
    assert waits[0] == 0.25 and len(waits) == 2  # Retry-After wins; then jittered backoff


def test_bad_requests_are_not_retried(fake_llm):
    fake_llm.add({"error": 400}, {"content": "never reached"})
    llm = ResilientLLM([Endpoint("fake", client_for(fake_llm), "m")], RetryPolicy(sleep=lambda s: None))
    with pytest.raises(openai.BadRequestError):
        llm.complete([{"role": "user", "content": "hi"}])
    assert len(fake_llm.requests) == 1


def test_fallback_to_second_provider(fake_llm):
    from tests.fake_llm import FakeLLM

    backup = FakeLLM([{"content": "from backup"}]).start()
    try:
        fake_llm.add(*[{"error": 500}] * 2)
        llm = ResilientLLM(
            [Endpoint("primary", client_for(fake_llm), "m"), Endpoint("backup", client_for(backup), "m2")],
            RetryPolicy(max_attempts=2, sleep=lambda s: None),
        )
        assert llm.complete([{"role": "user", "content": "hi"}]).content == "from backup"
        assert backup.requests[0]["model"] == "m2"
    finally:
        backup.stop()


def test_all_endpoints_failing_raises(fake_llm):
    fake_llm.add(*[{"error": 503}] * 3)
    llm = ResilientLLM([Endpoint("fake", client_for(fake_llm), "m")], RetryPolicy(max_attempts=3, sleep=lambda s: None))
    with pytest.raises(AllEndpointsFailed):
        llm.complete([{"role": "user", "content": "hi"}])


def test_full_jitter_backoff_is_bounded():
    policy = RetryPolicy(base_delay=1, max_delay=8)
    delays = [policy.delay(attempt, Exception()) for attempt in range(10) for _ in range(20)]
    assert all(0 <= d <= 8 for d in delays) and len(set(delays)) > 50  # spread out, capped


def test_circuit_breaker_opens_and_half_opens():
    now = [0.0]
    cb = CircuitBreaker(failure_threshold=3, reset_timeout=10, clock=lambda: now[0])
    for _ in range(3):
        cb.record_failure()
    assert cb.state == "open" and not cb.allow()
    now[0] = 11
    assert cb.state == "half_open" and cb.allow()
    cb.record_failure()  # the trial failed -> open again
    assert cb.state == "open"
    now[0] = 25
    cb.record_success()
    assert cb.state == "closed"


def test_token_bucket_paces_requests():
    now, slept = [0.0], []

    def sleep(s):
        slept.append(s)
        now[0] += s

    bucket = TokenBucket(rate=2, capacity=2, clock=lambda: now[0], sleep=sleep)
    for _ in range(6):
        bucket.acquire()
    assert now[0] == pytest.approx(2.0)  # burst of 2, then 4 more at 2/s


# ---- lesson 16 ------------------------------------------------------------------
def test_tracer_builds_a_tree_and_records_errors():
    exporter = InMemoryExporter()
    tracer = Tracer([exporter])
    with tracer.span("root") as root:
        with tracer.span("child", x=1):
            pass
        with pytest.raises(ValueError):
            with tracer.span("bad"):
                raise ValueError("boom")
    child, bad = exporter.by_name("child")[0], exporter.by_name("bad")[0]
    assert child.parent_id == root.span_id and child.trace_id == root.trace_id
    assert bad.status == "error" and bad.attributes["error.message"] == "boom"


def test_agent_turn_is_traced_end_to_end(fake_llm, make_agent):
    from hermes_lite.tracing import get_tracer

    exporter = InMemoryExporter()
    get_tracer().add_exporter(exporter)
    try:
        fake_llm.add(
            {"error": 429, "retry_after": 0},
            {"tool_calls": [{"name": "terminal", "arguments": {"command": "echo hi"}}]},
            {"content": "done"},
        )
        make_agent(enable_review=False).run_conversation("say hi")
    finally:
        get_tracer().exporters.remove(exporter)

    turn = exporter.by_name("agent.turn")[0]
    llm_calls = exporter.by_name("llm.chat")
    tool = exporter.by_name("tool.terminal")[0]
    assert all(s.parent_id == turn.span_id for s in llm_calls + [tool])
    assert llm_calls[0].attributes["attempts"] == 2 and llm_calls[0].events[0]["name"] == "retry"
    assert llm_calls[0].attributes["gen_ai.usage.input_tokens"] == 100  # from the streamed usage chunk
    assert turn.attributes["tool_calls"] == 1
    tree = render_trace([json.loads(json.dumps(s.__dict__, default=str)) for s in exporter.spans])
    assert "agent.turn" in tree and "└── " in tree

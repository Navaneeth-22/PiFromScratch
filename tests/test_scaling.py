"""Part 8: scaling AI systems."""

from __future__ import annotations

import asyncio
import math
import multiprocessing as mp
import threading
from collections import Counter

import openai
import pytest

from hermes_lite.scaling import capacity as cap
from hermes_lite.scaling.async_runner import AsyncTokenBucket, openai_caller, run_batch
from hermes_lite.scaling.fair_queue import FairQueue, drain_order
from hermes_lite.scaling.jobs import JobQueue, StaleLease, run_worker
from hermes_lite.scaling.limiter import InMemoryStore, SQLiteStore, TenantLimiter, TenantLimits
from tests.fake_llm import FakeLLM


class FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


# ---- lesson 36: capacity ------------------------------------------------------------------
def test_capacity_plan_worked_example():
    w = cap.Workload(1_000_000, 3000, 300, latency_s=8, cache_hit_rate=0.7)
    cp = cap.plan(w, cap.Prices(3.0, 15.0, 0.3), tpm_limit_per_key=2_000_000)
    assert cp.avg_rps == pytest.approx(11.57, abs=0.01)
    assert cp.peak_rps == pytest.approx(34.72, abs=0.01)
    assert cp.peak_concurrency == pytest.approx(277.8, abs=0.1)  # Little's law: 34.7/s x 8 s
    assert cp.peak_input_tpm == pytest.approx(6_250_000)
    assert cp.cost_per_month_no_cache == pytest.approx(405_000)  # $0.0135/request
    assert cp.cost_per_day == pytest.approx(7_830)  # 70% of input at the cached price
    assert cp.keys_needed == 4  # 6.875M tokens/min over 2M per key


def test_agent_steps_multiply_calls_and_cost():
    one = cap.plan(cap.Workload(100_000, 2000, 200, 5), cap.Prices(1, 4))
    ten = cap.plan(cap.Workload(100_000, 2000, 200, 5, calls_per_request=10), cap.Prices(1, 4))
    assert ten.peak_calls_per_min == pytest.approx(10 * one.peak_calls_per_min)
    assert ten.cost_per_request == pytest.approx(10 * one.cost_per_request)


def test_erlang_c_and_waiting():
    # One server at 50% load: M/M/1 says P(wait) = rho and Wq = rho/(1-rho) * S.
    assert cap.erlang_c(0.5, 1.0, 1) == pytest.approx(0.5)
    assert cap.mean_wait(0.5, 1.0, 1) == pytest.approx(1.0)
    assert cap.erlang_c(2.0, 1.0, 2) == 1.0 and math.isinf(cap.mean_wait(2.0, 1.0, 2))
    waits = [w for _, w in cap.utilisation_curve(service_time=1.0, servers=10)]
    assert waits == sorted(waits)  # waiting only grows with utilisation...
    assert waits[-1] > 20 * waits[len(waits) // 2]  # ...and explodes near 100%
    c = cap.slots_for_wait(arrival_rate=30, service_time=8, max_mean_wait=0.5)
    assert c > 240 and cap.mean_wait(30, 8, c) <= 0.5 < cap.mean_wait(30, 8, c - 1)


def test_pooling_beats_splitting():
    # Same total slots and load: one shared pool waits less than two separate halves.
    shared = cap.mean_wait(18, 1.0, 20)
    split = cap.mean_wait(9, 1.0, 10)
    assert shared < split


# ---- lesson 37: async concurrency ----------------------------------------------------------
@pytest.fixture
def slow_llm():
    server = FakeLLM(latency=0.1, default_reply={"content": "ok"}).start()
    yield server
    server.stop()


def _client(server: FakeLLM) -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(base_url=server.base_url, api_key="test", max_retries=0)


def test_run_batch_caps_concurrency_and_keeps_order(slow_llm):
    async def go():
        client = _client(slow_llm)
        seen = []

        async def call(item: str) -> str:
            await openai_caller(client, "fake-model")(item)
            return item.upper()

        report = await run_batch([f"q{i}" for i in range(40)], call, concurrency=8, on_result=seen.append)
        await client.close()
        return report, seen

    report, seen = asyncio.run(go())
    assert [r.output for r in report.results] == [f"Q{i}" for i in range(40)]
    assert report.errors == 0 and len(seen) == 40
    assert report.max_in_flight == 8 and slow_llm.max_in_flight <= 8
    # 40 calls of 0.1 s through 8 slots is ~0.5 s; sequential would be 4 s.
    assert report.wall_s < 2.0 and report.throughput > 20


def test_more_concurrency_more_throughput(slow_llm):
    async def go(concurrency: int) -> float:
        client = _client(slow_llm)
        report = await run_batch(["x"] * 24, openai_caller(client, "fake-model"), concurrency=concurrency)
        await client.close()
        return report.throughput

    assert asyncio.run(go(12)) > 3 * asyncio.run(go(2))


def test_run_batch_retries_rate_limits_but_not_bad_requests():
    server = FakeLLM([{"error": 429, "retry_after": 0.01}, {"error": 429, "retry_after": 0.01}, {"content": "done"}]).start()
    try:
        async def go():
            client = _client(server)
            r = await run_batch(["a"], openai_caller(client, "m"), concurrency=1)
            server.add({"error": 400})
            bad = await run_batch(["b"], openai_caller(client, "m"), concurrency=1)
            await client.close()
            return r, bad

        r, bad = asyncio.run(go())
    finally:
        server.stop()
    assert r.results[0].output == "done" and r.results[0].attempts == 3
    assert bad.errors == 1 and bad.results[0].attempts == 1  # a 400 won't succeed on retry


def test_run_batch_deadline():
    async def go():
        async def hang(_: str) -> str:
            await asyncio.sleep(10)
            return "never"

        return await run_batch(["a", "b"], hang, timeout_s=0.05, max_attempts=2)

    report = asyncio.run(go())
    assert report.errors == 2 and all(r.attempts == 2 for r in report.results)
    assert report.wall_s < 3


def test_async_token_bucket_paces_calls():
    async def go():
        bucket = AsyncTokenBucket(rate_per_s=50, capacity=5)
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await asyncio.gather(*(bucket.acquire() for _ in range(25)))
        return loop.time() - t0

    elapsed = asyncio.run(go())
    assert 0.3 < elapsed < 1.5  # 5 from the burst, 20 more at 50/s = 0.4 s


# ---- lesson 38: rate limits and fairness ---------------------------------------------------
def test_tenant_limiter_rpm_tpm_and_settle():
    clock = FakeClock()
    lim = TenantLimiter(InMemoryStore(), lambda t: TenantLimits(rpm=60, tpm=10_000), clock)
    assert lim.check("acme", 4000).allowed
    assert lim.check("acme", 4000).allowed
    d = lim.check("acme", 4000)
    assert not d.allowed and d.reason == "tokens per minute"
    assert d.retry_after_s == pytest.approx(2000 / (10_000 / 60))
    assert lim.check("globex", 4000).allowed  # tenants don't share budgets

    lim.settle("acme", reserved=4000, actual=500)  # refund what the answer didn't use
    assert lim.check("acme", 3500).allowed

    assert not lim.check("acme", 20_000).allowed  # bigger than the whole limit: never fits
    clock.t += 60
    assert lim.check("acme", 9000).allowed  # refilled


def test_tenant_limiter_rpm_and_refund_of_rejected_request():
    clock = FakeClock()
    lim = TenantLimiter(InMemoryStore(), lambda t: TenantLimits(rpm=3, tpm=1e9), clock)
    assert [lim.check("a", 1).allowed for _ in range(4)] == [True, True, True, False]
    clock.t += 20  # 3/min refills one request in 20 s
    assert lim.check("a", 1).allowed and not lim.check("a", 1).allowed


def _hammer(path, n, out):
    lim = TenantLimiter(SQLiteStore(path), lambda t: TenantLimits(rpm=1e9, tpm=1000), lambda: 0.0)
    out.put(sum(lim.check("shared", 10).allowed for _ in range(n)))


def test_sqlite_store_is_shared_across_processes(tmp_path):
    # 4 processes x 100 attempts of 10 tokens against a 1000-token budget: exactly 100 succeed.
    path = tmp_path / "limits.db"
    SQLiteStore(path)
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=_hammer, args=(path, 100, out)) for _ in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    assert sum(out.get(timeout=5) for _ in procs) == 100


def test_fair_queue_beats_fifo_head_of_line_blocking():
    q = FairQueue(quantum=1)
    for i in range(100):
        q.put("bulk", i)
    for i in range(3):
        q.put("small", i)
    order = drain_order(q, 6)
    assert order.count("small") == 3  # served within the first round trips, not after 100 bulk jobs


def test_fair_queue_weights_and_costs():
    q = FairQueue(quantum=100)
    q.set_weight("interactive", 4)
    for i in range(500):
        q.put("interactive", i, cost=10)
        q.put("batch", i, cost=10)
    counts = Counter(drain_order(q, 250))
    assert counts["interactive"] / counts["batch"] == pytest.approx(4, rel=0.15)

    q2 = FairQueue(quantum=100)
    for i in range(50):
        q2.put("big", i, cost=1000)  # 10x costlier jobs
        q2.put("tiny", i, cost=100)
    counts = Counter(drain_order(q2, 44))
    assert counts["tiny"] == pytest.approx(10 * counts["big"], rel=0.3)  # equal TOKENS, not equal jobs
    assert len(q2) == 100 - 44


# ---- lesson 39: durable jobs ---------------------------------------------------------------
def test_job_lifecycle_and_idempotency(tmp_path):
    jq = JobQueue(tmp_path / "jobs.db")
    a = jq.enqueue("agent", {"task": "summarise"}, idempotency_key="req-1")
    assert jq.enqueue("agent", {"task": "summarise"}, idempotency_key="req-1") == a  # retried submit
    job = jq.claim("agent", "w1")
    assert job and job.payload == {"task": "summarise"} and jq.claim("agent", "w2") is None
    jq.complete(job, {"answer": 42})
    assert jq.get(a)["status"] == "done" and jq.get(a)["result"] == {"answer": 42}
    assert jq.stats() == {"done": 1}


def test_expired_lease_is_reclaimed_and_zombie_is_fenced(tmp_path):
    clock = FakeClock()
    jq = JobQueue(tmp_path / "jobs.db", clock)
    jid = jq.enqueue("q", {"n": 1})
    first = jq.claim("q", "w1", lease_s=30)
    clock.t += 31  # w1 "crashed" (or paused): its lease ran out
    second = jq.claim("q", "w2", lease_s=30)
    assert second and second.attempt == 2
    with pytest.raises(StaleLease):
        jq.complete(first, "zombie result")  # the old owner can't overwrite
    with pytest.raises(StaleLease):
        jq.heartbeat(first)
    jq.heartbeat(second)
    clock.t += 25
    assert jq.claim("q", "w3") is None  # heartbeat extended the lease
    jq.complete(second, "real result")
    assert jq.get(jid)["result"] == "real result"


def test_retries_then_dead_letter(tmp_path, monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr("hermes_lite.scaling.jobs.random.uniform", lambda lo, hi: hi)
    jq = JobQueue(tmp_path / "jobs.db", clock)
    jid = jq.enqueue("q", {}, max_attempts=3)
    outcomes = []
    for _ in range(3):
        job = jq.claim("q", "w")
        assert job is not None
        outcomes.append(jq.fail(job, "provider 503"))
        assert jq.claim("q", "w") is None or outcomes[-1] == "dead"  # backoff: not due yet
        clock.t += 10
    assert outcomes == ["queued", "queued", "dead"]
    assert jq.get(jid)["status"] == "dead" and jq.claim("q", "w") is None
    jq.requeue_dead(jid)  # operator fixed the cause: a fresh set of attempts
    revived = jq.claim("q", "w")
    assert revived and revived.id == jid and revived.attempt == 1
    jq.complete(revived, None)

    poison = jq.enqueue("q", {}, max_attempts=5)
    job = jq.claim("q", "w")
    assert job and job.id == poison
    assert jq.fail(job, "ValueError: bad input", retryable=False) == "dead"  # no point retrying


def test_crash_on_final_attempt_is_dead_lettered(tmp_path):
    clock = FakeClock()
    jq = JobQueue(tmp_path / "jobs.db", clock)
    doomed = jq.enqueue("q", {"x": 1}, max_attempts=1)
    jq.claim("q", "w1", lease_s=5)
    nxt = jq.enqueue("q", {"x": 2})
    clock.t += 6
    job = jq.claim("q", "w2")
    assert job and job.payload == {"x": 2}  # skipped the dead one, didn't return None
    assert jq.get(doomed)["status"] == "dead" and job.id == nxt


def test_workers_process_every_job_exactly_once(tmp_path):
    jq = JobQueue(tmp_path / "jobs.db")
    ids = [jq.enqueue("q", {"n": i}) for i in range(60)]
    seen: list[int] = []
    lock = threading.Lock()

    def handler(payload, heartbeat):
        heartbeat()
        with lock:
            seen.append(payload["n"])
        if payload["n"] % 20 == 7 and jq.get(ids[payload["n"]])["attempts"] == 1:
            raise ConnectionError("flaky")  # first attempt fails, the retry succeeds
        return payload["n"] * 2

    stop = threading.Event()
    workers = [threading.Thread(target=run_worker, args=(jq, "q", handler, stop), kwargs={"poll_s": 0.02}) for _ in range(4)]
    for w in workers:
        w.start()
    for _ in range(500):
        if jq.stats("q").get("done") == 60:
            break
        stop.wait(0.02)
    stop.set()
    for w in workers:
        w.join(5)
    assert jq.stats("q") == {"done": 60}
    assert sorted(set(seen)) == list(range(60)) and len(seen) == 63  # 3 flaky jobs ran twice
    assert all(jq.get(i)["result"] == n * 2 for n, i in enumerate(ids))

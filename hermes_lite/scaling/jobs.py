"""A durable job queue for long-running AI work (lesson 39).

An agent run can take minutes. Holding an HTTP request open that long is
fragile: load balancers time out, clients disconnect, servers restart during
deploys. The standard fix is a **job queue**: the API enqueues the work and
returns a job id at once; workers pick jobs up; clients poll or stream
progress. This module implements one on SQLite, small enough to read and
with the semantics production queues (SQS, Celery, RQ, Postgres SKIP LOCKED
queues, Temporal) share:

* **Leases (visibility timeout).** A worker *claims* a job for `lease_s`
  seconds. If the worker crashes, the lease expires and another worker picks
  the job up. Long jobs `heartbeat()` to extend the lease.
* **At-least-once delivery.** A job can run more than once (crash after the
  work, before `complete`). So handlers must be **idempotent**, and callers
  pass an **idempotency key** so a retried submit doesn't create a duplicate.
* **Fencing.** A worker whose lease expired might still be running (a long GC
  pause, a network partition). Every claim increments `attempts`; `complete`
  and `fail` only succeed for the current (worker, attempt) pair, so a zombie
  can't overwrite the result of the worker that took over.
* **Retries with backoff, then a dead-letter state** for jobs that keep
  failing, so one poison job can't loop forever; a human inspects `dead` jobs.
"""

from __future__ import annotations

import functools
import json
import random
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id              TEXT PRIMARY KEY,
    queue           TEXT NOT NULL,
    payload         TEXT NOT NULL,
    idempotency_key TEXT UNIQUE,
    status          TEXT NOT NULL,         -- queued | running | done | dead
    attempts        INTEGER NOT NULL DEFAULT 0,
    max_attempts    INTEGER NOT NULL,
    run_after       REAL NOT NULL,
    lease_until     REAL,
    worker          TEXT,
    result          TEXT,
    error           TEXT,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_ready ON jobs(queue, status, run_after);
"""


@dataclass
class ClaimedJob:
    id: str
    payload: dict
    attempt: int
    worker: str


class StaleLease(Exception):
    """This worker no longer owns the job (its lease expired and someone else claimed it)."""


class JobQueue:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self.path, self.clock = path, clock
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.executescript(SCHEMA)  # executescript manages its own transaction
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """One short write transaction. BEGIN IMMEDIATE takes the write lock up front, so two
        workers can't both read the same ready job and both claim it."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    # ---- producer side --------------------------------------------------------------
    def enqueue(self, queue: str, payload: dict, idempotency_key: str | None = None, max_attempts: int = 5, delay_s: float = 0.0) -> str:
        """Add a job, or return the existing job's id when the idempotency key was seen before."""
        now = self.clock()
        with self._tx() as c:
            if idempotency_key:
                row = c.execute("SELECT id FROM jobs WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
                if row:
                    return row["id"]
            job_id = uuid.uuid4().hex
            c.execute(
                "INSERT INTO jobs (id, queue, payload, idempotency_key, status, max_attempts, run_after, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'queued', ?, ?, ?, ?)",
                (job_id, queue, json.dumps(payload), idempotency_key, max_attempts, now + delay_s, now, now),
            )
            return job_id

    def get(self, job_id: str) -> dict | None:
        with self._tx() as c:
            row = c.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["payload"] = json.loads(d["payload"])
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return d

    def stats(self, queue: str | None = None) -> dict[str, int]:
        with self._tx() as c:
            q = "SELECT status, COUNT(*) AS n FROM jobs" + (" WHERE queue = ?" if queue else "") + " GROUP BY status"
            rows = c.execute(q, (queue,) if queue else ()).fetchall()
        return {r["status"]: r["n"] for r in rows}

    # ---- worker side ----------------------------------------------------------------
    def claim(self, queue: str, worker: str, lease_s: float = 60.0) -> ClaimedJob | None:
        """Atomically take the oldest ready job: queued and due, or running with an expired lease."""
        now = self.clock()
        with self._tx() as c:
            while True:
                row = c.execute(
                    "SELECT id, payload, attempts, max_attempts, status FROM jobs WHERE queue = ? AND "
                    "((status = 'queued' AND run_after <= ?) OR (status = 'running' AND lease_until < ?)) "
                    "ORDER BY run_after, rowid LIMIT 1",  # oldest first; rowid breaks ties FIFO
                    (queue, now, now),
                ).fetchone()
                if row is None:
                    return None
                if row["status"] == "running" and row["attempts"] >= row["max_attempts"]:
                    # The last allowed attempt died mid-run: dead-letter it and look for the next job.
                    c.execute("UPDATE jobs SET status='dead', error=COALESCE(error, 'lease expired on final attempt'), "
                              "worker=NULL, lease_until=NULL, updated_at=? WHERE id=?", (now, row["id"]))
                    continue
                break
            attempt = row["attempts"] + 1
            c.execute(
                "UPDATE jobs SET status='running', attempts=?, worker=?, lease_until=?, updated_at=? WHERE id=?",
                (attempt, worker, now + lease_s, now, row["id"]),
            )
            return ClaimedJob(row["id"], json.loads(row["payload"]), attempt, worker)

    def _owned(self, c: sqlite3.Connection, job: ClaimedJob) -> None:
        row = c.execute("SELECT status, worker, attempts FROM jobs WHERE id=?", (job.id,)).fetchone()
        if not row or row["status"] != "running" or row["worker"] != job.worker or row["attempts"] != job.attempt:
            raise StaleLease(f"job {job.id} attempt {job.attempt} is no longer owned by {job.worker}")

    def heartbeat(self, job: ClaimedJob, lease_s: float = 60.0) -> None:
        with self._tx() as c:
            self._owned(c, job)
            c.execute("UPDATE jobs SET lease_until=?, updated_at=? WHERE id=?", (self.clock() + lease_s, self.clock(), job.id))

    def complete(self, job: ClaimedJob, result: Any) -> None:
        with self._tx() as c:
            self._owned(c, job)  # fencing: a zombie worker can't overwrite the new owner's result
            c.execute("UPDATE jobs SET status='done', result=?, lease_until=NULL, updated_at=? WHERE id=?",
                      (json.dumps(result), self.clock(), job.id))

    def fail(self, job: ClaimedJob, error: str, retryable: bool = True, base_delay_s: float = 1.0) -> str:
        """Record a failure. Retryable failures go back to the queue with jittered backoff until max_attempts."""
        now = self.clock()
        with self._tx() as c:
            self._owned(c, job)
            row = c.execute("SELECT attempts, max_attempts FROM jobs WHERE id=?", (job.id,)).fetchone()
            if retryable and row["attempts"] < row["max_attempts"]:
                delay = random.uniform(0, base_delay_s * 2 ** (row["attempts"] - 1))
                c.execute("UPDATE jobs SET status='queued', error=?, run_after=?, worker=NULL, lease_until=NULL, updated_at=? WHERE id=?",
                          (error[:2000], now + delay, now, job.id))
                return "queued"
            c.execute("UPDATE jobs SET status='dead', error=?, worker=NULL, lease_until=NULL, updated_at=? WHERE id=?",
                      (error[:2000], now, job.id))
            return "dead"

    def requeue_dead(self, job_id: str) -> None:
        """Operator action after fixing the cause: give a dead job a fresh set of attempts."""
        now = self.clock()
        with self._tx() as c:
            c.execute("UPDATE jobs SET status='queued', attempts=0, run_after=?, error=NULL, updated_at=? WHERE id=? AND status='dead'",
                      (now, now, job_id))


def run_worker(
    jq: JobQueue,
    queue: str,
    handler: Callable[[dict, Callable[[], None]], Any],
    stop: threading.Event,
    worker_id: str | None = None,
    lease_s: float = 60.0,
    poll_s: float = 0.5,
    is_retryable: Callable[[Exception], bool] = lambda e: True,
) -> None:
    """Claim and process jobs until `stop` is set. handler(payload, heartbeat) returns a JSON-able result."""
    worker = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
    while not stop.is_set():
        job = jq.claim(queue, worker, lease_s)
        if job is None:
            stop.wait(poll_s)
            continue
        try:
            result = handler(job.payload, functools.partial(jq.heartbeat, job, lease_s))
            jq.complete(job, result)
        except StaleLease:
            continue  # someone else owns it now; drop our work
        except Exception as exc:  # noqa: BLE001 - record every failure on the job
            try:
                jq.fail(job, f"{type(exc).__name__}: {exc}", retryable=is_retryable(exc))
            except StaleLease:
                continue

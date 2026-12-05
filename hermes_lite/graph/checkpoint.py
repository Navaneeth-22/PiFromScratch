"""Checkpointers: durable graph state, one snapshot per superstep (lesson 71).

A checkpoint is everything needed to continue a run from the end of a superstep:
the state, which tasks run next, writes already made by tasks of a step that
failed half-way (so they aren't redone), join progress, pending interrupts and
the answers to them. Checkpoints form a tree per thread: each has a parent, and
resuming from an old one starts a new branch (time travel / forking).

Two savers with one interface:

    MemorySaver    a dict; for tests and notebooks
    SQLiteSaver    a table; survives restarts. State must be JSON-serialisable.

Postgres, Redis or DynamoDB savers have the same four methods.
"""

from __future__ import annotations

import builtins
import json
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class Checkpoint:
    thread_id: str
    id: str
    parent_id: str | None
    step: int
    state: dict[str, Any]
    next_tasks: list[dict[str, Any]]  # [{"id", "node", "input" (Send payload or None)}]
    pending_writes: dict[str, dict[str, Any]] = field(default_factory=dict)  # task id -> update, for a failed step
    joins: dict[str, list[str]] = field(default_factory=dict)  # join target -> sources finished so far
    interrupts: list[dict[str, Any]] = field(default_factory=list)  # [{"task_id", "node", "value"}]
    resume: dict[str, list[Any]] = field(default_factory=dict)  # task id -> answers to its interrupt() calls
    skip_interrupt_before: bool = False  # set when resuming past an interrupt_before pause
    metadata: dict[str, Any] = field(default_factory=dict)  # {"source": input|loop|update|fork, "writes": ..., "created_at"}


def new_checkpoint_id(step: int) -> str:
    """Sortable within a thread: zero-padded step, then a random suffix (branches share step numbers)."""
    return f"{step + 1:06d}-{uuid.uuid4().hex[:8]}"


class Checkpointer(Protocol):
    def put(self, cp: Checkpoint) -> None: ...
    def get(self, thread_id: str, checkpoint_id: str | None = None) -> Checkpoint | None: ...
    def list(self, thread_id: str) -> builtins.list[Checkpoint]: ...  # newest first
    def threads(self) -> builtins.list[str]: ...


class MemorySaver:
    def __init__(self) -> None:
        self._data: dict[str, dict[str, Checkpoint]] = {}
        self._latest: dict[str, str] = {}
        self._lock = threading.Lock()

    def put(self, cp: Checkpoint) -> None:
        cp.metadata.setdefault("created_at", time.time())
        with self._lock:
            # Deep-copy through JSON so later mutation of live state can't rewrite history, and so the
            # in-memory saver rejects exactly what the SQLite saver would.
            self._data.setdefault(cp.thread_id, {})[cp.id] = Checkpoint(**json.loads(json.dumps(asdict(cp))))
            self._latest[cp.thread_id] = cp.id

    def get(self, thread_id: str, checkpoint_id: str | None = None) -> Checkpoint | None:
        with self._lock:
            cps = self._data.get(thread_id, {})
            cid = checkpoint_id or self._latest.get(thread_id)
            cp = cps.get(cid) if cid else None
            return Checkpoint(**json.loads(json.dumps(asdict(cp)))) if cp else None

    def list(self, thread_id: str) -> builtins.list[Checkpoint]:
        with self._lock:
            cps = list(self._data.get(thread_id, {}).values())
        return sorted(cps, key=lambda c: c.metadata.get("created_at", 0), reverse=True)

    def threads(self) -> builtins.list[str]:
        with self._lock:
            return list(self._data)


SCHEMA = """
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id  TEXT NOT NULL,
    id         TEXT NOT NULL,
    parent_id  TEXT,
    step       INTEGER NOT NULL,
    created_at REAL NOT NULL,
    data       TEXT NOT NULL,
    PRIMARY KEY (thread_id, id)
);
CREATE INDEX IF NOT EXISTS idx_cp_thread_time ON checkpoints(thread_id, created_at);
"""


class SQLiteSaver:
    """One row per checkpoint. Every put is its own transaction, so a crash between supersteps loses at
    most the step in flight, never a half-written checkpoint."""

    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        self._local = threading.local()
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30)
            conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn = conn
        return conn

    def put(self, cp: Checkpoint) -> None:
        created = cp.metadata.setdefault("created_at", time.time())
        data = json.dumps(asdict(cp))  # raises TypeError for non-JSON state: fail loudly, at write time
        with self._conn() as conn:
            conn.execute("INSERT OR REPLACE INTO checkpoints VALUES (?, ?, ?, ?, ?, ?)",
                         (cp.thread_id, cp.id, cp.parent_id, cp.step, created, data))

    def get(self, thread_id: str, checkpoint_id: str | None = None) -> Checkpoint | None:
        conn = self._conn()
        if checkpoint_id:
            row = conn.execute("SELECT data FROM checkpoints WHERE thread_id = ? AND id = ?", (thread_id, checkpoint_id)).fetchone()
        else:
            row = conn.execute("SELECT data FROM checkpoints WHERE thread_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
                               (thread_id,)).fetchone()
        return Checkpoint(**json.loads(row[0])) if row else None

    def list(self, thread_id: str) -> builtins.list[Checkpoint]:
        rows = self._conn().execute("SELECT data FROM checkpoints WHERE thread_id = ? ORDER BY created_at DESC, rowid DESC",
                                    (thread_id,)).fetchall()
        return [Checkpoint(**json.loads(r[0])) for r in rows]

    def threads(self) -> builtins.list[str]:
        return [r[0] for r in self._conn().execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()]

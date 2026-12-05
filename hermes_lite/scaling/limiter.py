"""Multi-tenant rate limiting for an LLM gateway (lesson 38).

One provider quota, many customers. Without per-tenant limits one customer's
batch job eats the whole tokens-per-minute budget and everyone else gets
429s. A gateway therefore enforces, per tenant:

  * requests per minute (RPM): protects against floods of small calls
  * tokens per minute  (TPM): what actually costs money and what providers limit

Tokens are only known AFTER the call (output length varies), so we do
**reserve-then-settle**: reserve an estimate up front (input tokens + the
max_tokens you allow), then settle with the real usage, refunding or
charging the difference. That's how you stay under a TPM limit without
knowing the future.

**Where the state lives matters.** With one server, an in-process dict and a
lock work. With 20 servers behind a load balancer, each would allow the full
limit, 20x too much. The counters must live in a shared store with atomic
updates: in production that's Redis (a Lua script makes read-refill-take one
atomic step). Here, `SQLiteStore` gives the same semantics across processes
on one machine using a write transaction, so you can see the pattern working
without running Redis.
"""

from __future__ import annotations

import math
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol


class BucketStore(Protocol):
    def take(self, key: str, amount: float, rate: float, capacity: float, now: float) -> tuple[bool, float]:
        """Atomically refill bucket `key` and take `amount` if available. Returns (allowed, retry_after_s)."""
        ...

    def give(self, key: str, amount: float, capacity: float) -> None:
        """Return tokens (refund an over-reservation)."""
        ...

    def charge(self, key: str, amount: float, rate: float, capacity: float, now: float) -> None:
        """Take `amount` unconditionally, even below zero. Usage that already HAPPENED (an
        overrun found at settle time) must be paid for; the debt delays the tenant's next calls."""
        ...


def _refill_and_take(tokens: float, last: float, amount: float, rate: float, capacity: float, now: float) -> tuple[bool, float, float]:
    tokens = min(capacity, tokens + max(0.0, now - last) * rate)
    if amount <= tokens:
        return True, tokens - amount, 0.0
    return False, tokens, (amount - tokens) / rate if rate > 0 else math.inf


class InMemoryStore:
    """Correct for ONE process. Behind a load balancer each replica would have its own copy."""

    def __init__(self) -> None:
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, key, amount, rate, capacity, now):
        with self._lock:
            tokens, last = self._b.get(key, (capacity, now))
            ok, tokens, wait = _refill_and_take(tokens, last, amount, rate, capacity, now)
            self._b[key] = (tokens, now)
            return ok, wait

    def give(self, key, amount, capacity):
        with self._lock:
            if key in self._b:
                tokens, last = self._b[key]
                self._b[key] = (min(capacity, tokens + amount), last)

    def charge(self, key, amount, rate, capacity, now):
        with self._lock:
            tokens, last = self._b.get(key, (capacity, now))
            tokens = min(capacity, tokens + max(0.0, now - last) * rate)
            self._b[key] = (tokens - amount, now)  # may go negative: that's the debt


class SQLiteStore:
    """Shared across processes: BEGIN IMMEDIATE takes the write lock, so read-refill-take is atomic.
    The same shape as a Redis Lua script, which is what you'd use across machines."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS buckets (key TEXT PRIMARY KEY, tokens REAL, last REAL)")

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        c.execute("PRAGMA journal_mode=WAL")
        return c

    def take(self, key, amount, rate, capacity, now):
        c = self._conn()
        try:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT tokens, last FROM buckets WHERE key=?", (key,)).fetchone()
            tokens, last = row if row else (capacity, now)
            ok, tokens, wait = _refill_and_take(tokens, last, amount, rate, capacity, now)
            c.execute("INSERT OR REPLACE INTO buckets VALUES (?, ?, ?)", (key, tokens, now))
            c.execute("COMMIT")
            return ok, wait
        except BaseException:
            c.execute("ROLLBACK")
            raise
        finally:
            c.close()

    def give(self, key, amount, capacity):
        c = self._conn()
        try:
            c.execute("UPDATE buckets SET tokens = MIN(?, tokens + ?) WHERE key = ?", (capacity, amount, key))
        finally:
            c.close()

    def charge(self, key, amount, rate, capacity, now):
        c = self._conn()
        try:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT tokens, last FROM buckets WHERE key=?", (key,)).fetchone()
            tokens, last = row if row else (capacity, now)
            tokens = min(capacity, tokens + max(0.0, now - last) * rate)
            c.execute("INSERT OR REPLACE INTO buckets VALUES (?, ?, ?)", (key, tokens - amount, now))
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise
        finally:
            c.close()


@dataclass(frozen=True)
class TenantLimits:
    rpm: float
    tpm: float


@dataclass
class Decision:
    allowed: bool
    retry_after_s: float = 0.0
    reason: str = ""
    reserved_tokens: int = 0


class TenantLimiter:
    def __init__(self, store: BucketStore, limits: Callable[[str], TenantLimits], clock: Callable[[], float] = time.time):
        self.store, self.limits, self.clock = store, limits, clock

    def check(self, tenant: str, estimated_tokens: int) -> Decision:
        """Call before the model call. On allowed=False, return 429 with Retry-After."""
        lim, now = self.limits(tenant), self.clock()
        if estimated_tokens > lim.tpm:
            return Decision(False, math.inf, f"request needs {estimated_tokens} tokens; the tenant limit is {lim.tpm:.0f}/min")
        ok, wait = self.store.take(f"rpm:{tenant}", 1, lim.rpm / 60, lim.rpm, now)
        if not ok:
            return Decision(False, wait, "requests per minute")
        ok, wait = self.store.take(f"tpm:{tenant}", estimated_tokens, lim.tpm / 60, lim.tpm, now)
        if not ok:
            self.store.give(f"rpm:{tenant}", 1, lim.rpm)  # don't charge a request we're rejecting
            return Decision(False, wait, "tokens per minute")
        return Decision(True, reserved_tokens=estimated_tokens)

    def settle(self, tenant: str, reserved: int, actual: int) -> None:
        """Call after the response with real usage: refund unused reservation, or charge the overrun."""
        lim = self.limits(tenant)
        if actual < reserved:
            self.store.give(f"tpm:{tenant}", reserved - actual, lim.tpm)
        elif actual > reserved:
            # Not take(): take() refuses when the bucket is low, which would let the overrun go
            # unpaid. The tokens were already spent, so charge them and let the balance go negative.
            self.store.charge(f"tpm:{tenant}", actual - reserved, lim.tpm / 60, lim.tpm, self.clock())

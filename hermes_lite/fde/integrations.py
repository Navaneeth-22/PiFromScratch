"""Plugging into the customer's systems (lesson 52).

A deployed AI system is mostly integration: events come in from the
customer's tools (a new ticket, a new claim, a document uploaded), results
go back (a field updated, a note added, a task created). Three patterns
cover most of it, and each prevents a classic production incident:

**Signed webhooks.** Anyone who finds your webhook URL can POST to it. The
sender signs ``timestamp.body`` with a shared secret (HMAC-SHA256); you
recompute and compare in constant time, and reject old timestamps so a
captured request can't be replayed. Support several signatures at once so the
secret can be rotated without downtime. (Stripe, GitHub, Slack and Shopify all
work this way; the header formats differ.)

**Idempotency keys.** Webhooks are delivered *at least once*: the sender
retries on timeouts, even when you processed the event. Without
idempotency, a retried "claim created" event files two claims. Record each
event id before doing the work; a duplicate returns the stored result.

**Cached OAuth tokens.** Calling the customer's API usually means OAuth2
client credentials: exchange a client id/secret for an access token that
expires. Fetch once, reuse until shortly before expiry, and make sure 50
concurrent workers don't all refresh at once (single flight).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable


class WebhookError(Exception):
    pass


def sign_webhook(secret: str, body: bytes, timestamp: int | None = None) -> str:
    """The signature header value: 't=<unix time>,v1=<hex hmac of "t.body">'."""
    t = int(time.time()) if timestamp is None else timestamp
    mac = hmac.new(secret.encode(), f"{t}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={t},v1={mac}"


def verify_webhook(secrets: str | list[str], body: bytes, header: str | None, tolerance_s: int = 300, now: float | None = None) -> int:
    """Raise WebhookError unless `header` is a fresh, valid signature of the *raw* body by one of `secrets`.

    Verify the raw bytes, before parsing JSON: re-serialising changes whitespace and key order,
    and the signature no longer matches. Returns the signed timestamp.
    """
    if not header:
        raise WebhookError("missing signature header")
    parts: dict[str, list[str]] = {}
    for item in header.split(","):
        k, _, v = item.strip().partition("=")
        parts.setdefault(k, []).append(v)
    try:
        t = int(parts["t"][0])
    except (KeyError, ValueError):
        raise WebhookError("malformed signature header") from None
    if abs((time.time() if now is None else now) - t) > tolerance_s:
        raise WebhookError("timestamp outside tolerance (possible replay)")
    candidates = parts.get("v1", [])
    for secret in [secrets] if isinstance(secrets, str) else secrets:  # several secrets = rotation
        expected = hmac.new(secret.encode(), f"{t}.".encode() + body, hashlib.sha256).hexdigest()
        if any(hmac.compare_digest(expected, c) for c in candidates):
            return t
    raise WebhookError("signature mismatch")


class InProgress(Exception):
    """The same key is being processed right now (a concurrent duplicate). Tell the sender to retry later."""


class IdempotencyStore:
    """Run each keyed operation at most once; duplicates get the stored result.

    States: no row -> claim it ('running') -> 'done' with the result. A failure deletes the claim
    so the sender's retry can run it again. A crash mid-run leaves a stale 'running' row: claims
    older than `stale_after_s` can be taken over.
    """

    def __init__(self, path: Path, stale_after_s: float = 600) -> None:
        self.path, self.stale_after_s = path, stale_after_s
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS idempotency (key TEXT PRIMARY KEY, state TEXT, result TEXT, updated REAL)")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30, isolation_level=None)

    def run_once(self, key: str, fn: Callable[[], Any]) -> tuple[Any, bool]:
        """Returns (result, replayed). replayed=True means this key was already processed."""
        now = time.time()
        c = self._conn()
        try:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT state, result, updated FROM idempotency WHERE key = ?", (key,)).fetchone()
            if row and row[0] == "done":
                c.execute("COMMIT")
                return json.loads(row[1]), True
            if row and row[0] == "running" and now - row[2] < self.stale_after_s:
                c.execute("COMMIT")
                raise InProgress(key)
            c.execute("INSERT OR REPLACE INTO idempotency VALUES (?, 'running', NULL, ?)", (key, now))
            c.execute("COMMIT")
        finally:
            c.close()
        try:
            result = fn()
        except BaseException:
            with self._conn() as c:
                c.execute("DELETE FROM idempotency WHERE key = ? AND state = 'running'", (key,))
            raise
        with self._conn() as c:
            c.execute("UPDATE idempotency SET state = 'done', result = ?, updated = ? WHERE key = ?",
                      (json.dumps(result, default=str), time.time(), key))
        return result, False


class TokenCache:
    """OAuth2 access tokens, refreshed `skew_s` before they expire, one refresh at a time.

    `fetch` returns (access_token, expires_in_seconds), e.g. a POST to the token endpoint with
    grant_type=client_credentials. Call `invalidate()` on a 401 and retry once.
    """

    def __init__(self, fetch: Callable[[], tuple[str, float]], skew_s: float = 60, clock: Callable[[], float] = time.monotonic) -> None:
        self.fetch, self.skew_s, self.clock = fetch, skew_s, clock
        self._token: str | None = None
        self._expires = 0.0
        self._lock = threading.Lock()
        self.refreshes = 0

    def get(self) -> str:
        if self._token and self.clock() < self._expires - self.skew_s:
            return self._token
        with self._lock:  # single flight: the first thread refreshes, the rest wait and reuse it
            if self._token and self.clock() < self._expires - self.skew_s:
                return self._token
            token, expires_in = self.fetch()
            self._token, self._expires = token, self.clock() + expires_in
            self.refreshes += 1
            return token

    def invalidate(self) -> None:
        with self._lock:
            self._token = None

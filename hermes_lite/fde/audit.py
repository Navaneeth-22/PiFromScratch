"""A tamper-evident audit log of what the AI did (lesson 83).

Regulated customers (insurance, banking, healthcare, government) will ask:
"if the system changes a record, can you show who asked, what it did, and
prove the log wasn't edited afterwards?" Application logs can't answer that:
anyone with access can rewrite a line.

A **hash chain** can. Each record stores the hash of the previous record and
its own hash over (its content + the previous hash). Editing, deleting or
reordering any record breaks every hash after it, and `verify` points to the
first broken record. It's the same idea as git commits and certificate
transparency logs.

Limits, and what production adds:
  * Someone who can rewrite the whole file can recompute the whole chain.
    Pass a `key` to use HMAC instead of a plain hash (they'd need the key), and
    periodically copy the latest hash somewhere they can't write: a WORM
    bucket (S3 Object Lock), a ticket, an email to the customer's security team.
  * Log *what* happened without copying sensitive data into the log: record
    arguments after redaction (lesson 22) and a hash of large results, not the
    results themselves.

`audit_callbacks` records every tool call an agent makes, with the user it acted for.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


def _canonical(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode()


@dataclass
class VerifyResult:
    ok: bool
    records: int
    first_bad: int | None = None  # seq of the first record that fails
    reason: str = ""


class AuditLog:
    def __init__(self, path: Path, key: bytes | None = None) -> None:
        self.path, self.key = path, key
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._seq, self._prev = self._tail()

    def _digest(self, body: dict) -> str:
        data = _canonical(body)
        return hmac.new(self.key, data, hashlib.sha256).hexdigest() if self.key else hashlib.sha256(data).hexdigest()

    def _tail(self) -> tuple[int, str]:
        if not self.path.exists():
            return 0, GENESIS
        last = None
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line
        if last is None:
            return 0, GENESIS
        rec = json.loads(last)
        return int(rec["seq"]), str(rec["hash"])

    def append(self, actor: str, action: str, details: dict[str, Any] | None = None) -> dict:
        with self._lock:
            body: dict[str, Any] = {"seq": self._seq + 1, "ts": round(time.time(), 3), "actor": actor, "action": action,
                    "details": details or {}, "prev": self._prev}
            record: dict[str, Any] = {**body, "hash": self._digest(body)}
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                f.flush()
            self._seq, self._prev = record["seq"], record["hash"]
            return record

    @property
    def head(self) -> str:
        """The latest hash. Publish it somewhere append-only to anchor the chain."""
        return self._prev

    def verify(self) -> VerifyResult:
        prev, expected_seq, n = GENESIS, 1, 0
        if not self.path.exists():
            return VerifyResult(True, 0)
        with self.path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    claimed = rec.pop("hash")
                except (json.JSONDecodeError, KeyError):
                    return VerifyResult(False, n, expected_seq, f"line {lineno} is not a valid record")
                if rec.get("seq") != expected_seq:
                    return VerifyResult(False, n, expected_seq, f"expected seq {expected_seq}, found {rec.get('seq')} (deleted or reordered)")
                if rec.get("prev") != prev:
                    return VerifyResult(False, n, expected_seq, "prev hash doesn't match the previous record")
                if not hmac.compare_digest(self._digest(rec), claimed):
                    return VerifyResult(False, n, expected_seq, "content was modified after it was written")
                prev, expected_seq, n = claimed, expected_seq + 1, n + 1
        return VerifyResult(True, n)


def audit_callbacks(log: AuditLog, actor: str, base=None):
    """Wrap AgentCallbacks so every tool call is audited, then passed on to `base` (the UI).

    Arguments are redacted before logging; results are stored as a hash and a length, so the log
    proves *what* came back without holding a copy of the data.
    """
    from hermes_lite.agent import AgentCallbacks
    from hermes_lite.security import redact, unwrap

    base = base or AgentCallbacks()

    def start(name: str, args: str) -> None:
        log.append(actor, "tool_call", {"tool": name, "arguments": redact(args)[:4000]})
        base.on_tool_start(name, args)

    def end(name: str, args: str, result: str) -> None:
        raw = unwrap(result)
        log.append(actor, "tool_result", {"tool": name, "sha256": hashlib.sha256(raw.encode()).hexdigest(), "chars": len(raw),
                                          "error": raw.lstrip().startswith('{"error"')})
        base.on_tool_end(name, args, result)

    return AgentCallbacks(on_text=base.on_text, on_reasoning=base.on_reasoning, on_tool_start=start, on_tool_end=end,
                          on_notice=base.on_notice, approve=base.approve)

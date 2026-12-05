"""Let an agent query a customer's database without being able to hurt it (lesson 79).

Lesson 50 built text-to-SQL on a demo shop: ``SafeExecutor``'s layers (read-only
connection, authorizer, one statement, time and row limits), schema prompts and
execution-match evals. This is the version you point at a *customer's* database,
where three more things matter:

1. **Per-table and per-column permissions.** The customer decides what the agent
   may read. The authorizer enforces a table allowlist and blocked columns (an
   SSN column the agent must never read) inside the engine, for every table and
   column a statement touches, so no rewording of the question gets around it.
   Postgres equivalents: GRANTs, column privileges, row-level security, on a
   read replica so a runaway query can't slow the system people work in.
2. **Their data dictionary.** Column names like ``clm_sts_cd`` mean nothing to a
   model. The customer's dictionary ("clm_sts_cd: O=open, C=closed, R=reopened")
   plus a few sample rows is the single biggest accuracy win. Restricted columns
   are left out of the schema the model sees, not just refused at query time.
3. **Errors written for the model.** A refusal or timeout comes back as a short
   instruction ("filter earlier or aggregate") the agent can act on.

Evaluate text-to-SQL by **execution match**: run the gold query and the
generated one and compare results, not SQL strings (many queries are right).
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from hermes_lite.sql_agent import _DENIED_FUNCTIONS


class SQLError(Exception):
    pass


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool
    elapsed_s: float

    def as_dict(self) -> dict:
        return {
            "columns": self.columns,
            "rows": [list(r) for r in self.rows],
            "row_count": len(self.rows),
            "truncated": self.truncated,
            "note": "Result truncated: add filters, aggregate, or use LIMIT." if self.truncated else "",
        }


_START = re.compile(r"^\s*(?:--[^\n]*\n\s*|/\*.*?\*/\s*)*(select|with)\b", re.IGNORECASE | re.DOTALL)


class ReadOnlySQL:
    def __init__(
        self,
        path: Path,
        max_rows: int = 200,
        timeout_s: float = 5.0,
        allowed_tables: set[str] | None = None,
        blocked_columns: set[str] | None = None,  # {"policyholders.ssn", ...}
        descriptions: dict[str, str] | None = None,  # data dictionary: {"claims.status": "O=open, C=closed"}
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise SQLError(f"No database at {self.path}")
        self.max_rows, self.timeout_s = max_rows, timeout_s
        self.allowed_tables = {t.lower() for t in allowed_tables} if allowed_tables else None
        self.blocked_columns = {c.lower() for c in blocked_columns or set()}
        self.descriptions = descriptions or {}

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)

    def _authorizer(self, action: int, arg1, arg2, _db, _trigger) -> int:
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            table = (arg1 or "").lower()
            if table.startswith("sqlite_"):
                return sqlite3.SQLITE_DENY
            if self.allowed_tables is not None and table not in self.allowed_tables:
                return sqlite3.SQLITE_DENY
            if f"{table}.{(arg2 or '').lower()}" in self.blocked_columns:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:  # ordinary functions, but not load_extension, readfile, ...
            return sqlite3.SQLITE_DENY if (arg2 or "").lower() in _DENIED_FUNCTIONS else sqlite3.SQLITE_OK
        if action == getattr(sqlite3, "SQLITE_RECURSIVE", 33):  # WITH RECURSIVE
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY  # writes, PRAGMA, ATTACH, temp tables, ... all refused by the engine

    def tables(self) -> list[str]:
        with self._connect() as c:
            names = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view') "
                                             "AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        return [n for n in names if self.allowed_tables is None or n.lower() in self.allowed_tables]

    def schema(self, sample_rows: int = 3) -> str:
        """Tables, columns, row counts, data-dictionary notes and sample rows: what the model needs to write SQL."""
        out = []
        with self._connect() as c:
            for table in self.tables():
                cols = [(r[1], r[2]) for r in c.execute(f'PRAGMA table_info("{table}")')]
                visible = [(n, t) for n, t in cols if f"{table.lower()}.{n.lower()}" not in self.blocked_columns]
                count = c.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                out.append(f"TABLE {table} ({count:,} rows)")
                if table in self.descriptions:
                    out.append(f"  -- {self.descriptions[table]}")
                for name, typ in visible:
                    note = self.descriptions.get(f"{table}.{name}")
                    out.append(f"  {name} {typ or ''}".rstrip() + (f"  -- {note}" if note else ""))
                hidden = len(cols) - len(visible)
                if hidden:
                    out.append(f"  ({hidden} restricted column(s) not shown)")
                if sample_rows and visible:
                    names = ", ".join(f'"{n}"' for n, _ in visible)
                    rows = c.execute(f'SELECT {names} FROM "{table}" LIMIT {int(sample_rows)}').fetchall()
                    for r in rows:
                        out.append("  e.g. " + ", ".join(f"{n}={v!r}" for (n, _), v in zip(visible, r, strict=True)))
                out.append("")
        return "\n".join(out).strip()

    def query(self, sql: str) -> QueryResult:
        if not _START.match(sql):
            raise SQLError("Only read queries (SELECT or WITH ... SELECT) are allowed.")
        conn = self._connect()
        deadline = time.monotonic() + self.timeout_s
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        conn.set_authorizer(self._authorizer)
        start = time.monotonic()
        try:
            cur = conn.execute(sql)
            rows = cur.fetchmany(self.max_rows + 1)
            columns = [d[0] for d in cur.description or []]
        except sqlite3.DatabaseError as exc:
            msg = str(exc)
            if "interrupted" in msg:
                msg = f"Query exceeded the {self.timeout_s:g}s time limit. Filter earlier or aggregate."
            elif "not authorized" in msg or "prohibited" in msg:
                msg = "Not allowed: the query touches a table or column this agent may not read, or isn't a read."
            raise SQLError(msg) from None
        except sqlite3.Warning as exc:  # e.g. "You can only execute one statement at a time."
            raise SQLError(str(exc)) from None
        finally:
            conn.close()
        return QueryResult(columns, [tuple(r) for r in rows[: self.max_rows]], len(rows) > self.max_rows, time.monotonic() - start)


def _canon_row(row: tuple) -> tuple:
    return tuple(round(v, 4) if isinstance(v, float) else v for v in row)


def execution_match(db: Path, gold_sql: str, predicted_sql: str, ordered: bool = False) -> bool:
    """True if both queries return the same rows (as a multiset unless `ordered`). Column names are ignored."""
    ro = ReadOnlySQL(db, max_rows=100_000)
    gold = [_canon_row(r) for r in ro.query(gold_sql).rows]
    try:
        pred = [_canon_row(r) for r in ro.query(predicted_sql).rows]
    except SQLError:
        return False
    return gold == pred if ordered else Counter(gold) == Counter(pred)

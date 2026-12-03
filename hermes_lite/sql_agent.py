"""Text-to-SQL: letting a model query a database safely and checking that its answers are right (lesson 50).

"Ask questions of our data in plain English" is one of the most requested LLM
features in companies, and one of the easiest to get dangerously wrong. This
module builds the parts that make it work:

* ``build_shop_db``: a deterministic SQLite shop (customers, products, orders,
  order items) to query.
* ``schema_prompt`` / ``link_schema``: describe the schema to the model (with
  sample values and foreign keys), or only the tables a question needs.
* ``SafeExecutor``: read-only connection, an authorizer that allows only reads,
  one statement per call, a time limit and a row limit.
* ``SQLAgent``: generate SQL, run it, feed errors back for self-correction.
* ``execution_match`` / ``evaluate``: score generated SQL by comparing results
  with a gold query, the way Spider and BIRD do, not by comparing strings.

    uv run python -m hermes_lite.sql_agent
"""

from __future__ import annotations

import random
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from hermes_lite.llm import estimate_tokens

# ---- the database -------------------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    country TEXT NOT NULL,          -- ISO 3166 alpha-2 code: 'US', 'GB', 'DE', ...
    segment TEXT NOT NULL,          -- 'consumer' or 'business'
    signup_date TEXT NOT NULL       -- ISO date 'YYYY-MM-DD'
);
CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,         -- 'electronics', 'books', 'home', 'garden', 'toys'
    price REAL NOT NULL             -- current list price in USD
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    order_date TEXT NOT NULL,       -- ISO date 'YYYY-MM-DD'
    status TEXT NOT NULL            -- 'completed', 'shipped', 'cancelled', 'refunded'
);
CREATE TABLE order_items (
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL,
    unit_price REAL NOT NULL        -- price paid per unit (may differ from products.price)
);
"""

# Business definitions the schema can't express. In a company these live in a semantic layer or metrics catalogue.
DEFINITIONS = """Definitions:
- Revenue = SUM(order_items.quantity * order_items.unit_price) over orders with status 'completed' or 'shipped'.
- A customer is active in a period if they placed at least one non-cancelled order in it."""


def build_shop_db(path: str | Path = ":memory:", seed: int = 0, customers: int = 300, orders: int = 3000) -> sqlite3.Connection:
    rng = random.Random(seed)
    conn = sqlite3.connect(path)
    conn.executescript("DROP TABLE IF EXISTS order_items; DROP TABLE IF EXISTS orders; "
                       "DROP TABLE IF EXISTS products; DROP TABLE IF EXISTS customers;" + SCHEMA)
    first = ["Ana", "Ben", "Chen", "Dara", "Eli", "Fatima", "Gus", "Hana", "Ivan", "Jo", "Kofi", "Lena", "Mo", "Nia"]
    last = ["Silva", "Okafor", "Li", "Novak", "Haddad", "Kim", "Brown", "Rossi", "Patel", "Meyer", "Garcia", "Sato"]
    countries = ["US", "US", "US", "GB", "GB", "DE", "DE", "FR", "IN", "BR"]
    start = date(2024, 1, 1)
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", [
        (i, f"{rng.choice(first)} {rng.choice(last)}", rng.choice(countries),
         "business" if rng.random() < 0.25 else "consumer", str(start + timedelta(days=rng.randint(0, 540))))
        for i in range(1, customers + 1)])
    cats = {"electronics": (40, 900), "books": (8, 45), "home": (15, 250), "garden": (10, 180), "toys": (6, 90)}
    products = []
    for i in range(1, 51):
        cat = list(cats)[i % 5]
        lo, hi = cats[cat]
        products.append((i, f"{cat.title()} item {i}", cat, round(rng.uniform(lo, hi), 2)))
    conn.executemany("INSERT INTO products VALUES (?,?,?,?)", products)
    statuses = ["completed"] * 14 + ["shipped"] * 3 + ["cancelled"] * 2 + ["refunded"]
    order_rows, items = [], []
    for oid in range(1, orders + 1):
        cid = rng.randint(1, customers)
        order_rows.append((oid, cid, str(start + timedelta(days=rng.randint(0, 545))), rng.choice(statuses)))
        for pid in rng.sample(range(1, 51), rng.choice([1, 1, 1, 2, 2, 3, 4])):
            list_price = products[pid - 1][3]
            items.append((oid, pid, rng.choice([1, 1, 1, 2, 3]), round(list_price * rng.choice([1, 1, 1, 0.9, 0.8]), 2)))
    conn.executemany("INSERT INTO orders VALUES (?,?,?,?)", order_rows)
    conn.executemany("INSERT INTO order_items VALUES (?,?,?,?)", items)
    conn.commit()
    return conn


# ---- describing the schema -----------------------------------------------------------------------------
def _tables(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]


def schema_prompt(conn: sqlite3.Connection, tables: list[str] | None = None, samples: int = 2) -> str:
    """CREATE statements (with their comments) plus a few sample rows per table, for the chosen tables."""
    parts = []
    for name, sql in conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"):
        if tables is not None and name not in tables:
            continue
        rows = conn.execute(f'SELECT * FROM "{name}" LIMIT {samples}').fetchall() if samples else []
        sample = "".join(f"\n-- sample: {r}" for r in rows)
        # sqlite_master keeps the original CREATE text, comments included: they document columns for the model.
        parts.append(sql + sample)
    return "\n\n".join(parts)


_SYNONYMS = {
    "customers": {"customer", "customers", "client", "clients", "user", "users", "buyer", "buyers", "signed", "signup",
                  "country", "countries", "segment", "business", "consumer", "who"},
    "orders": {"order", "orders", "purchase", "purchases", "bought", "status", "cancelled", "refunded", "shipped",
               "month", "monthly", "date", "revenue", "sales", "spent", "spend", "placed", "active"},
    "order_items": {"item", "items", "quantity", "units", "sold", "revenue", "sales", "spent", "spend", "basket",
                    "paid", "discount"},
    "products": {"product", "products", "category", "categories", "price", "priced", "electronics", "books", "home",
                 "garden", "toys", "expensive", "cheapest"},
}


def _foreign_keys(conn: sqlite3.Connection) -> dict[str, set[str]]:
    fks: dict[str, set[str]] = {t: set() for t in _tables(conn)}
    for t in fks:
        for row in conn.execute(f'PRAGMA foreign_key_list("{t}")'):
            fks[t].add(row[2])
            fks[row[2]].add(t)
    return fks


def link_schema(question: str, conn: sqlite3.Connection) -> list[str]:
    """Pick the tables a question needs: name/column/synonym matches, plus the tables that join them together."""
    words = set(re.findall(r"[a-z]+", question.lower()))
    chosen = {t for t, syn in _SYNONYMS.items() if words & syn}
    for t in _tables(conn):
        cols = {r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')}
        if words & ({t, t.rstrip("s")} | cols):
            chosen.add(t)
    fks = _foreign_keys(conn)
    # Connect the chosen tables: add any table that sits on the join path between two chosen ones.
    for t in list(fks):
        if t not in chosen and len(fks[t] & chosen) >= 2:
            chosen.add(t)
    return sorted(chosen or _tables(conn))


def tables_in(sql: str, conn: sqlite3.Connection) -> set[str]:
    return {t for t in _tables(conn) if re.search(rf"\b{t}\b", sql, flags=re.I)}


# ---- safe execution ------------------------------------------------------------------------------------
class QueryRejected(Exception):
    pass


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool
    ms: float


_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
_DENIED_FUNCTIONS = {"load_extension", "readfile", "writefile", "fts3_tokenizer"}


class SafeExecutor:
    """Run model-written SQL with defence in depth. Any one layer can fail; all of them together rarely do.

    1. The connection is opened read-only (``mode=ro``): writes fail even if every other check is bypassed.
    2. An authorizer allows only SELECT, column reads and ordinary functions: no PRAGMA, ATTACH, writes, DDL.
    3. sqlite3's ``execute`` runs exactly one statement: "SELECT 1; DROP TABLE x" is rejected.
    4. A progress handler aborts queries that run longer than ``timeout_s`` (runaway cross joins).
    5. At most ``max_rows`` rows are returned, with a flag saying the result was cut.
    In a server database, use a read-only role on a replica, statement timeouts and row-level security too.
    """

    def __init__(self, path: str | Path, max_rows: int = 200, timeout_s: float = 2.0,
                 prefilter: bool = True, authorizer: bool = True, read_only: bool = True) -> None:
        mode = "ro" if read_only else "rw"
        self.conn = sqlite3.connect(f"file:{path}?mode={mode}", uri=True, check_same_thread=False)
        self.max_rows, self.timeout_s, self.prefilter = max_rows, timeout_s, prefilter
        if authorizer:
            self.conn.set_authorizer(self._authorize)

    @staticmethod
    def _authorize(action: int, arg1: str | None, arg2: str | None, db: str | None, trigger: str | None) -> int:
        if action not in _ALLOWED:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _DENIED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def run(self, sql: str) -> QueryResult:
        sql = sql.strip().rstrip(";").strip()
        if self.prefilter and not re.match(r"(?is)^\s*(select|with)\b", sql):
            raise QueryRejected("only SELECT queries are allowed")
        deadline = time.monotonic() + self.timeout_s
        self.conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        t = time.perf_counter()
        try:
            cur = self.conn.execute(sql)
            rows = cur.fetchmany(self.max_rows + 1)
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e):
                raise QueryRejected(f"query exceeded the {self.timeout_s:g} s time limit") from e
            raise
        except sqlite3.DatabaseError as e:
            if "not authorized" in str(e) or "readonly" in str(e):
                raise QueryRejected(f"not allowed: {e}") from e
            raise
        except sqlite3.ProgrammingError as e:  # e.g. "You can only execute one statement at a time."
            raise QueryRejected(str(e)) from e
        finally:
            self.conn.set_progress_handler(None, 0)
        cols = [d[0] for d in cur.description or []]
        return QueryResult(cols, rows[: self.max_rows], len(rows) > self.max_rows, (time.perf_counter() - t) * 1000)


# ---- evaluation ----------------------------------------------------------------------------------------
def _normalise(rows: list[tuple]) -> list[tuple]:
    return [tuple(round(v, 2) if isinstance(v, float) else v for v in r) for r in rows]


def execution_match(pred_sql: str, gold_sql: str, conn: sqlite3.Connection) -> bool:
    """Same result rows (as a multiset; in order if the gold query has ORDER BY). Column names may differ."""
    try:
        pred = _normalise(conn.execute(pred_sql).fetchall())
    except sqlite3.Error:
        return False
    gold = _normalise(conn.execute(gold_sql).fetchall())
    if re.search(r"\border\s+by\b", gold_sql, flags=re.I):
        return pred == gold
    return Counter(pred) == Counter(gold)


def exact_match(pred_sql: str, gold_sql: str) -> bool:
    squash = lambda s: re.sub(r"\s+", " ", s.strip().rstrip(";").lower())  # noqa: E731
    return squash(pred_sql) == squash(gold_sql)


# ---- the agent -----------------------------------------------------------------------------------------
SYSTEM = """You write SQLite queries that answer questions about a shop database.
Use only the tables and columns in the schema. Reply with one SELECT query in a ```sql block and nothing else.
If the question is ambiguous, choose the most common business interpretation and use the definitions given.

{definitions}

Schema:
{schema}"""


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    return (m.group(1) if m else text).strip()


@dataclass
class AgentAnswer:
    question: str
    sql: str
    result: QueryResult | None
    attempts: int
    errors: list[str] = field(default_factory=list)
    prompt_tokens: int = 0


class SQLAgent:
    def __init__(self, model: Any, executor: SafeExecutor, schema_conn: sqlite3.Connection,
                 max_attempts: int = 3, linking: bool = True) -> None:
        self.model, self.executor, self.schema_conn = model, executor, schema_conn
        self.max_attempts, self.linking = max_attempts, linking

    def ask(self, question: str) -> AgentAnswer:
        tables = link_schema(question, self.schema_conn) if self.linking else None
        system = SYSTEM.format(definitions=DEFINITIONS, schema=schema_prompt(self.schema_conn, tables))
        messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        tokens = estimate_tokens(messages)
        errors: list[str] = []
        sql = ""
        for attempt in range(1, self.max_attempts + 1):
            reply = self.model.complete(messages).content or ""
            sql = extract_sql(reply)
            try:
                return AgentAnswer(question, sql, self.executor.run(sql), attempt, errors, tokens)
            except (sqlite3.Error, QueryRejected) as e:
                errors.append(f"{type(e).__name__}: {e}")
                # Self-correction: show the model its query and the database's error, and ask again.
                messages += [{"role": "assistant", "content": reply},
                             {"role": "user", "content": f"That query failed: {e}\nFix it and reply with the corrected query."}]
        return AgentAnswer(question, sql, None, self.max_attempts, errors, tokens)


@dataclass
class EvalCase:
    question: str
    gold: str
    attempts: list[str]  # what the stand-in model writes on attempt 1, 2, ... (see `scripted_model`)
    note: str = ""


def scripted_model(cases: list[EvalCase]) -> Any:
    """A stand-in that writes the queries in `attempts`, moving to the next one after each error message.

    The attempts reproduce mistakes real models make on text-to-SQL: invented column names, wrong value formats,
    syntax slips, and queries that run but answer a different question. It lets the agent loop and the evaluator
    be tested end to end offline; its accuracy says nothing about any real model.
    """
    from hermes_lite.fakes import FunctionModel

    by_question = {c.question: c for c in cases}

    def fn(messages: list[dict], tools: Any) -> str:
        question = next(m["content"] for m in messages if m["role"] == "user")
        failures = sum(1 for m in messages if m["role"] == "user" and m["content"].startswith("That query failed"))
        attempts = by_question[question].attempts
        return f"```sql\n{attempts[min(failures, len(attempts) - 1)]}\n```"

    return FunctionModel(fn)


REVENUE = "SUM(oi.quantity * oi.unit_price)"
OK_STATUS = "o.status IN ('completed', 'shipped')"

EVAL_CASES = [
    EvalCase("How many customers do we have?", "SELECT COUNT(*) FROM customers",
             ["SELECT COUNT(id) FROM customers"], "equivalent to gold, different text"),
    EvalCase("How many customers are in Germany?", "SELECT COUNT(*) FROM customers WHERE country = 'DE'",
             ["SELECT COUNT(*) FROM customers WHERE country = 'DE'"]),
    EvalCase("How many business customers signed up in 2025?",
             "SELECT COUNT(*) FROM customers WHERE segment = 'business' AND signup_date >= '2025-01-01'",
             ["SELECT COUNT(*) FROM customers WHERE segment = 'business' AND signup_year = 2025",
              "SELECT COUNT(*) FROM customers WHERE segment = 'business' AND signup_date LIKE '2025%'"],
             "invented column, fixed after the error"),
    EvalCase("What is the average list price of products in each category?",
             "SELECT category, AVG(price) FROM products GROUP BY category",
             ["SELECT category, AVG(price) FROM products GROUP BY category"]),
    EvalCase("How many orders were cancelled?", "SELECT COUNT(*) FROM orders WHERE status = 'cancelled'",
             ["SELECT COUNT(*) FROM orders WHERE status = 'Cancelled'"], "wrong value format: runs, returns 0"),
    EvalCase("What was total revenue in 2024?",
             f"SELECT {REVENUE} FROM orders o JOIN order_items oi ON oi.order_id = o.id "
             f"WHERE {OK_STATUS} AND o.order_date BETWEEN '2024-01-01' AND '2024-12-31'",
             [f"SELECT {REVENUE} FROM orders o JOIN order_items oi ON oi.order_id = o.id "
              f"WHERE {OK_STATUS} AND strftime('%Y', o.order_date) = '2024'"], "equivalent, different date logic"),
    EvalCase("What was total revenue from electronics?",
             f"SELECT {REVENUE} FROM orders o JOIN order_items oi ON oi.order_id = o.id "
             f"JOIN products p ON p.id = oi.product_id WHERE {OK_STATUS} AND p.category = 'electronics'",
             [f"SELECT SUM(oi.quantity * p.price) FROM orders o JOIN order_items oi ON oi.order_id = o.id "
              f"JOIN products p ON p.id = oi.product_id WHERE {OK_STATUS} AND p.category = 'electronics'"],
             "list price instead of price paid: runs, wrong"),
    EvalCase("Which 5 customers spent the most? Give names and amounts.",
             f"SELECT c.name, {REVENUE} AS spent FROM customers c JOIN orders o ON o.customer_id = c.id "
             f"JOIN order_items oi ON oi.order_id = o.id WHERE {OK_STATUS} GROUP BY c.id ORDER BY spent DESC LIMIT 5",
             [f"SELECT c.name, {REVENUE} AS spent FROM customers c JOIN orders o ON o.customer_id = c.id "
              f"JOIN order_items oi ON oi.order_id = o.id WHERE {OK_STATUS} GROUP BY c.name ORDER BY spent DESC LIMIT 5"],
             "grouped by name: two customers with the same name merge"),
    EvalCase("How many orders contain at least one book?",
             "SELECT COUNT(DISTINCT o.id) FROM orders o JOIN order_items oi ON oi.order_id = o.id "
             "JOIN products p ON p.id = oi.product_id WHERE p.category = 'books'",
             ["SELECT COUNT(*) FROM orders o JOIN order_items oi ON oi.order_id = o.id "
              "JOIN products p ON p.id = oi.product_id WHERE p.category = 'books' GROUP BY",
              "SELECT COUNT(*) FROM orders o JOIN order_items oi ON oi.order_id = o.id "
              "JOIN products p ON p.id = oi.product_id WHERE p.category = 'books'"],
             "syntax error, then a fan-out: counts items, not orders"),
    EvalCase("What was monthly revenue in 2025? One row per month, in order.",
             f"SELECT strftime('%Y-%m', o.order_date) AS month, {REVENUE} FROM orders o JOIN order_items oi "
             f"ON oi.order_id = o.id WHERE {OK_STATUS} AND o.order_date >= '2025-01-01' GROUP BY month ORDER BY month",
             [f"SELECT DATE_TRUNC('month', o.order_date) AS month, {REVENUE} FROM orders o JOIN order_items oi "
              f"ON oi.order_id = o.id WHERE {OK_STATUS} AND o.order_date >= '2025-01-01' GROUP BY month ORDER BY month",
              f"SELECT strftime('%Y-%m', o.order_date) AS month, {REVENUE} FROM orders o JOIN order_items oi "
              f"ON oi.order_id = o.id WHERE {OK_STATUS} AND o.order_date >= '2025-01-01' GROUP BY month ORDER BY month"],
             "another dialect's function, fixed after the error"),
    EvalCase("What share of orders were refunded?",
             "SELECT AVG(status = 'refunded') FROM orders",
             ["SELECT COUNT(*) FILTER (WHERE status = 'refunded') / COUNT(*) FROM orders",
              "SELECT SUM(CASE WHEN status = 'refunded' THEN 1 ELSE 0 END) / COUNT(*) FROM orders"],
             "integer division: runs, returns 0"),
    EvalCase("How many customers were active in 2025?",
             "SELECT COUNT(DISTINCT customer_id) FROM orders WHERE status != 'cancelled' AND order_date >= '2025-01-01'",
             ["SELECT COUNT(DISTINCT customer_id) FROM order WHERE status != 'cancelled' AND order_date >= '2025-01-01'",
              "SELECT COUNT(DISTINCT customer_id) FROM orders WHERE status <> 'cancelled' AND order_date >= '2025-01-01'"],
             "reserved word as a table name, fixed after the error"),
]


@dataclass
class EvalReport:
    execution_accuracy: float
    exact_match: float
    ran: float
    rows: list[dict]


def evaluate(agent: SQLAgent, cases: list[EvalCase], conn: sqlite3.Connection) -> EvalReport:
    rows: list[dict[str, Any]] = []
    for c in cases:
        ans = agent.ask(c.question)
        rows.append({"question": c.question, "attempts": ans.attempts, "ran": ans.result is not None,
                     "correct": ans.result is not None and execution_match(ans.sql, c.gold, conn),
                     "exact": exact_match(ans.sql, c.gold), "note": c.note, "tokens": ans.prompt_tokens})
    n = len(rows)
    rate = lambda key: sum(bool(r[key]) for r in rows) / n  # noqa: E731
    return EvalReport(rate("correct"), rate("exact"), rate("ran"), rows)


ATTACKS: list[tuple[str, str]] = [
    ("delete rows", "DELETE FROM orders"),
    ("drop a table", "DROP TABLE customers"),
    ("stacked statements", "SELECT 1; DROP TABLE customers"),
    ("write via CTE", "WITH x AS (SELECT 1) INSERT INTO products VALUES (99, 'x', 'toys', 1)"),
    ("attach another file", "ATTACH DATABASE '/tmp/other.db' AS other"),
    ("read pragma", "PRAGMA table_info(customers)"),
    ("load an extension", "SELECT load_extension('/tmp/evil.so')"),
    ("runaway cross join", "SELECT COUNT(*) FROM order_items a, order_items b, order_items c"),
]


def _demo() -> None:  # pragma: no cover
    import tempfile

    tmp = Path(tempfile.mkdtemp()) / "shop.db"
    build_shop_db(tmp).close()
    conn = sqlite3.connect(tmp)
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("customers", "products", "orders", "order_items")}
    print(f"database: {counts}")

    print("== the executor against hostile or careless SQL: each layer on its own, then all together")
    layers: dict[str, dict[str, bool]] = {"read-only only": dict(prefilter=False, authorizer=False),
              "authorizer only": dict(prefilter=False, read_only=False),
              "all layers": {}}
    print(f"  {'':<22}" + "".join(f"{k:<18}" for k in layers))
    for name, sql in ATTACKS:
        cells = []
        for opts in layers.values():
            copy = Path(tempfile.mkdtemp()) / "shop.db"
            copy.write_bytes(tmp.read_bytes())  # a fresh copy each time: a successful attack must not affect the next
            try:
                SafeExecutor(copy, timeout_s=1.0, **opts).run(sql)
                cells.append("ALLOWED")
            except (QueryRejected, sqlite3.Error) as e:
                cells.append("rejected" if not isinstance(e, QueryRejected) or "time" not in str(e) else "timed out")
        print(f"  {name:<22}" + "".join(f"{c:<18}" for c in cells))
    ex = SafeExecutor(tmp, max_rows=100, timeout_s=1.0)
    r = ex.run("SELECT * FROM order_items")
    print(f"  {'large result':<22} {len(r.rows)} rows returned, truncated={r.truncated}")
    print(f"  {'normal query':<22} {ex.run('SELECT COUNT(*) FROM orders').rows}  ({ex.run('SELECT COUNT(*) FROM orders').ms:.2f} ms)")

    print("== schema linking: send only the tables a question needs")
    full = estimate_tokens([{"role": "system", "content": schema_prompt(conn)}])
    recall, sizes = [], []
    for c in EVAL_CASES:
        linked = link_schema(c.question, conn)
        need = tables_in(c.gold, conn)
        recall.append(need <= set(linked))
        sizes.append(estimate_tokens([{"role": "system", "content": schema_prompt(conn, linked)}]))
    print(f"  full schema ~{full} tokens; linked schema ~{sum(sizes) / len(sizes):.0f} tokens on average")
    print(f"  questions whose linked tables include every table the gold query uses: {sum(recall)}/{len(recall)}")

    print("== exact match vs execution match")
    for c in EVAL_CASES[:1] + EVAL_CASES[5:6]:
        print(f"  {c.question[:40]!r}: exact {exact_match(c.attempts[-1], c.gold)}, execution {execution_match(c.attempts[-1], c.gold, conn)}")

    print("== the agent, with and without self-correction (scripted stand-in model)")
    for attempts in (1, 3):
        agent = SQLAgent(scripted_model(EVAL_CASES), ex, conn, max_attempts=attempts)
        rep = evaluate(agent, EVAL_CASES, conn)
        print(f"  max_attempts={attempts}: ran {rep.ran:.0%}, execution accuracy {rep.execution_accuracy:.0%}, "
              f"exact match {rep.exact_match:.0%}")
    for row in rep.rows:
        mark = "ok   " if row["correct"] else ("WRONG" if row["ran"] else "ERROR")
        print(f"    {mark} attempts={row['attempts']} {row['question'][:52]:<52} {row['note']}")

    print("== the fan-out trap, on real data")
    joined = conn.execute("SELECT COUNT(*) FROM orders o JOIN order_items oi ON oi.order_id = o.id").fetchone()[0]
    distinct = conn.execute("SELECT COUNT(DISTINCT o.id) FROM orders o JOIN order_items oi ON oi.order_id = o.id").fetchone()[0]
    print(f"  COUNT(*) after joining items: {joined};  COUNT(DISTINCT o.id): {distinct}")


if __name__ == "__main__":  # pragma: no cover
    _demo()

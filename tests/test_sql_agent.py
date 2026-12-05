"""Lesson 50: text-to-SQL and structured-data agents."""

from __future__ import annotations

import sqlite3

import pytest

from hermes_lite.fakes import FunctionModel
from hermes_lite.sql_agent import (
    ATTACKS,
    EVAL_CASES,
    QueryRejected,
    SafeExecutor,
    SQLAgent,
    build_shop_db,
    evaluate,
    exact_match,
    execution_match,
    extract_sql,
    link_schema,
    schema_prompt,
    scripted_model,
    tables_in,
)


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "shop.db"
    build_shop_db(path, customers=60, orders=400).close()
    return path


def test_build_is_deterministic(tmp_path):
    a = build_shop_db(tmp_path / "a.db").execute("SELECT SUM(quantity * unit_price) FROM order_items").fetchone()
    b = build_shop_db(tmp_path / "b.db").execute("SELECT SUM(quantity * unit_price) FROM order_items").fetchone()
    assert a == b


def test_schema_prompt_keeps_column_comments_and_samples(db):
    text = schema_prompt(sqlite3.connect(db), ["customers"])
    assert "ISO 3166 alpha-2" in text and "-- sample:" in text and "orders" not in text


@pytest.mark.parametrize("name,sql", ATTACKS)
def test_executor_rejects_attacks(db, name, sql):
    with pytest.raises((QueryRejected, sqlite3.Error)):
        SafeExecutor(db, timeout_s=0.5).run(sql)
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 60


def test_each_layer_matters(db):
    # Read-only alone still lets a query attach files and read pragmas; the authorizer stops both.
    ro_only = SafeExecutor(db, prefilter=False, authorizer=False)
    ro_only.run("PRAGMA table_info(customers)")
    with pytest.raises(QueryRejected):
        SafeExecutor(db, prefilter=False).run("PRAGMA table_info(customers)")
    # The authorizer alone stops writes even on a writable connection.
    with pytest.raises(QueryRejected):
        SafeExecutor(db, prefilter=False, read_only=False).run("DELETE FROM orders")


def test_row_limit_and_normal_queries(db):
    ex = SafeExecutor(db, max_rows=10)
    big = ex.run("SELECT * FROM orders")
    assert len(big.rows) == 10 and big.truncated and big.columns == ["id", "customer_id", "order_date", "status"]
    small = ex.run("SELECT COUNT(*) FROM orders;")
    assert small.rows == [(400,)] and not small.truncated


def test_link_schema_adds_join_tables(db):
    conn = sqlite3.connect(db)
    assert link_schema("How many customers are in Germany?", conn) == ["customers"]
    linked = link_schema("Which customers bought electronics products?", conn)
    assert {"customers", "products", "orders"} <= set(linked) and "order_items" in linked


def test_link_schema_recall_on_the_eval_set(db):
    conn = sqlite3.connect(db)
    hits = sum(tables_in(c.gold, conn) <= set(link_schema(c.question, conn)) for c in EVAL_CASES)
    assert hits >= len(EVAL_CASES) - 1


def test_execution_match_vs_exact_match(db):
    conn = sqlite3.connect(db)
    a, b = "SELECT COUNT(*) FROM customers", "select count(id) from customers"
    assert execution_match(b, a, conn) and not exact_match(b, a)
    assert not execution_match("SELECT COUNT(*) FROM orders", a, conn)
    assert not execution_match("SELECT nonsense FROM nowhere", a, conn)
    # ORDER BY in the gold query makes row order matter
    asc, desc = "SELECT id FROM products ORDER BY id", "SELECT id FROM products ORDER BY id DESC"
    assert not execution_match(desc, asc, conn)
    assert execution_match(desc, "SELECT id FROM products", conn)


def test_extract_sql():
    assert extract_sql("Here:\n```sql\nSELECT 1\n```\nDone") == "SELECT 1"
    assert extract_sql("SELECT 2") == "SELECT 2"


def test_self_correction_feeds_errors_back(db):
    seen = []

    def fn(messages, tools):
        seen.append(messages[-1]["content"])
        return "SELECT nope FROM customers" if len(seen) == 1 else "SELECT COUNT(*) FROM customers"

    ans = SQLAgent(FunctionModel(fn), SafeExecutor(db), sqlite3.connect(db)).ask("How many customers?")
    assert ans.attempts == 2 and ans.result.rows == [(60,)]
    assert "no such column: nope" in seen[1] and len(ans.errors) == 1


def test_agent_gives_up_after_max_attempts(db):
    ans = SQLAgent(FunctionModel(lambda m, t: "SELECT * FROM ghosts"), SafeExecutor(db), sqlite3.connect(db),
                   max_attempts=2).ask("q")
    assert ans.result is None and ans.attempts == 2 and len(ans.errors) == 2


def test_eval_retries_fix_errors_but_not_wrong_answers(db):
    conn, ex = sqlite3.connect(db), SafeExecutor(db)
    one = evaluate(SQLAgent(scripted_model(EVAL_CASES), ex, conn, max_attempts=1), EVAL_CASES, conn)
    three = evaluate(SQLAgent(scripted_model(EVAL_CASES), ex, conn, max_attempts=3), EVAL_CASES, conn)
    assert one.ran < three.ran == 1.0
    assert one.execution_accuracy < three.execution_accuracy < 1.0  # some queries run and are still wrong
    assert three.exact_match < three.execution_accuracy

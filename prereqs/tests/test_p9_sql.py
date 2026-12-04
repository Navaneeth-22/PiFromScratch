"""Checks for prerequisite P9: SQL. Run: uv run pytest prereqs/tests/test_p9_sql.py"""

from __future__ import annotations

import sqlite3

import pytest
from conftest import load

m = load("p9_sql")


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.executescript(m.SCHEMA)
    c.executemany("INSERT INTO customers VALUES (?,?,?)",
                  [(1, "Ana", "DE"), (2, "Ben", "US"), (3, "Chen", "US"), (4, "Dara", "GB"), (5, "Eli", "US")])
    c.executemany("INSERT INTO products VALUES (?,?,?)", [(1, "Shelf", 80.0), (2, "Lamp", 25.0), (3, "Book", 12.5)])
    c.executemany("INSERT INTO orders VALUES (?,?,?)",
                  [(1, 1, "2025-01-05"), (2, 2, "2025-02-10"), (3, 2, "2025-03-01"), (4, 3, "2025-03-15")])
    c.executemany("INSERT INTO order_items VALUES (?,?,?)",
                  [(1, 1, 1), (1, 3, 2), (2, 2, 4), (3, 3, 10), (4, 1, 2)])
    c.commit()
    return c


def test_customers_in_uses_parameters(conn):
    assert m.customers_in(conn, "US") == ["Ben", "Chen", "Eli"]
    assert m.customers_in(conn, "FR") == []
    assert m.customers_in(conn, "x' OR '1'='1") == []  # string formatting would return every customer


def test_order_counts_includes_customers_without_orders(conn):
    assert m.order_counts(conn) == [("Ben", 2), ("Ana", 1), ("Chen", 1), ("Dara", 0), ("Eli", 0)]


def test_revenue_by_product(conn):
    # Shelf: 1 x 80 + 2 x 80 = 240; Book: 2 x 12.5 + 10 x 12.5 = 150; Lamp: 4 x 25 = 100
    assert m.revenue_by_product(conn, 2) == [("Shelf", 240.0), ("Book", 150.0)]


def test_countries_with_at_least(conn):
    assert m.countries_with_at_least(conn, 2) == ["US"]
    assert m.countries_with_at_least(conn, 1) == ["DE", "GB", "US"]


def test_orders_between(conn):
    assert m.orders_between(conn, "2025-02-01", "2025-03-01") == 2
    assert m.orders_between(conn, "2024-01-01", "2024-12-31") == 0


def test_create_order_is_atomic(conn):
    oid = m.create_order(conn, 4, "2025-04-01", [(2, 1), (3, 3)])
    assert conn.execute("SELECT COUNT(*) FROM order_items WHERE order_id = ?", (oid,)).fetchone()[0] == 2
    before = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    with pytest.raises(ValueError):
        m.create_order(conn, 4, "2025-04-02", [(1, 1), (99, 1)])
    assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == before
    assert conn.execute("SELECT COUNT(*) FROM order_items").fetchone()[0] == 7  # 5 original + 2 from the good order

"""Prerequisite P9: SQL with sqlite3.

Exercises: replace every `raise NotImplementedError` with your code, then run the checks.
Stuck? The reference solution is in prereqs/solutions/ (try for 10 minutes first).

Every function receives an open sqlite3 connection to a database with this schema (see SCHEMA):
customers(id, name, country), products(id, name, price), orders(id, customer_id, created_at),
order_items(order_id, product_id, quantity).
Always pass values as query parameters (?), never by formatting them into the SQL string.
Check your own version with: uv run pytest prereqs/tests/test_p9_sql.py
"""

from __future__ import annotations

import sqlite3

SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, country TEXT NOT NULL);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT NOT NULL, price REAL NOT NULL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id),
                     created_at TEXT NOT NULL);
CREATE TABLE order_items (order_id INTEGER NOT NULL REFERENCES orders(id),
                          product_id INTEGER NOT NULL REFERENCES products(id), quantity INTEGER NOT NULL);
"""


def customers_in(conn: sqlite3.Connection, country: str) -> list[str]:
    """Names of customers in `country`, alphabetical."""
    raise NotImplementedError("your code here")


def order_counts(conn: sqlite3.Connection) -> list[tuple[str, int]]:
    """(customer name, number of orders) for EVERY customer, including those with no orders (count 0),
    most orders first, ties by name."""
    raise NotImplementedError("your code here")


def revenue_by_product(conn: sqlite3.Connection, top: int) -> list[tuple[str, float]]:
    """The `top` products by revenue (quantity x price summed over all order items), highest first."""
    raise NotImplementedError("your code here")


def countries_with_at_least(conn: sqlite3.Connection, n: int) -> list[str]:
    """Countries with at least n customers, alphabetical (GROUP BY ... HAVING)."""
    raise NotImplementedError("your code here")


def orders_between(conn: sqlite3.Connection, start: str, end: str) -> int:
    """How many orders have created_at between start and end inclusive (ISO dates 'YYYY-MM-DD')."""
    raise NotImplementedError("your code here")


def create_order(conn: sqlite3.Connection, customer_id: int, created_at: str, items: list[tuple[int, int]]) -> int:
    """Insert an order and its (product_id, quantity) items in ONE transaction and return the new order id.
    If any product id doesn't exist, raise ValueError and leave the database unchanged."""
    raise NotImplementedError("your code here")

# P9: SQL in 40 minutes

**Time:** about 40 minutes · **Practice:** [`prereqs/exercises/p9_sql.py`](../../prereqs/exercises/p9_sql.py) · **Check:** `uv run pytest prereqs/tests/test_p9_sql.py`

SQL shows up throughout the course:
- Sessions are stored in SQLite, with full-text search over past conversations (lesson 8).
- Durable job queues are database tables (lesson 39).
- Lesson 50 builds a text-to-SQL agent that writes queries for you, and you can only judge its queries if you can
  write them yourself.

Most AI engineering jobs also involve pulling data for evals out of a production database. Python ships with SQLite,
so there's nothing to install.

**Skip test:** if you can write a `LEFT JOIN` with `GROUP BY` and `HAVING`, explain why string-formatted queries are
dangerous, and use a transaction, do the practice file and move on.

## 1. Tables

A table has typed columns and rows. A **primary key** identifies each row, and a **foreign key** points at a row in
another table. The practice schema is a tiny shop:

```sql
CREATE TABLE customers   (id INTEGER PRIMARY KEY, name TEXT NOT NULL, country TEXT NOT NULL);
CREATE TABLE products    (id INTEGER PRIMARY KEY, name TEXT NOT NULL, price REAL NOT NULL);
CREATE TABLE orders      (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id),
                          created_at TEXT NOT NULL);
CREATE TABLE order_items (order_id INTEGER NOT NULL REFERENCES orders(id),
                          product_id INTEGER NOT NULL REFERENCES products(id), quantity INTEGER NOT NULL);
```

## 2. Reading: SELECT

```sql
SELECT name, country FROM customers
WHERE country = 'US' AND name LIKE 'B%'      -- filter rows; LIKE with % wildcards
ORDER BY name                                -- sort (DESC for descending)
LIMIT 10;                                    -- at most 10 rows

SELECT COUNT(*) FROM orders WHERE created_at BETWEEN '2025-02-01' AND '2025-03-01';   -- inclusive both ends
```

Store dates as ISO strings (`YYYY-MM-DD`): they sort and compare correctly as text.

## 3. Joins

A join combines rows from two tables where a condition matches.

```sql
SELECT c.name, o.id, o.created_at
FROM orders AS o
JOIN customers AS c ON c.id = o.customer_id;           -- INNER JOIN: only rows that match on both sides

SELECT c.name, COUNT(o.id) AS n_orders
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.id          -- LEFT JOIN: every customer, even with no orders
GROUP BY c.id
ORDER BY n_orders DESC, c.name;
```

Two traps to know:
- **INNER versus LEFT.** An inner join silently drops customers with no orders. Use `LEFT JOIN` when "every X" must
  appear, and `COUNT(o.id)`, not `COUNT(*)`, which would count the empty match as 1.
- **Fan-out.** Joining orders to order_items repeats each order once per item. Counting orders after that join
  over-counts. Lesson 50's agent makes exactly this mistake (5,960 "orders" instead of 3,000); `COUNT(DISTINCT o.id)`
  fixes it.

## 4. Aggregation

```sql
SELECT p.name, SUM(oi.quantity * p.price) AS revenue
FROM order_items AS oi JOIN products AS p ON p.id = oi.product_id
GROUP BY p.id                                -- one output row per product
ORDER BY revenue DESC
LIMIT 3;

SELECT country, COUNT(*) AS n FROM customers
GROUP BY country
HAVING COUNT(*) >= 2;                        -- HAVING filters groups; WHERE filters rows before grouping
```

`COUNT`, `SUM`, `AVG`, `MIN` and `MAX` are the aggregates you need. Every selected column must either be grouped or
be inside an aggregate.

## 5. Writing, transactions and parameters

```python
import sqlite3

conn = sqlite3.connect("shop.db")            # or ":memory:" for a throwaway database
rows = conn.execute("SELECT name FROM customers WHERE country = ? ORDER BY name", (country,)).fetchall()

with conn:                                    # a transaction: commits if the block succeeds, rolls back on error
    cur = conn.execute("INSERT INTO orders (customer_id, created_at) VALUES (?, ?)", (4, "2025-04-01"))
    order_id = cur.lastrowid
    conn.execute("INSERT INTO order_items VALUES (?, ?, ?)", (order_id, 2, 1))
```

- **Always use parameters (`?`)**, never f-strings or `%`, to put values into SQL. With
  `f"... WHERE country = '{country}'"`, the input `x' OR '1'='1` returns every customer. That's **SQL injection**, the
  same class of attack as prompt injection (lessons 22 and 49). Parameters send the value separately from the query
  text, so it can never become code.
- **Transactions** make several writes all-or-nothing. An order without its items, or items without an order, is a
  corrupt state. `with conn:` gives you atomicity for free.
- `fetchall()` gives a list of tuples and `fetchone()` gives one tuple or `None`.

## Practice

Open `prereqs/exercises/p9_sql.py`. The checks build a small in-memory shop and test that you:
- use a parameterized filter (one test tries an injection)
- keep customers with zero orders using a `LEFT JOIN`
- compute revenue per product with a join and `SUM`
- filter groups with `GROUP BY ... HAVING`
- count orders in a date range
- create an order with its items in one transaction that rolls back completely on a bad product id

```bash
uv run pytest prereqs/tests/test_p9_sql.py -v
```

## Key takeaways

- `SELECT ... FROM ... JOIN ... WHERE ... GROUP BY ... HAVING ... ORDER BY ... LIMIT`, in that order.
- `LEFT JOIN` keeps unmatched rows; watch for fan-out when joining one-to-many, and count `DISTINCT` ids.
- Always pass values as parameters: string-built SQL is an injection hole.
- Group related writes in a transaction (`with conn:`).

Next: [Lesson 00: Setup](../00-setup.md), now with everything it assumes. When you want Python at interview depth,
continue with [P10: Iteration in depth](p10-iteration.md).

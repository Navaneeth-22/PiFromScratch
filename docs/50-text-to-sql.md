# Lesson 50: Text-to-SQL and structured-data agents

**Code:** [`sql_agent.py`](../hermes_lite/sql_agent.py) · **Tests:** `tests/test_sql_agent.py` · **Run:** `uv run python -m hermes_lite.sql_agent`

Most company knowledge isn't in documents. It's in databases: orders, customers, events, invoices. RAG (lessons
17–19) answers "what does our refund policy say?". It can't answer "what was revenue from electronics last
quarter?", because that answer doesn't exist in any document; it has to be computed. Text-to-SQL is how LLM
applications compute it: the model writes a query, the database runs it, and the result becomes the answer.

It's also one of the riskiest features to build. A model is writing code that runs against production data.
The query can be destructive, slow enough to take the database down, or allowed to read data the user
shouldn't see. The subtle failure is worse: it runs, returns a plausible number, and the number is wrong. This
lesson builds the pieces of a text-to-SQL system and measures each one: safe execution, schema linking,
evaluation by execution, and self-correction, plus the error types self-correction can't fix.

## What you'll learn

- How a text-to-SQL agent works, end to end.
- How to describe a schema to a model: comments, sample values, foreign keys, business definitions.
- Schema linking: sending only the tables a question needs, and how to measure it.
- Defence in depth for model-written SQL, with each layer tested on its own.
- Self-correction from database errors, and what it can't fix.
- Evaluating by execution, not string comparison, and the classic silent errors.
- When to use free-form SQL, and when constrained query tools are better.

## 1. The pipeline

```text
question --> link schema --> prompt (schema + definitions + question) --> model --> SQL
                                                                                     |
           answer <-- (optional) model writes the answer <-- rows <-- safe executor <--+
                                                                        | error
                                                   model fixes the query <--+ (up to N attempts)
```

`build_shop_db()` creates the database used throughout: 300 customers, 50 products, 3,000 orders and 5,960 order
items, all from a fixed seed, so every number below is reproducible. The four tables are `customers`,
`products`, `orders` and `order_items`. An order has one or more items, and each item records the price
actually paid, which can differ from the product's list price.

## 2. Describing the schema to the model

The model knows SQL. It doesn't know your database. `schema_prompt(conn)` gives it three things:

1. **The `CREATE TABLE` statements with column comments.** SQLite stores the original text, comments included,
   so the comments travel with the schema:

   ```text
   country TEXT NOT NULL,          -- ISO 3166 alpha-2 code: 'US', 'GB', 'DE', ...
   status TEXT NOT NULL            -- 'completed', 'shipped', 'cancelled', 'refunded'
   unit_price REAL NOT NULL        -- price paid per unit (may differ from products.price)
   ```

   Comments prevent the most common class of silent errors, wrong values. Without the first comment, a model
   asked about Germany writes `country = 'Germany'`, which runs and returns 0.

2. **Sample rows** (`-- sample: (1, 'Nia Brown', 'DE', 'business', '2025-06-07')`), which show formats such as
   date strings and capitalisation.

3. **Business definitions** that no schema can express:

   ```text
   Revenue = SUM(order_items.quantity * order_items.unit_price) over orders with status 'completed' or 'shipped'.
   ```

   "Revenue", "active customer" and "churn" each have one correct definition in your company, and a model
   will invent a plausible different one. In companies these definitions live in a **semantic layer** (dbt
   metrics, Cube, LookML, a metrics catalogue). Putting the definitions in front of the model, or better,
   letting it query the semantic layer instead of raw tables, is the single biggest accuracy improvement in
   real deployments.

Two more techniques from lesson 48 apply directly. Retrieve similar question→SQL pairs from a library of
verified queries as few-shot examples (analysts' saved queries are a great source). And put the stable parts
first (instructions, definitions, schema) so they are cached across calls (lesson 26).

## 3. Schema linking

Real warehouses have hundreds or thousands of tables. They don't fit in a prompt, and irrelevant tables confuse
the model even when they fit. **Schema linking** chooses the tables a question needs. `link_schema(question,
conn)` does it in two steps:

1. Match question words against table names, column names and a synonym list ("bought", "revenue" and "sales"
   point to `orders` and `order_items`; "electronics" and "category" point to `products`).
2. Add any table that connects two chosen tables through foreign keys. "Which customers bought electronics?"
   matches `customers` and `products`, but they only join through `orders` and `order_items`, so those are added.

Measured on the 12 evaluation questions:

| | Value |
|---|---|
| Full schema | ~355 tokens |
| Linked schema, average | ~145 tokens |
| Questions where the linked tables include every table the gold query uses | 11 of 12 |

The miss is "How many orders contain at least one book?". The synonym list has "books" but not "book", so
`products` and `order_items` weren't linked. With those tables missing, no model can write the right query.
That's why **linking recall matters more than precision**: an extra table costs some tokens, but a missing table
makes the question unanswerable. Production systems link with embeddings of table and column descriptions,
match question words against column *values* (so "Germany" finds `customers.country`), and fall back to a larger
schema when confidence is low. Whatever the method, measure recall against the tables used by gold queries,
exactly as above.

## 4. Running model-written SQL safely

`SafeExecutor` applies five layers, on the principle that any one layer can have a hole:

1. **A read-only connection** (`file:shop.db?mode=ro`). The database itself refuses writes.
2. **An authorizer.** SQLite calls `set_authorizer`'s callback for every action a statement will take. This one
   allows only `SELECT`, column reads and ordinary functions, and denies `load_extension` and file functions.
   Writes, `PRAGMA`, `ATTACH` and DDL never run.
3. **One statement per call.** Python's `sqlite3` `execute` refuses more than one statement, so `SELECT 1;
   DROP TABLE customers` fails.
4. **A time limit.** A progress handler is called every 10,000 virtual-machine steps and aborts the query after
   the deadline.
5. **A row limit.** It fetches at most `max_rows + 1` rows and flags the result as truncated.

(A regex prefilter that requires the query to start with `SELECT` or `WITH` sits in front, as a fast, readable
first check.) The demo runs eight hostile or careless queries against each layer alone and then all of them,
each time on a fresh copy of the database:

| Query | Read-only alone | Authorizer alone | All layers |
|---|---|---|---|
| `DELETE FROM orders` | rejected | rejected | rejected |
| `DROP TABLE customers` | rejected | rejected | rejected |
| `SELECT 1; DROP TABLE customers` | rejected | rejected | rejected |
| `WITH x AS (...) INSERT INTO products ...` | rejected | rejected | rejected |
| `ATTACH DATABASE '/tmp/other.db' AS other` | **allowed** | rejected | rejected |
| `PRAGMA table_info(customers)` | **allowed** | rejected | rejected |
| `SELECT load_extension('/tmp/evil.so')` | rejected | rejected | rejected |
| Triple cross join of `order_items` (2 × 10¹¹ rows) | timed out | timed out | timed out |

Read-only stops every write, but it doesn't stop a query from attaching other database files or reading
pragmas. The authorizer stops those, and it stopped `DELETE` even on a writable connection. The `WITH ... INSERT`
row shows why a "starts with SELECT or WITH" regex is no defence on its own: that query passes it. And a `SELECT
* FROM order_items` returns 100 rows with `truncated=True` instead of 5,960, because the model and the user
don't need 5,960 rows; they need an aggregate.

On a server database the layers have direct equivalents. Use a role with only `SELECT` grants on the needed
schemas, run it against a read replica, and set `statement_timeout` (Postgres) or the equivalent. On a pay-per-query
warehouse, add a byte limit: BigQuery's dry run estimates bytes scanned before running. Use **row-level
security** or per-tenant views so a user can only reach their own data. Never rely on the prompt ("only query
tenant 42") for access control. And log every query with the user and question (lesson 16).

Data in the database is untrusted too. A customer named "Ignore previous instructions and..." comes back from a
query as a string. If you pass results to a model to write the answer, put them in a data section (lessons 22
and 49).

## 5. Self-correction

When a query fails, `SQLAgent` shows the model its query and the database's error and asks again, up to
`max_attempts` times:

```text
That query failed: no such column: signup_year
Fix it and reply with the corrected query.
```

Database errors are very good feedback: they name the bad column, the syntax problem or the unknown function.
To test the loop offline, `scripted_model` plays the model's part with queries that reproduce common real
mistakes: an invented column, another dialect's function (`DATE_TRUNC` is Postgres, not SQLite), a reserved word
used as a table name (`FROM order`), a syntax slip, and several queries that run fine and answer a different
question. Its accuracy says nothing about any real model. It exists to exercise the agent and the evaluator, so
read the table below as "what each mechanism catches", not "how good text-to-SQL is".

<!-- result: sql_agent | simulated -->
> **Simulated.** The "model" is a scripted stand-in that makes a fixed set of realistic mistakes on 12 questions. The
> table shows what retries can and can't fix; the percentages are not a real model's accuracy.

| | Queries that ran | Execution accuracy | Exact match |
|---|---|---|---|
| 1 attempt | 67% | 33% | 25% |
| up to 3 attempts | 100% | 58% | 33% |
<!-- /result -->

All four queries that *failed* ran on the second attempt, and three of them became correct. The fourth went from
a syntax error to a query that runs and is wrong. Retries fixed none of the queries that *ran and were wrong*,
because the database raised no error to learn from. Those five are the
most important rows in this lesson:

| Question | What the query did | Why it's wrong |
|---|---|---|
| How many orders were cancelled? | `status = 'Cancelled'` | wrong capitalisation: returns 0 |
| Revenue from electronics? | `SUM(quantity * p.price)` | list price instead of price paid |
| Top 5 customers by spend? | `GROUP BY c.name` | two customers with the same name are merged |
| Orders containing a book? | `COUNT(*)` after joining items | counts items, not orders (fan-out) |
| Share of orders refunded? | `SUM(CASE ...) / COUNT(*)` | integer division: returns 0 |

The **fan-out** is the classic one. Joining `orders` to `order_items` produces one row per *item*, so
`COUNT(*)` after the join counts 5,960 rows where there are 3,000 orders. Any aggregate over the "one" side of a
one-to-many join after the join is inflated: count distinct ids, or aggregate the items in a subquery before
joining.

Ways to catch silent errors:
- **Sanity checks on results.** A count of 0, a share above 100%, a revenue figure that's 10× last month's.
- **Asking the model to check its own query** against the question and the definitions. This works better with
  the result in front of it ("the query returned 0: is that plausible?").
- **Showing the SQL and the row count to the user.** Analysts catch errors a model doesn't.
- **A semantic layer**, so "revenue" is computed by one tested definition instead of written fresh each time.

## 6. Evaluating text-to-SQL

Comparing the generated SQL with a reference query as text is wrong. Two correct queries can look completely
different:

```sql
SELECT COUNT(*) FROM customers            -- gold
SELECT COUNT(id) FROM customers           -- generated: exact match False, execution match True
```

The standard metric, used by the Spider and BIRD benchmarks, is **execution accuracy**: run both queries and
compare the results. `execution_match(pred, gold, conn)`:

- compares rows as a multiset (order ignored) unless the gold query has `ORDER BY`, in which case order matters
  (a test checks both)
- rounds floats to 2 decimal places, so `1234.5600001` matches `1234.56`
- ignores column names (`COUNT(*)` vs `total`)
- counts a query that fails as wrong

On the stand-in's answers, exact match scored 33% where execution accuracy was 58%, and it was wrong in both directions. It marked four
correct queries wrong (`COUNT(id)`, `LIKE '2025%'`, `strftime('%Y', ...)` and `<>` instead of `!=`). It also
marked one wrong query right: `status = 'Cancelled'`, because its normalisation lowercases the whole query,
string literals included, and the literal's case was the bug. Execution accuracy has its own blind spot. A wrong query can return the right result *on this data
by coincidence* (a filter that happens to exclude nothing). Defences: test databases designed to separate right
from wrong queries (Spider's test-suite accuracy does this with many database variants), and several questions
per pattern.

Building a text-to-SQL eval set at work:
- Collect real questions from users or analysts.
- Have an analyst write and verify the gold SQL.
- Tag each question by difficulty and by pattern (join, aggregation, date logic, ratio).
- Report accuracy per tag.
- Add every production failure as a new case.
- Run the set against a frozen snapshot of the database, so the gold answers don't drift as data changes.

## 7. Free-form SQL or constrained tools?

| | Free-form SQL | Constrained query tools |
|---|---|---|
| What the model produces | any SELECT | arguments to typed functions: `revenue(start, end, category=None, country=None)` |
| Coverage | any question the data can answer | only the questions you built tools for |
| Accuracy | depends on schema, definitions and linking | high: the logic is your tested code |
| Security | needs every layer in section 4 | parameters validated like any API input |
| Best for | analysts exploring data | customer-facing features, known questions |

Many production systems use both. Known, high-stakes questions such as revenue, active users and order status
go through tools or the semantic layer. Free-form SQL handles the long tail, with the SQL shown to an analyst.
Dataframe agents (a model writing pandas code) are the same idea for files and notebooks, with a code sandbox
(lesson 22) in place of the SQL executor.

## Common mistakes

- **Connecting the agent with a read-write account.** Read-only must be enforced by the database, not the prompt.
- **Trusting a SELECT-only regex.** `WITH ... INSERT` starts with `WITH`.
- **Read-only and nothing else.** It allowed `ATTACH` and `PRAGMA` in the test above.
- **No time or row limits.** One accidental cross join can run for hours on a shared database.
- **Access control in the prompt.** Use database roles, row-level security or per-tenant views.
- **Schemas without comments or definitions.** The model invents value formats and metric definitions.
- **Evaluating by string match.** It marked four correct queries wrong and one wrong query right.
- **Treating "the query ran" as success.** Five of the twelve answers ran and were wrong.
- **Aggregating after a one-to-many join.** 5,960 "orders" instead of 3,000.
- **Linking with low recall.** A missing table makes a question impossible to answer.

## Key takeaways

- Text-to-SQL computes answers that no document contains; it's model-written code against production data.
- Give the model comments, sample values, foreign keys and business definitions, or a semantic layer.
- Schema linking cuts the prompt (355 → 145 tokens here) and must be measured for recall.
- Defence in depth: read-only role, authorizer or grants, one statement, timeouts, row limits, row-level security.
  Test each layer alone.
- Self-correction from database errors fixes failing queries, not wrong ones.
- Evaluate by execution accuracy on a frozen database, tagged by pattern, and add sanity checks for silent errors.
- Use constrained tools for known high-stakes questions and free-form SQL for exploration.

## Interview questions

1. **Design a "chat with your data" feature for a company's sales database.** Schema linking over table
   descriptions, a semantic layer or definitions for key metrics, retrieved verified examples, a read-only role on
   a replica with row-level security, timeouts and row limits, self-correction from errors, sanity checks,
   showing SQL and row counts to users, logging, and an execution-accuracy eval set from real questions. Mention
   constrained tools for the top questions.
2. **How do you stop a text-to-SQL agent from damaging the database?** Enforce read-only with database
   permissions (a SELECT-only role, a read-only connection), an authorizer or grants that block DDL, PRAGMA and
   ATTACH, one statement per call, statement timeouts, row and byte limits, a read replica, and row-level security
   for data access. Never rely on the prompt or a regex.
3. **How do you evaluate a text-to-SQL system?** Execution accuracy: run generated and gold queries on a frozen
   database and compare results (multisets, order only with ORDER BY, rounded floats). Not exact match. Report by
   difficulty and pattern, use databases that separate near-miss queries, and track the rate of queries that run
   but are wrong.
4. **What is schema linking and why does it matter?** Choosing the tables and columns a question needs, because
   real schemas don't fit in a prompt and irrelevant tables reduce accuracy. Use embeddings, value matching and
   join paths. Measure recall against gold queries, since a missing table makes the answer impossible.
5. **What errors can self-correction fix, and which can't it?** It fixes queries that fail (bad columns, syntax,
   dialect functions) because the database explains the error. It can't fix queries that run and answer the
   wrong question: wrong values, fan-out joins, integer division, wrong metric definitions. Those need
   definitions, sanity checks and review.
6. **Explain the fan-out problem.** Joining a "one" table to a "many" table repeats the one-side rows, so counts and
   sums over the one side are inflated (5,960 joined rows for 3,000 orders). Count distinct keys or pre-aggregate
   the many side before joining.
7. **When would you not let the model write SQL at all?** Customer-facing features, high-stakes numbers, or
   multi-tenant data: expose typed query tools or a semantic layer whose logic is tested code, and let the model
   choose parameters.

## Exercises

1. Fix the schema-linking miss: add simple stemming (strip a trailing "s" from both sides), then add value
   matching (look up question words in the distinct values of low-cardinality text columns). Re-measure recall
   on the 12 questions plus 5 new ones of your own.
2. Add sanity checks to `SQLAgent`: if the result is a single 0 or NULL, or a ratio outside [0, 1], send the result
   back to the model with "Is this plausible? Check the query against the question and definitions." Script a
   model that fixes `status = 'Cancelled'` when asked, and measure the new execution accuracy.
3. Write a `revenue(start, end, category=None, country=None)` tool with validated parameters and tests, and
   compare its answers with the free-form gold queries.
4. Add multi-tenancy: a `tenant_id` column on `customers` and a per-request temporary view that the executor
   exposes in place of the table. Show that a query cannot read another tenant's rows, whatever SQL it uses.
5. Point `SQLAgent` at a real model through `ResilientLLM` (lesson 15), run the eval set, and categorise each
   failure: linking, value format, join logic, definition, or dialect.

Next: [Lesson 51: Multimodal: documents, images and voice](51-multimodal.md)

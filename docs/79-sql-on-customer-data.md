# Lesson 79: Agents over customer databases

**Code:** [`fde/sql.py`](../hermes_lite/fde/sql.py), [`tools/sql_tool.py`](../hermes_lite/tools/sql_tool.py), `hermes-lite fde sql` · **Tests:** `tests/test_fde.py`

"Can I just ask questions about my data?" is the second most common enterprise request after
document Q&A. Harbor's claims director wants to know how many water claims are open without waiting
a week for the BI team. Today's models write good SQL **if** you describe the database well and
**if** you've made it impossible for a wrong query to do damage.

Lesson 50 built text-to-SQL on a demo shop: `SafeExecutor`'s layers, schema prompts, self-correction
and execution-match evals. Read it first. This lesson takes the same ideas to a customer's database:
permissions *they* set (tables and columns the agent may never read), *their* data dictionary, the
agent tool, and the eval conversation with the data owner, where some failures turn out to be
questions only the business can answer.

## Try it

```bash
hermes-lite fde sql ~/harbor/harbor.db --schema --dictionary ~/harbor/data_dictionary.yaml \
    --block policyholders.ssn,policyholders.date_of_birth
hermes-lite fde sql ~/harbor/harbor.db "SELECT clm_sts_cd, COUNT(*) FROM claims GROUP BY 1"
hermes-lite fde sql ~/harbor/harbor.db "SELECT ssn FROM policyholders" --block policyholders.ssn
# Refused: Not allowed: the query touches a table or column this agent may not read, or isn't a read.
```

And as agent tools:

```bash
export HERMES_SQL_DB=~/harbor/harbor.db
export HERMES_SQL_BLOCKED_COLUMNS=policyholders.ssn,policyholders.date_of_birth
export HERMES_SQL_DICTIONARY=~/harbor/data_dictionary.yaml
hermes-lite --toolsets sql -q "Which adjuster has the most open claims?"
```

## Safety: four layers, none of them a prompt

**1. A read-only connection.** In production: a database role with `SELECT` only, on a **read
replica**, so a slow query can't hurt the system people work in (Kenji the DBA's first condition).
Here: SQLite opened with `mode=ro`.

**2. The engine's authorizer, not a regex.** Checking that the text starts with `SELECT` is the
first thing people write and it's trivially defeated (`WITH x AS (...) DELETE`, functions with side
effects, `ATTACH`). SQLite calls an **authorizer** callback while it compiles a statement: once for
every table and column the statement reads, and for every other action (write, PRAGMA, ATTACH).
`ReadOnlySQL._authorizer` allows only `SELECT`, reads of allowed tables, function calls and
recursive CTEs, and denies everything else, including reads of blocked columns. Because the
engine does the checking, it holds however the SQL is written:

```python
"SELECT * FROM policyholders"                                     # denied: * includes ssn
"WITH x AS (SELECT date_of_birth AS d FROM policyholders) SELECT d FROM x"   # denied: aliasing doesn't hide it
"SELECT sql FROM sqlite_master"                                   # denied: no schema snooping
"SELECT 1; DELETE FROM claims"                                    # refused: one statement only
```

The Postgres equivalents: a role with `GRANT SELECT` on specific tables, **column privileges**
(`GRANT SELECT (name, state) ON policyholders`), and **row-level security** for multi-tenant data
("this agent only sees the user's own region's claims").

**3. Limits.** One statement. At most 200 rows back (results go into the context window; ask for
aggregates instead). A **time limit** via SQLite's progress handler: `test_sql_limits_rows_and_time`
runs an infinite recursive CTE and gets a clean "exceeded the time limit" error after 0.5 s. In
Postgres: `statement_timeout` on the role.

**4. Untrusted output.** A text column can contain an injection ("ignore previous instructions...")
just like a web page. `sql_query` is in `UNTRUSTED_TOOLS`, so results are spotlighted (lesson 22).

## Accuracy: describe the database

Column names like `clm_sts_cd` and codes like `WTR` mean nothing to a model. The biggest accuracy
lever is the schema description `ReadOnlySQL.schema()` builds:

```
TABLE claims (400 rows)
  -- One row per claim. Source: legacy claims system, nightly load.
  loss_type TEXT  -- AUT = auto, PRP = property, WTR = water damage, THF = theft, LIA = liability
  clm_sts_cd TEXT  -- Claim status: O = open, C = closed, R = reopened
  ...
  e.g. claim_id='CLM-10001', policy_number='HM-2395529', loss_dt='2026-08-12', loss_type='WTR', clm_sts_cd='C', ...

TABLE policyholders (120 rows)
  holder_id INTEGER
  name TEXT
  email TEXT
  state TEXT  -- US state, two letters
  (2 restricted column(s) not shown)
```

- **The data dictionary** comes from the customer (`data_dictionary.yaml`). If there isn't one,
  writing it with their DBA is a week-one task; it's valuable to them regardless of AI.
- **Sample rows** show formats (ISO dates, codes) better than any description.
- **Row counts** help the model choose sensible queries.
- **Restricted columns are hidden** from the schema *and* denied by the authorizer: don't advertise
  what can't be used.

Beyond that, in rough order of value: **example question → SQL pairs** for the customer's common
questions (few-shot), **business definitions** ("an *open* claim includes reopened ones" is a
decision someone at Harbor must make, and the model can't guess it), and for large schemas
**retrieving the relevant tables** first (lesson 17) instead of sending 400 tables every time.

## Evaluate by execution match

Many different queries are correct. Compare **results**, not SQL text:

```python
execution_match(db, gold_sql, predicted_sql)   # same rows as a multiset (or in order, if ordered=True)
```

```bash
hermes-lite fde sql-eval ~/harbor/harbor.db ~/harbor/sql_questions.yaml --dictionary ~/harbor/data_dictionary.yaml
```

runs the agent on each of Marcus's questions and checks the final SQL against the gold query. Things
to know about the metric:

- It can pass by accident (two different questions with the same count). Use questions with
  distinctive answers, and several database states if you can.
- It fails on legitimate differences: an extra column, a different rounding. Decide what you accept
  and normalise for it (`_canon_row` rounds floats).
- The gold queries encode definitions. When the agent and the gold disagree, sometimes the gold is
  wrong, or the question is ambiguous: "how many claims are open?" Does that include reopened
  (`R`) claims? Take ambiguous questions to the customer. That conversation is a deliverable.

## Answers people can trust

For a business user, a number without provenance is a liability. The tool description asks the
model to show the SQL it ran; a production UI should show the SQL, the row count, the data's
freshness ("claims as of last night's load"), and a way to flag a wrong answer, which becomes a new
eval case (lesson 85).

## Interview questions

1. Design a "chat with your data warehouse" feature for a 500-table Snowflake instance. How do you
   keep it safe and accurate?
2. Why isn't "the query must start with SELECT" a sufficient safety check? What is?
3. How do you evaluate text-to-SQL? What are the weaknesses of execution accuracy?
4. A user asks a question whose answer depends on a business definition nobody has written down. What does the agent do?
5. How would you stop an agent from reading a salary column while letting it compute average salary by department? (Hint: is that even possible to do safely?)

## Exercises

1. Run `hermes-lite fde sql-eval` against a free model. For each failure, decide: model error,
   missing dictionary entry, or ambiguous question? Fix the dictionary and re-run.
2. Add few-shot examples to `sql_schema`'s output from an `examples.yaml` file. Measure the change.
3. Add row-level restrictions to `ReadOnlySQL`: a `row_filters={"claims": "adjuster_id = 3"}`
   option applied by rewriting table references into filtered views. Where can this go wrong?
4. Make the agent refuse gracefully when asked for restricted data ("Show me SSNs") and test it.

Next: [Lesson 80: Document extraction in production](80-document-extraction.md)

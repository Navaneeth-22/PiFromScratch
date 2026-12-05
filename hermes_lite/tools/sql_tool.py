"""sql_schema / sql_query (lesson 50): question answering over a customer database.

Enable with ``--toolsets terminal,file,sql`` and point it at a database:

    export HERMES_SQL_DB=~/harbor/harbor.db
    export HERMES_SQL_BLOCKED_COLUMNS=policyholders.ssn,policyholders.date_of_birth   # optional
    export HERMES_SQL_DICTIONARY=~/harbor/data_dictionary.yaml                       # optional

Everything is enforced in ``fde.sql.ReadOnlySQL`` (read-only connection, the
SQLite authorizer, row and time limits), not in the prompt. Results are
untrusted data (a text column can contain an injection) and get spotlighted
like any other tool output (lesson 22).
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from hermes_lite.fde.sql import ReadOnlySQL, SQLError
from hermes_lite.tools.registry import ToolContext, registry


def _db() -> ReadOnlySQL:
    path = os.environ.get("HERMES_SQL_DB")
    if not path:
        raise SQLError("No database configured. Set HERMES_SQL_DB to the path of a SQLite database.")
    blocked = {c.strip() for c in os.environ.get("HERMES_SQL_BLOCKED_COLUMNS", "").split(",") if c.strip()}
    descriptions: dict[str, str] = {}
    dictionary = os.environ.get("HERMES_SQL_DICTIONARY")
    if dictionary and Path(dictionary).expanduser().exists():
        descriptions = {str(k): str(v) for k, v in (yaml.safe_load(Path(dictionary).expanduser().read_text()) or {}).items()}
    return ReadOnlySQL(Path(path).expanduser(), blocked_columns=blocked, descriptions=descriptions)


@registry.tool(
    "sql_schema",
    "sql",
    "Describe the database: tables, columns with their meaning, row counts and sample rows. "
    "Call this before writing SQL.",
    {"type": "object", "properties": {}},
)
def sql_schema(ctx: ToolContext) -> dict:
    try:
        return {"schema": _db().schema()}
    except SQLError as exc:
        return {"error": str(exc)}


@registry.tool(
    "sql_query",
    "sql",
    "Run ONE read-only SQLite query (SELECT or WITH). At most 200 rows come back, so aggregate in SQL "
    "(COUNT, SUM, GROUP BY) instead of fetching raw rows. Some columns are restricted; if a query is "
    "refused, don't try to work around it. Show the user the SQL you ran with your answer.",
    {
        "type": "object",
        "properties": {"sql": {"type": "string", "description": "A single SELECT statement"}},
        "required": ["sql"],
    },
)
def sql_query(sql: str, ctx: ToolContext) -> dict:
    try:
        return {"sql": sql, **_db().query(sql).as_dict()}
    except SQLError as exc:
        return {"error": str(exc), "sql": sql}

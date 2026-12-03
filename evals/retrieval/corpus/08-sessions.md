# Lesson 8: Sessions and search

**Code:** [`sessions.py`](../hermes_lite/sessions.py) · [`tools/session_search_tool.py`](../hermes_lite/tools/session_search_tool.py) · **Tests:** `tests/test_sessions.py`

Memory holds ~1,300 tokens of key facts. Everything else you've ever discussed with the agent
should still be findable. Hermes stores every message in SQLite with an **FTS5** full-text index.
So do we.

## Schema

```sql
sessions(id, title, model, source, parent_id, created_at, updated_at)
messages(id, session_id, role, content, tool_calls JSON, tool_call_id, name, created_at)
messages_fts  -- FTS5 index over messages.content, kept in sync by triggers
```

- **`source`** separates `cli` sessions from `subagent` ones (lesson 11).
- The FTS table is *external content* (`content='messages'`): the text is stored once, and the
  index is updated by `AFTER INSERT` triggers, so application code never touches it.
- WAL mode plus a lock makes it safe to write from the background review thread.

## Resume

`AIAgent.resume(id)` loads the stored messages behind a **fresh** system prompt, so a resumed
session sees today's memory and skills. `hermes-lite -c` continues the latest session;
`/resume <id>` switches in the REPL.

## Recall: `session_search`

```json
{"query": "nginx reverse proxy"}
→ [{"session_id": "...", "message_id": 812, "when": "2026-11-02 14:10",
    "snippet": "…edit the >>>nginx<<< config for the >>>reverse<<< >>>proxy<<<…"}]
{"session_id": "...", "message_id": 812}    → the messages around that hit
```

Search is **ranked by BM25**, excludes the current session (that's already in context), and
returns snippets rather than whole sessions, so the agent decides what to read in full.

**Never pass raw user text to `MATCH`.** FTS5 has its own query syntax (`"`, `-`, `NEAR`, `:`),
so a stray quote raises an error and `-word` changes the meaning. `_to_fts_query` turns free text
into quoted terms joined with `OR`. A test feeds it `"; DROP TABLE messages; --`.

## Memory vs session search

| | Memory | Session search |
|---|---|---|
| Size | ~1,300 tokens | unlimited |
| Cost | in every prompt | zero until called |
| Curated? | yes, by the agent | no, everything is stored |
| Use | facts needed every time | "what did we decide last week?" |

## Exercises

1. Add `hermes-lite sessions export <id>` to dump a session as Markdown.
2. Add a `/search <words>` REPL command that shows hits without involving the model.
3. Add a `summarize` mode: run a cheap model over a found session and return a summary instead
   of raw messages (Hermes calls this LLM-summarised recall).

Next: [Lesson 9: The learning loop](09-learning-loop.md)

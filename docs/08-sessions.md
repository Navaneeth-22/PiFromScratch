# Lesson 8: Sessions and search

**Code:** [`sessions.py`](../hermes_lite/sessions.py) · [`tools/session_search_tool.py`](../hermes_lite/tools/session_search_tool.py) · **Tests:** `tests/test_sessions.py`

Memory (lesson 6) holds under a thousand tokens of key facts. Skills (lesson 7) hold procedures.
But most of what you discuss with an agent is neither: the decision you made last Tuesday, the
error message you hit in October, the name of that library you rejected. That's *episodic*
memory, and it should all still be findable. Hermes stores every message in SQLite with a
full-text index, and gives the agent a tool to search it. So do we.

## What you'll learn

- Why one embedded SQLite file is enough to persist every conversation.
- The schema, and how an FTS5 full-text index is kept in sync with triggers.
- How resuming a session works, and why it uses a *fresh* system prompt.
- How full-text search ranks results (BM25), and why it returns snippets, not sessions.
- Why raw user text must never go straight into an FTS `MATCH` query.
- When to use memory, session search, or a vector index.

## 1. Why SQLite

Requirements: store every message as it happens (lesson 5's `_append`), list and resume sessions,
and search all text quickly. Options:

| Option | Verdict |
|---|---|
| JSON file per session | simple, but search means reading every file; no atomic appends |
| Postgres / Elasticsearch | powerful, but a server to install and run for a local CLI tool |
| a vector database | good for fuzzy semantic search (lesson 17), but heavy, and bad at exact terms like error codes |
| **SQLite + FTS5** | one file (`~/.hermes-lite/state.db`), in the Python standard library, transactions, full-text search built in, millisecond queries |

SQLite is the most deployed database in the world for exactly this kind of job: local,
single-user, durable state. Hermes uses the same design.

## 2. The schema

```sql
CREATE TABLE sessions (
    id TEXT PRIMARY KEY, title TEXT, model TEXT,
    source TEXT,          -- 'cli', 'subagent', 'review', ...
    parent_id TEXT,       -- set for subagent sessions
    created_at REAL NOT NULL, updated_at REAL NOT NULL
);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL, content TEXT,
    tool_calls TEXT,      -- JSON, for assistant messages that call tools
    tool_call_id TEXT,    -- for role='tool' results
    name TEXT, created_at REAL NOT NULL
);
CREATE INDEX idx_messages_session ON messages(session_id, id);
```

Design notes:

- **One row per message**, mirroring the OpenAI message shape, so loading a session is a single
  ordered query that rebuilds the exact list the model saw. `tool_calls` is stored as JSON text
  because it's a nested structure only ever read back whole.
- **The index on `(session_id, id)`** makes "all messages of session X in order" an index scan,
  however large the table grows.
- **`source` and `parent_id`** separate your CLI sessions from subagent and reviewer sessions
  (lessons 9 and 11). `list_sessions` shows only `cli` sessions by default, but the others are
  there to inspect: "what did that subagent actually do?"
- **Session ids** look like `20261102-141005-a3f9c1`: a timestamp prefix sorts naturally and is
  readable; the random suffix avoids collisions.
- **Titles** come from the first user message (`COALESCE(title, ?)` sets it once and never
  overwrites it).

### The full-text index

```sql
CREATE VIRTUAL TABLE messages_fts USING fts5(
    content, content='messages', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;
```

**FTS5** is SQLite's full-text search engine. It builds an *inverted index*: for each word, the
list of rows containing it. Finding "nginx" means looking up one entry instead of scanning every
message.

- **External content** (`content='messages'`): the text is stored once, in `messages`; the FTS
  table stores only the index and reads text from `messages` when it needs to show a snippet.
  This halves storage compared to keeping two copies.
- **Triggers keep it in sync.** Application code inserts into `messages` and never touches
  `messages_fts`; the database updates the index in the same transaction. There's no way to
  forget, and no window where a message exists but isn't searchable.
- **`tokenize='porter unicode61'`**: `unicode61` splits text into words and folds case and
  accents; `porter` stems English words, so a search for "deploying" also finds "deployed" and
  "deploys".

### Concurrency

```python
self._conn = sqlite3.connect(path, check_same_thread=False)
self._conn.execute("PRAGMA journal_mode=WAL")
self._lock = threading.Lock()
```

The background reviewer (lesson 9) and subagents (lesson 11) write from other threads. **WAL
(write-ahead log) mode** lets readers proceed while a write is in progress instead of blocking on
the whole file. The Python-level lock serialises writes on the shared connection, and
`with self._lock, self._conn:` wraps each write in a transaction that commits (or rolls back) as
a unit.

## 3. Resume

```python
def resume(self, session_id):
    history = [m for m in self.sessions.load_messages(session_id) if m["role"] != "system"]
    self.messages = [{"role": "system", "content": self.system_prompt}, *history]
    self.repair_history()
```

Two decisions here:

1. **The stored system prompt is discarded; a fresh one is used.** The session might be a week
   old, and since then the agent has saved new memories and skills. A fresh system prompt means
   the resumed conversation sees today's memory snapshot and skills index. (It also means the
   prompt cache from the old session doesn't apply, which is unavoidable after a week anyway.)
2. **`repair_history()` runs** (lesson 5), because a crash may have stored a tool call without its
   result.

`hermes-lite -c` continues the latest CLI session; `hermes-lite -r <id>` or `/resume <id>` in the
REPL resumes a specific one, and `/sessions` lists recent ones. The resumed agent keeps appending
to the same session id.

## 4. Recall: the `session_search` tool

The agent can search its own past conversations:

```json
{"query": "nginx reverse proxy"}
→ {"query": "nginx reverse proxy", "results": [
     {"session_id": "20261102-141005-a3f9c1", "session_title": "set up the staging box",
      "role": "assistant", "message_id": 812, "when": "2026-11-02 14:10",
      "snippet": "…edit the >>>nginx<<< config for the >>>reverse<<< >>>proxy<<<…"}]}

{"session_id": "20261102-141005-a3f9c1", "message_id": 812}
→ the user and assistant messages around that hit
```

It's a two-step interface on purpose, the progressive-disclosure pattern again (lesson 7): first
cheap snippets from many sessions, then the full exchange around the one hit that matters. Dumping
whole matching sessions into the context would cost thousands of tokens per result.

The SQL behind the first step:

```sql
SELECT m.session_id, m.role, m.id AS message_id, m.created_at, s.title,
       snippet(messages_fts, 0, '>>>', '<<<', ' … ', 24) AS snippet
FROM messages_fts
JOIN messages m ON m.id = messages_fts.rowid
JOIN sessions s ON s.id = m.session_id
WHERE messages_fts MATCH ? AND m.role IN ('user', 'assistant')
  AND m.session_id != ?          -- the current session: already in context
ORDER BY bm25(messages_fts) LIMIT ?
```

- **`snippet(...)`** returns about 24 words around the matches with the hits marked
  `>>>like this<<<`, so the model sees *why* each result matched.
- **Only user and assistant messages.** Tool results are indexed too, but they're noisy (a
  2,000-line file that happens to contain "proxy" would dominate the results). The conversation
  itself is a better summary of what happened.
- **The current session is excluded**: everything in it is already in the context window.
- **Ranked by BM25**, the classic relevance formula (lesson 18 implements it from scratch):
  matches on rare words count more than matches on common ones, and a hit in a short message counts
  more than one in a long message. `bm25()` returns lower-is-better scores, hence `ORDER BY`
  ascending.

The tool's description tells the model *when* to search: "when the user refers to something from
before ('like last time', 'that bug we fixed')". Without that hint, models rarely think to look.

## 5. Never pass raw user text to `MATCH`

FTS5 has its own query language: `"phrases"`, `-exclusions`, `NEAR(a b)`, `column:term`, `AND`,
`OR`, `NOT`, prefix `term*`. If the model searches for `don't use "sudo"`, the unbalanced quote is
a syntax error. If it searches for `docker -compose`, the `-` means "exclude compose". So the text
is converted to a safe query first:

```python
def _to_fts_query(text):
    words = [w for w in "".join(c if c.isalnum() else " " for c in text).split() if len(w) > 1]
    return " OR ".join(f'"{w}"' for w in words[:12])
```

`nginx reverse-proxy "config"` becomes `"nginx" OR "reverse" OR "proxy" OR "config"`: every
character that isn't a letter or digit becomes a space, one-character words are dropped, each word
is quoted (so `AND` or `NEAR` are treated as literal words), and at most 12 are used. `OR`
semantics mean a message needs only some of the words; BM25 then ranks messages with more and
rarer matches first.

This is the same lesson as SQL injection, one level up: the query *value* is passed as a bound
parameter (`MATCH ?`), so it can't break out of the SQL, but the value is itself a query in
another language, and must be sanitised for *that* language. `tests/test_sessions.py`
searches for `"; DROP TABLE messages; --` and checks it simply returns no results. As a last line of
defence, an `OperationalError` from a malformed query returns no results instead of crashing the
tool.

## 6. Memory vs session search vs vector search

| | Memory (lesson 6) | Session search (this lesson) | Vector RAG (lesson 17) |
|---|---|---|---|
| Size | under 1,000 tokens | unlimited | unlimited |
| Cost per request | in every prompt | zero until called | zero until called |
| Curated? | yes, by the agent | no, everything is stored | no |
| Finds | always present | exact words, error codes, names | paraphrases, similar meaning |
| Misses | anything not saved | different wording for the same idea | exact identifiers, rare terms |
| Use for | facts needed every time | "what did we decide last week?" | "find docs about this concept" |

These are complementary. A good harness keeps the always-needed facts in the prompt and makes the
long tail searchable. Lesson 18 combines keyword and vector search ("hybrid") to get the strengths
of both.

## Common mistakes

- **Saving the conversation only at exit.** A crash loses everything. Append as you go.
- **Searching tool output by default.** It drowns the signal; search the conversation.
- **Returning whole sessions from search.** Return snippets and let the agent drill in.
- **Building FTS queries with string formatting** from user text.
- **Restoring the old system prompt on resume**, so the agent forgets everything it learned since.

## Key takeaways

- One SQLite file with an FTS5 index persists and searches every conversation, with no server.
- Triggers keep the index in sync inside the same transaction; application code never touches it.
- Resume rebuilds the message list behind a fresh system prompt and repairs broken tool calls.
- Search returns ranked snippets first and full context on request.
- Sanitise text for the query language it's embedded in, even when the SQL itself is parameterised.

## Exercises

1. Add `hermes-lite sessions export <id>` to dump a session as Markdown.
2. Add a `/search <words>` REPL command that shows hits without involving the model.
3. Add a `summarize` mode: run a cheap model over a found session and return a summary instead of
   raw messages (Hermes calls this LLM-summarised recall). What are the cost and accuracy
   trade-offs?
4. Open `~/.hermes-lite/state.db` with the `sqlite3` CLI and run
   `SELECT source, COUNT(*) FROM sessions GROUP BY source;`. Then write an FTS query by hand using
   `NEAR`.
5. Change `_to_fts_query` to use `AND` instead of `OR`. Which searches get better, and which find
   nothing at all?

Next: [Lesson 9: The learning loop](09-learning-loop.md)

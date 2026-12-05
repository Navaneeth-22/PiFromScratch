"""Sessions and search (lesson 8).

Every message of every conversation goes into one SQLite database
(``<home>/state.db``), the way Hermes stores sessions. That gives us:

* **Resume**: reload a past session's messages and keep going.
* **Recall**: an FTS5 full-text index over all message text, exposed to the
  agent as the ``session_search`` tool. Memory (lesson 6) holds a few key
  facts in every prompt; session search finds anything else, on demand, at
  zero token cost until it's used.

FTS5 is built into SQLite: no extra service, no embeddings, ~ms queries.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT PRIMARY KEY,
    title      TEXT,
    model      TEXT,
    source     TEXT,            -- 'cli', 'subagent', 'review', ...
    parent_id  TEXT,            -- set for subagent sessions
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL REFERENCES sessions(id),
    role         TEXT NOT NULL,
    content      TEXT,
    tool_calls   TEXT,          -- JSON, for assistant messages that call tools
    tool_call_id TEXT,          -- for role='tool' results
    name         TEXT,
    created_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

-- Full-text index over message content. 'content=' makes it an external-content
-- table: the text lives once, in messages; FTS only stores the index.
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content, content='messages', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;
"""


class SessionDB:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()

    def close(self) -> None:
        self._conn.close()

    # ---- writing ----------------------------------------------------------
    def create_session(self, model: str = "", source: str = "cli", parent_id: str | None = None) -> str:
        session_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO sessions (id, model, source, parent_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, model, source, parent_id, now, now),
            )
        return session_id

    def append_message(self, session_id: str, message: dict) -> None:
        content = message.get("content")
        if isinstance(content, list):  # multi-part content: keep the text parts
            content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
        tool_calls = message.get("tool_calls")
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO messages (session_id, role, content, tool_calls, tool_call_id, name, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    message["role"],
                    content,
                    json.dumps(tool_calls) if tool_calls else None,
                    message.get("tool_call_id"),
                    message.get("name"),
                    now,
                ),
            )
            # The first user message becomes the session title.
            if message["role"] == "user" and content:
                self._conn.execute(
                    "UPDATE sessions SET title = COALESCE(title, ?), updated_at = ? WHERE id = ?",
                    (content[:80], now, session_id),
                )
            else:
                self._conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))

    # ---- reading ----------------------------------------------------------
    def load_messages(self, session_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT role, content, tool_calls, tool_call_id, name FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        messages = []
        for r in rows:
            msg: dict = {"role": r["role"], "content": r["content"]}
            if r["tool_calls"]:
                msg["tool_calls"] = json.loads(r["tool_calls"])
            if r["tool_call_id"]:
                msg["tool_call_id"] = r["tool_call_id"]
            if r["name"]:
                msg["name"] = r["name"]
            messages.append(msg)
        return messages

    def list_sessions(self, limit: int = 20, source: str | None = "cli") -> list[dict]:
        query = "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS n FROM sessions s"
        params: tuple = ()
        if source:
            query += " WHERE s.source = ?"
            params = (source,)
        query += " ORDER BY s.updated_at DESC LIMIT ?"
        return [dict(r) for r in self._conn.execute(query, params + (limit,)).fetchall()]

    def count_messages(self, session_id: str) -> int:
        """How many messages the session holds. Cheap freshness check for cached agents (lesson 24)."""
        return self._conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)).fetchone()[0]

    def exists(self, session_id: str) -> bool:
        return self._conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone() is not None

    def latest_session(self) -> str | None:
        sessions = self.list_sessions(limit=1)
        return sessions[0]["id"] if sessions else None

    def search(self, query: str, limit: int = 10, exclude_session: str | None = None) -> list[dict]:
        """Full-text search over user and assistant messages, best matches first."""
        fts_query = _to_fts_query(query)
        if not fts_query:
            return []
        sql = """
            SELECT m.session_id, m.role, m.id AS message_id, m.created_at, s.title,
                   snippet(messages_fts, 0, '>>>', '<<<', ' … ', 24) AS snippet
            FROM messages_fts
            JOIN messages m ON m.id = messages_fts.rowid
            JOIN sessions s ON s.id = m.session_id
            WHERE messages_fts MATCH ? AND m.role IN ('user', 'assistant')
        """
        params: list = [fts_query]
        if exclude_session:
            sql += " AND m.session_id != ?"
            params.append(exclude_session)
        sql += " ORDER BY bm25(messages_fts) LIMIT ?"
        params.append(limit)
        try:
            rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []
        return [
            {
                "session_id": r["session_id"],
                "session_title": r["title"],
                "role": r["role"],
                "message_id": r["message_id"],
                "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(r["created_at"])),
                "snippet": r["snippet"],
            }
            for r in rows
        ]

    def context_around(self, session_id: str, message_id: int, window: int = 3) -> list[dict]:
        """A few messages either side of a search hit, so the agent can read the exchange."""
        rows = self._conn.execute(
            "SELECT id, role, content FROM messages WHERE session_id = ? AND id BETWEEN ? AND ? "
            "AND role IN ('user', 'assistant') AND content IS NOT NULL ORDER BY id",
            (session_id, message_id - window * 2, message_id + window * 2),
        ).fetchall()
        return [{"message_id": r["id"], "role": r["role"], "content": (r["content"] or "")[:2000]} for r in rows]


def _to_fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query: quoted words OR-ed together.

    Raw user text can contain FTS syntax (quotes, '-', ':', AND/NOT) that would
    error or change the meaning, so each word becomes a quoted literal.
    """
    words = [w for w in "".join(c if c.isalnum() else " " for c in text).split() if len(w) > 1]
    return " OR ".join(f'"{w}"' for w in words[:12])

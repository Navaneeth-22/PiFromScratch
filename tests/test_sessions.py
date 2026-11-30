"""Lesson 8: SQLite session storage and FTS5 search."""

import json

from hermes_lite.sessions import SessionDB
from hermes_lite.tools.registry import registry


def test_store_and_load_round_trip(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    sid = db.create_session("m")
    msgs = [
        {"role": "user", "content": "list files"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
        {"role": "assistant", "content": "There is a.txt"},
    ]
    for m in msgs:
        db.append_message(sid, m)
    assert db.load_messages(sid) == msgs
    assert db.list_sessions()[0]["title"] == "list files"
    assert db.latest_session() == sid


def test_full_text_search_across_sessions(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    old = db.create_session()
    db.append_message(old, {"role": "user", "content": "How do I configure the nginx reverse proxy?"})
    db.append_message(old, {"role": "assistant", "content": "Edit /etc/nginx/sites-enabled/default"})
    current = db.create_session()
    db.append_message(current, {"role": "user", "content": "nginx again"})

    hits = db.search("nginx proxy", exclude_session=current)
    assert hits and all(h["session_id"] == old for h in hits)
    assert ">>>" in hits[0]["snippet"]  # matched words are highlighted

    assert db.search('"; DROP TABLE messages; --') == []  # FTS syntax can't break the query


def test_session_search_tool(ctx):
    sid = ctx.sessions.create_session()
    ctx.sessions.append_message(sid, {"role": "user", "content": "the deploy key lives in vault"})
    res = json.loads(registry.dispatch("session_search", '{"query": "deploy key"}', ctx))
    hit = res["results"][0]
    around = json.loads(registry.dispatch("session_search", json.dumps({"session_id": hit["session_id"], "message_id": hit["message_id"]}), ctx))
    assert "vault" in around["messages"][0]["content"]

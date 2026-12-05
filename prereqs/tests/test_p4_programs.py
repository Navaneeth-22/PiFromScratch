"""Checks for prerequisite P4: Python for real programs. Run: uv run pytest prereqs/tests/test_p4_programs.py"""

from __future__ import annotations

import json

import pytest
from conftest import load

m = load("p4_programs")


def test_message_validates_and_round_trips():
    msg = m.Message("user", "hi")
    assert msg.to_dict() == {"role": "user", "content": "hi"}
    assert m.Message.from_dict({"role": "assistant", "content": "yo"}) == m.Message("assistant", "yo")
    with pytest.raises(ValueError):
        m.Message("robot", "beep")
    with pytest.raises(ValueError, match="content"):
        m.Message.from_dict({"role": "user"})


def test_conversation_basics():
    c = m.Conversation()
    c.add("system", "be brief")
    c.add("user", "hello there")
    assert [x.role for x in c.last(1)] == ["user"]
    assert len(c.last(10)) == 2 and c.last(0) == []
    assert c.estimate_tokens() == 5  # 8 + 11 = 19 characters -> ceil(19 / 4) = 5
    assert m.Conversation().messages == []  # each conversation gets its own list
    assert m.Conversation().messages is not c.messages


def test_conversation_save_and_load(tmp_path):
    c = m.Conversation()
    c.add("user", "hi")
    c.add("assistant", "hello")
    path = tmp_path / "nested" / "conv.json"
    c.save(path)
    assert json.loads(path.read_text()) == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert m.Conversation.load(path) == c


def test_read_jsonl(tmp_path):
    p = tmp_path / "data.jsonl"
    p.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert m.read_jsonl(p) == [{"a": 1}, {"a": 2}]
    p.write_text('{"a": 1}\n{"a": 2}\n{oops}\n')
    with pytest.raises(ValueError, match="line 3"):
        m.read_jsonl(p)


def test_env_int(monkeypatch):
    monkeypatch.delenv("MAX_TURNS", raising=False)
    assert m.env_int("MAX_TURNS", 8) == 8
    monkeypatch.setenv("MAX_TURNS", "12")
    assert m.env_int("MAX_TURNS", 8) == 12
    monkeypatch.setenv("MAX_TURNS", "")
    assert m.env_int("MAX_TURNS", 8) == 8
    monkeypatch.setenv("MAX_TURNS", "lots")
    with pytest.raises(ValueError, match="MAX_TURNS"):
        m.env_int("MAX_TURNS", 8)


def test_token_budget():
    b = m.TokenBudget(100)
    assert b.spend(60) == 40
    with pytest.raises(m.BudgetExceeded):
        b.spend(50)
    assert b.spent == 60 and b.spend(40) == 0
    assert issubclass(m.BudgetExceeded, Exception)

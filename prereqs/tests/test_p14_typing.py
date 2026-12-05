"""Checks for prerequisite P14: type hints and data modelling. Run: uv run pytest prereqs/tests/test_p14_typing.py"""

from __future__ import annotations

import dataclasses
import operator
from dataclasses import dataclass, field
from typing import Annotated, Literal, TypedDict

import pytest
from conftest import load

m = load("p14_typing")


def test_stack():
    s = m.Stack()
    s.push(1)
    s.push(2)
    assert len(s) == 2 and s.pop() == 2 and s.pop() == 1
    with pytest.raises(IndexError):
        s.pop()


def test_protocol_is_structural():
    class Hashing:  # no inheritance from Embedder
        dim = 8

        def embed(self, texts):
            return [[0.0] * 8 for _ in texts]

    class NotOne:
        def embed(self, texts):
            return []

    assert m.is_embedder(Hashing()) and not m.is_embedder(NotOne()) and not m.is_embedder("x")


def test_message_dataclass():
    msg = m.Message("user", "hi")
    with pytest.raises(dataclasses.FrozenInstanceError):
        msg.content = "changed"
    assert msg.with_content("bye") == m.Message("user", "bye") and msg.content == "hi"
    with pytest.raises(ValueError):
        m.Message("robot", "x")
    with pytest.raises(ValueError):
        m.Message("tool", "result")
    assert m.Message("tool", "r", tool_call_id="c1").tool_call_id == "c1"
    assert m.Message("user", "a").metadata is not m.Message("user", "b").metadata  # default_factory
    assert not hasattr(msg, "__dict__")  # slots=True


def test_parse_action_discriminates():
    a = m.parse_action('{"kind": "search", "query": "rag", "k": 3}')
    assert isinstance(a, m.Search) and a.k == 3
    assert isinstance(m.parse_action('{"kind": "finish", "answer": "42"}'), m.Finish)
    for bad in ['{"kind": "search", "query": ""}', '{"kind": "fly"}', "not json", '{"kind": "search", "query": "x", "k": 99}']:
        with pytest.raises(ValueError):
            m.parse_action(bad)


class Doc(TypedDict, total=False):
    id: str
    tags: list[str]


class Req(TypedDict):
    q: str
    mode: Literal["bm25", "vector"]
    doc: Doc | None


@dataclass
class Hit:
    id: str
    score: float
    extra: dict[str, int] = field(default_factory=dict)


def test_json_schema():
    assert m.json_schema(list[int]) == {"type": "array", "items": {"type": "integer"}}
    assert m.json_schema(dict[str, float]) == {"type": "object", "additionalProperties": {"type": "number"}}
    assert m.json_schema(str | None) == {"type": "string", "nullable": True}
    s = m.json_schema(Req)
    assert s["required"] == ["doc", "mode", "q"]
    assert s["properties"]["mode"] == {"enum": ["bm25", "vector"]}
    assert s["properties"]["doc"]["nullable"] is True
    assert s["properties"]["doc"]["required"] == [] and s["properties"]["doc"]["properties"]["tags"]["type"] == "array"
    h = m.json_schema(Hit)
    assert h == {"type": "object", "required": ["id", "score"], "properties": {
        "id": {"type": "string"}, "score": {"type": "number"},
        "extra": {"type": "object", "additionalProperties": {"type": "integer"}}}}
    with pytest.raises(TypeError):
        m.json_schema(set[int])


class State(TypedDict):
    messages: Annotated[list, operator.add]
    steps: Annotated[int, operator.add]
    answer: str


def test_apply_update_uses_reducers():
    s0 = {"messages": ["hi"], "steps": 1, "answer": ""}
    s1 = m.apply_update(s0, {"messages": ["there"], "steps": 1, "answer": "done"}, State)
    assert s1 == {"messages": ["hi", "there"], "steps": 2, "answer": "done"}
    assert s0 == {"messages": ["hi"], "steps": 1, "answer": ""}  # not modified
    assert m.apply_update({}, {"messages": ["a"]}, State) == {"messages": ["a"]}
    with pytest.raises(KeyError):
        m.apply_update(s0, {"nope": 1}, State)


def test_total_tokens():
    assert m.total_tokens([{"prompt_tokens": 10, "completion_tokens": 2}, {"prompt_tokens": 5}, {}]) == 17


def test_validated_coerces():
    @m.validated
    def get(n: int, tags: list[str] | None = None) -> int:
        return n * 2

    assert get("3") == 6
    with pytest.raises(ValueError):
        get("x")


def test_to_json():
    out = m.to_json({"hits": [Hit("a", 0.5)], "action": m.Finish(kind="finish", answer="y")})
    assert out == '{"action":{"answer":"y","kind":"finish"},"hits":[{"extra":{},"id":"a","score":0.5}]}'
    with pytest.raises(TypeError):
        m.to_json({"s": {1, 2}})

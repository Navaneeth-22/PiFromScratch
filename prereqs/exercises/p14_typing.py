"""Prerequisite P14: type hints and data modelling: generics, Protocol, TypedDict, Literal, Annotated,
dataclasses and pydantic.

Exercises: replace every `raise NotImplementedError` with your code, then run the checks.
Stuck? The reference solution is in prereqs/solutions/ (try for 10 minutes first).

Check your own version with: uv run pytest prereqs/tests/test_p14_typing.py
"""

from __future__ import annotations

import dataclasses
import json
import types
import typing
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Annotated, Any, Generic, Literal, Protocol, TypedDict, TypeVar, runtime_checkable

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

T = TypeVar("T")


class Stack(Generic[T]):
    """A generic LIFO stack: Stack[int] holds ints, Stack[str] holds strs (for the type checker)."""

    def __init__(self) -> None:
        raise NotImplementedError("your code here")

    def push(self, item: T) -> None:
        """Add an item on top."""
        raise NotImplementedError("your code here")

    def pop(self) -> T:
        """Remove and return the top item; IndexError("pop from empty stack") when empty."""
        raise NotImplementedError("your code here")

    def __len__(self) -> int:
        raise NotImplementedError("your code here")


@runtime_checkable
class Embedder(Protocol):
    """Structural type: ANY object with these two members is an Embedder, no inheritance needed."""

    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def is_embedder(obj: object) -> bool:
    """True if obj structurally satisfies Embedder (isinstance works because it's @runtime_checkable)."""
    raise NotImplementedError("your code here")


ROLES = ("system", "user", "assistant", "tool")


@dataclass(frozen=True, slots=True)
class Message:
    """An immutable chat message. __post_init__ validates: role must be one of ROLES (ValueError otherwise)
    and a "tool" message needs a tool_call_id (ValueError otherwise)."""

    role: str
    content: str
    tool_call_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        raise NotImplementedError("your code here")

    def with_content(self, content: str) -> Message:
        """Return a copy with new content (dataclasses.replace): frozen objects are never modified."""
        raise NotImplementedError("your code here")


class Search(BaseModel):
    kind: Literal["search"]
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)


class Calculate(BaseModel):
    kind: Literal["calculate"]
    expression: str


class Finish(BaseModel):
    kind: Literal["finish"]
    answer: str


Action = Annotated[Search | Calculate | Finish, Field(discriminator="kind")]
_ACTION = TypeAdapter(Action)


def parse_action(raw: str) -> Search | Calculate | Finish:
    """Parse a model's JSON reply into the right Action model, using the "kind" field as a discriminator
    (pydantic TypeAdapter over the Annotated union). Invalid JSON or an invalid action -> ValueError with
    the validation message."""
    raise NotImplementedError("your code here")


_PRIMITIVES: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


def json_schema(tp: Any) -> dict[str, Any]:
    """Convert a Python type annotation into JSON Schema, recursively:
    str/int/float/bool -> {"type": ...}; list[X] -> array with items; dict[str, X] -> object with
    additionalProperties; Literal["a","b"] -> {"enum": ["a","b"]}; X | None -> schema of X plus
    "nullable": True; a TypedDict -> object with properties for every key and "required" listing the
    keys that are required (TypedDict.__required_keys__, sorted); a dataclass -> object with properties
    and "required" = fields without defaults, in field order. Anything else -> TypeError."""
    raise NotImplementedError("your code here")


def apply_update(state: dict[str, Any], update: dict[str, Any], schema: type) -> dict[str, Any]:
    """Merge `update` into `state` and return a NEW dict (state is not modified). `schema` is a TypedDict
    whose keys may be Annotated with a reducer, e.g. `messages: Annotated[list, operator.add]`: for such
    a key the new value is reducer(old, new) (old missing -> just new); for plain keys the update
    overwrites. Keys not in the schema -> KeyError. (This is exactly how graph engines merge node outputs,
    Part 11.) Use typing.get_type_hints(schema, include_extras=True) and look for a callable in __metadata__."""
    raise NotImplementedError("your code here")


class Usage(TypedDict, total=False):
    prompt_tokens: int
    completion_tokens: int


def total_tokens(usages: Iterable[Usage]) -> int:
    """Sum prompt_tokens + completion_tokens over usage dicts in which either key may be missing."""
    raise NotImplementedError("your code here")


def validated(fn: Callable[..., T]) -> Callable[..., T]:
    """Decorator: before calling fn, coerce and validate its arguments against its type hints with
    pydantic (pydantic.validate_call); bad arguments raise ValueError (pydantic's ValidationError is a
    subclass). E.g. a tool declared `def get(n: int)` called with n="3" receives 3; with n="x" it fails."""
    raise NotImplementedError("your code here")


def to_json(obj: Any) -> str:
    """Serialise dataclasses, pydantic models, and lists/dicts of them to compact JSON with sorted keys."""

    raise NotImplementedError("your code here")

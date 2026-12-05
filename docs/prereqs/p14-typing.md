# P14: Type hints and data modelling

**Time:** about 60 minutes · **Practice:** [`prereqs/exercises/p14_typing.py`](../../prereqs/exercises/p14_typing.py) · **Check:** `uv run pytest prereqs/tests/test_p14_typing.py`

In AI engineering, types are not decoration. A type hint becomes a JSON Schema the model is constrained to follow
(structured outputs, lesson 14). It becomes a tool's parameter contract (lesson 4). It becomes the validation that
rejects a hallucinated argument before it reaches your database. It becomes the state schema of a graph, whose
annotations decide how parallel updates merge (Part 13). This module covers the typing features you'll meet in
production code and in every agent SDK: generics, `Protocol`, `TypedDict`, `Literal`, `Annotated`, dataclasses in
depth, and pydantic v2 with discriminated unions. It also covers how to turn annotations into schemas at runtime.

**Skip test:** you can explain structural vs nominal typing, write a `TypedDict` with optional keys, use
`Annotated` metadata at runtime, and parse a discriminated union of tool calls with pydantic.

## What you'll learn

- What type hints do (and don't do) at runtime; mypy in CI.
- Unions, `Optional`, generics, `TypeVar`, and `Generic` classes.
- `Protocol` (structural typing) vs inheritance.
- `TypedDict`, `Literal`, `Annotated`, `Final`, `ParamSpec`.
- Dataclasses: `field(default_factory=...)`, `frozen`, `slots`, `__post_init__`, `replace`.
- pydantic v2: validation, coercion, `Field` constraints, discriminated unions, `TypeAdapter`, `validate_call`.
- Turning annotations into JSON Schema yourself, and reducers via `Annotated`.
- Choosing between dataclass, TypedDict and pydantic.

## 1. What hints are

Python ignores hints at run time unless something reads them. **mypy** (run in this repo's CI) and editors read them
statically to catch bugs before they ship: `None` where a string was expected, a misspelled key, a wrong return type.
**Libraries** read them at runtime with `typing.get_type_hints` to build schemas and validate (pydantic, FastAPI,
agent SDKs).

```python
def search(query: str, k: int = 5, filters: dict[str, str] | None = None) -> list[Hit]: ...
```

With `from __future__ import annotations` (used throughout this repo), annotations are stored as strings and resolved
lazily. Always use `typing.get_type_hints(obj)`, never raw `__annotations__`, when you need real types. Python 3.14
made lazy evaluation the default (PEP 649); `get_type_hints` and `annotationlib` remain the right way to read them.

## 2. The building blocks

```python
from typing import Any, Literal, TypeVar, Generic, Final, Callable

x: int | None = None                     # Optional[int]: "maybe missing" must be handled
mode: Literal["bm25", "vector", "hybrid"] # only these values: a schema enum, and mypy checks call sites
MAX_TOKENS: Final = 8192                 # don't reassign
Handler = Callable[[str, dict], str]     # a function type alias

T = TypeVar("T")
def first(items: list[T]) -> T: ...      # generic function: first([1,2]) is an int to the checker

class Stack(Generic[T]):                 # generic class (3.12+ also allows `class Stack[T]:`)
    def push(self, item: T) -> None: ...
    def pop(self) -> T: ...
```

`Any` switches checking off. Prefer `object` when you mean "anything, and I won't use it as something specific".

## 3. Protocol: duck typing the checker understands

```python
from typing import Protocol, runtime_checkable

@runtime_checkable
class Embedder(Protocol):
    dim: int
    def embed(self, texts: list[str]) -> list[list[float]]: ...

def build_index(e: Embedder, docs: list[str]): ...   # ANY object with .dim and .embed fits: no base class needed
```

This is **structural** typing: the shape matters, not the ancestry. It's how you keep a provider-agnostic design. The
course's `Embedder` (lesson 17) is a Protocol, so the hashing embedder, an OpenAI client wrapper and a local model all
plug in without sharing a base class. `@runtime_checkable` allows `isinstance` checks, which only verify that the
members exist, not their signatures.

## 4. TypedDict, Annotated and friends

Chat messages, tool calls and API payloads are dicts. `TypedDict` types them without changing the runtime object:

```python
from typing import TypedDict, NotRequired, Annotated
import operator

class ToolCall(TypedDict):
    id: str
    name: str
    arguments: str

class Usage(TypedDict, total=False):      # every key optional...
    prompt_tokens: int
    completion_tokens: int

class Msg(TypedDict):
    role: Literal["user", "assistant", "tool"]
    content: str
    tool_calls: NotRequired[list[ToolCall]]   # ...or mark individual keys

class AgentState(TypedDict):
    messages: Annotated[list[Msg], operator.add]   # metadata: HOW to merge updates to this key
    answer: str
```

`Annotated[T, *metadata]` attaches arbitrary objects to a type. The type checker sees `T`, and runtime code can read
the metadata with `get_type_hints(cls, include_extras=True)`. pydantic uses it for constraints (`Annotated[int,
Field(ge=0)]`). Graph engines use it for **reducers**: a node returning `{"messages": [new]}` *appends* instead of
overwriting. You'll implement that merge in the practice file (`apply_update`) and reuse the idea in Part 13.

`ParamSpec` types decorators that keep the wrapped signature (`Callable[P, R] -> Callable[P, R]`). `@overload`
declares several signatures for one function. `Self` is the return type of fluent methods.

## 5. Dataclasses in depth

```python
from dataclasses import dataclass, field, replace

@dataclass(frozen=True, slots=True, kw_only=False)
class Message:
    role: str
    content: str
    tool_call_id: str | None = None
    metadata: dict = field(default_factory=dict)     # NEVER `= {}`: one dict shared by every instance

    def __post_init__(self):                         # validation hook: runs after the generated __init__
        if self.role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"bad role {self.role!r}")

m2 = replace(m, content="edited")                    # copy with changes: the way to "modify" frozen objects
```

- `frozen=True`: immutable and hashable. It's safe to cache and to share between threads.
- `slots=True`: no per-instance `__dict__`, so less memory and faster attribute access. That matters when you hold
  millions of chunks.
- `order=True` generates comparisons. `field(repr=False)` hides secrets from logs. `asdict` converts recursively.
- Dataclasses **don't validate types**. `Message(role=3, content=None)` constructs happily unless you check in
  `__post_init__`.

## 6. pydantic v2: validation at the boundary

Anything that comes from outside (model output, HTTP bodies, config files, tool arguments) should be validated.
pydantic parses, coerces and validates in one step, and produces JSON Schema from the same definition:

```python
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from typing import Annotated, Literal

class Search(BaseModel):
    kind: Literal["search"]
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)

class Finish(BaseModel):
    kind: Literal["finish"]
    answer: str

Action = Annotated[Search | Finish, Field(discriminator="kind")]
adapter = TypeAdapter(Action)
action = adapter.validate_json('{"kind": "search", "query": "rag"}')   # -> Search(kind='search', query='rag', k=5)
adapter.json_schema()                                                   # give this to the model as the output schema
```

A **discriminated union** uses a literal tag field to pick the model. That gives faster validation, much clearer error
messages, and a schema that providers' strict structured-output modes accept. It's the standard way to model "the
model chooses one of N actions".

Other pieces worth knowing:
- `model_validate` / `model_validate_json` / `model_dump(mode="json")` move data in and out.
- `@field_validator` and `@model_validator` hold custom rules. `ConfigDict(extra="forbid")` rejects unknown keys, which
  is strict and catches hallucinated fields. `strict=True` turns off coercion.
- `@validate_call` validates a function's arguments from its hints. Agent frameworks wrap tools this way, so a model
  sending `"3"` for an `int` gets coerced, and `"three"` gets a clear error to repair from (lesson 14).

## 7. Annotations to JSON Schema, by hand

Libraries do this for you, but writing it once makes it concrete, and interviewers ask. Walk the type with
`get_origin`/`get_args`:

```python
def json_schema(tp):
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):      # X | None
        (inner,) = [a for a in args if a is not type(None)]
        return {**json_schema(inner), "nullable": True}
    if origin is Literal:  return {"enum": list(args)}
    if origin is list:     return {"type": "array", "items": json_schema(args[0])}
    if origin is dict:     return {"type": "object", "additionalProperties": json_schema(args[1])}
    if tp in PRIMITIVES:   return {"type": PRIMITIVES[tp]}
    if typing.is_typeddict(tp): ...                    # properties + __required_keys__
    if dataclasses.is_dataclass(tp): ...               # fields without defaults are required
    raise TypeError(tp)
```

(Strict structured-output modes need extra rules, such as `additionalProperties: false` and every key listed in
`required`. Lesson 14 and the new strict-schema code handle them.)

## 8. Which one?

| | dataclass | TypedDict | pydantic BaseModel |
|---|---|---|---|
| runtime object | class instance | plain dict | class instance |
| validation | none (write `__post_init__`) | none | yes, with coercion |
| JSON Schema | write it yourself | write it yourself | built in |
| speed / overhead | fast | zero | fast (Rust core), a little overhead |
| best for | internal domain objects | typing existing dict payloads (messages) | every trust boundary: model output, APIs, config |

A sensible default: pydantic at the edges, dataclasses inside, `TypedDict` for dicts you pass to SDKs that expect dicts.

## Common mistakes

- Mutable defaults in dataclasses (`= []`): use `default_factory`.
- Trusting model output because it "matches the type hint". Hints don't validate. Parse with pydantic.
- Reading `__annotations__` directly, and getting strings under postponed evaluation.
- `Any` everywhere, so mypy catches nothing.
- Large unions without a discriminator, which give slow and confusing validation errors.
- Validating inside hot loops when one validation at the boundary would do.

## Interview questions

1. **Protocol vs ABC?** An ABC is nominal: classes must inherit from it. A Protocol is structural: any class with the
   right members fits. Use a Protocol for pluggable components (embedders, LLM clients) so third-party objects fit
   without wrappers.
2. **How do you make an LLM reliably return one of several action types?** Model each as a pydantic class with a
   literal tag, combine them in a discriminated union, pass its JSON Schema to the provider's structured-output mode,
   validate the reply, and on failure send the errors back to repair (lesson 14).
3. **dataclass vs pydantic?** Dataclasses are plain containers without validation, for trusted internal data.
   pydantic validates and coerces, and generates schemas, for untrusted boundaries.
4. **What is `Annotated` for?** It attaches metadata to a type without changing what the checker sees. Uses include
   constraints (`Field(ge=0)`), dependency injection (FastAPI `Depends`), and reducers in graph state.
5. **What does `total=False` on a TypedDict mean?** Every key is optional, so access them with `.get`. `NotRequired`
   marks a single key.
6. **How would you add type checking to an untyped codebase?** Run mypy in CI on new modules first. Type the public
   boundaries (tool functions, API models) and tighten gradually (`disallow_untyped_defs` per module). Use pydantic
   where data enters.

## Practice

Open `prereqs/exercises/p14_typing.py` and write:
- a generic `Stack`
- a structural `is_embedder` check
- a frozen, slotted, validated `Message` dataclass
- `parse_action`, with a pydantic discriminated union
- a recursive `json_schema` for primitives, lists, dicts, literals, optionals, TypedDicts and dataclasses
- `apply_update`, with `Annotated` reducers
- `total_tokens` over optional keys
- the `validated` decorator
- `to_json` for dataclasses and models

```bash
uv run pytest prereqs/tests/test_p14_typing.py -v
```

## Key takeaways

- Hints are read by checkers statically and by libraries at runtime. Use `get_type_hints`.
- Protocols for pluggable parts, TypedDict for dict payloads, Literal for enums, Annotated for metadata.
- Dataclasses: `default_factory`, `frozen`, `slots`, `__post_init__`, `replace`.
- pydantic at every trust boundary. Discriminated unions model "one of N actions".

Next: [P15: Python internals, performance and interview classics](p15-internals.md)

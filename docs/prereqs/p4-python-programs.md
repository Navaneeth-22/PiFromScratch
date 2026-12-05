# P4: Python for real programs

**Time:** about 40 minutes · **Practice:** [`prereqs/exercises/p4_programs.py`](../../prereqs/exercises/p4_programs.py) · **Check:** `uv run pytest prereqs/tests/test_p4_programs.py`

P3 was the language. This module covers what turns scripts into programs:
- classes and dataclasses to model your data
- exceptions to handle failure on purpose
- files, JSON and paths to keep state on disk
- modules and imports to organise code

From lesson 2 on, Hermes Lite stores conversations as JSON, defines messages and tool results as dataclasses, raises
its own exceptions, and reads settings from the environment. That's exactly this module.

**Skip test:** if you can finish the practice file in 20 minutes, move on to P5.

## 1. Classes and dataclasses

A class bundles data with the functions (methods) that act on it. A `@dataclass` writes the boring parts for you:
`__init__`, a readable `__repr__`, and `==` that compares fields.

```python
from dataclasses import dataclass, field, asdict

@dataclass
class Message:
    role: str
    content: str

    def __post_init__(self):            # runs after the generated __init__: the place to validate
        if self.role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"unknown role {self.role!r}")

    def to_dict(self) -> dict:
        return asdict(self)              # {'role': ..., 'content': ...}

    @classmethod
    def from_dict(cls, data: dict) -> "Message":   # an alternative constructor
        return cls(data["role"], data["content"])

@dataclass
class Conversation:
    messages: list[Message] = field(default_factory=list)   # NOT = []: same trap as P3

    def add(self, role: str, content: str) -> Message:
        msg = Message(role, content)
        self.messages.append(msg)
        return msg
```

The key ideas:
- `self` is the instance and `cls` is the class.
- `@classmethod` constructors such as `from_dict` and `load` are the usual way to build objects from files or API
  responses.
- `@property` makes a method read like an attribute: `conv.token_count` instead of `conv.token_count()`.
- Use a plain class with `__init__` when the object has behaviour and changing state (a budget, a client). Use a
  dataclass when it is mostly data.

## 2. Exceptions

```python
class BudgetExceeded(Exception):        # your own error type: callers can catch exactly this
    pass

def spend(budget, tokens):
    if budget.spent + tokens > budget.limit:
        raise BudgetExceeded(f"{budget.spent} + {tokens} > {budget.limit}")
    budget.spent += tokens

try:
    spend(budget, 500)
except BudgetExceeded as e:             # catch specific errors, never a bare except:
    print("stopping:", e)
else:
    print("ran without error")          # only if no exception
finally:
    print("always runs")                # cleanup, error or not
```

Rules that matter in this course:
- **Catch narrowly.** `except Exception:` around a whole agent loop hides bugs. Catch the errors you expect and can
  handle (a timeout, a JSON decode error) and let the rest surface.
- **Validate at the edges.** Check input where it enters (a config value, a model's tool arguments) and raise a clear
  error naming what was wrong. An error like `HERMES_MAX_TURNS must be an integer, got 'ten'` saves an hour.
- **Change the type, keep the cause.** Use `raise ValueError("missing field 'role'") from e` to translate a
  low-level `KeyError` into a meaningful error. `from None` hides the original when it adds nothing.
- **Don't change state before raising.** If an operation fails halfway, leave the object as it was (the practice
  `TokenBudget` must not spend anything when it raises).

## 3. Files, paths and JSON

```python
from pathlib import Path
import json

root = Path("sessions")
root.mkdir(parents=True, exist_ok=True)
path = root / "chat-001.json"                       # / joins paths on every OS

path.write_text(json.dumps({"messages": []}, indent=2), encoding="utf-8")
data = json.loads(path.read_text(encoding="utf-8"))

for p in sorted(root.glob("*.json")):               # every JSON file in the folder
    print(p.name, p.stem, p.suffix, p.stat().st_size)

with open("log.jsonl", "a", encoding="utf-8") as f: # 'with' closes the file even on error
    f.write(json.dumps({"event": "start"}) + "\n")
```

**JSON Lines** (`.jsonl`) puts one JSON object per line. It's the standard format for logs, traces, eval datasets
and fine-tuning data (lessons 16, 19 and 25), because you can append to it and stream it line by line. JSON only
knows dicts, lists, strings, numbers, booleans and `null`. Convert dataclasses with `asdict` and
`Message(**d)`/`from_dict` on the way back.

## 4. Settings from the environment

```python
import os

model = os.environ.get("HERMES_MODEL", "small")    # a string, or the default if unset
max_turns = int(os.environ.get("HERMES_MAX_TURNS", "10"))   # convert, and fail loudly if it's not a number
```

Lesson 0's configuration code works exactly like this: environment variables beat defaults, and a `.env` file fills
in variables that aren't already set.

## 5. Modules and imports

A `.py` file is a module; a folder of them (optionally with `__init__.py`) is a package.

```python
from hermes_lite.llm import LLMClient       # absolute import from the package
from .tools import registry                 # relative import, inside the same package

if __name__ == "__main__":                  # only when run as a script, not when imported
    main()
```

`uv run python -m hermes_lite.cli` runs a module inside the package. Keep top-level code free of side effects (no
network calls at import time) so tests can import modules safely.

## 6. Reading a traceback

Read a traceback from the bottom: the last line is the error type and message, and the line above it is where it
happened. Further up is the chain of calls that got there. Look for the first frame in *your* code. P6 practises
this.

## Practice

Open `prereqs/exercises/p4_programs.py` and build:
- a validated `Message` dataclass with dict round-tripping
- a `Conversation` that saves to and loads from JSON
- a JSON Lines reader that skips blank lines
- an `env_int` setting reader with a clear error
- a `TokenBudget` that raises your own `BudgetExceeded` exception

```bash
uv run pytest prereqs/tests/test_p4_programs.py -v
```

## Key takeaways

- Dataclasses for data, with validation in `__post_init__` and `@classmethod` constructors.
- Raise specific, well-named exceptions with useful messages; catch only what you can handle.
- `pathlib` for paths, `json` with `encoding="utf-8"`, `with` for files, JSON Lines for logs and datasets.
- Settings come from the environment, converted and validated where they enter.

Next: [P5: Python power tools](p5-python-power-tools.md)

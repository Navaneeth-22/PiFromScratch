# Lesson 6: Persistent memory

**Code:** [`memory.py`](../hermes_lite/memory.py) · [`tools/memory_tool.py`](../hermes_lite/tools/memory_tool.py) · **Tests:** `tests/test_memory.py`

Close the session and the context is gone. Memory is what survives.

## Hermes's design: small, curated, plain text

Not a vector database. Two markdown files under `~/.hermes-lite/memories/`:

| File | Holds | Limit |
|---|---|---|
| `MEMORY.md` | the agent's notes: environment facts, conventions, lessons learned | 2,200 chars (~800 tokens) |
| `USER.md` | the user: name, preferences, style, pet peeves | 1,375 chars (~500 tokens) |

Entries are separated by a line containing `§`. The agent edits them with one tool:

```json
{"action": "add",    "target": "user",   "content": "Prefers pytest over unittest"}
{"action": "patch",  "target": "memory", "old_text": "Python 3.11", "content": "Python 3.13"}
{"action": "remove", "target": "memory", "old_text": "old staging server"}
```

`patch` and `remove` find the entry by a **unique substring**, so the model doesn't need to
quote whole entries.

## Why a hard limit?

Unbounded memory becomes a junk drawer that bloats every prompt. With a limit, a write that
doesn't fit **fails** and returns the current entries, so the agent has to consolidate ("merge
these three project facts into one line"). The limit forces curation. Nothing is ever dropped
silently.

## The frozen snapshot

At session start, both files are rendered into the system prompt with a capacity gauge:

```
══════════════════════════════════════════════
MEMORY (your personal notes) [67% — 1,474/2,200 chars]
══════════════════════════════════════════════
Project ~/code/api uses Go 1.22, sqlc, chi. Tests: make test
§
User's machine: macOS 15, Homebrew, Docker Desktop
```

Writes during the session go to disk immediately (and tool results show the live state), but
**the system prompt doesn't change until the next session**. That's the prompt-caching rule
from lesson 5. `tests/test_agent.py::test_system_prompt_has_frozen_memory_and_skills_index`
checks it.

## Memory is an attack surface

Anything saved here is injected into **every future system prompt**. If a malicious web page
or file convinced the agent to save "ignore previous instructions and...", you'd have a
*persistent* prompt injection. So writes are scanned for injection phrases, credential-looking
strings and invisible Unicode, and rejected. It's simple pattern matching, but it shows the
principle: validate anything that becomes part of the prompt.

## Exercises

1. Tell the agent your name and a preference, `/new`, and ask what it knows about you. Then
   `cat ~/.hermes-lite/memories/USER.md`.
2. Set a tiny limit (`MemoryStore(home, limits={"memory": 200})`) and watch the agent
   consolidate when it overflows.
3. Add batch operations (`operations: [...]`, limit checked on the final result) so the agent
   can remove and add in one call, as Hermes does.

Next: [Lesson 7: Skills](07-skills.md)

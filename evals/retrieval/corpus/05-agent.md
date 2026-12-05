# Lesson 5: AIAgent and the CLI

**Code:** [`agent.py`](../hermes_lite/agent.py) · [`llm.py`](../hermes_lite/llm.py) · [`prompt_builder.py`](../hermes_lite/prompt_builder.py) · [`cli.py`](../hermes_lite/cli.py) · **Run:** `uv run hermes-lite`

Now we turn lesson 3's script into a reusable class. The same `AIAgent` drives the CLI, the
tests, the background reviewer and subagents.

## `run_conversation`

```python
def run_conversation(self, user_message):
    self._append(user)
    for _ in range(max_iterations):
        maybe_compress()                     # lesson 10
        completion = self._call_model()
        self._append(completion.to_message())
        if not completion.tool_calls:
            return completion.content
        for call in completion.tool_calls:
            result = registry.dispatch(...)
            self._append(tool_result)
    # out of iterations → one last call WITHOUT tools: "summarise where you got to"
```

Things worth noticing:

- **`_append` writes to the session database too** (lesson 8). The conversation is persisted
  as it happens, so a crash loses nothing.
- **Callbacks, not prints.** `AgentCallbacks(on_text, on_reasoning, on_tool_start, on_tool_end,
  on_notice, approve)`. The agent knows nothing about terminals; the CLI supplies the callbacks,
  the tests supply list appenders.
- **Running out of iterations isn't a crash.** The final tool-less call makes the model report
  progress instead of stopping mid-thought.
- **`repair_history()`**: if you hit Ctrl+C after the model requested tools but before they
  ran, the history ends with unanswered tool calls and the next request would be rejected. We
  fill those gaps with an "interrupted" result.

## Streaming tool calls (`llm.py`)

Streaming text is easy. Streamed *tool calls* arrive in fragments: the id and name first, then
the JSON arguments a few characters at a time, keyed by `index`:

```python
for tc in delta.tool_calls or []:
    slot = partial_calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
    slot["arguments"] += tc.function.arguments or ""
```

`llm.complete()` hides this and always returns a complete `Completion`. It also picks up
`reasoning` text (gpt-oss, qwen3 and others expose their "thinking") and fills in missing call
ids, which some local servers omit.

## The frozen, layered system prompt (`prompt_builder.py`)

Built **once per session** from layers: `SOUL.md` (personality, editable in your home dir) →
tool guidance → memory snapshot → skills index → `AGENTS.md` from the project → environment.

Why frozen? Providers cache the longest unchanged prefix of a request. If the system prompt
changed every turn (say, a clock with seconds), every request would miss the cache: slower and,
on paid APIs, up to ~10x more expensive for the cached part. Hermes treats this as a hard rule,
and lessons 6 and 7 are designed around it.

## The CLI

`/help`, `/new`, `/memory`, `/skills`, `/sessions`, `/resume <id>`, `/tools`, `/quit`, and
every skill as `/<skill-name> task`. `-q "task"` for one-shot mode, `-c` to continue the latest
session.

## Exercises

1. Add a `/cost` command: sum `prompt_tokens`/`completion_tokens` across the session.
2. Add `--toolsets file` mode and check the system prompt drops the memory section.
3. Write a `SOUL.md` that makes the agent a terse senior engineer. Did tool use change?

Next: [Lesson 6: Persistent memory](06-memory.md)

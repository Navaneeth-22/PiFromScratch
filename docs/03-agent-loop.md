# Lesson 3: The agent loop

**Code:** [`lessons/03_agent_loop.py`](../lessons/03_agent_loop.py) · **Run:** `uv run lessons/03_agent_loop.py "What is the project name in pyproject.toml?"`

This is the most important lesson in the course. An **agent is a model in a loop with tools**.
Everything after this (memory, skills, subagents, evals, scaling) is this loop with more care
around it. Understand every line here and the rest of the course is detail.

## What you'll learn

- What a tool is, from the model's side and from your code's side.
- The exact messages exchanged when a model calls a tool, including the ids that link them.
- The loop itself, and why it terminates.
- Why tool errors should be returned to the model instead of raised.
- Parallel tool calls, malformed arguments, and the other things real models do.
- How the model "decides" to use a tool, and why tool descriptions are prompt engineering.

## 1. Tools: a description plus code you run

The model can't execute anything. It can only produce text. A **tool** is two halves:

1. A **schema** the model reads: a name, a description, and a JSON Schema for the arguments.
2. A **function** your harness runs when the model asks for that name.

```python
TOOLS = [{
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a text file and return its contents.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to the file"}},
            "required": ["path"],
        },
    },
}]

def run_tool(name: str, args: dict) -> str:
    if name == "read_file":
        return Path(args["path"]).read_text()
    raise ValueError(f"Unknown tool: {name}")
```

You send `TOOLS` with every request (`tools=TOOLS`). The server injects the schemas into the
prompt (through the chat template, as text the model was fine-tuned to understand). The model
was also fine-tuned to answer in a special format when it wants a tool, which the server parses
into structured `tool_calls`. Tool calling is *learned behaviour*, which is why it varies so much
between models.

Every word of the schema is read by the model and shapes its decisions:

- **name**: short, verb-like, unambiguous (`read_file`, not `file`).
- **description**: *when* to use the tool and what it returns. This is where most tool-use
  quality comes from. "Read a text file" vs "Read a text file. Use this before editing a file.
  Returns at most 2,000 lines." produce noticeably different behaviour.
- **parameters**: types, descriptions and `required`. The model fills these in.

## 2. The conversation on the wire

Run the script and this is the sequence of messages (simplified):

```json
// request 1: messages
[{"role": "system", "content": "You are a helpful assistant. Use tools when you need to look at files."},
 {"role": "user",   "content": "What is the project name in pyproject.toml?"}]

// response 1: the model asks for a tool instead of answering
{"role": "assistant", "content": null,
 "tool_calls": [{"id": "call_a1", "type": "function",
                 "function": {"name": "read_file", "arguments": "{\"path\": \"pyproject.toml\"}"}}]}
// finish_reason: "tool_calls"
```

Your harness runs `read_file("pyproject.toml")`, then sends the whole history back with two new
messages:

```json
// request 2: messages
[ ...system, user...,
 {"role": "assistant", "content": null, "tool_calls": [{"id": "call_a1", ...}]},
 {"role": "tool", "tool_call_id": "call_a1", "content": "[project]\nname = \"hermes-lite\"\n..."}]

// response 2
{"role": "assistant", "content": "The project is called hermes-lite."}
// finish_reason: "stop"
```

Three details are easy to get wrong:

- **The assistant message with `tool_calls` goes into the history, unchanged.** It's the model's
  own record of having asked. Leave it out and the tool result appears from nowhere.
- **Each `tool` message references its call by `tool_call_id`.** Providers validate this link:
  every tool call must be followed by exactly one result with its id, before the next user or
  assistant message. Break it and the request is rejected with a 400 error.
- **`arguments` is a JSON *string*, not an object.** The model generates it as text, so it can be
  invalid JSON, use the wrong types, or miss required fields. Parse it defensively.

## 3. The loop

```python
for _ in range(10):                                        # hard cap
    response = client.chat.completions.create(model=cfg.model, messages=messages, tools=TOOLS)
    message = response.choices[0].message
    messages.append(message.model_dump(exclude_none=True))  # keep the tool_calls

    if not message.tool_calls:                              # no tools requested → done
        print(message.content)
        break

    for call in message.tool_calls:
        args = json.loads(call.function.arguments or "{}")
        try:
            result = run_tool(call.function.name, args)
        except Exception as exc:
            result = f"Error: {exc}"                       # errors go back to the model
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
```

As a state machine:

```
          ┌─────────────────────────────────────────────┐
          ▼                                             │
   call the model ──► reply has tool_calls? ── yes ──► run each tool,
          │                                            append results
          no
          ▼
   reply is the final answer
```

Notice what's *not* there: no logic deciding when to read a file. You didn't write
`if "pyproject" in question: read_file(...)`. The model decided, based on the question, the
system prompt and the tool's description. That's the shift from programming to agent
engineering: you write capabilities and constraints, and the model writes the control flow.

### Why it terminates

The loop ends when the model replies without tool calls. Usually that happens because it has
what it needs. But a model can also get stuck: reading the same file again, retrying a failing
command forever, or alternating between two tools. The `range(10)` cap is cheap insurance against
an infinite loop that burns your quota. Hermes Lite's real loop (lesson 5) uses a configurable
cap (`HERMES_MAX_ITERATIONS`, default 50) and, when it's reached, makes one final call *without
tools* so the model reports what it got done instead of stopping silently.

## 4. Errors are results, not crashes

```python
try:
    result = run_tool(call.function.name, args)
except Exception as exc:
    result = f"Error: {exc}"
```

If the model asks for `pyproject.tml` (typo) and your code raises, the whole agent crashes and
the user gets a stack trace. If you return `"Error: [Errno 2] No such file or directory:
'pyproject.tml'"`, the model reads it and usually tries `pyproject.toml` on the next round.
Models are good at recovering from clear errors.

This makes **error messages part of your prompt engineering**. Compare:

| Error returned | What the model tends to do |
|---|---|
| `Error` | retry the same call, or give up |
| `Error: file not found` | guess another path |
| `Error: 'pyproject.tml' not found. Files in this directory: pyproject.toml, README.md, src/` | fix the typo immediately |

The registry in lesson 4 enforces this: tools never raise into the agent loop.

One caveat: `json.loads` in this script sits *outside* the `try`. If a model sends malformed JSON
arguments, this teaching script crashes. The real agent (lesson 4) catches it and returns a
"your arguments weren't valid JSON" error so the model can fix them.

## 5. What real models do that the simple loop must survive

- **Parallel tool calls.** A model can request several tools in one reply ("read these three
  files"). The loop above handles this: it runs every call and appends one `tool` message per
  call, each with its own id. All results must be appended before the next model call.
- **Text plus tool calls.** Some models say "Let me check the config file." *and* call a tool
  in the same message. Keep both; the text is part of the history.
- **Hallucinated tools.** A model may call a tool that doesn't exist. Return an error naming the
  tools that do.
- **Huge results.** A 5 MB log returned as a tool result will blow the context window (lesson 2).
  Real tools truncate and say so: "showing first 2,000 lines of 48,213; use offset to read more".
- **Missing ids.** Some local servers don't return a call id. Lesson 5's `llm.py` fills them in.

## 6. How Hermes does it

Hermes Agent's version is `AIAgent.run_conversation()`, and it's the same loop with more care:

| This script | Hermes / Hermes Lite |
|---|---|
| one hard-coded tool | a self-registering registry of many tools (lesson 4) |
| `range(10)` | configurable cap plus a final "summarise your progress" call (lesson 5) |
| errors as strings | structured errors, permission checks, approval prompts (lessons 4, 22) |
| blocking calls | streaming text *and* streaming tool calls (lesson 5) |
| history in a list | persisted to SQLite as it happens (lesson 8) |
| grows forever | compressed when it nears the context limit (lesson 10) |
| crash on Ctrl+C | repairs unanswered tool calls on interrupt (lesson 5) |

## Key takeaways

- A tool is a schema the model reads and a function you run. The model only ever *asks*.
- An assistant message with `tool_calls` must be followed by one `tool` message per call, linked
  by `tool_call_id`.
- The loop ends when the model stops asking for tools; cap it anyway.
- Return errors to the model with enough detail to fix them; don't raise.
- Tool names, descriptions and error messages are prompts. Write them as carefully as the system
  prompt.

## Exercises

1. Add a `list_dir` tool and ask "what Python files are in this project?" Watch whether the model
   uses `list_dir` before `read_file`.
2. Make `read_file` return an error for files over 10 KB ("file is 48 KB; too large") and ask
   about `uv.lock`. What does the model do next? Improve the error message and compare.
3. Print `messages` at the end and trace the exact sequence of roles. Find each `tool_call_id`
   and its matching call.
4. Move `json.loads` inside the `try` so malformed arguments become an error result.
5. Ask a question that needs two files at once ("compare README.md and pyproject.toml"). Does
   your model make parallel calls or sequential ones? Try another provider.
6. Remove the assistant-message append (keep only the tool results) and read the provider's
   error. This is the bug you'll most often see in other people's agent code.

Next: [Lesson 4: Tools and the registry](04-tools.md)

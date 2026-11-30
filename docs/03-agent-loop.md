# Lesson 3: The agent loop

**Code:** [`lessons/03_agent_loop.py`](../lessons/03_agent_loop.py) · **Run:** `uv run lessons/03_agent_loop.py "What is the project name in pyproject.toml?"`

This is the most important lesson. An **agent is a model in a loop with tools**.

## Tools

A tool is a description the model reads plus code *you* run:

```python
{"type": "function", "function": {
    "name": "read_file",
    "description": "Read a text file and return its contents.",
    "parameters": {"type": "object",
                   "properties": {"path": {"type": "string"}},
                   "required": ["path"]}}}
```

The model can't execute anything. It can only reply with a **tool call**: a name and JSON
arguments. Your harness runs it and sends the result back.

## The loop

```python
while True:
    message = call_model(messages, tools=TOOLS)
    messages.append(message)                       # includes its tool_calls
    if not message.tool_calls:
        break                                      # no tools requested → final answer
    for call in message.tool_calls:
        result = run_tool(call.function.name, json.loads(call.function.arguments))
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
```

The details that matter:

- **The assistant message with `tool_calls` goes into the history.** Each `tool` message
  references its call by `tool_call_id`. Break that link and the provider rejects the request.
- **Arguments arrive as a JSON string.** Parse them, and expect them to be wrong sometimes.
- **Errors are results, not crashes.** "File not found" goes back to the model, which usually
  tries another path. Error messages are part of your prompt engineering.
- **Cap the iterations.** A confused model can loop forever; a cap is cheap insurance.

Watch it run: the model asks for `read_file`, gets the contents, *then* answers. You didn't
write any logic to decide when to read a file; the model decided.

## How Hermes does it

Hermes's version is `AIAgent.run_conversation()`, and it's the same loop with more care around
it: streaming, retries, interrupts, compression, persistence. We build ours in lesson 5.

## Exercises

1. Add a `list_dir` tool and ask "what Python files are in this project?"
2. Make `read_file` raise for files over 10 KB with a helpful message, and watch the model react.
3. Print `messages` at the end and trace the exact sequence of roles.

Next: [Lesson 4: Tools and the registry](04-tools.md)

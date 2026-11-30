"""Lesson 3: the agent loop.

This is THE lesson. An "agent" is a model in a loop:

    1. send the messages, plus a list of tools the model may call
    2. if the reply asks for tools -> run them, append the results, go to 1
    3. otherwise                   -> the model is done; show its answer

Every harness, Hermes included, is this loop plus a lot of polish. In Hermes
it lives in AIAgent.run_conversation(); we build our own in lesson 5.

Run:  uv run lessons/03_agent_loop.py "What is the name of this project in pyproject.toml?"
"""

import json
import sys
from pathlib import Path

from hermes_lite.config import load_config, make_client

cfg = load_config()
client = make_client(cfg)

# A tool is a name, a description (the model reads it to decide when to call
# the tool) and a JSON Schema for the arguments. The model never runs anything
# itself; it only ASKS us to run the tool.
TOOLS = [
    {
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
    }
]


def run_tool(name: str, args: dict) -> str:
    """The code that actually runs when the model calls a tool."""
    if name == "read_file":
        return Path(args["path"]).read_text()
    raise ValueError(f"Unknown tool: {name}")


prompt = " ".join(sys.argv[1:]) or "What is in pyproject.toml?"
messages = [
    {"role": "system", "content": "You are a helpful assistant. Use tools when you need to look at files."},
    {"role": "user", "content": prompt},
]

# ---- the agent loop ----------------------------------------------------------
for _ in range(10):  # a hard cap, so a confused model can't loop forever
    response = client.chat.completions.create(model=cfg.model, messages=messages, tools=TOOLS)
    message = response.choices[0].message

    # Record what the model said, INCLUDING its tool calls. The tool results
    # we add next must point back at these calls by id.
    messages.append(message.model_dump(exclude_none=True))

    if not message.tool_calls:  # no tools requested: the model is done
        print(message.content)
        break

    for call in message.tool_calls:
        args = json.loads(call.function.arguments or "{}")  # arguments arrive as a JSON string
        print(f"[tool] {call.function.name}({args})")
        try:
            result = run_tool(call.function.name, args)
        except Exception as exc:
            # Errors go back to the model too. It reads them and usually
            # recovers, e.g. "file not found" -> it tries another path.
            result = f"Error: {exc}"
        # One "tool" message per call, linked by tool_call_id.
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

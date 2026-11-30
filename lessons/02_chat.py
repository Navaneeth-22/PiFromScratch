"""Lesson 2: a streaming, multi-turn chat.

Two new ideas:
  1. The model is stateless. Its "memory" of the conversation is just a list
     of messages that WE keep and re-send on every request. That list is the
     agent's context.
  2. Streaming: print tokens as they arrive instead of waiting for the end.

Run:  uv run lessons/02_chat.py      (Ctrl+D or "exit" to quit)
"""

from hermes_lite.config import load_config, make_client

cfg = load_config()
client = make_client(cfg)

# THE context. Every turn appends to it.
messages = [{"role": "system", "content": "You are a helpful assistant. Be concise."}]

while True:
    try:
        user_input = input("\n> ").strip()
    except EOFError:
        break
    if user_input in ("exit", "quit"):
        break
    if not user_input:
        continue

    messages.append({"role": "user", "content": user_input})

    stream = client.chat.completions.create(model=cfg.model, messages=messages, stream=True)

    reply = ""
    for chunk in stream:
        if not chunk.choices:
            continue  # some providers send a final usage-only chunk
        delta = chunk.choices[0].delta.content or ""
        print(delta, end="", flush=True)
        reply += delta
    print()

    # Without this line the model forgets its own answers. Try deleting it!
    messages.append({"role": "assistant", "content": reply})

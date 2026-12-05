# Lesson 2: Chat and context

**Code:** [`lessons/02_chat.py`](../lessons/02_chat.py) · **Run:** `uv run lessons/02_chat.py`

## The model is stateless

The API remembers nothing between calls. A "conversation" is an illusion we build by
re-sending the whole history every time:

```python
messages = [{"role": "system", "content": "..."}]
while True:
    messages.append({"role": "user", "content": input("> ")})
    reply = call_model(messages)
    messages.append({"role": "assistant", "content": reply})   # delete this line: instant amnesia
```

That list **is** the agent's context: its entire working memory. Almost everything in the rest
of the course is about managing it:

- what goes in first (the system prompt: lessons 5-7),
- what gets added (tool results: lesson 3),
- what to do when it gets too big (compression: lesson 10),
- what survives after it's gone (memory, skills, session search: lessons 6-8).

Because the full history is re-sent every turn, **cost and latency grow with conversation
length**. Providers soften this with *prompt caching*: an unchanged prefix is processed once and
reused. Keep that in mind; lesson 5 designs around it.

## Streaming

`stream=True` returns chunks as the model generates them. Each chunk carries a small `delta`:

```python
for chunk in client.chat.completions.create(..., stream=True):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Same answer, but the user sees progress immediately instead of staring at a blank terminal.

## Exercises

1. Delete the `messages.append({"role": "assistant", ...})` line, tell it your name, then ask
   for it back.
2. Print `len(str(messages))` each turn and watch it grow.
3. Replace the history with only the last 4 messages. What breaks? (A first, crude form of
   context management.)

Next: [Lesson 3: The agent loop](03-agent-loop.md)

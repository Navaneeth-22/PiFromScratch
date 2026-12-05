# Lesson 1: Talk to a model

**Code:** [`lessons/01_hello.py`](../lessons/01_hello.py) · **Run:** `uv run lessons/01_hello.py "What is an agent harness?"`

## The idea

Every agent, however clever, is built on one operation:

```
messages in  ──►  model  ──►  one message out
```

```python
response = client.chat.completions.create(
    model=cfg.model,
    messages=[
        {"role": "system", "content": "You are a helpful assistant. Be concise."},
        {"role": "user", "content": prompt},
    ],
)
print(response.choices[0].message.content)
```

- **`system`** messages set the rules: who the model is and how it should behave.
- **`user`** messages are what the human typed.
- **`assistant`** messages are what the model said (you'll send these back in lesson 2).
- **`finish_reason`** says why the model stopped: `stop` = finished naturally, `length` = hit the
  token limit, and (lesson 3) `tool_calls` = "please run these tools".
- **`usage`** counts tokens, the unit you pay for (on paid tiers) and the unit context windows
  are measured in.

A "harness" is all the code around this call: what goes into `messages`, what happens with the
output, and the loop that keeps it going.

## Exercises

1. Change the system prompt to "Answer only in haiku." Same question, different behaviour:
   the system prompt is the cheapest lever you have.
2. Run the same prompt three times. Why do the answers differ? (Look up `temperature`.)
3. Switch providers (`HERMES_PROVIDER=ollama` or `gemini`) without changing any code.

Next: [Lesson 2: Chat and context](02-chat.md)

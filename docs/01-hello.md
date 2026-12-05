# Lesson 1: Talk to a model

**Code:** [`lessons/01_hello.py`](../lessons/01_hello.py) · **Run:** `uv run lessons/01_hello.py "What is an agent harness?"`

Every agent, however clever, is built on a single operation: send a list of messages, get one
message back. This lesson takes that operation apart field by field, because every later
lesson is about choosing what goes into that list and what to do with what comes out.

## What you'll learn

- The exact request and response of a chat completion, field by field.
- What the three message roles mean to the model, and why the system prompt is so powerful.
- What a token is, and why `usage` is the number you'll watch for the rest of the course.
- What `finish_reason` tells you, and the bugs you get by ignoring it.
- Why the same prompt gives different answers, and what `temperature` actually changes.
- What people mean by a *harness*.

## 1. The one operation

```
messages in  ──►  model  ──►  one message out
```

Here is the whole of `lessons/01_hello.py` that matters:

```python
cfg = load_config()          # lesson 0: provider, key, model
client = make_client(cfg)    # an openai.OpenAI pointed at that provider

response = client.chat.completions.create(
    model=cfg.model,
    messages=[
        {"role": "system", "content": "You are a helpful assistant. Be concise."},
        {"role": "user", "content": prompt},
    ],
)
choice = response.choices[0]
print(choice.message.content)
print(f"finish_reason={choice.finish_reason}")
print(f"tokens in={response.usage.prompt_tokens} out={response.usage.completion_tokens}")
```

That's one HTTP POST. Nothing is kept on the server afterwards: no session, no memory, no
conversation id. Lesson 2 builds conversations on top of this fact.

## 2. The request

The SDK turns the call into this JSON body:

```json
{
  "model": "openai/gpt-oss-120b",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant. Be concise."},
    {"role": "user", "content": "What is an agent harness?"}
  ]
}
```

Optional fields you'll meet later: `stream` (lesson 2), `tools` (lesson 3), `temperature`,
`max_tokens`, `response_format` (lesson 14).

### The roles

| Role | Who writes it | What it's for |
|---|---|---|
| `system` | you, the developer | rules, persona, constraints, context the model should always have |
| `user` | the human | the request |
| `assistant` | the model | its earlier replies, which you send back (lesson 2) |
| `tool` | your code | the result of a tool the model asked for (lesson 3) |

The model doesn't see JSON. The server converts the list into one long sequence of tokens using
the model's **chat template**, with special marker tokens around each message, roughly:

```
<|start|>system<|message|>You are a helpful assistant. Be concise.<|end|>
<|start|>user<|message|>What is an agent harness?<|end|>
<|start|>assistant<|message|>
```

and then asks the model to continue from the last line. The model was trained on millions of
conversations in this format, so "continue after `assistant`" means "write the assistant's
reply". Roles are a training convention, not a security boundary: the model *tends* to give the
system message priority because it was trained to, not because anything enforces it. That
distinction becomes very important in lesson 22 (prompt injection).

### Why the system prompt is the cheapest lever

The system prompt sits at the start of every request and shapes everything after it. Changing
"Be concise." to "Answer only in haiku." changes the behaviour completely without touching any
code. In Hermes the system prompt is assembled from layers (personality, tool guidance, memory,
skills, project instructions); lessons 5 to 7 build it. A good rule: try fixing behaviour in the
prompt before writing code, and write code when the prompt can't make the behaviour *reliable*.

## 3. The response

```json
{
  "id": "chatcmpl-...",
  "model": "openai/gpt-oss-120b",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "A harness is the code around a model..."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 84, "completion_tokens": 58, "total_tokens": 142}
}
```

- **`choices`** is a list because you *can* ask for several alternative replies (`n=3`). Agents
  almost always use one, so the code reads `choices[0]`.
- **`message`** is the reply, already in the shape you'd append to a conversation.
- **`finish_reason`** says why generation stopped.
- **`usage`** counts tokens in and out.

### `finish_reason`

| Value | Meaning | What your code should do |
|---|---|---|
| `stop` | the model finished on its own | use the answer |
| `length` | it hit `max_tokens` or the context limit mid-answer | the answer is **truncated**: don't parse it as complete JSON, don't treat it as final |
| `tool_calls` | it wants you to run tools (lesson 3) | run them and call again |
| `content_filter` | the provider's safety filter stopped it | show a clear message, don't retry blindly |

Ignoring `length` is a classic bug: the code parses a half-finished JSON object, or shows the
user an answer that stops mid-sentence and calls it done. Always check it when output must be
complete.

## 4. Tokens and `usage`

Models don't read characters or words, they read **tokens**: chunks of text from a fixed
vocabulary of 100k to 200k entries. Common words are one token; rare words, code and non-English
text split into several. A useful rule of thumb is **about 4 characters per token for English
prose**. Lesson 13 builds a tokenizer from scratch.

Tokens matter because everything is measured in them:

- **Price.** Paid APIs charge per million input tokens and per million output tokens, with output
  usually several times more expensive.
- **Speed.** The model generates output one token at a time, so a 500-token answer takes roughly
  five times as long as a 100-token one.
- **Limits.** The *context window* (how much the model can see at once) is a token count.

Compare `prompt_tokens` with the length of the text you sent: it's higher than "characters
divided by four" suggests, because the chat template's marker tokens count too (and some
providers add a hidden default system prompt). Get into the habit of printing `usage`. In an agent, input
tokens grow with every tool round (lesson 2 shows why), and that growth is what you'll be
optimising in lessons 5, 10 and 26.

## 5. Why the same prompt gives different answers

Run the script three times with the same prompt and you'll get three different answers. At each
step the model outputs a probability for every token in its vocabulary, and the server *samples*
one. `temperature` reshapes that distribution:

- `temperature=0`: (almost) always pick the most likely token. Close to deterministic, though
  providers don't guarantee identical output because of batching and hardware effects.
- `temperature≈0.7-1.0` (typical defaults): sample in proportion to probability. More varied.
- higher: flatter distribution, more surprising and more error-prone.

For agents, lower temperatures usually help: you want the same correct tool call every time,
not a creative one. Lesson 13 implements temperature and top-p sampling on a toy distribution so
you can see the numbers.

## 6. What a "harness" is

A model on its own is a function from messages to one message. A **harness** is all the code
around that call:

- what goes into `messages` (system prompt, history, memory, retrieved documents),
- what happens with the output (show it, parse it, run the tools it asks for),
- the loop that keeps calling the model until the task is done,
- and everything that makes that safe and reliable: retries, limits, permissions, logging.

The rest of this course builds a harness, Hermes Lite, piece by piece. Every piece is a variation
on: *decide what to send, send it, decide what to do with the reply.*

## Common mistakes

- **Reading `message.content` without checking `finish_reason`.** A `length` stop means the
  content is incomplete; a `tool_calls` stop often means `content` is empty or `None`.
- **Assuming `content` is always a string.** It can be `None`. `print(None)` hides the bug.
- **Putting secrets or per-request data into the system prompt casually.** It's sent on every
  request, logged by your own tooling, and, as lesson 22 shows, can be coaxed out of the model.
- **Hard-coding the model name.** Names change constantly; keep it in configuration (lesson 0).

## Key takeaways

- A chat completion is one stateless HTTP call: messages in, one message out.
- Roles become tokens in a chat template; the model follows them because of training.
- `finish_reason` and `usage` are not decoration: check the first, watch the second.
- Sampling makes output vary; lower temperature for agents that must act reliably.
- A harness is everything around the call, and that's what you're going to build.

## Exercises

1. Change the system prompt to "Answer only in haiku." Same question, different behaviour.
2. Run the same prompt three times, then add `temperature=0` to the call and run it three more
   times. How much closer are the answers?
3. Add `max_tokens=10` and ask a long question. What is `finish_reason`, and what does the
   content look like?
4. Print `response.usage` for a one-word prompt and for a 300-word prompt. Estimate the
   characters per token from your numbers.
5. Switch providers (`HERMES_PROVIDER=ollama` or `gemini`) without changing any code, and compare
   the token counts for the same prompt. Why can they differ?

Next: [Lesson 2: Chat and context](02-chat.md)

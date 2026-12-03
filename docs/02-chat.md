# Lesson 2: Chat and context

**Code:** [`lessons/02_chat.py`](../lessons/02_chat.py) · **Run:** `uv run lessons/02_chat.py`

Lesson 1 made one call. A chat feels like an ongoing conversation, yet the API remembers nothing
between calls. This lesson shows how conversations are faked, why that makes the message list
the most important data structure in the course, and how streaming works underneath.

## What you'll learn

- Why the model is stateless and what that means for every agent you'll build.
- How a conversation grows, and why its cost grows faster than its length.
- What the *context window* is and what happens when you fill it.
- How prompt caching works and why it shapes the design of later lessons.
- How streaming works on the wire, and the edge cases a streaming loop must handle.

## 1. The model is stateless

Each request is independent. The server doesn't keep the previous turns; it reads the messages
you send *in this request*, generates a reply, and forgets everything. A "conversation" is an
illusion we build by re-sending the whole history every time:

```python
messages = [{"role": "system", "content": "You are a helpful assistant. Be concise."}]

while True:
    user_input = input("\n> ").strip()
    messages.append({"role": "user", "content": user_input})

    stream = client.chat.completions.create(model=cfg.model, messages=messages, stream=True)
    reply = ""
    for chunk in stream:
        if not chunk.choices:
            continue                      # some providers send a final usage-only chunk
        delta = chunk.choices[0].delta.content or ""
        print(delta, end="", flush=True)
        reply += delta

    messages.append({"role": "assistant", "content": reply})   # delete this: instant amnesia
```

Trace three turns and look at what is actually sent:

```
turn 1 request: [system, user1]
turn 2 request: [system, user1, assistant1, user2]
turn 3 request: [system, user1, assistant1, user2, assistant2, user3]
```

Every request contains everything before it. If you forget to append the assistant's reply, the
model sees your questions but never its own answers: ask "what's my name?" after telling it, and
it will have no idea, because from its point of view it never heard you.

That list **is** the agent's context: its entire working memory. The model knows only two things:
what it learned in training, and what's in this list right now. Almost everything else in the
course is about managing the list:

| Question | Where it's answered |
|---|---|
| What goes in first? | the system prompt: lessons 5-7 |
| What gets added during a task? | tool calls and results: lesson 3 |
| What happens when it's too big? | compression: lesson 10 |
| What survives after it's gone? | memory, skills, session search: lessons 6-8 |
| What's retrieved into it on demand? | RAG: lessons 17-19 |

## 2. Context grows, and cost grows faster

Suppose each turn adds about 200 tokens (a question and an answer). The request for turn *n*
carries all *n* turns:

| Turn | Tokens sent this turn | Total tokens sent so far |
|---|---|---|
| 1 | 200 | 200 |
| 5 | 1,000 | 3,000 |
| 10 | 2,000 | 11,000 |
| 20 | 4,000 | 42,000 |

Per-turn input grows *linearly*, so the total across a conversation grows *quadratically*
(roughly n²/2 × 200). Agents make this worse: a single task can add tens of thousands of tokens
of file contents and command output, and every tool round re-sends all of it. Lesson 13's
`costs.py` computes exactly this curve. Two consequences:

- **Latency grows.** Before writing the first new token, the model must process the whole input
  (the *prefill*, lesson 13). Long histories mean a slower time to first token.
- **Cost grows.** On paid APIs you pay for every input token on every request.

## 3. The context window

Every model has a maximum number of tokens it can process in one request: the **context window**
(for current models, typically 128k to 1M tokens). The window holds input *and* output, so a
request with a 120k-token history and a 128k window has only ~8k tokens left for the reply.

When you exceed it, providers reject the request with an error (some silently truncate the
oldest messages, which is worse because you don't notice). A naive chat loop eventually crashes
this way. Two more subtle problems arrive long before the hard limit:

- **Quality degrades with length.** Models attend less reliably to information buried in the
  middle of a long context ("lost in the middle"). More context isn't free even when it fits.
- **Old noise crowds out new signal.** A 3,000-line log the agent read an hour ago is still in
  every request, still costing tokens, and still distracting the model.

So "just keep everything" doesn't scale. Lesson 10 replaces the middle of the history with a
summary when it passes ~80% of the budget, and lessons 6-8 move durable knowledge out of the
context into files and a database.

## 4. Prompt caching

Providers soften the re-sending cost with **prompt caching**. Processing a prompt produces
internal state (the key-value cache, lesson 13). If the next request starts with *exactly the
same tokens*, the provider can reuse that state for the shared prefix instead of recomputing it:

```
request 3: [system, u1, a1, u2, a2, u3]
request 4: [system, u1, a1, u2, a2, u3, a3, u4]
            └──────── cached prefix ────────┘ └ new ┘
```

Cached input is typically several times cheaper and much faster to process. The catch is the
word *exactly*: the cache matches a prefix token for token. Change one character near the start
(say, a timestamp with seconds in the system prompt) and everything after it misses the cache.

This is why the conversation is **append-only** in good harnesses, and why lesson 5 freezes the
system prompt for the whole session, lesson 6 doesn't inject new memories mid-session, and lesson
9 forks background work with an identical prefix. Keep "never rewrite the beginning of the
history" in mind; it's a design constraint you'll meet repeatedly.

## 5. Streaming

Without streaming, the user stares at a blank screen until the whole answer is ready. With
`stream=True`, the server sends the answer as it's generated using **server-sent events (SSE)**:
one HTTP response that stays open and delivers lines like these:

```
data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}

data: {"choices":[{"index":0,"delta":{"content":"A harness"}}]}

data: {"choices":[{"index":0,"delta":{"content":" is the code"}}]}

data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

The SDK parses each `data:` line into a chunk object. Each chunk carries a small **delta**: only
the new piece, not the whole message so far. Your code accumulates the deltas:

```python
reply = ""
for chunk in stream:
    if not chunk.choices:        # 1. usage-only or keep-alive chunks have no choices
        continue
    delta = chunk.choices[0].delta.content or ""   # 2. content can be None (role/finish chunks)
    print(delta, end="", flush=True)               # 3. flush, or the terminal buffers it
    reply += delta
```

Each line handles a real edge case:

1. Some providers send a final chunk with only `usage` and an empty `choices` list.
   `chunk.choices[0]` on it raises `IndexError`.
2. The first and last chunks often carry a role or a `finish_reason` but no content.
3. `print` buffers output until a newline; `flush=True` shows each token as it arrives.

Streaming doesn't make the answer *finish* sooner. It makes the first visible output arrive
sooner, which is what users perceive as speed. The metric for this is **time to first token
(TTFT)**, and lesson 16 measures it.

Streaming text is easy. Streaming **tool calls** is harder: their JSON arguments arrive in
fragments that must be stitched together by index. Lesson 5 handles that in `llm.py`.

## Common mistakes

- **Forgetting to append the assistant reply.** The model loses its side of the conversation.
- **Appending the reply before the stream finishes**, or appending only the last delta.
- **Mutating earlier messages** (editing the system prompt each turn). Correct, but it defeats
  prompt caching and makes behaviour harder to debug.
- **Trimming history by cutting it in half blindly.** In lesson 3 you'll see that some messages
  come in pairs (a tool call and its result); cutting between them makes the provider reject
  the request.

## Key takeaways

- The API is stateless; the message list you re-send *is* the conversation and the agent's
  working memory.
- Input grows with every turn, so total cost grows roughly quadratically with conversation
  length.
- The context window is a hard limit, and quality degrades well before you reach it.
- Prompt caching rewards an append-only history with a stable prefix.
- Streaming improves perceived latency; it needs care with empty and `None` chunks.

## Exercises

1. Delete the `messages.append({"role": "assistant", ...})` line, tell it your name, then ask for
   it back. Then restore the line and try again.
2. Print `len(str(messages))` and, using the stream's final usage if your provider sends it
   (`stream_options={"include_usage": True}`), the prompt token count each turn. Plot or tabulate
   how they grow.
3. Replace the history with only the last 4 messages. What does the model forget first? What
   would break if one of those 4 was a tool result whose call had been cut off?
4. Add a `/reset` command that clears everything except the system prompt. When would a user
   want this?
5. Time the first chunk and the whole reply with `time.perf_counter()` for a short and a long
   conversation. Which one grows with history length?

Next: [Lesson 3: The agent loop](03-agent-loop.md)

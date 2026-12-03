# Lesson 10: Context compression

**Code:** [`compression.py`](../hermes_lite/compression.py) · [`llm.py: estimate_tokens`](../hermes_lite/llm.py) · **Test:** `tests/test_agent.py::test_compression_keeps_tool_pairs_and_recent_turns`

Lesson 2 showed that the context grows with every message and is re-sent on every request.
A long working session (reading files, running tests, fixing, re-running) can reach 100k tokens
within an hour. Long before the hard limit, requests get slow and expensive, and the model gets
worse at using what's in there. This lesson implements the standard fix: when the context gets
too big, replace the middle with a summary, carefully enough that the agent can keep working as if
nothing happened.

## What you'll learn

- When to compress, and how the size is measured.
- The shape of a compressed conversation, and why each part is kept.
- How to choose a cut point that never breaks tool-call pairs.
- What makes a good working summary, and why vague ones make agents redo work.
- What compression costs: a cache miss, a model call, and lost detail.
- The alternatives (truncation, elision, retrieval) and where this design falls short.

## 1. When to compress

```python
def should_compress(self, messages, last_prompt_tokens=None):
    used = max(last_prompt_tokens or 0, estimate_tokens(messages))
    return used > self.context_limit * self.threshold      # default: 80% of HERMES_CONTEXT_LIMIT
```

`AIAgent` checks this before **every** model call, not once per turn, because a single turn with
many tool calls can grow the context by tens of thousands of tokens.

Two measurements, take the larger:

- **`last_prompt_tokens`**: the exact count the provider reported for the previous request
  (`usage.prompt_tokens`). Accurate, but one step behind: it doesn't include the tool results
  appended since.
- **`estimate_tokens(messages)`**: a fast estimate of the current list, ~4 characters per token
  plus a few tokens per message for formatting overhead:

```python
def estimate_tokens(messages):
    chars = 0
    for m in messages:
        chars += len(str(m.get("content") or ""))
        for tc in m.get("tool_calls") or []:
            chars += len(tc["function"]["name"]) + len(tc["function"]["arguments"])
    return chars // 4 + 4 * len(messages)
```

The estimate can be off by 20-30% (code and non-English text use more tokens per character), and
that's fine: the 80% threshold leaves headroom, and running a real tokenizer on every check would
cost more than it saves. Lesson 13 explains why the provider's tokenizer is the only exact count.

Why 80% and not 100%? The request also needs room for the reply, for the summary call itself, and
for the next tool result, which might be large. And quality degrades before the limit (lesson 2's
"lost in the middle"), so `HERMES_CONTEXT_LIMIT` (default 100k) is deliberately set below most
models' real windows: it's a *working budget*, not the model's maximum.

## 2. The shape of a compressed conversation

```
before:  [system] [u1] [a+tools] [tool] [tool] [u2] [a] … … … [u7] [a+tools] [tool] [a]
after:   [system] [u: SUMMARY + original request] [a: "Understood."] [u7] [a+tools] [tool] [a]
                   └──────────── compressed middle ───────────────┘  └─── recent, verbatim ───┘
```

```python
def compress(self, messages):
    cut = self.split_point(messages)
    if cut is None:
        return messages                               # nothing safe to compress yet
    system, middle, tail = messages[0], messages[1:cut], messages[cut:]
    first_request = next((m["content"] for m in middle if m["role"] == "user" and m.get("content")), "")
    summary = self.llm.complete([
        {"role": "system", "content": SUMMARY_SYSTEM},
        {"role": "user", "content": SUMMARY_INSTRUCTIONS + render_transcript(middle)},
    ]).content.strip()
    note = (f"[CONTEXT SUMMARY - {len(middle)} earlier messages were compressed to save space]\n"
            f"Original request: {json.dumps(first_request)[:2000]}\n\n{summary}")
    return [system,
            {"role": "user", "content": note},
            {"role": "assistant", "content": "Understood. I have the summary and will continue from there."},
            *tail]
```

Why each piece is there:

- **The system prompt is untouched.** It holds identity, tools guidance and memory, and it's the
  prefix shared with every other request in the session.
- **The summary goes in a `user` message**, labelled as a summary so the model knows it's
  second-hand notes, not something the user just typed.
- **The original request is copied verbatim** at the top. The first user message usually defines
  the whole task ("refactor the auth module, keep the public API, don't touch tests"). A summary
  might paraphrase away a constraint; the exact words can't be lost.
- **A short assistant acknowledgement** keeps the roles alternating naturally (user, assistant,
  user...) before the verbatim tail, which starts with a user message. Some providers and chat
  templates misbehave with two user messages in a row.
- **The recent tail is kept word for word.** It's what the model is working on right now: the
  file it just read, the error it's fixing. Summarising it would force the agent to re-read
  everything.

## 3. The cut point: never split a tool pair

Recall lesson 3's rule: every assistant message with `tool_calls` must be followed by a `tool`
result for each call, and every `tool` message must follow the call it answers. If the cut fell
here:

```
... [a: tool_calls=[call_9]]  ✂  [tool: call_9 result] [u] ...
```

the tail would start with an orphaned `tool` message whose call was summarised away, and the
provider rejects the request with a 400. So the tail must start at a safe boundary, and the
simplest always-safe boundary is a **user message**: tool pairs never span a user message.

```python
def split_point(self, messages):
    """Index where the verbatim tail starts: a user message, at least keep_recent from the end."""
    start = len(messages) - self.keep_recent           # keep at least 10 messages
    for i in range(start, 1, -1):                       # walk backwards to a user message
        if messages[i]["role"] == "user":
            return i if i > 2 else None
    return None
```

It starts `keep_recent` (10) messages from the end and walks *backwards* until it finds a user
message, so the tail is at least 10 messages and starts cleanly. If the only user message is at
the very start, there's nothing safe to compress and the conversation is returned unchanged.

`test_compression_keeps_tool_pairs_and_recent_turns` builds a conversation of six tool rounds with
2,000-character results, compresses it with a 1,000-token limit, and checks that the summary note
mentions the task, that the kept tail starts at a user message, and that no tool result in the
tail lost its call.

### A real limitation

Look again at what "walk back to a user message" means for a single, very long turn: the user
asks once, and the agent makes 60 tool calls. All 120 messages after that user message belong to
the current turn, so the cut can only fall *before* the current turn. Compression can summarise
previous turns but never the inside of the turn in progress, however large it grows. For a first
turn it can't compress at all.

Production harnesses handle this with finer-grained cut points: any position just after a
complete tool-result batch (an assistant message whose calls have all been answered) is also
safe. Exercise 4 asks you to implement that.

## 4. The summary prompt

```
SUMMARY_SYSTEM = "You compress conversations into working notes for an AI agent that will continue the work."

Summarize the conversation transcript below so the agent can continue seamlessly without it. Include:
- The user's goal(s) and any constraints or preferences they stated
- Key decisions made and why
- Files created, read or modified (with paths) and commands that mattered
- Important results, errors and how they were resolved
- The current state: what is done, what is in progress, what remains
Be specific (names, paths, numbers). Write compact bullet points, no preamble.
```

This is a summary *for an agent that will keep working*, not for a human reader, and that changes
what matters. Compare two summaries of the same hour:

> **Vague:** The user wanted to fix some failing tests. We looked at several files and made changes.
> Most tests pass now.

> **Specific:** Goal: make `tests/test_auth.py` pass without changing the public API.
> Fixed: `auth/tokens.py:88` compared expiry in local time; now UTC (`datetime.now(timezone.utc)`).
> Still failing: `test_refresh_rotates` (expects a new refresh token; `rotate()` returns the old one).
> Run tests with `uv run pytest tests/test_auth.py -q`. Don't edit fixtures (user's request).

After the vague one, the agent re-reads files, re-runs tests and may redo the fix it already made.
After the specific one, it continues with `rotate()`. "Be specific (names, paths, numbers)" is the
most important line in the prompt.

### Rendering the transcript

```python
def render_transcript(messages, max_tool_chars=1500):
    for m in messages:
        if m["role"] == "tool":
            lines.append(f"[tool result] {content[:1500]} …[truncated]")
        else:
            lines.append(f"[{role}] {content}")
            for tc in m.get("tool_calls") or []:
                lines.append(f"[{role} called {tc['function']['name']}] {tc['function']['arguments'][:500]}")
```

The middle is flattened into plain text rather than sent as structured messages. That avoids all
tool-pair validation issues in the summary call, and lets the code truncate each tool result to
1,500 characters: a 30k-character file listing doesn't need to be summarised in full, only the
fact that it was read and what mattered in it. Without this cap, the summary request could itself
exceed the context window, the problem it exists to solve.

## 5. Compress the copy, not the record

`compress` returns a new list that replaces `agent.messages`. The session database (lesson 8)
still has every original message: `_append` wrote them as they happened, and compression doesn't
delete anything. So:

- `session_search` can still find details that were summarised away.
- Resuming a session loads the full history (and may compress it again if it's too big).
- You can always inspect exactly what happened, which matters for debugging and evals.

## 6. What compression costs

Compression isn't free, which is why it happens rarely and in big steps:

1. **An extra model call** over a large transcript (the summary).
2. **A prompt cache miss.** Everything after the system prompt changes, so the next request pays
   full price for the whole (smaller) context. Then the new prefix is cached again.
3. **Lost detail.** However good the summary, some fact will be gone; the agent may need to
   re-read a file.

Trimming "a little every turn" would pay costs 1 and 2 on every turn. Compressing a lot, rarely,
amortises them. The `🗜 Compressed context: 84 -> 14 messages` notice makes each event visible.

## 7. Alternatives

| Strategy | How | Trade-off |
|---|---|---|
| **truncate oldest** | drop the earliest messages | cheapest; loses the original task first, which is the worst thing to lose |
| **elide tool output** | replace old tool results with `[output elided]` | cheap, no model call, keeps the structure; often enough on its own, since tool output is most of the bulk |
| **summarise the middle** (this lesson) | LLM summary of old turns | keeps meaning; costs a call; lossy |
| **retrieve on demand** | store old turns, search them when needed (lesson 8) | nothing lost; the agent must know to look |
| **subagents** (lesson 11) | keep bulky exploration out of the main context in the first place | prevention instead of cure |

Real harnesses combine these: elide first, summarise if that's not enough, keep everything
searchable, and delegate bulky work. Hermes makes the strategy pluggable (`ContextEngine`) so it can
be swapped and compared.

## Key takeaways

- Check the size before every model call; use the provider's count when you have it and a cheap
  estimate otherwise. Compress at ~80% of a working budget.
- Keep the system prompt, the original request (verbatim) and the recent turns; summarise the
  middle.
- Cut only at boundaries that can't split a tool call from its result.
- Summaries for agents must be specific: paths, commands, errors, current state.
- Compression rewrites the copy sent to the model; the database keeps everything.
- Each compression costs a model call and a cache miss, so do it rarely and in big steps.

## Exercises

1. Set `HERMES_CONTEXT_LIMIT=4000` and have a long conversation. Watch for the 🗜 notice, then ask
   about something from the start. What survived?
2. Before summarising, replace old tool *outputs* with `[output elided]` and only summarise if
   that isn't enough. Measure how often elision alone suffices.
3. Hermes makes the compressor pluggable (`ContextEngine`). Define a small interface and add a
   "drop oldest turns" engine to compare against.
4. Make `split_point` also accept the position right after a fully answered tool batch, so a
   single long turn can be compressed. Write a test with one user message and 30 tool rounds.
5. Print the summary each time compression runs. Is it specific enough to continue from? Improve
   the prompt and compare.

Next: [Lesson 11: Subagents](11-subagents.md)

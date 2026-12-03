# Lesson 5: AIAgent and the CLI

**Code:** [`agent.py`](../hermes_lite/agent.py) · [`llm.py`](../hermes_lite/llm.py) · [`prompt_builder.py`](../hermes_lite/prompt_builder.py) · [`cli.py`](../hermes_lite/cli.py) · **Tests:** `tests/test_agent.py` · **Run:** `uv run hermes-lite`

Lesson 3's loop was a script. Now it becomes a reusable class, `AIAgent`, and the same class
drives everything: the interactive CLI, one-shot mode, the tests, the background reviewer
(lesson 9), subagents (lesson 11) and the HTTP server (lesson 24). This lesson covers how it's
structured so that one class can serve all of those, and three hard problems it solves: streamed
tool calls, interrupted turns and a cache-friendly system prompt.

## What you'll learn

- The structure of `run_conversation` and every step that was added to lesson 3's loop.
- Why the agent talks to the outside world through callbacks, not `print`.
- How streamed tool calls are reassembled from fragments.
- What happens when the loop runs out of iterations or budget.
- How a Ctrl+C mid-turn can corrupt a conversation, and how `repair_history` fixes it.
- How the layered system prompt is built and why it's frozen for the whole session.

## 1. The shape of `AIAgent`

```python
agent = AIAgent(
    cfg,                         # provider, model, limits (lesson 0)
    toolsets=["file", "terminal", "memory", ...],   # which tools it gets (lesson 4)
    memory=MemoryStore(...), skills=SkillStore(...), sessions=SessionDB(...),
    callbacks=AgentCallbacks(on_text=..., on_tool_start=..., approve=...),
    cwd=Path("."),
)
answer = agent.run_conversation("Fix the failing test in utils.py")
```

The constructor does the setup once per session:

1. Builds the resilient LLM client (retries and fallbacks, lesson 15).
2. Resolves the toolsets into `tool_defs` (the schemas the model sees) and `allowed_tools` (the
   names `dispatch` will accept). It even drops the `knowledge` toolset when the knowledge base is
   empty: advertising a tool that can only return "nothing found" wastes calls and tokens.
3. Creates a session row in the database (lesson 8).
4. Builds the `ToolContext` (lesson 4), wiring in the approval callback and `spawn_child` for
   subagents.
5. Builds the system prompt **once** and starts `messages` with it.

Everything stateful lives on the instance: `messages`, `session_id`, `turns`, token counts. One
agent object is one conversation.

## 2. `run_conversation`, step by step

```python
def _run_turn(self, user_message):
    self._append({"role": "user", "content": user_message})
    for _ in range(self.cfg.max_iterations):
        if self.compressor.should_compress(self.messages, self.last_prompt_tokens):
            self.messages = self.compressor.compress(self.messages)        # lesson 10

        completion = self._call_model()                                    # streaming or not
        self.last_prompt_tokens = completion.prompt_tokens
        self.tokens_this_turn += prompt_tokens + completion_tokens
        self._append(completion.to_message())

        if not completion.tool_calls:
            return completion.content                                      # the answer

        self._run_tools(completion.tool_calls)                             # lesson 4 + 22

        if over := self.budget.exceeded(tokens, tool_calls, elapsed):      # lesson 42
            return self._wrap_up(f"You have used up this turn's {over}.")
    else:
        return self._wrap_up("You have reached the tool-call limit for this turn.")
```

After the turn, `run_conversation` wraps it in a tracing span (lesson 16) and calls
`_after_turn`, which may start the background review (lesson 9).

Compare with lesson 3. The skeleton is identical (call, append, stop if no tools, run tools,
repeat), and every addition is something a real agent needs:

| Addition | Problem it solves |
|---|---|
| `_append` persists every message | a crash or Ctrl+C loses nothing; sessions can be resumed (lesson 8) |
| compression check before each call | long tasks don't overflow the context window (lesson 10) |
| token accounting | knows when to compress; enforces cost budgets |
| `_wrap_up` instead of silent stop | the user gets a progress report, not a dead end |
| `RunBudget` | caps tokens, tool calls and seconds per turn (lesson 42) |
| policy check, redaction, spotlighting in `_execute_tool` | permissions and prompt-injection defence (lesson 22) |
| parallel execution of read-only tools | faster multi-file reads (lesson 42) |

### `_append` writes to the database too

```python
def _append(self, message):
    self.messages.append(message)
    if self.sessions and self.session_id:
        self.sessions.append_message(self.session_id, message)
```

Every message is persisted *as it happens*, not at the end of the turn. If the process dies in
the middle of a 20-tool task, the database still has the first 15 results. Write-ahead
persistence like this is what makes `hermes-lite -c` (continue the last session) reliable.

### Running out isn't a crash

When the loop hits `max_iterations` (the `for ... else` branch) or the budget, `_wrap_up` appends
a user message like *"[You have reached the tool-call limit for this turn. Stop using tools.
Summarize what you did, what works, and what remains.]"* and makes one last call **without
tools**. With no tools available the model can only answer in text, so the user gets "I fixed
the import error and two of three tests pass; the third fails because..." instead of an agent
that simply stops mid-thought. `stop_reason` records why, for the CLI and for evals.

### Tool execution order

```python
parallel = len(calls) > 1 and all(name in PARALLEL_SAFE_TOOLS for _, name, _ in calls)
```

If the model asks for several tools in one reply and *all* of them only read (`read_file`,
`search_files`, `skill_view`, ...), they run in a thread pool. If any of them writes (`patch`,
`terminal`, `memory`), they all run sequentially in the order requested, because "write the file,
then run the tests" depends on order. Either way, results are appended in the original order, so
each `tool` message lines up with its call.

## 3. Callbacks, not prints

```python
@dataclass
class AgentCallbacks:
    on_text: Callable[[str], None]               # streamed answer text
    on_reasoning: Callable[[str], None]          # streamed "thinking", if exposed
    on_tool_start: Callable[[str, str], None]    # (name, JSON args)
    on_tool_end: Callable[[str, str, str], None] # (name, args, result)
    on_notice: Callable[[str], None]             # "compressed context", "memory saved", ...
    approve: Callable[[str, str], bool]          # dangerous-command prompt; default: deny
```

`AIAgent` never prints and never reads from the keyboard. Each environment supplies its own
callbacks:

- **The CLI** prints coloured text, tool icons and one-line result previews, and asks y/n for
  approvals.
- **The tests** append everything to lists and assert on them.
- **Subagents and the background reviewer** use no-op callbacks: nobody is watching them.
- **The HTTP server** (lesson 24) turns them into server-sent events for a browser.

This is the separation that lets one class serve every interface. If `print` were inside the
loop, the server would write to its own stdout and the tests would be full of noise.

## 4. Streaming tool calls (`llm.py`)

Streaming text is easy (lesson 2). Streamed **tool calls** arrive in fragments spread over many
chunks. A typical sequence for one call looks like:

```
chunk 1: tool_calls=[{index: 0, id: "call_a1", function: {name: "read_file", arguments: ""}}]
chunk 2: tool_calls=[{index: 0, function: {arguments: "{\"pa"}}]
chunk 3: tool_calls=[{index: 0, function: {arguments: "th\": \"pyproj"}}]
chunk 4: tool_calls=[{index: 0, function: {arguments: "ect.toml\"}"}}]
chunk 5: finish_reason="tool_calls"
```

The id and name come first; the arguments trickle in a few characters at a time. With parallel
calls, fragments for `index: 0` and `index: 1` can interleave. So `llm.complete` keeps one slot
per index and concatenates:

```python
partial_calls: dict[int, dict] = {}
for chunk in chunks:
    ...
    for tc in delta.tool_calls or []:
        slot = partial_calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
        if tc.id:
            slot["id"] = tc.id
        if tc.function and tc.function.name:
            slot["name"] += tc.function.name
        if tc.function and tc.function.arguments:
            slot["arguments"] += tc.function.arguments
```

After the stream ends, the slots become complete tool calls, sorted by index, with a generated
`call_<random>` id for servers that omit one (some local servers do, and an empty id breaks the
`tool_call_id` link from lesson 3). The arguments are only valid JSON once *all* fragments have
arrived, which is why nothing tries to parse them mid-stream.

`complete()` hides all of this. Streaming or not, it returns one `Completion`:

```python
@dataclass
class Completion:
    content: str
    tool_calls: list[dict]
    reasoning: str            # "thinking" text from gpt-oss, qwen3, deepseek...
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
```

Two more provider quirks it handles:

- **Reasoning text** arrives in a non-standard field (`reasoning` or `reasoning_content`
  depending on the server). `_extra()` reads whichever exists and sends it to `on_reasoning`, so
  the CLI can show the model "thinking" in dim text.
- **Usage in streaming mode** requires `stream_options={"include_usage": True}`, which some
  servers reject with a 400. The first rejection is remembered per base URL and the option is
  never sent there again.

## 5. Interrupts and `repair_history()`

Picture this: the model replies with two tool calls, the first one starts running a slow test
suite, and you press Ctrl+C. The history now ends with:

```
assistant: tool_calls=[call_1 (terminal), call_2 (read_file)]
           ← no tool results
```

The next request is invalid: every tool call must be answered before the conversation continues
(lesson 3), and the provider rejects it with a 400. Without a fix, the session is bricked:
every future message fails. `repair_history()` walks the messages and inserts a result for every
unanswered call:

```python
answered = {m.get("tool_call_id") for m in self.messages if m["role"] == "tool"}
for i, m in enumerate(list(self.messages)):
    for tc in m.get("tool_calls") or []:
        if tc["id"] not in answered:
            self.messages.insert(i + 1, {"role": "tool", "tool_call_id": tc["id"],
                "content": '{"error": "Interrupted by the user before this tool ran."}'})
```

The model then sees honestly what happened, and can say "the test run was interrupted; want me to
run it again?" The same repair runs when resuming a stored session, since a crash can leave the
same shape in the database.

## 6. The frozen, layered system prompt (`prompt_builder.py`)

The system prompt is assembled from layers, in this order:

| Layer | Source | Lesson |
|---|---|---|
| 1. Identity | `SOUL.md` in the agent's home (created with a default; edit it to change personality) | 5 |
| 2. Tool guidance | "Read a file before you patch it. Run the tests after changing code..." | 5 |
| 3. Security guidance | how to treat untrusted tool output | 22 |
| 4. Memory | guidance + frozen snapshot of `MEMORY.md` and `USER.md` | 6 |
| 5. Skills index | guidance + one line per skill | 7 |
| 6. Session / knowledge guidance | only if those tools are enabled | 8, 17 |
| 7. Project context | `AGENTS.md` / `HERMES.md` from the working directory, capped at 20k chars | 5 |
| 8. Environment | working directory, OS, session start time | 5 |

Each layer is only included when it applies: no memory guidance for an agent without the
`memory` tool, which keeps restricted agents from being told about abilities they don't have.

The general-to-specific order is deliberate: stable content (identity, guidance) comes first and
project- and time-specific content last. If two agents share the first layers, they can share
cached prefixes too.

### Why frozen?

The prompt is built **once per session**, in the constructor, and never changes. Providers cache
the longest unchanged *prefix* of a request (lesson 2). The system prompt is the start of every
request, so:

- If it's identical on every turn, everything up to the newest messages is a cache hit:
  lower latency and, on paid APIs, the cached part costs a fraction of normal input.
- If it changes every turn (a clock with seconds, a "memories saved so far" list that grows), the
  cache misses from the first token and **every** request pays full price for the whole history.

Note the environment layer records the session *start* time to the minute, then never updates.
Hermes treats "don't mutate the prefix" as a hard rule, and it drives later designs: new memories
are written to disk but only appear in the *next* session's prompt (lesson 6), new skills likewise
(lesson 7), and the background reviewer forks with an identical prefix (lesson 9). The cost of the
rule is staleness: within a session the agent doesn't see its own new memories in the prompt
(it does see the tool call that saved them in the history, which is usually enough).

## 7. The CLI

```bash
uv run hermes-lite                 # interactive chat
uv run hermes-lite -q "task"       # one-shot: run one task and exit
uv run hermes-lite -c              # continue the most recent session
uv run hermes-lite -r <session-id> # resume a specific session
uv run hermes-lite --toolsets file # a restricted agent
```

Inside the chat: `/help`, `/new` (fresh session, re-reads memory and skills), `/memory`,
`/skills`, `/sessions`, `/resume <id>`, `/tools`, `/trace` (lesson 16), `/quit`, and every
installed skill as `/<skill-name> task` (lesson 7).

The CLI is deliberately thin: it parses arguments, builds the stores and an `AIAgent`, implements
the callbacks as terminal output (`Display`), and loops over `input()`. All behaviour lives in
`AIAgent`, which is what keeps the CLI, server and tests consistent.

## Key takeaways

- `AIAgent.run_conversation` is lesson 3's loop plus persistence, compression, budgets, policy and
  a graceful wrap-up.
- Callbacks separate the agent from its interface, so one class serves the CLI, tests, server and
  subagents.
- Streamed tool calls must be reassembled per `index`; parse arguments only after the stream ends.
- An unanswered tool call bricks a conversation; `repair_history` answers it honestly.
- Build the system prompt once, from stable to specific layers, and never mutate it mid-session:
  that's what keeps the prompt cache warm.

## Exercises

1. Add a `/cost` command: sum `prompt_tokens` and `completion_tokens` across the session (hint:
   they're returned on every `Completion`; store a running total on the agent).
2. Run `hermes-lite --toolsets file` and print `agent.system_prompt`. Check the memory and skills
   sections are gone.
3. Write a `SOUL.md` that makes the agent a terse senior engineer. Does its tool use change, or
   only its tone?
4. Set `HERMES_MAX_ITERATIONS=2` and give it a multi-step task. Read the wrap-up message.
5. Write a test with the fake LLM that scripts a reply with two tool calls, then simulates an
   interrupt by appending only the assistant message, and checks `repair_history()` makes the
   next request succeed.
6. Put the current time with seconds into the system prompt on every turn, run a 5-turn session
   against a provider that reports cached tokens, and compare the cached-token counts with and
   without the change.

Next: [Lesson 6: Persistent memory](06-memory.md)

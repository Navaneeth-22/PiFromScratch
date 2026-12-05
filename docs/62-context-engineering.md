# Lesson 62: Context engineering

**Code:** [`context_engineering.py`](../hermes_lite/context_engineering.py) · [`scaling/inference_opt.py`](../hermes_lite/scaling/inference_opt.py) (prefix caching) · **Tests:** `tests/test_frontier.py` (context and prefix-cache tests)

Part 12 covers what changed in agent engineering in 2025-26 and what frontier labs and agent startups now
expect you to know. It starts with the skill that replaced "prompt engineering" as the core craft:
**context engineering**. Andrej Karpathy's phrase for it is "the delicate art and science of filling the
context window with just the right information for the next step".

Prompt engineering asks how to phrase an instruction. Context engineering asks a bigger question: of
everything the agent *could* see right now (system prompt, tool schemas, memory, retrieved documents,
conversation history, tool output, notes, the user's files), which tokens earn their place, in what order,
and at what size? In a coding agent's 40th step, the system prompt is maybe 3% of the context. The other
97% was put there by the harness: you, the engineer.

Bigger windows made this matter more. A 1M-token window doesn't mean 1M useful tokens. Cost and latency
grow with every token on every step, the prompt cache only helps a prefix that stays the same, and accuracy
drops as the relevant facts get buried. A 2025 Chroma study called this **context rot**: across many models,
performance on the same task fell as irrelevant text was added around it, well before the window was full.

## What you'll learn

- The parts of an agent's context, what each costs, and the four operations on context: write, select,
  compress, isolate.
- Budgeted assembly: filling a token budget by priority without starving what matters.
- Ordering for the prompt cache, and a lint that finds cache-breaking changes.
- Offloading big tool results: handles and previews instead of 40 KB blobs.
- Tool selection when there are hundreds of tools.
- Notes, todo lists and memory as context the agent writes for itself.
- How to measure whether a context change helped.

## 1. What's in the window, and what it costs

A typical coding-agent request at step 40 of a task, measured roughly:

| Part | Typical size | Changes | Who decides |
|---|---|---|---|
| system prompt (identity, rules) | 1-3k tokens | never in a session | you |
| tool schemas | 2-50k tokens | when tools are added | you, the user (MCP servers) |
| memory, project file (AGENTS.md) | 0.5-5k tokens | rarely | the agent, the user |
| retrieved documents | 0-20k tokens | every step | the retriever |
| conversation and tool calls | grows to 100k+ | every step (appended) | the loop |
| tool results | most of the above | every step | tools |

Three facts follow, and they drive everything in this lesson:

1. **Tool output dominates.** In a coding session most tokens are file contents, test output and command
   output. That's where savings are.
2. **Every token is paid again on every step.** A 30k-token file read at step 5 of a 50-step task is
   re-sent 45 times. With caching it's cheaper, but it still takes up context and the model's attention.
3. **The stable part must come first.** Providers cache by prefix (lesson 13, lesson 26). Anything that
   changes early in the prompt makes everything after it a cache miss.

### The four operations

A useful way to sort the techniques (LangChain's framing, now common):

| Operation | Meaning | In this course |
|---|---|---|
| **write** | save information outside the window for later | memory (6), skills (7), notes (§6), offloading (§4) |
| **select** | pull the relevant part back in | RAG (17-19), session search (8), tool selection (§5) |
| **compress** | keep the meaning, drop the tokens | summaries (10), tool-result clearing (10), shrinking (§2) |
| **isolate** | keep work out of the main context | subagents (11), sandboxed tool processes |

## 2. Budgeted assembly

When you build a request from parts, you need a policy for when they don't all fit. "Truncate whatever is
last" is the default most code ends up with, and it's usually wrong: it drops what was added most recently,
which is usually what matters.

`assemble` takes sections with a priority and a size policy:

```python
@dataclass
class Section:
    name: str
    text: str
    priority: int          # 0 = required; lower = more important
    stable: bool = False   # unchanged between requests (goes first, for the cache)
    min_tokens: int = 0    # can shrink to this; 0 = all-or-nothing
    shrink: Callable | None = None
```

and fills the budget in two passes:

```python
for s in sorted(sections, key=lambda s: s.priority):
    if tokens(s.text) <= remaining:      include whole
    elif s.priority == 0:                raise: a required section doesn't fit
    elif s.min_tokens <= remaining:      RESERVE its minimum; expand it later
    else:                                drop it
for s in reserved:                       give it its minimum plus whatever is left
```

The reservation matters. Without it, a shrinkable section that doesn't fit at its turn either gets
everything that's left (starving the less important but small sections after it) or nothing (because a
less important section took the space first). The test builds exactly that case: system (required), history
(priority 1, 3,000 tokens, can shrink to 200), memory (priority 1, 100 tokens), retrieved docs (priority 2,
2,000 tokens) in a 1,500-token budget. The result keeps system and memory whole, shrinks history to fit, and
drops the retrieved documents.

The default shrink keeps the **head and tail** of a text, because that's where commands print what they did
and how it ended. For conversation history the right shrink is lesson 10's summary; for a document it might
be the chunks most similar to the query. The policy is a function, so each section can have its own.

### Order for the cache

The output order isn't the priority order:

```python
ordered.sort(key=lambda s: (not s.stable, s.priority))   # stable sections first
```

Stable sections (system prompt, tool schemas, memory snapshot) go first so they form a prefix that stays
identical from one request to the next and gets cached. Volatile ones (retrieved documents, the latest tool
output) go last. Hermes Lite does this throughout: lesson 6 snapshots memory into the system prompt at
session start and doesn't rebuild it when memory changes mid-session, for exactly this reason.

There's a tension with "lost in the middle" (lesson 2): models attend best to the start and end of the
context. Put the *instructions that matter most* in the stable prefix, and the *task-specific material* near
the end, right before the question. Both rules agree on that layout.

## 3. A lint for cache-breaking changes

Prompt caching is the largest cost lever for agents (cached input is typically billed at 10-50% of the normal
price, and it's faster to process), and it breaks silently.
Nothing errors; the bill just goes up. `cache_divergence` compares two consecutive requests:

```python
d = cache_divergence(prev_messages, new_messages, prev_tools, new_tools)
d.first_changed_message   # None = append-only (healthy); 0 = the system prompt changed; -1 = tools changed
d.reusable                # fraction of the new request that a cache filled by the old one could serve
```

In a healthy loop every request only *appends*, so `first_changed_message` is `None` and almost everything
is reusable. The classic bugs it catches:

| Bug | What `cache_divergence` reports |
|---|---|
| "Current time: 10:02" in the system prompt | message 0 changed: everything is re-processed |
| tools re-ordered (a dict iterated in a different order) or an MCP server reconnecting with a new list | tools changed: the whole prompt misses |
| memory written mid-session and the system prompt rebuilt | message 0 changed |
| compression ran (lesson 10) | first changed message ≈ 1: expected, and why compression should be rare |
| a message edited in place (a trimmed tool result) | that index: the cost of tool-result clearing |

The server-side view is in `scaling/inference_opt.py`. `PrefixCache` is a block-level prefix cache like
vLLM's: each 16-token block is identified by a hash of the previous block's hash plus its own tokens, so two
prompts share block ids exactly as far as they share a prefix. Simulated agent traffic (20 sessions, 15
steps each, a shared 3,000-token system prompt, about 400 new tokens per step):

<!-- result: lesson41 | simulated -->
> **Simulated.** Generated agent traffic with random token ids (`agent_traffic()`), not a real server's logs.

```
cache big enough:            93.2% of prompt tokens served from cache
cache holding 5,000 blocks:  70.2%   (eviction under memory pressure)
"current time" in the prompt: 0.0%   (every prompt differs at token 0)
```
<!-- /result -->

One timestamp line in the wrong place wipes out the cache, on the provider's side or on your own servers.
Put dynamic facts like the date in the *latest user message*, or at the end of the context.

## 4. Offloading: handles instead of blobs

A test run that prints 1,000 lines of `PASSED` and one `FAILED` line is 40 KB, about 10,000 tokens, and the
model needs one line of it. Lesson 4 truncates the middle of long output; lesson 10 clears old results.
Offloading is the third option: **don't put the bulk in the context at all.**

```python
o = Offloader(threshold_tokens=1500)
stub = o.offload("terminal", output)
# [Output stored as 'terminal-3f9a1c2e': 40,426 chars, 1,001 lines. Preview below.
#  Call read_output(handle, start_line, end_line) or grep_output(handle, pattern) for more.]
# PASSED tests/test_mod0.py::test_case_0 ... (first 600 chars)
# …
# FAILED tests/test_auth.py::test_refresh - AssertionError: expected new token   (last 300 chars)
```

That's 269 tokens instead of 10,107, and nothing is lost: `grep_output(handle, "FAILED")` returns the
line, and `read_output(handle, 950, 1001)` reads a slice. The model pays for the parts it asks for.

This is the "file system as context" pattern that coding agents converged on: write bulky things to files
or a store, keep paths and short previews in the conversation, and let the agent read slices back with tools
it already has (`read_file` with offsets, `search_files`). Its costs are real. The agent needs an extra call
when it does need the content, and a weaker model may not think to look. Measure with your evals: offloading
should cut tokens without lowering the pass rate.

## 5. Tool selection

Lesson 23 §7 did the arithmetic: six MCP servers with 50 tools each is about 52,000 tokens of schemas on
every request. Hermes Lite's 13 built-in tools are 2,270 tokens. Two problems grow with the tool count: cost,
and selection accuracy, because models choose worse among hundreds of similar tools.

`select_tools` retrieves the tools relevant to the current request and always keeps a core set:

```python
picked = select_tools("run the failing tests and fix the bug", schemas, k=4, always=("read_file", "terminal"))
# -> delegate_task, patch, read_file, session_search, terminal   (870 tokens instead of 2,270)
```

The results are worth reading closely, because they show the method's limits:

```
"what did we decide last week about the db schema" -> knowledge_search, memory, patch, read_file, session_search, terminal
"remember that I prefer tabs"                      -> delegate_task, read_file, session_search, skill_view, terminal, write_file
```

The second query didn't select `memory`. BM25 matches words, and the user said "remember" while the tool
description doesn't use that word. Two fixes, both standard: write tool descriptions in the words users use
(add "remember", "preference", "save for later" to the memory tool's description), or retrieve with
embeddings, which match meaning. For this reason production systems often use the model itself: give it one
`search_tools(query)` tool and load full schemas for what it finds (lesson 23's "tool search").

Two engineering rules for any selection scheme:

- **Keep the order stable.** `select_tools` returns tools in registry order, not relevance order. The same
  selection then produces the same prefix and caches; relevance order would reshuffle on every request.
- **Select per task, not per step.** Changing the tool list between steps breaks the cache every step
  (`cache_divergence` reports `tools changed`). Choose the toolset when the task starts and keep it.

## 6. Context the agent writes for itself

Some of the best context isn't retrieved or summarised. The agent writes it on purpose:

- **Todo lists.** Coding agents keep an explicit plan ("1. reproduce the bug, 2. write a failing test,
  3. fix, 4. run the full suite") and update it as they go. The list is re-read on every step, so the
  agent doesn't lose the plot 60 tool calls in, and it survives compression because it's short and current.
- **Notes files.** For long tasks, a `NOTES.md` in the workspace: decisions made, dead ends, open
  questions. It sits outside the context until read, so it costs nothing until needed. Labs describing
  hours-long agent runs (long coding tasks, agents playing video games for days) describe this pattern:
  progress kept in files the agent re-reads, not in an ever-growing conversation.
- **Memory and skills** (lessons 6-7) are the cross-session version: what's worth knowing next week.

The design question for each one is the same as for memory: what's worth writing, when to read it back, and
how to keep it short. A notes file that grows without limit becomes the next context problem.

## 7. Isolation: the cheapest tokens are the ones never added

Lesson 11's subagents are a context technique as much as a parallelism one. A subagent that reads 40 files
to answer "where is the auth token refreshed?" returns a 200-token answer. The parent's context grows by
200 tokens instead of 40 files. The cost is the subagent's own tokens and the risk that its summary leaves
something out. Multi-agent research systems (lesson 47) use this deliberately: each worker explores in its
own window, and the lead agent only sees condensed findings.

## 8. Measuring a context change

Context changes are model changes in disguise: they change what the model sees, so they need evals (lesson
20), not intuition. What to measure:

| Metric | Why |
|---|---|
| task pass rate (pass^k) | the only thing users care about |
| input tokens per task, and cached fraction | the cost of the change |
| tool calls per task | offloading and selection can add calls |
| latency per step | time to first token grows with uncached input |

And three ablations worth running on any agent: remove the memory block, remove half the tools, and replace
old tool results with stubs. The size of each drop tells you what that part of the context is actually worth.
Often one of them costs nothing, and that's free money.

## Common mistakes

- **Dynamic data at the top of the prompt** (timestamps, user names, request ids). It silently kills the
  prompt cache.
- **Rebuilding the system prompt mid-session** when memory or settings change.
- **Re-ordering tools** between requests: iterating a set or a dict that isn't ordered the same way.
- **Truncating whatever comes last**, which is usually the newest and most relevant content.
- **Keeping every tool result verbatim forever.** After the model has acted on it, most of it is dead weight.
- **Assuming a bigger window solves it.** It moves the limit; it doesn't fix rot, cost or latency.
- **Changing context without evals.** "The prompt is shorter now" isn't a result; the pass rate is.

## Key takeaways

- Context engineering decides which tokens the model sees on each step; in agents the harness puts in
  far more of them than the prompt author does.
- Four operations: write (memory, notes, offloading), select (RAG, tool selection), compress (summaries,
  clearing), isolate (subagents).
- Assemble by priority with reservations for shrinkable sections; emit stable sections first.
- The prompt cache is the biggest cost lever; one changing line early in the prompt disables it. Lint for it.
- Offload bulky output behind handles; the model reads the slices it needs.
- With many tools, retrieve a stable per-task subset, and write tool descriptions in users' words.
- Measure every context change with evals and token counts.

## Interview questions

1. **What's the difference between prompt engineering and context engineering?** Prompt engineering is
   wording the instructions. Context engineering is deciding everything the model sees on each call (tools,
   memory, retrieved data, history, tool output), how big each part is and in what order. In agents most of
   the context is generated by the loop, so the engineering is in the harness, not the prompt.
2. **Your agent's cost per task doubled after a release, with no model change. Where do you look?** The
   cached-token fraction first. Diff consecutive requests to find where the prefix diverges: a timestamp or
   user-specific field added to the system prompt, re-ordered or changed tool schemas, memory rebuilt
   mid-session, or compression running more often. Then input tokens per step: a tool that started
   returning bigger output.
3. **A user connects 300 MCP tools. What breaks and what do you do?** Tens of thousands of schema tokens per
   request, worse tool selection, and a cache that misses whenever the list changes. Load toolsets per task,
   retrieve tools by relevance with a stable order and a core set, or give the model a tool-search tool and
   load schemas lazily. Measure selection accuracy on an eval set.
4. **How do you handle a tool that returns 50,000 lines?** Don't put it in the context. Store it, return a
   handle with size information and a head-and-tail preview, and give the agent tools to read slices or grep.
   Truncate the middle as a fallback. Check with evals that the agent still finds what it needs.
5. **Long context window vs RAG?** Long context is simpler and can reason across a whole document; RAG is
   cheaper per request, scales past any window, and keeps irrelevant text out (less rot). Production systems
   often combine them: retrieve generously, then use a long window for the retrieved set. Decide with an eval
   that measures accuracy and cost on your own questions.
6. **How would you keep an agent on track during a 3-hour task?** A short, explicit plan the agent updates
   and that survives compression; notes in files for decisions and dead ends; summaries that keep the
   original request word for word (lesson 10); subagents for exploration; and periodic checks against the
   goal.

## Exercises

1. Add "remember", "preference" and "save for later" to the memory tool's description and re-run the
   `select_tools` example. Then build 30 labelled (query, correct tool) pairs and measure selection accuracy
   for k = 3, 5 and 8.
2. Wire `Offloader` into `_run_tools` for terminal output over 1,500 tokens and add `read_output` and
   `grep_output` tools. Run the eval suite before and after: tokens per task, tool calls, pass rate.
3. Log `cache_divergence` between consecutive requests in `AIAgent` and print a warning when
   `first_changed_message` isn't `None` and compression didn't just run. Then deliberately add the date to
   the system prompt and watch it fire.
4. Write a section policy for retrieved documents that shrinks by dropping the least relevant chunks rather
   than cutting text, and test it with `assemble`.
5. Run the three ablations from §8 (no memory, half the tools, stubbed old tool results) on 10 eval tasks
   with 3 trials each. Which part of the context was worth least?

Next: [Lesson 63: Reasoning models in production](63-reasoning-models.md)

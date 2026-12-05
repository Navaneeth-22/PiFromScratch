# Lesson 12: Part 1 recap, and what comes next

You've built the core of a self-improving agent: a tool loop (lessons 3-5), tools and a registry
(4), persistent memory (6), self-written skills (7), searchable history (8), a learning loop (9),
compression (10) and subagents (11). That's the foundation of Hermes Agent, and of most agents.

This lesson puts the pieces together. It follows one real request through every component,
summarises the design decisions and the principle behind each, lists what Part 1 deliberately
left out, and maps the rest of the course. Finish with the self-check; if you can answer it
without notes, you understand agent harnesses better than most people who use them.

## 1. The architecture on one page

```
                          ┌──────────────── HERMES_HOME (~/.hermes-lite) ────────────────┐
                          │ SOUL.md   memories/MEMORY.md USER.md   skills/*/SKILL.md      │
                          │ state.db (sessions, messages, FTS5 index)                     │
                          └──────▲──────────────▲────────────────▲──────────────▲─────────┘
                                 │ read once    │ memory tool    │ skill tools  │ every message
 CLI / tests / server            │              │                │              │
   │ callbacks          ┌────────┴──────────────┴────────────────┴──────────────┴──────┐
   └──────────────────► │ AIAgent                                                     │
                        │  system prompt (frozen)   messages (append-only)            │
                        │  loop: compress? → model → tools → repeat → wrap up          │
                        └───┬────────────────────────┬──────────────────────┬──────────┘
                            │ llm.complete           │ registry.dispatch    │ after turn
                            ▼                        ▼                      ▼
                    provider (HTTP,          tools: file, terminal,   review fork (thread)
                    OpenAI-compatible)       memory, skills, search,  delegate_task → child AIAgents
                                             delegate ...
```

## 2. One request, end to end

You run `hermes-lite` in a project and type: *"The tests in test_dates.py fail since yesterday.
Fix them. Use pytest -q, I hate verbose output."* Here's everything that happens:

1. **Startup** (lessons 0, 5). `load_config` resolves provider, key and model. The CLI builds the
   memory, skill and session stores and an `AIAgent`. The constructor creates a session row and
   builds the system prompt once: `SOUL.md`, tool guidance, the memory snapshot ("User prefers
   concise answers"), the skills index (`- python-project-setup: ...`), the project's `AGENTS.md`,
   environment. Frozen for the session.
2. **The user message is appended** and written to `state.db` immediately (lessons 5, 8).
3. **Compression check** (10): the context is small, so nothing happens.
4. **Model call 1** (1, 2, 5): system prompt + tool schemas (sorted, lesson 4) + one user message.
   The reply streams back as fragments; `llm.complete` reassembles a tool call:
   `terminal({"command": "pytest -q tests/test_dates.py"})`.
5. **Tool execution** (4, 22): the policy check passes, `dispatch` validates the arguments, the
   command runs with `stdin` closed and a timeout, and the output is middle-truncated. The result,
   `{"exit_code": 1, "output": "...AssertionError: expected 2026-01-01..."}`, is appended with
   its `tool_call_id`.
6. **Model calls 2-6**: `read_file` on the test and on `dates.py` (both read-only, so they run in
   parallel, lesson 5), a `patch` with an exact unique match, then `pytest -q` again: exit code 0.
   Each call re-sends the growing history; after the first call, the stable prefix is served from
   the provider's prompt cache (2).
7. **Final answer**: a reply with no tool calls ends the loop. The CLI shows it via `on_text`.
8. **After the turn** (9): six tool calls ≥ 5, so `should_review` starts the background fork with
   the parent's exact prefix (cheap, cached) and a runtime allow-list. It saves
   `memory(target="user", content="Prefers pytest -q (dislikes verbose output)")` and, judging the
   fix too specific to reuse, no skill. A `💾 User profile updated` notice appears.
9. **Next week**, a new session's system prompt includes that preference (6), and when you ask
   "what was that date bug?", `session_search` finds this conversation by its words (8).

Every lesson in Part 1 played a part in one ordinary request.

## 3. The design decisions, and the principle behind each

| Decision | Lesson | Principle |
|---|---|---|
| one OpenAI-compatible client for every provider | 0 | depend on an interface, configure the implementation |
| tests against a scripted fake server | 0 | test the harness deterministically; evaluate the model statistically |
| the message list is the agent's working memory | 2 | the model knows only its training and its context |
| tool errors become results | 3, 4 | the model can fix what it can read |
| self-registering registry, toolsets | 4 | extend without touching the core; least privilege |
| `patch` must match exactly once | 4 | fail loudly instead of guessing |
| callbacks, not prints | 5 | separate behaviour from interface |
| frozen system prompt, append-only history | 5, 6 | keep the cache prefix stable |
| `repair_history` | 5 | the conversation must always be a valid request |
| small capped memory with consolidation | 6 | curation beats accumulation |
| scan memory writes | 6, 22 | validate anything that becomes part of a future prompt |
| progressive disclosure of skills | 7 | cheap summary always, expensive detail on demand |
| persist every message as it happens | 8 | durability first; derived views (search, summaries) later |
| sanitise FTS queries | 8 | escape for the language the value is embedded in |
| background review with an allow-list | 9 | separate acting from reflecting; enforce permissions in code |
| summarise the middle, never split tool pairs | 10 | keep the task and the present; respect protocol invariants |
| subagents return reports only | 11 | keep bulky work out of the main context |

The table is worth memorising more than any code: these principles transfer to every agent
framework you'll use.

## 4. What Part 1 left out on purpose

The agent works, but it isn't production-ready. Each gap is a later lesson:

| Gap | Symptom you'd hit | Lesson |
|---|---|---|
| no understanding of costs and latency | surprise bills; slow first tokens | 13 |
| free-form text where you need data | parsing failures | 14 |
| a single provider, no retries | one 429 or outage stops everything | 15 |
| no visibility | "why did it do that?" has no answer | 16 |
| no document knowledge | can't answer from your docs | 17-19 |
| no measurement of quality | every prompt change is a guess | 20-21 |
| weak security model | prompt injection, secrets in logs | 22 |
| one interface (CLI) | no other apps can use it | 23-24 |
| one user, one process | doesn't scale | 36-45 |

## 5. What comes next

Parts 2-6 take the same codebase to production depth, the level interviews probe:

| Part | Lessons | Why it matters in interviews |
|---|---|---|
| **2. How LLMs work** | 13 internals: tokenizer, attention, KV cache, sampling, cost math | fundamentals round; explains latency and cost |
| **3. Production engineering** | 14 structured outputs · 15 resilience · 16 observability | "how would you run this for real users?" |
| **4. Retrieval** | 17 RAG foundations · 18 hybrid search, HNSW, reranking · 19 RAG evaluation | the most common system-design question |
| **5. Quality and safety** | 20 agent evals · 21 LLM-as-judge · 22 security | what separates senior candidates |
| **6. Platform** | 23 MCP · 24 serving · 25 fine-tuning · 26 cost, routing, caching | breadth across the stack |
| **Capstone** | 27 projects to extend it yourself | your own work to talk about |
| **7. Open source** | 28-35: how OSS works, reading codebases, git, debugging, quality bars, PRs, Hermes Agent, practice lab | contribute to real projects with confidence |
| **8. Scaling** | 36-45: capacity and queueing, async, rate limits and fairness, durable jobs, retrieval at scale, GPU serving, agent scaling, load testing, scaling laws, a 1M-user case study | "now make it work for a million users" |

Then [interview prep](interview/README.md): question bank, system design, coding drills, and how to
pitch this project.

## 6. Self-check

Try to answer each question out loud before reading the answer.

1. **Why must a tool result reference its `tool_call_id`, and what breaks if it doesn't?**
   The model can call several tools in one reply; the id ties each result to its call so the model
   knows which output belongs to which request. Providers validate that every call is answered and
   every result has a call, and reject the request with a 400 otherwise. A missing or orphaned
   result (after an interrupt, or a bad compression cut) bricks the conversation until it's
   repaired.
2. **Why is the system prompt frozen per session?** Providers cache the longest unchanged prefix of
   a request. The system prompt is the start of every request; if it changed (new memories, a
   ticking clock), every request would miss the cache, paying full price and latency for the whole
   history. New memories and skills therefore appear from the next session.
3. **Why does memory have a hard size limit?** It's injected into every prompt, so unbounded memory
   costs tokens and attention on every request and fills with stale trivia. A write that overflows
   fails with the current entries, forcing the agent to consolidate. Nothing is dropped silently.
4. **How does the learning loop's fork stay cheap?** It reuses the parent's exact system prompt,
   tool definitions and messages, so its first request is a prompt-cache hit for almost all of its
   length. It restricts itself with a runtime allow-list rather than a different tool schema,
   which would break the cache.
5. **Which rule must compression never break?** Never separate a tool call from its result. The
   verbatim tail must start at a boundary (a user message) so no `tool` message loses the assistant
   message that requested it.
6. **Why do tools return errors instead of raising?** A raised exception ends the turn; an error
   message lets the model correct its call. Specific errors ("appears 3 times; add context") get
   fixed on the next round.
7. **When would you delegate to a subagent, and when not?** Delegate bulky, self-contained
   exploration whose conclusion is small (context hygiene), and independent tasks that can run in
   parallel. Don't delegate small tasks, tightly coupled steps, or concurrent edits to the same
   files.
8. **Why does `patch` refuse ambiguous matches?** Replacing the "first" of several matches can
   silently edit the wrong code. Refusing turns a silent error into a visible retry with more
   context.

## Exercises

1. Draw the architecture diagram from memory, then compare it with section 1.
2. Run a real multi-step task with `/trace` enabled (lesson 16 explains the output) and map each
   span to a step in section 2.
3. Pick any open-source agent framework, find its equivalent of `run_conversation`, and list which
   of the decisions in section 3 it makes the same way and which differently.

## Capstone for Part 1

You've finished Part 1. Now build it yourself: **[a PR review agent that learns your team's conventions](capstones/01-pr-review-agent.md)**.
An agent written without frameworks, with tools that read beyond the diff, parallel subagents, and a
learning loop that adapts to maintainer feedback, measured on a seeded-bug benchmark. Build it
without opening the course code, using everything from lessons 3-11. Read
[how the capstones work](capstones/README.md) and [how reviews and help work](capstones/REVIEWING.md) first.

Next: [Lesson 13: LLM internals](13-llm-internals.md)

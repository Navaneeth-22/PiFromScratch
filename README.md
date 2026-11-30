# ☤ Hermes Lite

**A self-improving AI agent, built from scratch in Python, one lesson at a time.**

Hermes Lite is a small, readable re-implementation of the core ideas behind
[Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research: an agent that
works in your terminal, **remembers you across sessions**, **writes its own skills** from
experience, **searches its past conversations**, and **delegates to subagents**. It runs on
**free** model APIs (Groq, Gemini, OpenRouter) or fully offline with Ollama.

Each concept is a lesson: a short guide in [`docs/`](docs/) plus the code that implements it.
The whole agent is ~2,300 lines of heavily commented Python with two dependencies (`openai`, `pyyaml`),
and it's covered by a test suite that runs against a scripted fake LLM server, so the tests
need no key and no network.

> This is an independent educational project, not affiliated with Nous Research. Hermes Agent
> is MIT-licensed; Hermes Lite follows its design (names like `AIAgent.run_conversation`,
> `MEMORY.md`/`USER.md`, `SKILL.md`, `session_search`) but every line here is written from scratch.

## Quickstart

```bash
git clone <this repo> && cd PiFromScratch
uv sync                                   # or: pip install -e .

# Pick a free provider (see docs/00-setup.md for the others):
export GROQ_API_KEY=...                   # free key: https://console.groq.com/keys

uv run hermes-lite                        # chat
uv run hermes-lite -q "what's in this directory?"   # one-shot
uv run pytest                             # 38 tests, no API key needed
```

Fully offline instead: install [Ollama](https://ollama.com), `ollama pull qwen3:8b`, then
`export HERMES_PROVIDER=ollama`.

## Lessons

| # | Lesson | You learn | Code |
|---|--------|-----------|------|
| 0 | [Setup](docs/00-setup.md) | Free providers, API keys, running the tests | `config.py` |
| 1 | [Talk to a model](docs/01-hello.md) | One chat-completion call, roles, finish reasons | `lessons/01_hello.py` |
| 2 | [Chat and context](docs/02-chat.md) | Statelessness, conversation history, streaming | `lessons/02_chat.py` |
| 3 | [The agent loop](docs/03-agent-loop.md) | Tool calling, the loop that makes an "agent" | `lessons/03_agent_loop.py` |
| 4 | [Tools and the registry](docs/04-tools.md) | Self-registering tools, toolsets, safe dispatch, file + terminal tools | `tools/` |
| 5 | [AIAgent and the CLI](docs/05-agent.md) | Streaming tool calls, a frozen system prompt, callbacks, the REPL | `agent.py`, `llm.py`, `prompt_builder.py`, `cli.py` |
| 6 | [Persistent memory](docs/06-memory.md) | Bounded curated memory, frozen snapshots, injection scanning | `memory.py` |
| 7 | [Skills](docs/07-skills.md) | Procedural memory, progressive disclosure, agent-written skills | `skills.py` |
| 8 | [Sessions and search](docs/08-sessions.md) | SQLite + FTS5, resume, recall across sessions | `sessions.py` |
| 9 | [The learning loop](docs/09-learning-loop.md) | Background review that turns experience into memory and skills | `review.py` |
| 10 | [Context compression](docs/10-compression.md) | Summarising long sessions without breaking tool-call pairs | `compression.py` |
| 11 | [Subagents](docs/11-subagents.md) | Delegation, fresh contexts, parallel workers | `tools/delegate_tool.py` |
| 12 | [Where to go next](docs/12-next-steps.md) | Exercises: scheduling, messaging gateways, MCP, evals | |

## Architecture

```mermaid
flowchart TD
    CLI["cli.py<br/>REPL · slash commands · display"] -->|user message| AG

    subgraph AG["AIAgent.run_conversation (agent.py)"]
        direction TB
        P["prompt_builder<br/>SOUL + memory snapshot + skills index + AGENTS.md<br/>(built once, frozen)"]
        L{{"loop: call model → tool calls? → dispatch → append results"}}
        C["compression.py<br/>summarise the middle when the context fills up"]
        P --> L
        C --> L
    end

    L -->|chat completions| LLM["llm.py<br/>any OpenAI-compatible API<br/>Groq · Gemini · OpenRouter · Ollama"]
    L -->|tool calls| REG["tools/registry.py"]
    REG --> T1["terminal · read_file · write_file · patch · search_files"]
    REG --> T2["memory"] --> MEM[("MEMORY.md / USER.md")]
    REG --> T3["skills_list · skill_view · skill_manage"] --> SK[("skills/*/SKILL.md")]
    REG --> T4["session_search"] --> DB[("state.db · SQLite + FTS5")]
    REG --> T5["delegate_task"] -->|fresh AIAgent per task| AG
    AG -->|every message| DB
    AG -.->|after complex turns| REV["review.py<br/>background fork saves memories & skills"]
    REV --> T2 & T3
```

Everything the agent knows about you lives in plain files you can read and edit, under
`~/.hermes-lite/` (`HERMES_HOME`):

```
~/.hermes-lite/
├── SOUL.md              # the agent's personality: edit it
├── memories/MEMORY.md   # the agent's notes about your environment and projects
├── memories/USER.md     # what it has learned about you
├── skills/<name>/SKILL.md
└── state.db             # every session, full-text searchable
```

## Design decisions

The choices below are the interesting part of the project, and each lesson explains one in depth:

- **The loop is tiny, the tools carry the weight.** `run_conversation` is ~40 lines. New
  abilities are new tool files that register themselves; the loop never changes.
- **Tools never raise.** Bad JSON, unknown tools, wrong arguments and crashes all come back to
  the model as error messages it can act on, so one bad call doesn't end the turn.
- **The system prompt is frozen per session.** Memory written mid-session goes to disk but not
  into the prompt, so the provider's prompt cache stays valid for the whole session.
- **Memory is small on purpose.** A hard character limit forces the agent to curate. When
  memory is full, the write fails with the current entries, and the agent consolidates.
- **Progressive disclosure for skills.** The prompt lists one line per skill; full instructions
  load only when needed. 100 skills cost about 100 lines of context.
- **Learning happens after the answer.** A background fork re-reads the conversation (same
  prompt prefix, so it's cache-friendly) with only memory and skill tools allowed.
- **Compression never splits a tool call from its result**, and the database keeps the full
  history even when the in-memory context is summarised.
- **Tests use a real HTTP fake.** `tests/fake_llm.py` speaks the OpenAI wire format (streaming
  too), so the tests exercise the real SDK, deterministically and for free.

## Project layout

```
hermes_lite/
├── config.py           # providers (all free), paths, limits
├── llm.py              # one model call; reassembles streamed tool calls
├── prompt_builder.py   # the layered, frozen system prompt
├── agent.py            # AIAgent: the loop, sessions, review trigger, subagent factory
├── memory.py           # MEMORY.md / USER.md store
├── skills.py           # SKILL.md store with progressive disclosure
├── sessions.py         # SQLite + FTS5 session database
├── compression.py      # context compressor
├── review.py           # the learning loop
├── cli.py              # terminal UI
├── bundled_skills/     # skills copied into a new home on first run
└── tools/              # registry + one file per tool family
lessons/                # standalone scripts for lessons 1-3
tests/                  # pytest suite + fake OpenAI-compatible server
docs/                   # the lessons
```

## License

MIT

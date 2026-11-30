# Lesson 12: Where to go next

You now have the core of a self-improving agent: a tool loop, persistent memory, self-written
skills, searchable history, a learning loop, compression and subagents. Real Hermes Agent builds
much more on the same foundation. Each item below is a good next project (and a good portfolio
talking point).

## Features Hermes has that we don't (yet)

| Feature | Sketch |
|---|---|
| **Scheduled tasks (cron)** | A `cron` tool that saves `{schedule, prompt}` jobs to SQLite, plus a `hermes-lite scheduler` process that runs due jobs in fresh `AIAgent`s and saves the output. |
| **Messaging gateway** | A Telegram bot (`python-telegram-bot`) that maps each chat to a session id and calls `run_conversation`. Same agent, new interface: that's why callbacks matter. |
| **MCP client** | Connect to Model Context Protocol servers and register their tools in the registry at startup. The loop doesn't change. |
| **Terminal backends** | Run `terminal` inside Docker (`docker exec`) for real isolation. |
| **Provider fallback** | On rate limits (HTTP 429), retry on the next provider in a list. Useful with free tiers. |
| **Multiple API modes** | Add native Anthropic Messages or OpenAI Responses support behind `llm.complete()`. |
| **Execute code** | Let the model write a Python script that calls tools over RPC, collapsing ten tool rounds into one. |

## Make it measurable: evals

The most valuable addition for an AI engineering portfolio is an **evaluation harness**:

1. Write 20 small tasks with automatic checks ("create `fib.py` whose `fib(10) == 55`", "fix the
   failing test in fixture repo X").
2. Run each task in a fresh temp directory, then score it with a check script.
3. Compare models, prompts and tool descriptions by pass rate, tokens and tool calls per task.

That turns "I built an agent" into "I built an agent and measured which design choices made it
better", which is what AI engineering roles actually involve.

## Presenting it

- Keep the README's **Design decisions** section current: interviewers ask *why*, not *what*.
- Record a short terminal demo (asciinema or VHS) of memory working across `/new`.
- Write a blog post on one lesson you found surprising (the frozen system prompt, or the
  never-split-tool-pairs rule).
- Keep CI green: `uv run pytest` runs in under 20 seconds with no keys.

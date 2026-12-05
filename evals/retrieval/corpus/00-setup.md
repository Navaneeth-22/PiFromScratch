# Lesson 0: Setup

You need Python 3.11+ and [uv](https://docs.astral.sh/uv/) (or plain pip).

```bash
uv sync            # creates .venv and installs openai + pyyaml (+ pytest for dev)
uv run pytest      # the full suite runs against a fake LLM server, so no key is needed
```

## Pick a free model provider

Every provider here speaks the **OpenAI chat-completions API**, so the agent uses one client
(`openai.OpenAI`) for all of them. Switching is a base URL, a key and a model name, all handled
in [`hermes_lite/config.py`](../hermes_lite/config.py).

| `HERMES_PROVIDER` | Free allowance (Nov 2026) | Default model | Key |
|---|---|---|---|
| `groq` (default) | ~1,000 requests/day, very fast | `openai/gpt-oss-120b` | [console.groq.com/keys](https://console.groq.com/keys) → `GROQ_API_KEY` |
| `gemini` | per-model daily limits | `gemini-2.5-flash` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) → `GEMINI_API_KEY` |
| `openrouter` | 20/min, 50/day on `:free` models | `openrouter/free` | [openrouter.ai/keys](https://openrouter.ai/keys) → `OPENROUTER_API_KEY` |
| `ollama` | unlimited, runs on your machine | `qwen3:8b` | none: install [Ollama](https://ollama.com), `ollama pull qwen3:8b` |

An agent makes **several requests per task** (one per tool round), so a 50/day limit runs out
fast. Groq or Ollama are the most comfortable for learning.

```bash
cp .env.example .env    # then fill in one provider; real env vars override .env
```

Overrides: `HERMES_MODEL` (any model your provider serves), `HERMES_BASE_URL` + `HERMES_API_KEY`
(any other OpenAI-compatible server, e.g. LM Studio or vLLM), `HERMES_HOME` (where memory, skills
and sessions live, default `~/.hermes-lite`), `HERMES_STREAM=0` (if a provider struggles with
streaming tool calls).

**Privacy note:** free tiers often allow the provider to train on your prompts. Don't paste
secrets or private code into a free-tier agent. Ollama keeps everything local.

**Model choice matters.** Agents need a model that's good at *tool calling*. Very small local
models (under ~7B parameters) often answer "I'll save that to memory" without calling the tool. If
the agent seems lazy or confused, try a bigger model before blaming your code.

Next: [Lesson 1: Talk to a model](01-hello.md)

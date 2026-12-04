# Lesson 0: Setup

**Code:** [`hermes_lite/config.py`](../hermes_lite/config.py) · [`.env.example`](../.env.example) · [`tests/fake_llm.py`](../tests/fake_llm.py) · **Run:** `uv sync && uv run pytest -q`

Before writing an agent you need three things working: a Python environment, a model you can
call, and a way to run the code *without* calling a model at all. This lesson sets up all three
and explains what each piece of configuration actually does, so that when something breaks in
lesson 9 you know where to look.

> **New to the terminal, git, Python classes, HTTP or SQL?** Part 0 has nine short
> [prerequisite modules](prereqs/README.md) with auto-graded practice. Do the ones you need first:
> this lesson assumes P1 (terminal), P3 (Python core) and P4 (environment variables and files).

## What you'll learn

- What `uv sync` does and why the project pins exact dependency versions.
- What "OpenAI-compatible" means, and why one client can talk to four different companies.
- How `config.py` decides which provider, key and model to use (and in what order it looks).
- Why the test suite needs no API key, and why that matters for everything you build later.
- How to diagnose the five errors almost everyone hits on day one.

## 1. The Python environment

You need Python 3.11+ and [uv](https://docs.astral.sh/uv/) (plain `pip` also works).

```bash
uv sync            # creates .venv/ and installs everything in uv.lock
uv run pytest -q   # runs the full suite against a fake LLM server: no key needed
```

What `uv sync` does, step by step:

1. Reads `pyproject.toml`: the project's *direct* dependencies (`openai`, `pyyaml`, `pydantic`,
   `numpy`) and the `dev` group (`pytest`, `mypy`, `fastapi`, `httpx`).
2. Reads `uv.lock`: the *exact* version of every package, including dependencies of
   dependencies, with hashes. This is why the file is 230 KB.
3. Creates `.venv/` (if missing) and makes it match the lock file exactly, installing, upgrading
   or removing packages as needed.

`uv run <cmd>` runs a command inside that environment without you activating it. If you prefer
`pip`: `python -m venv .venv && source .venv/bin/activate && pip install -e . pytest`.

**Why a lock file?** `openai>=1.0` allows hundreds of versions. Without a lock, two learners
running the same lesson a month apart can get different SDK versions with different behaviour,
and a lesson that worked yesterday breaks today. A lock file makes "works on my machine" mean
"works on every machine".

## 2. What "OpenAI-compatible" means

A model provider is, from your code's point of view, just an HTTP server. When you "call the
model" the SDK sends something like this:

```http
POST https://api.groq.com/openai/v1/chat/completions
Authorization: Bearer gsk_...
Content-Type: application/json

{"model": "openai/gpt-oss-120b",
 "messages": [{"role": "user", "content": "Hi"}]}
```

and gets back JSON with `choices[0].message.content`. OpenAI designed this request and response
shape (the *chat completions API*), and it became the de facto standard. Groq, Gemini (through
its compatibility endpoint), OpenRouter, Ollama, vLLM, LM Studio and llama.cpp's server all
accept the same shape at their own URL.

So switching providers means changing three values and nothing else:

| Value | Example | What it is |
|---|---|---|
| `base_url` | `https://api.groq.com/openai/v1` | where the server lives; the SDK appends `/chat/completions` |
| `api_key` | `gsk_...` | sent as `Authorization: Bearer <key>` |
| `model` | `openai/gpt-oss-120b` | which model *that server* should run; names are provider-specific |

That's exactly what `Provider` in `config.py` holds:

```python
@dataclass(frozen=True)
class Provider:
    base_url: str
    key_env: str | None   # the env var holding the key (None = no key needed)
    default_model: str
    signup: str           # shown in the error message when the key is missing
```

The compatibility is good, not perfect. Providers differ in the edges: whether they stream tool
calls, whether they report `usage` in streaming mode, whether they return tool call ids, which
JSON-schema features they accept. The course code handles the common differences (lesson 5
shows several), and `HERMES_STREAM=0` is the escape hatch when a provider's streaming tool calls
misbehave.

## 3. Pick a free model provider

| `HERMES_PROVIDER` | Free allowance (Nov 2026) | Default model | Key |
|---|---|---|---|
| `groq` (default) | ~1,000 requests/day, very fast | `openai/gpt-oss-120b` | [console.groq.com/keys](https://console.groq.com/keys) → `GROQ_API_KEY` |
| `gemini` | per-model daily limits | `gemini-2.5-flash` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) → `GEMINI_API_KEY` |
| `openrouter` | 20/min, 50/day on `:free` models | `openrouter/free` | [openrouter.ai/keys](https://openrouter.ai/keys) → `OPENROUTER_API_KEY` |
| `ollama` | unlimited, runs on your machine | `qwen3:8b` | none: install [Ollama](https://ollama.com), `ollama pull qwen3:8b` |

Free allowances change often; check the provider's page if the numbers above look off.

### Why "requests per day" is the number that matters

A chat app makes one request per message. An agent makes **one request per tool round**. A
simple task like "find the bug in utils.py and fix it" looks like this:

```
request 1: model asks to list the directory
request 2: model asks to read utils.py
request 3: model asks to read the test that fails
request 4: model asks to edit utils.py
request 5: model asks to run the tests
request 6: model writes the final answer
```

Six requests for one task. A busy hour of learning can easily be 30 tasks, so 50 requests a day
runs out before lunch, while 1,000 a day (Groq) or unlimited (Ollama) is comfortable. Later
lessons add background requests too: the learning loop (lesson 9) and compression (lesson 10)
each make extra calls you didn't type.

### Choosing between them

- **Groq**: the default. Fast (hundreds of tokens per second), generous, good tool calling with
  `gpt-oss-120b`. Best for following the course.
- **Ollama**: fully local and private, no limits, works offline. Needs a machine with enough
  memory (roughly 8 GB free RAM or VRAM for an 8B model) and is slower. Best if you care about
  privacy or want to see how small models behave.
- **Gemini**: strong models and a large context window; good as a second provider to compare.
- **OpenRouter**: one key for many models; the free tier is tight for agent work.

**Model choice matters more than you expect.** Agents need a model that's good at *tool
calling*: deciding to call a tool, choosing the right one, and producing valid JSON arguments.
Very small local models (under ~7B parameters) often reply "I'll save that to memory" *without
calling the tool*. If the agent seems lazy or confused, try a bigger model before you blame your
code. Lesson 20 shows how to measure this instead of guessing.

## 4. How `config.py` resolves your settings

```bash
cp .env.example .env    # then fill in ONE provider
```

`load_config()` runs every time the agent starts. Reading it top to bottom:

```python
def load_config() -> Config:
    load_dotenv()                                   # 1. .env fills in what's missing
    default = "custom" if "HERMES_BASE_URL" in os.environ else "groq"
    name = os.environ.get("HERMES_PROVIDER", default).lower()   # 2. which preset
    preset = PROVIDERS.get(name)
    base_url = os.environ.get("HERMES_BASE_URL") or preset.base_url        # 3. URL
    api_key = os.environ.get("HERMES_API_KEY", "")                         # 4. key
    if not api_key and preset and preset.key_env:
        api_key = os.environ.get(preset.key_env, "")
        if not api_key:
            raise SystemExit(f"{preset.key_env} is not set. Get a free key at {preset.signup} ...")
    model = os.environ.get("HERMES_MODEL") or preset.default_model         # 5. model
```

The rules this encodes:

1. **Real environment variables beat `.env`.** `load_dotenv` uses `os.environ.setdefault`, so a
   value already exported in your shell is never overwritten. This lets you keep a `.env` with
   your usual provider and override it for one command:
   `HERMES_PROVIDER=ollama uv run hermes-lite`.
2. **Explicit beats preset.** `HERMES_BASE_URL`, `HERMES_API_KEY` and `HERMES_MODEL` override
   whatever the preset says. Setting only `HERMES_BASE_URL` selects a `custom` provider, which is
   how you point the agent at LM Studio, vLLM or any other compatible server.
3. **Fail early with the fix in the message.** A missing key stops the program *at startup*
   with the exact variable name and a signup link, instead of failing later with a 401 from deep
   inside the SDK. This pattern ("error messages name the cause and the fix") is used throughout
   the codebase.
4. **The SDK insists on a key.** Ollama needs none, so the config passes `"not-needed"` rather
   than an empty string, which the `openai` client would reject.

Other settings the same function reads:

| Variable | Default | Used in |
|---|---|---|
| `HERMES_HOME` | `~/.hermes-lite` | where memory, skills and the session database live (lessons 6-8) |
| `HERMES_STREAM` | `1` | `0` disables streaming if a provider garbles streamed tool calls |
| `HERMES_MAX_ITERATIONS` | `50` | cap on tool rounds per user message (lesson 5) |
| `HERMES_CONTEXT_LIMIT` | `100000` | token budget that triggers compression (lesson 10) |
| `HERMES_PERMISSIONS` | `default` | `readonly` / `yolo` presets (lesson 22) |
| `HERMES_SPOTLIGHT` | `1` | wraps untrusted tool output against prompt injection (lesson 22) |

`make_client(cfg)` builds the one `openai.OpenAI` client everything uses, with `timeout=120`
and `max_retries=3` (lesson 15 explains why that number becomes `0` once we do retries
ourselves).

### Check it works

```bash
uv run lessons/01_hello.py "Say hi"
```

You should see a reply and a line like
`[provider=groq model=openai/gpt-oss-120b finish_reason=stop]`. If the model works but the agent
later misbehaves, you now know the problem isn't your key.

## 5. Tests without a model: `tests/fake_llm.py`

`uv run pytest` passes with no API key and no network. That's because the tests start a tiny
HTTP server on `127.0.0.1` that *speaks the chat completions API* and replies from a script:

```python
fake_llm.script = [
    {"tool_calls": [{"name": "read_file", "arguments": {"path": "x"}}]},
    {"content": "The file says hello."},
]
```

The agent under test uses the **real** `openai` SDK over **real** HTTP against this server, so
the same code paths run as with Groq: request building, streaming, tool-call parsing. Only the
"intelligence" is scripted. It can also return errors (`{"error": 429, "retry_after": 0.05}`),
slow replies, reasoning text and embeddings.

Why this matters for the rest of the course:

- **Determinism.** A real model gives different answers each run, so a test built on one is
  flaky. A scripted model gives the same answer every time.
- **Speed and cost.** Hundreds of tests run in seconds for free.
- **Testing the hard cases.** You can't ask Groq to return a 429 on demand. The fake can, which is
  how lesson 15's retry logic is tested.

This split (deterministic tests for the harness, statistical evals for the model's behaviour)
is one of the main ideas of the course. Lesson 20 covers the second half.

## 6. Troubleshooting the first run

| Symptom | Cause | Fix |
|---|---|---|
| `GROQ_API_KEY is not set` | no key in env or `.env` | create a key; check `.env` is in the directory you run from |
| `401 Unauthorized` | key wrong, revoked, or for another provider | regenerate it; check `HERMES_PROVIDER` matches the key |
| `404 model not found` | model name not served by this provider | check the provider's model list; set `HERMES_MODEL` |
| `429 Too Many Requests` | free-tier limit reached | wait (the response says how long) or switch provider |
| `Connection refused` on port 11434 | Ollama isn't running | start the Ollama app or `ollama serve` |
| Model replies but never uses tools | model too small or weak at tool calling | use a larger model; try `HERMES_STREAM=0` |

## 7. Privacy

Free tiers often allow the provider to use your prompts for training. An agent sends *whatever
it reads* to the model: file contents, command output, error logs. Don't point a free-tier agent
at secrets or private code. Ollama keeps everything on your machine. Lesson 22 adds a scanner
that stops the agent from saving secrets into its memory, but the safest secret is one that
never reaches the agent.

## Key takeaways

- The model is an HTTP endpoint. "Switching providers" is three strings.
- Configuration resolves in a fixed order: shell env, then `.env`, then the provider preset.
- Fail at startup with the fix in the message, not later with a stack trace.
- The harness is tested against a scripted fake model; the model's behaviour is measured later
  with evals.
- Requests per day, not tokens, is the limit you'll feel first when running an agent.

## Exercises

1. Run `uv run pytest -q`, then open `tests/test_agent.py` and find one test that scripts a tool
   call. Change the scripted reply and watch the test fail. You've just seen what the fake LLM
   controls.
2. Set two providers in `.env`, then run `HERMES_PROVIDER=<the other one> uv run lessons/01_hello.py hi`.
   Confirm the shell variable wins.
3. Point the agent at a "custom" server: run Ollama, then set only
   `HERMES_BASE_URL=http://localhost:11434/v1 HERMES_MODEL=qwen3:8b`. Which provider name does
   lesson 1 print, and why?
4. Make a deliberately wrong model name and read the error. Where in the code would you add a
   better message for it?

Next: [Lesson 1: Talk to a model](01-hello.md)

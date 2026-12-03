# Lesson 4: Tools and the registry

**Code:** [`tools/registry.py`](../hermes_lite/tools/registry.py) · [`tools/files.py`](../hermes_lite/tools/files.py) · [`tools/terminal.py`](../hermes_lite/tools/terminal.py) · **Tests:** `tests/test_tools.py`

Lesson 3 had one tool in an `if` statement. A real agent has dozens, so we need structure.

## A self-registering registry

Hermes keeps every tool in one registry, and each tool file registers itself when imported.
Adding a tool means writing one file; the agent loop never changes.

```python
@registry.tool("read_file", "file", "Read a text file...", {...json schema...})
def read_file(path: str, ctx: ToolContext, offset: int = 1, limit: int = 2000) -> str:
    ...
```

- **Toolsets** (`file`, `terminal`, `memory`, `skills`, ...) group tools, so different agents
  get different abilities: `hermes-lite --toolsets file` is a read/write-only agent, and the
  background reviewer (lesson 9) only gets memory and skills.
- **`ToolContext`** carries shared state (working directory, memory store, session DB, an
  approval callback) so tools don't rely on globals.
- **`definitions()`** returns schemas in a stable order. A stable order keeps the request
  prefix identical between turns, which keeps prompt caching working.

## `dispatch()` never raises

```python
result = registry.dispatch(name, arguments_json, ctx, allowed=[...])  # always a string
```

Unknown tool, invalid JSON, missing or unknown arguments, an exception inside the tool: each
becomes a JSON error message the model can read and fix. One bad tool call never ends the
turn. (It also strips `null` arguments, which smaller models send for optional parameters.)

## The core tools

| Tool | Notes |
|---|---|
| `read_file` | Line-numbered, paged (`offset`/`limit`), long lines clipped. |
| `write_file` | Creates parent directories. |
| `patch` | Exact string replace. Must match **exactly once** (or `replace_all`). Refusing ambiguous edits is what makes edits reliable. |
| `search_files` | ripgrep if installed, Python fallback. Capped results. |
| `terminal` | `bash -c` in the working directory, timeout, stdin closed (no hanging on prompts), output truncated in the *middle* (keep the command's start and its errors at the end). |

### Safety: dangerous command approval

`terminal` checks commands against patterns (`rm -rf /`, `mkfs`, `curl … | sh`, force-push, ...)
and asks the user before running a match. It's a seatbelt, not a sandbox: a model can obfuscate
its way around regexes. For real isolation, run the agent in a container. Hermes has Docker, SSH
and cloud-sandbox terminal backends for exactly this reason.

## Exercises

1. Add a `web_fetch` tool (`urllib.request` + strip HTML tags) in a new file, import it in
   `tools/__init__.py`, and ask the agent to summarise a web page. You don't touch the loop.
2. Add `git push --force` variants the regex misses (`git push -f origin main`?) and a test.
3. Make `read_file` refuse binary files with a clear message.

Next: [Lesson 5: AIAgent and the CLI](05-agent.md)

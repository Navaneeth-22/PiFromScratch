# Lesson 4: Tools and the registry

**Code:** [`tools/registry.py`](../hermes_lite/tools/registry.py) · [`tools/files.py`](../hermes_lite/tools/files.py) · [`tools/terminal.py`](../hermes_lite/tools/terminal.py) · [`tools/__init__.py`](../hermes_lite/tools/__init__.py) · **Tests:** `tests/test_tools.py`

Lesson 3 had one tool inside an `if` statement. A real agent has dozens, used by several kinds of
agents (the CLI agent, a read-only reviewer, subagents), and every one of them can be called with
wrong arguments by a model that's guessing. This lesson builds the structure that makes that
manageable, and then looks closely at the five tools that do most of the work.

## What you'll learn

- How a self-registering registry works, and why the agent loop never changes when you add a tool.
- What toolsets are for, and how they give different agents different powers.
- How `dispatch()` turns every possible failure into a message the model can act on.
- The design decisions inside each core tool: paging, exact-match edits, middle truncation.
- What dangerous-command approval protects against, and what it doesn't.

## 1. The registry pattern

The problem: in lesson 3, adding a tool meant editing three places (the `TOOLS` list, the
`run_tool` function, and probably the system prompt). With twenty tools that becomes a merge
conflict magnet and an easy place for the schema and the code to drift apart.

The solution, used by Hermes and most harnesses: **one registry, and each tool registers itself
next to its code.**

```python
@registry.tool(
    "read_file",                       # name the model calls
    "file",                            # toolset
    "Read a text file. Returns lines prefixed with their line numbers. ...",   # description
    {"type": "object",                 # JSON Schema for the arguments
     "properties": {"path": {...}, "offset": {...}, "limit": {...}},
     "required": ["path"]},
)
def read_file(path: str, ctx: ToolContext, offset: int = 1, limit: int = 2000) -> str:
    ...
```

`registry.tool(...)` is a decorator factory. When Python imports `files.py`, the decorator runs
and calls `registry.register(name, toolset, description, parameters, fn)`, which stores a
`ToolEntry` in a dict keyed by name (and refuses duplicates, so two files can't silently fight
over a name). The function itself is returned unchanged, so it's still an ordinary function
you can call in tests.

What makes the tools appear is a single import:

```python
# tools/__init__.py
from hermes_lite.tools import delegate_tool, files, knowledge_tool, memory_tool, ...
```

Importing the package imports every tool module, every decorator runs, and the global `registry`
is full. Adding a tool is now: write one file, add one import. The agent loop asks the registry
for definitions and dispatches by name; it never mentions any specific tool.

### What the model sees: `definitions()`

```python
def definitions(self, toolsets=None) -> list[dict]:
    return [self._tools[n].definition() for n in sorted(self.names(toolsets))]
```

Each `ToolEntry.definition()` produces the OpenAI `{"type": "function", "function": {...}}` shape
from lesson 3. Two details matter:

- **Sorted by name.** Tool definitions are sent near the start of every request, so they're part
  of the prompt prefix. If their order changed between turns (dict ordering after a reload, a
  plugin registering late), the prefix would change and prompt caching (lesson 2) would miss on
  every request. A stable order is a cheap guarantee.
- **Filtered by toolset.** Only the enabled toolsets are sent.

### Toolsets: different agents, different powers

Every tool belongs to a toolset: `file`, `terminal`, `memory`, `skills`, `session_search`,
`knowledge` and `delegation`. An agent is constructed with a list of toolsets:

| Agent | Toolsets | Why |
|---|---|---|
| the main CLI agent | all of them | full assistant |
| `hermes-lite --toolsets file` | `file` | can read and edit, can't run commands |
| background reviewer (lesson 9) | the parent's toolsets, but only memory and skill tools may *run* (`allowed`) | may only learn, never touch your files |
| subagent (lesson 11) | `terminal`, `file` by default, never `delegation` | can't spawn subagents of its own |

Restricting tools is the strongest safety and focus control you have. A model can't misuse a
tool it doesn't know exists, and fewer tools also means fewer tokens per request and fewer wrong
choices. Many teams find that cutting a 40-tool agent down to the 8 it needs for a job improves
accuracy more than any prompt change.

### `ToolContext`: shared state without globals

```python
@dataclass
class ToolContext:
    cwd: Path                       # where relative paths resolve and commands run
    config: Config | None
    memory: MemoryStore | None      # lesson 6
    skills: SkillStore | None       # lesson 7
    sessions: SessionDB | None      # lesson 8
    session_id: str | None
    knowledge: KnowledgeBase | None # lesson 17
    approve: Callable[[str, str], bool] = lambda command, reason: False
    agent_factory: Callable | None  # lets delegate_task build subagents (lesson 11)
```

Every handler receives `ctx` as a keyword argument. This is dependency injection: tools don't
reach for global state, so a test can hand a tool a temporary directory and a fake memory store,
and two agents in the same process (a parent and its subagent) can have different working
directories. Note the default for `approve`: **deny**. If nobody wired up an approval prompt, a
dangerous command is refused, not allowed. Safe defaults matter most for code paths nobody tested.

## 2. `dispatch()`: the function that never raises

The agent loop calls exactly one thing for every tool call:

```python
result = registry.dispatch(name, arguments_json, ctx, allowed=[...])   # always a string
```

Inside, each check returns a JSON error instead of raising:

```python
entry = self._tools.get(name)
if entry is None or (allowed is not None and name not in allowed):
    return _error(f"Unknown tool {name!r}. Available tools: {available}")      # 1

try:
    args = json.loads(arguments) if arguments.strip() else {}
except json.JSONDecodeError as exc:
    return _error(f"Arguments were not valid JSON ({exc}). Send a JSON object.")  # 2
if not isinstance(args, dict):
    return _error("Arguments must be a JSON object.")                          # 3

args = {k: v for k, v in args.items() if v is not None}                        # 4

missing = [k for k in entry.parameters.get("required", []) if k not in args]
if missing: return _error(f"Missing required argument(s): ...")                # 5
unknown = [k for k in args if k not in properties]
if unknown: return _error(f"Unknown argument(s): ... Valid arguments: ...")    # 6

try:
    result = entry.handler(**args, ctx=ctx)
except Exception as exc:
    return _error(f"{type(exc).__name__}: {exc}\n{traceback}")                 # 7
return result if isinstance(result, str) else json.dumps(result, indent=2, default=str)
```

Walk through what each line defends against, because every one of them happens with real models:

1. **Hallucinated or disallowed tools.** The model invents `list_files` when the tool is
   `search_files`. The error lists the valid names, so the next call is usually right. The same
   message is used for a tool that exists but isn't allowed for this agent, so a restricted
   agent can't learn about tools it shouldn't use.
2. **Invalid JSON.** Truncated output, single quotes, trailing commas. The parser's message
   (with position) goes back.
3. **Valid JSON, wrong shape.** `"pyproject.toml"` instead of `{"path": "pyproject.toml"}`.
4. **Null for optional arguments.** Smaller models often send `{"offset": null}`. Passing
   `offset=None` would crash `int(offset)`; dropping nulls means "use the default".
5. **Missing required arguments.**
6. **Invented arguments.** `{"path": "x", "encoding": "utf-8"}`. Without this check Python
   would raise a confusing `TypeError: unexpected keyword argument`; with it, the model is told
   which arguments exist.
7. **Anything the tool itself raises.** A `FileNotFoundError` from `read_file` becomes
   `{"error": "FileNotFoundError: No such file: /work/pyproject.tml\n..."}`. This is why tool
   handlers can simply `raise` on bad input: the registry converts it.

The result is one rule the whole system relies on: **one bad tool call never ends the turn.**
The model sees what went wrong and gets another chance, and the loop keeps going. Non-string
results (dicts from `terminal`) are serialised to JSON so the model always reads text.

Note what `dispatch` doesn't do: full JSON-Schema validation of types. `{"limit": "50"}` reaches
the handler as a string; `read_file` survives because it calls `int(limit)`. Lesson 14 covers
strict schema validation and provider-side "structured outputs".

## 3. The core tools

### `read_file`: paged, numbered, clipped

```python
lines = file.read_text(errors="replace").splitlines()
start = max(1, int(offset))
end = min(len(lines), start - 1 + max(1, int(limit)))
for n in range(start, end + 1):
    line = lines[n - 1]
    if len(line) > MAX_LINE_CHARS:
        line = line[:MAX_LINE_CHARS] + " …[line truncated]"
    out.append(f"{n:>6}\t{line}")
if end < len(lines):
    out.append(f"\n[showing lines {start}-{end} of {len(lines)}; call again with offset={end + 1} for more]")
```

- **Line numbers** let the model refer to "line 42" and help it locate code for edits.
- **Paging** (2,000 lines by default) means one huge file can't fill the context window. The
  footer tells the model exactly how to get the rest: the tool teaches its own usage.
- **Long-line clipping** protects against minified JS or a one-line 5 MB JSON file, which has
  only one "line" but would still blow the budget.
- **`errors="replace"`** means an odd byte doesn't crash the read.

### `write_file`

Creates parent directories, overwrites the file, and reports how much it wrote. Its description
says "Prefer patch for small changes", because rewriting a 500-line file to change one line costs
500 lines of output tokens and risks the model "simplifying" code it was told not to touch.

### `patch`: exact match, exactly once

```python
count = text.count(old_string)
if count == 0:
    raise ValueError("old_string was not found. Read the file again and copy the text exactly.")
if count > 1 and not replace_all:
    raise ValueError(f"old_string appears {count} times. Add surrounding lines to make it unique, or set replace_all.")
```

This is the most important design decision in the file tools. Alternatives exist: unified diffs,
line-number edits ("replace lines 40-45"), or whole-file rewrites. Each has a failure mode with
LLMs. Models produce malformed diff hunks; line numbers go stale as soon as an earlier edit
shifts the file; rewrites are expensive and lossy. Exact string replacement is easy for a model
to produce (copy the text, change it) and easy to verify.

Refusing ambiguity is what makes it reliable. If `return None` appears four times, replacing "the
first one" would silently edit the wrong function. Refusing with "appears 4 times, add
surrounding lines" turns a silent wrong edit into a visible retry. That's a general principle in
agent tool design: **fail loudly and specifically rather than guess.**

### `search_files`

Uses ripgrep when installed (fast, respects `.gitignore`) and a Python `os.walk` fallback that
skips `.git`, `node_modules`, `.venv` and binary files. Both paths cap the output (100 lines,
300 characters each) and say how many matches were hidden. Without caps, searching for `import`
in a large repo returns thousands of lines and the agent effectively loses its context.

### `terminal`: the most powerful tool

One tool that runs shell commands gives the agent git, tests, package managers, curl, ls and
everything else a developer uses. The implementation handles the ways shell commands go wrong
for a non-interactive caller:

```python
proc = subprocess.run(
    ["bash", "-c", command],
    cwd=ctx.cwd,
    capture_output=True, text=True, errors="replace",
    timeout=timeout,              # default 180 s
    stdin=subprocess.DEVNULL,     # never hang waiting for input
)
return {"exit_code": proc.returncode, "output": truncate_middle(output.strip()) or "(no output)"}
```

- **`stdin=DEVNULL`**: a command that prompts ("Proceed? [y/N]", a pager, `git commit` opening an
  editor) gets end-of-file immediately and fails, instead of hanging the agent forever. The
  description tells the model to "pass flags like -y".
- **Timeout**: a server started in the foreground or an infinite loop is killed after 180 s, and
  any partial output is still returned so the model can see what happened.
- **Exit code included**: the model needs to know whether `pytest` passed, not just read output.
- **Middle truncation** (30,000 characters):

```python
def truncate_middle(text, limit=MAX_OUTPUT_CHARS):
    half = limit // 2
    return f"{text[:half]}\n\n…[{len(text) - limit} characters truncated]…\n\n{text[-half:]}"
```

Why the middle? Commands print what they're doing at the start and their errors or summary at
the end. For a failing test run, the end holds the failure and the "3 failed, 120 passed" line.
Keeping the head would lose it; keeping the tail would lose which command ran.

## 4. Dangerous-command approval

```python
DANGEROUS_PATTERNS = [
    (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+(/|~|\$HOME|\*)(\s|$)", "recursive delete of a top-level path"),
    (r"\bmkfs(\.\w+)?\b", "formats a filesystem"),
    (r"(curl|wget)[^|]*\|\s*(sudo\s+)?(ba|z)?sh\b", "pipes a download straight into a shell"),
    (r"\bgit\s+push\b.*(--force|-f)\b", "force-pushes git history"),
    ...
]

reason = check_dangerous(command)
if reason and not ctx.approve(command, reason):
    return {"error": f"Command blocked: it {reason}. The user did not approve it.",
            "hint": "Find a safer way, or ask the user to run it themselves."}
```

Before running, every command is matched against patterns. A match calls `ctx.approve`, which the
CLI implements as a yes/no prompt. A refusal returns an error *with a hint*, so the model looks
for another approach instead of retrying the same command.

Be clear about what this is: **a seatbelt, not a sandbox.** Regexes match text, and shell is
infinitely flexible. `rm -rf "$(echo /)"`, a base64-encoded script piped to `bash`, a Python
one-liner calling `shutil.rmtree`, or a script the agent wrote earlier and now runs: none of these
match. The patterns catch *accidents* by a well-meaning model, not attacks. Real isolation comes
from where the command runs: a container, VM or remote sandbox with only the files and network
access the task needs. Hermes has Docker, SSH and cloud-sandbox terminal backends for exactly
this reason, and lesson 22 adds permission presets and prompt-injection defences on top.

## Common mistakes when writing tools

- **Raising for expected situations without a helpful message.** "KeyError: 'x'" teaches the
  model nothing.
- **Returning unbounded output.** Every tool that returns data needs a cap and a "there's more"
  hint.
- **Vague descriptions.** If two tools could both plausibly answer a request, the model will
  pick inconsistently. Say when to use each.
- **Too many overlapping tools.** `read_file`, `cat_file`, `view_file` and `open_file` confuse
  models. One tool per job.
- **Interactive commands.** Anything that waits for input will hang without `stdin=DEVNULL` and a
  timeout.

## Key takeaways

- A registry plus self-registering modules means new tools never touch the agent loop.
- Toolsets give each agent only the powers it needs, the strongest safety and focus control.
- `dispatch()` converts every failure into a specific, actionable error. Tools never crash the loop.
- Cap every output and tell the model how to get more.
- Exact-match `patch` is reliable because it refuses ambiguity.
- Pattern-based command approval catches accidents; only a sandbox contains attacks.

## Exercises

1. Add a `web_fetch` tool (`urllib.request` + strip HTML tags) in a new file, import it in
   `tools/__init__.py`, and ask the agent to summarise a web page. You don't touch the loop. Cap
   its output.
2. Find `git push --force` variants the regex misses (`git push origin +main`? `git push -f`
   with options before it?), add patterns, and add a test for each.
3. Make `read_file` refuse binary files with a clear message (hint: check for NUL bytes in the
   first few KB).
4. Add type checking to `dispatch`: if the schema says `integer` and the model sends `"50"`,
   coerce it or return an error naming the expected type. Which is better for the model?
5. Run the agent with `--toolsets file` and ask it to run the tests. What does it do without a
   terminal?

Next: [Lesson 5: AIAgent and the CLI](05-agent.md)

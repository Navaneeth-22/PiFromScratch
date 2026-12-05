# Lesson 29: Reading an unfamiliar codebase

**Code:** [`devtools/repo_map.py`](../hermes_lite/devtools/repo_map.py) · tool [`tools/repo_map_tool.py`](../hermes_lite/tools/repo_map_tool.py) · **Tests:** `tests/test_devtools.py`

```bash
uv run hermes-lite repomap /path/to/any/repo            # overview
uv run hermes-lite repomap /path/to/any/repo --symbols  # every module's classes and signatures
```

Hermes Agent has **29,208 files**. Nobody reads that. Experienced contributors don't understand whole
codebases either. What they have is a method: get the *shape* of the project in fifteen minutes, get it
running, then go deep along **the one path** that matters for their change, and ignore everything else
until it becomes relevant.

The first hour in a new repository decides whether you contribute or give up. People who give up
usually opened files at random, read them top to bottom, and drowned. This lesson replaces that with a
four-step routine, a tool that automates step one, a worked trace through this repository with real
line numbers, and a set of techniques for answering "where does this happen?" and "why is it like
this?" quickly.

## What you'll learn

- The four-step method: shape, run, trace one path, read the history.
- How `repomap` finds the core and the leaves of a codebase from its import graph.
- A complete worked trace through this repository, written up as a contributor would.
- Search, history and debugger techniques for navigating code you didn't write.
- How to tell a bug from an intentional design you don't understand yet.
- How the same method applies in other languages.

## Step 1. Shape (15 minutes)

Read `README.md`, `CONTRIBUTING.md` and any `AGENTS.md` (lesson 28). Then get a structural summary.

### What `repomap` computes

```
size by language and top-level directory   where does the code live?
entry points                               console scripts, __main__ modules, if __name__ == "__main__"
contributor docs                           which of README, CONTRIBUTING, AGENTS.md... exist
most-imported internal modules             the core: everything depends on them
self-contained modules                     leaves: depend on nothing internal
per-module symbols (--symbols)             classes and functions with signatures and first doc lines
```

Python files are parsed with the standard library's `ast` module, which is exact: it sees the real
classes, functions, signatures and imports, not text that happens to look like them. Other languages
get a light regex pass for declarations (`function`, `func`, `fn`, `class`, `struct`...), enough to
orient yourself.

### Core and leaves from the import graph

```python
def internal_imports(self):
    names = set(self.modules)
    graph = {}
    for mod in self.modules.values():
        deps = set()
        for imp in mod.imports:
            # "pkg.sub.thing" may name a module or a symbol in one: walk up to the longest module match.
            parts = imp.split(".")
            for i in range(len(parts), 0, -1):
                cand = ".".join(parts[:i])
                if cand in names and cand != mod.name:
                    deps.add(cand)
                    break
        graph[mod.name] = deps
    return graph
```

Each module maps to the set of *internal* modules it imports. `from hermes_lite.security import redact`
records the import `hermes_lite.security.redact`; there's no module by that name, so the loop walks up
to `hermes_lite.security`, which exists. Imports of third-party packages never match and are ignored.

Two views come from this graph:

- **Most depended on** (in-degree, counting only non-test importers): modules many others import.
  Understanding them unlocks the rest, and changing them is risky because so much depends on them.
- **Leaves** (out-degree zero): modules that import nothing internal. They're self-contained, so you
  can understand one without reading anything else, and a change there can only break its own callers.
  That makes them good first contributions.

### Real output on this repository

```
## Languages (files)
Markdown 87, Python 82, YAML 9, TOML 1, Shell 1  (total 180)

## Read these first
- README.md
- CONTRIBUTING.md
- SECURITY.md
- CODE_OF_CONDUCT.md
- .github/PULL_REQUEST_TEMPLATE.md

## Entry points
- console script `hermes-lite` -> hermes_lite.cli:main
- script: hermes_lite/internals/bpe.py
- ...

## Python: 67 modules, 15 test modules
Most imported internally (the core, read these to understand the rest):
- hermes_lite.tools.registry (12 importers)
- hermes_lite.config (9 importers)
- hermes_lite.memory (7 importers)
- hermes_lite.skills (7 importers)
- hermes_lite.sessions (7 importers)
- hermes_lite.tracing (5 importers)
- hermes_lite.security (5 importers)
...
Self-contained modules (no internal imports; good first places to work): examples.mcp_demo_server,
hermes_lite.config, hermes_lite.devtools.repo_map, hermes_lite.evals.stats, hermes_lite.internals.bm25,
hermes_lite.internals.bpe, hermes_lite.llm, hermes_lite.memory, hermes_lite.rag.chunking, ...
```

It ran in 0.7 seconds. Reading it as a newcomer:

- The tool registry is the most central module: tools are how this agent does anything (lesson 4).
- Config, memory, skills and sessions come next: the agent's state.
- `hermes_lite.agent` has only 4 importers despite being the heart of the program. That's typical:
  the orchestrator *imports* many things and is imported by few (the CLI, the server, evals). In-degree
  finds foundations, not orchestrators. To find orchestrators, look at entry points and follow them.
- `config` and `memory` are both central *and* leaves: everyone depends on them and they depend on
  nothing. Those are the easiest important modules to understand in isolation.

And on a real project: Hermes Agent's `agent/` and `tools/` directories (603 Python files at the time
of writing, mapped in about 2 seconds):

```
Most imported internally (the core, read these to understand the rest):
- tools.registry (63 importers)          ← the same self-registering registry as lesson 4
- agent.model_metadata (50 importers)
- agent.redact (38 importers)            ← secret redaction everywhere, like lesson 22
- tools.context (37 importers)
- agent.context_compressor (32 importers)
- agent.conversation_loop (30 importers) ← the agent loop (lessons 3, 5)
```

In one command you know where to start reading, and that the concepts from this course are exactly
what the real project is built on.

## Step 2. Run it (15-60 minutes)

Get the project running and **the test suite passing on unmodified `main`** before you change
anything. If tests fail on a clean checkout, you need to know that now: otherwise you'll spend an hour
convinced your change broke something it didn't touch.

Follow CONTRIBUTING's setup exactly. Projects often have a canonical way to run tests that sets up
environment variables, fixtures or parallelism; Hermes Agent says to use `scripts/run_tests.sh`, never
bare `pytest`. This repository's equivalent is `./scripts/check.sh`, which runs what CI runs.

Write down the baseline: how many tests, how long they take, which (if any) fail or are skipped. You'll
compare against it after your change.

## Step 3. Trace one path end to end

Pick the user-visible behaviour your change touches and follow it from entry point to effect. Write
down the path as you go: file, function, what it does. That note becomes your mental model, and later
the "how it works" part of your PR description.

### Worked trace: "a tool call the user didn't approve"

Question: when the model asks to run a risky command and the user says no, what happens, and what
does the model see?

Start from something searchable. The error the model receives contains "did not approve", so:

```bash
rg -n "did not approve" hermes_lite/
```

That lands in `_execute_tool`. From there, read upward (who calls this?) and downward (what does it
call?). The resulting note:

```
User says no to a risky tool call: the path
1. agent.py:204  run_conversation: loop; calls the model, appends its reply
2. agent.py:235  no tool calls → final answer; :239 otherwise _run_tools(completion.tool_calls)
3. agent.py:263  _run_tools: parallel only if every call is in PARALLEL_SAFE_TOOLS; else one by one
4. agent.py:283  _one_tool: on_tool_start callback, opens a tool.<name> span, calls _execute_tool
5. agent.py:294  _execute_tool: policy.check(name, args, cwd) BEFORE dispatch
6. security.py:172 PermissionPolicy.check: parse args → subject; first matching rule wins (:182);
                 else path checks (:190 sensitive file, :192 write outside workspace) → "ask"
7. agent.py:299  action == "ask" → callbacks.approve(...) → cli.py:129 Display.approve prompts "Run it? [y/N]"
8. user answers N → returns '{"error": "The user did not approve this call (<reason>). Do not retry it; ..."}'
9. back in _one_tool: result starts with {"error" → span status "error"; on_tool_end callback
10. _run_tools appends {"role": "tool", "tool_call_id": ..., "content": <the error>}; the loop continues,
    and the model reads the refusal on its next call
```

Ten lines, and you now know where to change the message, where approvals are rendered, that the span
is marked as an error, that the model gets another turn to respond, and that in the HTTP server step 7
is a different callback (lesson 24). Exercise 2 asks you to verify every line of it.

### Navigation techniques

| Question | Technique |
|---|---|
| Where is this defined? | `rg -n "def _execute_tool"`, or the editor's go-to-definition |
| Who calls it? | `rg -n "_execute_tool\("`, or find-references (an LSP does this across files and aliases) |
| Where does this message come from? | `rg -n "did not approve"`. Error messages, log lines and UI strings are the best entry points into unfamiliar code. |
| Who changed this, and why? | `git log -S "<string>" --oneline`, `git blame -w -C path`, then read the commit and its PR |
| What happens at runtime? | a `breakpoint()` and step through; `where` in pdb prints the real call stack |
| What is this function supposed to do? | read its **tests** first: they're executable documentation |
| What are this config value's possible states? | search for where it's read, not where it's set |

On this repository, `git log -S "did not approve" --oneline` returns two commits: the lesson 4 commit
(the terminal's dangerous-command refusal) and the lessons 20-22 commit (the permission policy). In a
few seconds you know the message was introduced for one feature and reused by a later one, which
matters if you're about to change its wording.

## Step 4. Read the tests and the history of the area

```bash
git log --oneline -- hermes_lite/security.py | head -30   # what kinds of changes happen here?
git log -p --follow -- hermes_lite/security.py            # the full story, across renames
```

The history shows the *kinds* of changes that get made in an area and who makes them. Recent merged
PRs touching the area show which conventions reviewers enforce. The tests show the contract: what
callers rely on, and therefore what your change must not break.

## Reading strategies that save hours

- **Read top-down, skim bottom-up.** Signatures and docstrings first (`repomap --symbols`); function
  bodies only on your path.
- **Follow data, not just calls.** For an agent, the message list is the data: where is it created,
  appended to, compressed, persisted, sent? Most bugs are in a transformation of the data, and
  following it finds them faster than following the call graph.
- **Use the debugger as a reading tool.** A breakpoint in the middle of the path shows the real call
  stack and the real values. It beats guessing from imports, especially with dependency injection,
  callbacks and dynamic dispatch (like the registry, where a tool handler is never called by name).
- **Ask the codebase questions with an agent.** This agent has `repo_map`, `search_files` and
  `read_file`: "map this repo, then explain how a tool call gets dispatched, citing files and lines".
  Then **verify** what it says against the code. Agents are excellent at finding the right file and
  confidently wrong about details.
- **Keep a glossary.** Every codebase has its own words (toolset, spotlight, review fork). Note each
  one with a one-line definition as you meet it.

## Is it a bug, or is it the design?

The most expensive mistake a new contributor makes is "fixing" something that was deliberate.
Hermes Agent's rubric says: "verify the claim AND the intent (`git log -p -S "<symbol>"`): the isolation
is often the design."

An example from this course: in lesson 22, `PermissionPolicy.check` returns `allow` for tool arguments
that aren't valid JSON. That looks like a security hole. The comment and the design say otherwise: if
the arguments don't parse, the tool won't run anyway; dispatch returns a precise error the model can
fix, and denying here would hide the real problem. A PR "fixing" it to deny would be rejected.

Before calling something a bug:

1. Find the commit that introduced it (`git log -S`, `git blame`) and read the message and PR.
2. Look for a test that asserts the current behaviour. A test is a strong signal of intent.
3. Search issues for previous discussion.
4. If still unsure, ask in an issue: "Is X intentional? It causes Y in situation Z."

## Other ecosystems: orientation cheat sheet

| Ecosystem | Manifest | Entry points | Build / test |
|---|---|---|---|
| Python | `pyproject.toml`, `setup.cfg` | `[project.scripts]`, `__main__.py` | `uv sync` / `pip install -e .`; `pytest` (or the project's runner) |
| JS/TS | `package.json` (+ workspaces) | `"bin"`, `"main"`, `scripts.start` | `pnpm i` / `npm ci`; `npm test`; `tsc --noEmit` |
| Go | `go.mod` | `cmd/*/main.go` | `go build ./...`; `go test ./...` |
| Rust | `Cargo.toml` (+ workspace) | `src/main.rs`, `src/bin/` | `cargo build`; `cargo test`; `cargo clippy` |
| Java/Kotlin | `pom.xml`, `build.gradle(.kts)` | `main` classes, Spring `@SpringBootApplication` | `./mvnw test`, `./gradlew test` |
| C/C++ | `CMakeLists.txt`, `Makefile`, `meson.build` | `main()` | `cmake -B build && cmake --build build && ctest` |

The method is identical in every language: docs, run the tests, map, trace one path, history.
`repomap` gives a rough declaration list for non-Python files; for deep work use the language's own
tools (an LSP's go-to-definition, `go doc`, `cargo doc --open`).

## Common mistakes

- **Reading files at random, top to bottom.** Get the shape, then one path.
- **Changing code before the tests pass on clean `main`.** You can't tell your breakage from existing breakage.
- **Following calls but not data.**
- **Trusting an AI's explanation of the code without checking it.**
- **"Fixing" deliberate behaviour** without reading its history and tests.
- **Not writing anything down.** The path note is what makes the PR description easy.

## Key takeaways

- Shape → run → trace one path → history. Depth on one path beats breadth everywhere.
- The import graph finds the core (most depended on) and the leaves (safe first changes).
- Error messages and UI strings are the best entry points into unfamiliar code.
- Tests and commit history tell you what's intended; check both before calling something a bug.

## Interview questions

1. **You join a team with a 500,000-line codebase and get a bug ticket on day two. How do you start?**
   README and contributor docs; get it building and the tests passing; reproduce the bug; search for the
   error string or the UI text; trace that one path with search and a debugger; read the area's tests and
   history; ask a teammate about anything that looks deliberate.
2. **How would you find the most important modules in a codebase automatically?** Build the internal
   import (or call) graph; high in-degree modules are foundations; entry points lead to orchestrators;
   leaves are safe starting points.
3. **How do you decide whether odd-looking code is a bug?** Find the commit that introduced it, read its
   message and PR, look for tests asserting the behaviour, search past issues, then ask.
4. **How do you use an AI assistant when learning a codebase?** To locate code and summarise structure,
   always verifying claims against the source.

## Exercises

1. Run `hermes-lite repomap` on three repositories you use. For each, write three sentences: what the
   core modules are, where you'd start reading, and which leaf module looks like a safe first change.
2. Verify the worked trace above. Open each file at each line, correct any line number that has drifted,
   and add the step where the parallel path differs.
3. Trace a second path in this repo and write the 10-line note: "the user types `/new` in the CLI" or
   "a memory write is rejected as a prompt injection".
4. Clone Hermes Agent and find where its terminal tool asks for approval of dangerous commands, using
   only `rg`, `git log -S` and the repository's AGENTS.md files.
5. Find something in this repository that looks like a bug but is deliberate. Cite the comment, test or
   commit that shows the intent.

Next: [Lesson 30: Git and GitHub for contributors](30-git-for-contributors.md)

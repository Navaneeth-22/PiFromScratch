# Lesson 29: Reading an unfamiliar codebase

**Code:** [`devtools/repo_map.py`](../hermes_lite/devtools/repo_map.py) · tool [`tools/repo_map_tool.py`](../hermes_lite/tools/repo_map_tool.py) · **Tests:** `tests/test_devtools.py`

```bash
uv run hermes-lite repomap /path/to/any/repo            # overview
uv run hermes-lite repomap /path/to/any/repo --symbols  # every module's classes and signatures
```

Hermes Agent has **29,208 files**. Nobody reads that. Experienced contributors don't understand
whole codebases either: they get the *shape*, then go deep along **one path** that matters for
their change. This lesson is that method.

## The method: shape first, then one path deep

### Step 1. Shape (15 minutes)

- Read README, CONTRIBUTING, AGENTS.md (lesson 28).
- Run `repomap`. It gives you languages, top-level directories, entry points, contributor docs,
  the **most-imported internal modules** (the core you need to understand) and **self-contained
  modules** (leaves: good first places to work, because changes there can't break much).
- Real output on Hermes Agent's `agent/` and `tools/` directories (603 Python files, mapped in 2 seconds):

```
Most imported internally (the core, read these to understand the rest):
- tools.registry (63 importers)          ← the same self-registering registry as lesson 4
- agent.model_metadata (50 importers)
- agent.redact (38 importers)            ← secret redaction everywhere, like lesson 22
- tools.context (37 importers)
- agent.context_compressor (32 importers)
- agent.conversation_loop (30 importers) ← the agent loop (lessons 3, 5)
```

  In one command you know where to start reading, and that the concepts from this course are
  exactly what the real project is built on.

### Step 2. Run it (15-60 minutes)

Get the project running and **the test suite passing on unmodified `main`** before you change
anything. If tests fail on a clean checkout, you need to know that now, not after your change.
Follow CONTRIBUTING's setup exactly; projects often have a canonical test runner (Hermes:
`scripts/run_tests.sh`, never bare `pytest`).

### Step 3. Trace one path end to end

Pick the user-visible behaviour your change touches and follow it from entry point to effect.
For an agent: "user types a message → ... → tool runs → answer printed". Techniques:

| Technique | Command |
|---|---|
| find a definition | `rg -n "def handle_function_call"`, editor go-to-definition |
| find all callers | `rg -n "handle_function_call\("`, editor find-references |
| find where a string comes from | `rg -n "Timed out after"`: error messages are the best entry points into unfamiliar code |
| who changed this and why | `git log -p -S "<symbol>" -- path`, `git blame -w -C path`, then read the PR |
| what happens at runtime | add a `breakpoint()` and step through; or `python -X importtime`, `--verbose` flags, logs |
| what a function does | read its **tests** first: tests are executable documentation |

Write down the path as you go (a 10-line note: file → function → what it does). That note is what
lets you write a precise PR description later.

### Step 4. Read the tests and the history of the area

`git log --oneline -- path/to/area | head -30` shows what kinds of changes get made there and by
whom. Recent PRs in that area show the conventions reviewers enforce.

## Reading strategies that save hours

- **Read top-down, skim bottom-up.** Signatures and docstrings first (`repomap --symbols`), bodies
  only on your path.
- **Follow data, not just calls.** Where is the message list created, mutated, persisted?
- **Use the debugger as a reading tool.** A breakpoint in the middle of the path shows the real
  call stack (`where` in pdb), which beats guessing from imports.
- **Ask the codebase questions with an agent.** This agent has `repo_map`, `search_files` and
  `read_file`: "map this repo, then explain how a tool call gets dispatched, citing files". Verify
  what it says against the code.
- **Assume intent before calling something a bug.** Hermes's rubric: "verify the claim AND the
  intent (`git log -p -S "<symbol>"`): the isolation is often the design". Odd code often has a reason
  recorded in a commit message.

## Other ecosystems: orientation cheat sheet

| Ecosystem | Manifest | Entry points | Build / test |
|---|---|---|---|
| Python | `pyproject.toml`, `setup.cfg` | `[project.scripts]`, `__main__.py` | `uv sync` / `pip install -e .`; `pytest` (or the project's runner) |
| JS/TS | `package.json` (+ workspaces) | `"bin"`, `"main"`, `scripts.start` | `pnpm i` / `npm ci`; `npm test`; `tsc --noEmit` |
| Go | `go.mod` | `cmd/*/main.go` | `go build ./...`; `go test ./...` |
| Rust | `Cargo.toml` (+ workspace) | `src/main.rs`, `src/bin/` | `cargo build`; `cargo test`; `cargo clippy` |
| Java/Kotlin | `pom.xml`, `build.gradle(.kts)` | `main` classes, Spring `@SpringBootApplication` | `./mvnw test`, `./gradlew test` |
| C/C++ | `CMakeLists.txt`, `Makefile`, `meson.build` | `main()` | `cmake -B build && cmake --build build && ctest` |

The method is identical in every language: docs → run the tests → map → trace one path → history.
`repomap` gives a rough declaration list for non-Python files; for deep work use the language's
own tools (LSP go-to-definition, `go doc`, `cargo doc --open`).

## Exercises

1. Run `hermes-lite repomap` on three repos you use. For each, write three sentences: what the core
   modules are, where you'd start reading, and which leaf module looks like a safe first change.
2. In this repo, trace "a tool call the user didn't approve" from `agent.py` to the error message
   the model receives. Write the path as a 10-line note with file:line references.
3. Clone Hermes Agent and find where its terminal tool asks for approval of dangerous commands.
   Use only `rg`, `git log -S` and the repo's AGENTS.md files. (Hint: CONTRIBUTING.md's security
   table names the file.)

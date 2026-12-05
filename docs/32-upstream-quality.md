# Lesson 32: Meeting upstream quality bars

Every project has a quality bar. Most of it is enforced by CI: linters, type checkers, tests on several
Python versions. The rest is enforced by reviewers: style, naming, error messages, compatibility,
documentation, dependencies. Meet the whole bar *before* you ask for review, and each review round is
about your idea instead of your whitespace. That's how you become the contributor maintainers are happy
to see.

This lesson covers running CI's checks locally, what static analysis catches (with real output, and one
bug it misses), matching a project's style beyond the linters, compatibility and change management, the
cost of dependencies, a security checklist, and keeping documentation in step with code.

## What you'll learn

- How to find and run exactly what CI runs, and why that saves everyone's time.
- What linters and type checkers catch, shown on a small file, and what neither catches.
- How static analysis found a real crash in this repository that 100+ tests missed.
- Reading a project's unwritten style from its code and its agent-instruction files.
- Public APIs, semantic versioning, deprecation, defaults and migrations.
- Why a new dependency is a big ask, and how version bounds protect the supply chain.
- A security checklist and the "docs in the same PR" rule.

## 1. Run exactly what CI runs, locally

Find the commands in `.github/workflows/*.yml`, CONTRIBUTING.md, a `Makefile` or `justfile`, or a
script. Projects increasingly ship one command for it: Hermes Agent has `just check` / `python scripts/check`
("every blocking lint check CI runs, with CI's pinned tools"); this repository has `./scripts/check.sh`:

```bash
#!/usr/bin/env bash
# Everything CI runs, locally. Run before every push: ./scripts/check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== ruff (lint)";  uvx ruff check .
echo "== mypy (types)"; uv run mypy hermes_lite
echo "== pytest";       uv run pytest -q
echo "All checks passed."
```

Its output on a clean checkout:

```
== mypy (types)
Success: no issues found in 63 source files
== pytest
148 passed in 52.08s
All checks passed.
```

About a minute. `set -euo pipefail` makes the script stop at the first failing step, so you see one
problem at a time. Compare it with `.github/workflows/ci.yml`: the same three steps, plus a matrix over
Python 3.11 and 3.13. The script runs on whatever Python you have, so if you use 3.13 features (or rely
on 3.13 behaviour), CI's 3.11 job is where you'll find out, unless you also run
`uv run --python 3.11 pytest -q` locally.

Install the project's hooks if it has them (`uvx pre-commit install` here; `python scripts/check --install-hook pre-push`
in Hermes). Hooks run the fast checks on every commit, so formatting and import-order mistakes never even
reach your branch.

Why it matters: a PR that fails lint wastes a CI run, puts a red mark on the PR, and costs a reviewer a
context switch to tell you something a machine already said. Some reviewers won't look at a PR until CI
is green.

## 2. Static analysis finds real bugs

### What the tools catch

A deliberately bad file:

```python
import os, json
from typing import Optional

def load(path: str) -> dict:
    try:
        data = json.load(open(path))
    except:
        pass
    return data

def label(n: Optional[int]) -> str:
    return "n=" + n
```

`ruff` with this repository's rule set (`E`, `F`, `W`, `B`, `I`):

```
bad.py:1:1: E401 [*] Multiple imports on one line
bad.py:1:1: I001 [*] Import block is un-sorted or un-formatted
bad.py:1:8: F401 [*] `os` imported but unused
bad.py:7:5: E722 Do not use bare `except`
Found 4 errors.
[*] 3 fixable with the `--fix` option.
```

`mypy`:

```
bad.py:12: error: Unsupported operand types for + ("str" and "int")  [operator]
bad.py:12: error: Unsupported operand types for + ("str" and "None")  [operator]
bad.py:12: note: Right operand is of type "int | None"
```

The linter finds style and local mistakes: unused imports, import order, a bare `except` (which also
swallows `KeyboardInterrupt` and `SystemExit`). The type checker finds a real crash: `"n=" + 5` raises
`TypeError` at runtime, and so does `"n=" + None`.

### What neither catches

Look at `load` again. If `json.load` raises, the bare `except` swallows it, and `return data` raises
`UnboundLocalError` because `data` was never assigned. Neither ruff (with these rules) nor mypy reports
it. Pyright would ("possibly unbound"), and so would a test that loads an invalid file. Tools have
different blind spots; none replaces tests, and tests don't replace them.

### The real example

Adding mypy to this repository found 10 type errors. Most were cosmetic: missing `Optional`, a list
typed too narrowly. One was the terminal timeout crash from lesson 31: `bytes + str` on a path the test
suite never reached, because the existing test's command printed nothing. That's the argument for type
checkers in one example: they check *every* path, including the ones nobody thought to test.

### The tool landscape

| Purpose | Python | JS/TS | Others |
|---|---|---|---|
| lint | ruff, flake8, pylint | eslint, biome | clippy, golangci-lint |
| format | ruff format, black | prettier, biome | rustfmt, gofmt |
| types | mypy, pyright | tsc | (the compiler) |
| security | bandit, ruff `S` rules, pip-audit | npm audit | cargo audit, govulncheck |

Use the project's tools, the project's versions (CI often pins them) and the project's configuration
(`[tool.ruff]` and `[tool.mypy]` in `pyproject.toml` here). Your editor's default ruleset is not the
project's.

**Never reformat files you didn't otherwise change.** A PR that reformats 40 files to fix one bug is
unreviewable: the real change is lost in noise, and it conflicts with every other open PR. If the
formatter wants to change lines you didn't touch, leave them, and if the project should be reformatted,
propose it separately.

## 3. Matching the project's style

Linters enforce a minimum. Reviewers enforce the rest, which is mostly "make it look like the code around
it". Before writing, read the neighbouring code and copy its patterns: naming, error handling, logging,
how config is read, where tests go, how long functions are.

Hermes Agent's AGENTS.md shows how specific this gets:

- error messages "name the actual cause and the remediation step", never the proximate symptom;
- "comments keep the WHY, cut the WHAT";
- "no defensive clutter: no wrappers or `try/except: pass` around code that cannot fail";
- complexity ratchets: new functions with cyclomatic complexity ≤ 20 and ≤ 300 lines, files ≤ 2,000 lines;
- "dispatch by table, not `if name ==` ladders";
- "a new config key or slash command ships with its docs".

This repository's CONTRIBUTING.md has its own: tools never raise into the agent loop (they return an
error the model can act on), error messages name the cause and the fix, comments explain why.

Two examples of the difference this makes:

```python
# Proximate symptom (rejected):
raise RuntimeError("request failed")

# Cause and remediation (house style):
raise RuntimeError("GROQ_API_KEY is not set. Get a free key at https://console.groq.com and export it.")
```

```python
# Comment says WHAT (noise):
# loop over the parts and decode them
# Comment says WHY (useful):
# TimeoutExpired can carry bytes even with text=True, so decode each part on its own.
```

None of these rules is universal. All of them are written down somewhere in the project, or visible in its
code. Reading them is the point.

## 4. Compatibility and change management

Once people use a project, every observable behaviour is something someone depends on.

- **Public API**: what users import, CLI flags, config keys, environment variables, file formats, HTTP
  endpoints. Changing it breaks people. **Add, don't change.** A new optional parameter with the old
  behaviour as default is compatible; renaming a parameter is not.
- **Deprecate before removing.** Keep the old name working for a release or two, with a warning:

```python
def word_count(text, unique=False, *, distinct=None):
    if distinct is not None:
        warnings.warn("distinct= is deprecated; use unique=", DeprecationWarning, stacklevel=2)
        unique = distinct
```

  `stacklevel=2` makes the warning point at the *caller's* line, which is the one they need to change.
- **Semantic versioning.** MAJOR.MINOR.PATCH: a breaking change bumps MAJOR, a backwards-compatible
  feature bumps MINOR, a fix bumps PATCH. Your PR description should say if it's breaking, because that
  decides the next version number. Conventional Commits encode this (`feat!:` or a `BREAKING CHANGE:` footer).
- **Defaults are behaviour.** Changing a default value breaks everyone who relied on it without setting it.
  It's a breaking change even though no signature changed.
- **Migrations.** If you change a stored format (a database schema, a config file, the session database
  from lesson 8), existing data must keep working: migrate it on startup, or read both formats.
- **CHANGELOG** entries for user-visible changes, under `[Unreleased]` ([Keep a Changelog](https://keepachangelog.com/)
  format). This repository's changelog records, for example, the terminal fix under `### Fixed` with the
  sentence "Found by mypy."

The lab's issue #3 tests exactly this: add `word_count(text, unique=True)` without changing what
`word_count(text)` returns.

## 5. Dependencies

Adding a dependency is a big ask. It's code the project must trust, keep updated, and ship to every user
forever. It can be abandoned, compromised (supply-chain attacks target popular packages), or conflict with
the user's other packages. Prefer the standard library or an existing dependency; if you need one, open an
issue first (this repository's CONTRIBUTING.md asks for that) and justify it in the PR: what it does, why
the standard library won't do, its maintenance status, its licence (lesson 28).

### Version bounds

<!-- figures: reference -->
```
requests>=2.31            # floor only: any future version, including 3.0 with breaking changes
requests>=2.31,<3         # floor and ceiling: compatible releases only
```
<!-- /figures -->

Hermes Agent requires the second form (`>=floor,<next_major`) plus a committed lockfile. The ceiling
stops a future major release, with breaking changes or a compromised publish, from being installed
automatically. The lockfile (`uv.lock` here) pins every transitive dependency to an exact version and
hash, so CI and every developer install exactly the same code, and a tampered package fails its hash check.

## 6. Security checklist for any change

- **Input reaching a shell.** Use `subprocess.run([...])` with an argument list and no shell; if a shell is
  unavoidable, `shlex.quote()` every interpolated value.
- **Paths.** Resolve (`Path.resolve()`) **before** access checks, so `..` and symlinks can't bypass them
  (lesson 22's `_within` does this).
- **Secrets.** Never logged, never in error messages, never in test fixtures or recorded HTTP cassettes.
- **New network calls.** Timeouts, TLS verification on, and opt-in if it's telemetry.
- **Deserialisation.** `yaml.safe_load`, never `yaml.load`; never `pickle` untrusted data.
- **Say so.** Note in the PR description when a change is security-relevant, so it gets the right review.

## 7. Documentation is part of the change

If you change behaviour a doc describes, update the doc in the same PR. Otherwise the docs drift, and
the next person follows instructions that no longer work. Hermes Agent enforces this with tests
(`test_docs_drift.py` fails when a config key ships without docs). In this repository each lesson names the
files it explains, and CONTRIBUTING.md says: "If you change code a lesson explains, update that lesson in
the same PR."

## Common mistakes

- **Pushing without running the checks**, letting CI find your lint errors.
- **Using your editor's linter settings** instead of the project's.
- **Drive-by reformatting** of untouched code.
- **Renaming a public parameter** or changing a default without a deprecation path.
- **A new dependency** without discussion, or without an upper bound.
- **Code changed, docs not.**
- **`try/except: pass`** to make an error go away.

## Key takeaways

- Run exactly what CI runs before pushing; install the hooks.
- Linters, type checkers and tests each catch bugs the others miss.
- Match the project's style; read its contributor and agent docs for the unwritten rules.
- Add, don't change; deprecate before removing; defaults are behaviour; say when it's breaking.
- Dependencies are long-term liabilities: justify them, bound them, lock them.
- Docs change in the same PR as the code they describe.

## Interview questions

1. **What's the value of a type checker in a well-tested codebase?** It checks every path, including ones
   no test reaches; in this repository it found a crash the suite missed.
2. **How do you change a public function's parameter name without breaking users?** Accept both for a
   deprecation period, warn on the old one with `DeprecationWarning` and `stacklevel=2`, document it,
   remove it in the next major version.
3. **Why is changing a default value a breaking change?** Callers relying on the default silently get new
   behaviour without changing their code.
4. **Why do some projects require upper bounds on dependencies and a lockfile?** To avoid automatically
   installing breaking or compromised releases, and to make builds reproducible and hash-verified.
5. **What would you check in a PR that adds a feature that runs shell commands?** No shell with interpolated
   input (argument lists), path resolution before checks, timeouts, no secrets in logs, tests, docs.

## Exercises

1. Run `./scripts/check.sh`, then introduce a type error and a lint error and watch each step fail. Fix them
   and confirm the script passes.
2. Run the bad file from section 2 through `pyright` (`uvx pyright bad.py`). Does it report the unbound
   variable? Write the test that would catch it.
3. Pick a function in this repository with an unclear error message and improve it in the house style (cause
   and remediation), as a one-commit PR to your own fork.
4. In the lab, implement issue #3 (`word_count(text, unique=True)`) without changing the default behaviour,
   and add a CHANGELOG entry.
5. Read Hermes Agent's dependency pinning section in CONTRIBUTING.md and explain why `>=1.2` alone is rejected
   while `>=1.2,<2` is accepted.

Next: [Lesson 33: The pull request lifecycle](33-pull-request-lifecycle.md)

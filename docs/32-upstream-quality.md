# Lesson 32: Meeting upstream quality bars

Every project has a bar, mostly enforced by CI and the rest by reviewers. Meet it before you ask
for review, and you'll be the contributor maintainers are happy to see.

## Run exactly what CI runs, locally

Find the commands in `.github/workflows/*.yml`, CONTRIBUTING.md, a `Makefile`/`justfile`, or a
script. Projects increasingly ship one command for it: Hermes has `just check` / `python scripts/check`
("every blocking lint check CI runs, with CI's pinned tools"); this repo now has `./scripts/check.sh`:

```bash
./scripts/check.sh      # ruff (lint + imports) → mypy (types) → pytest
```

Install the project's pre-commit / pre-push hooks if it has them (`uvx pre-commit install` here;
`python scripts/check --install-hook pre-push` in Hermes). Pushing a PR that fails lint wastes a
CI run and a reviewer's attention.

## Static analysis finds real bugs

Adding mypy to this repo found **10 type errors**. Most were cosmetic, but one was a real crash
(the terminal timeout bug, lesson 31) that the test suite had missed. That's the argument for type
checkers in one example. Know the tools:

| Purpose | Python | JS/TS | Others |
|---|---|---|---|
| lint | ruff, flake8, pylint | eslint, biome | clippy, golangci-lint |
| format | ruff format, black | prettier, biome | rustfmt, gofmt |
| types | mypy, pyright | tsc | (compiler) |
| security | bandit, ruff `S` rules, pip-audit | npm audit | cargo audit, govulncheck |

**Never reformat files you didn't otherwise change.** A PR that reformats 40 files to fix one bug
is unreviewable. If the formatter wants to change lines you didn't touch, leave them.

## Matching the project's style

Beyond the linters, read neighbouring code and copy its patterns: naming, error handling, logging,
how config is read, where tests go. Hermes's AGENTS.md shows how specific this gets:

- error messages "name the actual cause and the remediation step", never the proximate symptom;
- "comments keep the WHY, cut the WHAT";
- "no defensive clutter: no wrappers or `try/except: pass` around code that cannot fail";
- complexity ratchets: new functions cyclomatic complexity ≤ 20, ≤ 300 lines; files ≤ 2,000 lines;
- "dispatch by table, not `if name ==` ladders";
- "a new config key or slash command ships with its docs".

None of that is universal. All of it is in the docs if you read them. That's the point.

## Compatibility and change management

- **Public API** (what users import, CLI flags, config keys, file formats): changing it breaks
  people. Add, don't change; deprecate before removing (`warnings.warn(..., DeprecationWarning)`
  for a release or two).
- **Semantic versioning:** MAJOR breaks compatibility, MINOR adds features, PATCH fixes bugs. Your PR
  description should say if it's a breaking change.
- **Defaults are behaviour.** Changing a default value is a breaking change for everyone relying on it.
- **Migrations:** if you change a stored format (database schema, config), existing data must keep working.
- **CHANGELOG** entries for user-visible changes, under `[Unreleased]` (Keep a Changelog).

## Dependencies

Adding a dependency is a big ask: it's code the project must trust, update and ship forever.
Prefer the standard library or an existing dependency. If you must add one, justify it in the PR
and follow the pinning policy (Hermes requires upper bounds, `>=floor,<next_major`, and a
committed lockfile, for supply-chain safety).

## Security checklist for any change

- User or model input reaching a shell: `shlex.quote()` or, better, an argument list without a shell.
- Paths: resolve (`realpath`) **before** access checks, so symlinks can't bypass them.
- Secrets: never logged, never in error messages, never in test fixtures.
- New network calls: timeouts, TLS verification on, and an opt-in if it's telemetry.
- Say in the PR description when a change is security-relevant.

## Documentation is part of the change

If you change behaviour a doc describes, update the doc in the same PR. Hermes enforces it with
tests (`test_docs_drift.py` fails when a config key ships without docs). In this repo, each lesson
names the files it explains: change one, update the other.

## Exercises

1. Run `./scripts/check.sh`, then introduce a type error and a lint error and watch both fail.
2. Pick a function in this repo with no docstring and an unclear error message; improve both in
   the house style, as a one-commit PR to your own fork.
3. Read Hermes's dependency pinning section in CONTRIBUTING.md and explain why `>=1.2` alone is
   rejected while `>=1.2,<2` is accepted.

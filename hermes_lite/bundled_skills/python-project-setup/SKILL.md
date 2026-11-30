---
name: python-project-setup
description: Create a new Python project with uv, a package layout, pytest and a README
version: 1.0.0
metadata:
  hermes:
    category: python
---

# Python Project Setup

## When to Use
The user asks to start a new Python project, library or CLI tool.

## Procedure
1. Check uv is installed: `uv --version`. If not: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   (ask the user first, since this pipes a script into the shell).
2. Create the project: `uv init --package <name>` then `cd <name>`.
3. Add test tooling: `uv add --dev pytest`.
4. Create `tests/test_smoke.py` with one test that imports the package.
5. Run `uv run pytest -q` and confirm it passes.
6. Write a README.md with: one-line description, install (`uv sync`), usage, and how to run tests.
7. `git init && git add -A && git commit -m "Initial project skeleton"` if the user wants git.

## Pitfalls
- `uv init` without `--package` creates a flat script layout with no importable package.
- Run commands from the project root, or uv won't find `pyproject.toml`.

## Verification
`uv run pytest -q` passes and `uv run python -c "import <name>"` works.

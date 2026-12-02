# Contributing to Hermes Lite

Thanks for helping. This project is a course, so contributions that make it **more correct, clearer
or more useful for learners** are the most valuable. Please read this whole page first; it's short.

## Priorities

1. **Bug fixes** in the code or in what a lesson claims (wrong explanations count as bugs).
2. **Clarity**: a lesson or docstring that confused you is worth a PR.
3. **Tests** for behaviour that isn't covered yet.
4. **Exercises completed as features** (each lesson's "Exercises" section), with tests and docs.
5. New lessons: open an issue to discuss first.

## Development setup

```bash
git clone https://github.com/<you>/PiFromScratch && cd PiFromScratch
git remote add upstream https://github.com/Navaneeth-22/PiFromScratch
uv sync                          # Python 3.11+; installs dev tools (pytest, mypy, fastapi, httpx)
./scripts/check.sh               # ruff + mypy + pytest: exactly what CI runs
uvx pre-commit install           # optional: run the quick checks on every commit
```

No API key is needed for development: tests use `tests/fake_llm.py`, a scripted OpenAI-compatible
HTTP server.

## Where things live

`uv run hermes-lite repomap . --symbols` prints the map. In short: `hermes_lite/agent.py` is the
loop, `hermes_lite/tools/` holds one file per tool family (they self-register in
`tools/registry.py`), and each lesson in `docs/` names the files it explains. **If you change code
a lesson explains, update that lesson in the same PR.**

## Testing rules

- **Behaviour, not implementation.** Assert what the code does for a caller ("a 429 is retried
  and the answer comes back"), not how ("function X was called twice"). Don't read source files in tests.
- **No change-detector tests.** Don't assert exact counts or lists that are expected to grow
  (`assert len(tools) == 11`); assert the relationship you care about.
- **No real network.** Use the `fake_llm` fixture; it supports streaming, tool calls, errors with
  `Retry-After`, and embeddings.
- **Bug fixes need a regression test that fails without the fix.** Check it: stash the fix, run
  the test, see it fail.
- **Inject time and randomness** (`clock=`, `sleep=`, seeded RNGs) instead of sleeping in tests.
- Tests must not touch `~/.hermes-lite`; use `tmp_path` (the fixtures in `tests/conftest.py` do).

## Code style

- `ruff` (lint + import order) and `mypy` must pass; `./scripts/check.sh` runs both.
- Comments explain *why*, not *what*. This is a teaching codebase, so a short note on the design
  reason is welcome where a learner would wonder.
- Error messages name the cause and the fix ("GROQ_API_KEY is not set. Get a free key at ...").
- Tools never raise into the agent loop; return an error the model can act on.
- Keep dependencies minimal; discuss any new one in an issue first.

## Commits and pull requests

- Branch from the latest `upstream/main`: `fix/<short-name>`, `feat/...`, `docs/...`, `test/...`, `refactor/...`.
- [Conventional Commits](https://www.conventionalcommits.org/): `<type>(<scope>): <summary>`, e.g.
  `fix(rag): skip empty chunks when indexing`. Scopes: `agent`, `tools`, `rag`, `evals`,
  `security`, `server`, `mcp`, `docs`, `lessons`, `devtools`.
- One logical change per PR. No drive-by reformatting.
- Add a CHANGELOG.md entry under `[Unreleased]` for user-visible changes.
- Rebase onto `upstream/main` before asking for review; don't merge main into your branch.
- Fill in the PR template, including how you tested it.
- **AI-assisted contributions are welcome if you understand and have verified every line.**
  Say in the PR description which parts were AI-assisted. You are responsible for the result.

## Good first issues

Real, open improvements, each small and well-scoped:

- `skills.py`: support `platforms: [linux, macos]` frontmatter and hide non-matching skills (lesson 7, exercise 2).
- `cli.py`: add a `/cost` command summing tokens from this session's traces (lesson 5, exercise 1).
- `tools/files.py`: `read_file` should refuse binary files with a clear message (lesson 4, exercise 3).
- `evals/runner.py`: `--parallel N` for trials, respecting rate limits (lesson 20, exercise 3).
- `rag/knowledge.py`: merge adjacent chunks from the same file before returning results (lesson 18).
- `tracing.py`: `hermes-lite traces --stats` with p50/p95 latency per day (lesson 16, exercise 1).

Comment on the issue (or open one) before starting, so two people don't build the same thing.

## Security

Don't open public issues for vulnerabilities; see [SECURITY.md](SECURITY.md).

## License

By contributing you agree that your contributions are licensed under the MIT License.

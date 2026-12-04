# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · Versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Changed
- Every lesson (00-45) rewritten in depth: each now walks through the real code, shows real output from
  running it, works through the numbers, and adds common mistakes, key takeaways, answered interview
  questions and harder exercises. Claims that turned out to be wrong when checked against the code were
  corrected (for example: subagents get no `RunBudget`; a timed-out command's captured output can be `None`, not `b""`;
  a deferred `BEGIN` in the limiter and job queue causes lock errors rather than overspending).
- The retrieval benchmark (`rag/bench.py`) runs on a frozen snapshot corpus in `evals/retrieval/corpus/`,
  so editing lessons no longer changes lesson 19's benchmark numbers.

### Added
- Part 0, prerequisites: nine 30–40 minute modules (terminal and bash, git, Python core, Python for real programs,
  Python power tools, tooling/testing/debugging, HTTP/APIs/async, maths and numpy, SQL) in `docs/prereqs/`, each
  with a practice file in `prereqs/exercises/` graded by checks in `prereqs/tests/`, and reference solutions.
  `tests/test_prereqs.py` keeps the solutions passing and the exercises unsolved.
- Part 9, AI engineering on the job: lessons 46-54 on workflow patterns, multi-agent systems, prompt engineering
  and prompt management, guardrails and responsible AI, text-to-SQL, multimodal documents and voice, LLMOps,
  ML fundamentals, and the job landscape, with new modules `workflows.py`, `multiagent.py`, `prompts.py`,
  `guardrails.py`, `sql_agent.py`, `multimodal.py`, `experiments.py`, `datasets.py`, `fakes.py` and
  `internals/ml_basics.py`, and their tests.
- Part 8: scaling AI systems (lessons 36-45). New `scaling/` package (capacity planning and Erlang C,
  async batch runner, per-tenant limiter with shared stores, Deficit Round Robin fair queue, durable
  SQLite job queue with leases and fencing, GPU math, batching simulator, open/closed-loop load
  tester), `rag/quantize.py` (int8, binary, PQ) and `rag/ivf.py`, `internals/scaling_laws.py`.
  CLI: `hermes-lite capacity|gpu|batching|loadtest`.
- Agent: read-only tool batches run in parallel; `RunBudget` caps tokens, tool calls and time per turn.
- Part 7: open-source contribution lessons (28-35), `repo_map` tool and `hermes-lite repomap`,
  contribution practice lab (`hermes-lite lab init|advance`) with a maintainer bot.
- Contributor tooling: CONTRIBUTING.md, PR/issue templates, pre-commit config, `scripts/check.sh`, mypy in CI.

### Fixed
- `terminal`: a command that timed out after printing output crashed with `TypeError` (bytes + str). Found by mypy.

## [0.3.0] - 2026-12-02
### Added
- Parts 2-6: LLM internals, structured outputs, resilience, tracing, RAG (hybrid search, HNSW), agent evals,
  LLM-as-judge, security, MCP, HTTP serving, fine-tuning data, routing and caching; interview prep.

## [0.2.0] - 2026-11-30
### Added
- Part 1: the agent (lessons 0-12): tool loop, memory, skills, session search, learning loop, compression, subagents.

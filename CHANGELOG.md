# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · Versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Added
- Part 9: forward deployed engineering (lessons 46-57) and an FDE interview guide. New `fde/` package:
  ROI and break-even model, CSV data profiling and normalisers, PII detection with validation and
  reversible pseudonymisation, read-only SQL with an engine-level authorizer (plus `sql_schema` /
  `sql_query` agent tools), field-level extraction evals with consensus confidence and Wilson-bounded
  review thresholds, signed webhooks / idempotency / OAuth token cache, environment preflight checks,
  a hash-chained audit log with agent callbacks, pilot scorecards and status reports, and the
  Harbor Mutual practice engagement. CLI: `hermes-lite fde case|roi|profile|redact|sql|sql-eval|extract|score|preflight|audit|pilot`.
- `Dockerfile` (non-root, health check, config by environment) and an air-gapped `docker-compose.yml` with Ollama.
- `hermes-lite serve` serves a one-file demo UI at `/demo`.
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

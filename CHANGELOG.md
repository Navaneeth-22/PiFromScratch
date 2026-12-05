# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · Versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Added
- Part 14: forward deployed engineering (lessons 75-86) and an FDE interview guide. New `fde/` package, building on
  lessons 49 and 50: ROI and break-even model, CSV data profiling and normalisers, customer-specific PII
  pseudonymisation, read-only SQL with per-table and per-column permissions and the customer's data dictionary
  (plus `sql_schema` / `sql_query` agent tools), field-level extraction evals with consensus confidence and
  Wilson-bounded review thresholds, signed webhooks / idempotency / OAuth token cache, environment preflight checks,
  a hash-chained audit log with agent callbacks, pilot scorecards and status reports, and the Harbor Mutual practice
  engagement. CLI: `hermes-lite fde case|roi|profile|redact|sql|sql-eval|extract|score|preflight|audit|pilot`.
- `Dockerfile` (non-root, health check, config by environment) and an air-gapped `docker-compose.yml` with Ollama.
- `hermes-lite serve` serves a one-file demo UI at `/demo`.
- Interview prep for Parts 10-12: question bank §15 (questions 169-196: graph engineering, data engineering and
  vector databases, fine-tuning on private data), and weeks 15-20 of the study plan for those parts.
- P8 sections 7 and 8: gradients and gradient descent (logistic regression's gradient, mini-batches, per-example
  gradients, numerical gradient checks) and distributions and sampling (normal and Bernoulli, adding variances,
  noise for privacy, the bootstrap), with six new auto-graded exercises and two quiz questions.
- `tests/test_cross_references.py`: link labels must match the lesson they open, and every interview answer must
  cite lessons that exist and contain the code it names.

- Part 10, graph engineering (lessons 55-60, capstone 10): `hermes_lite/graph/`, a state-graph engine built from
  scratch with a LangGraph-style API (StateGraph, reducers, supersteps, joins, Send, Command, subgraphs, build-time
  validation, recursion limit), checkpointers (memory and SQLite) with resume, pending writes, history, update_state
  and forking, static and dynamic interrupts, retry policies, stream modes with live custom events, tracing and
  Mermaid output. `graph/patterns.py` builds ReAct (with step budgets, loop detection and a wrap-up node),
  plan-and-execute, reflection, routing, map-reduce, supervisor, handoffs and a deep-research agent on it.
  `python -m hermes_lite.graph` measures what the lessons quote; `tests/test_graph.py` has 29 tests.
- Part 11, data engineering and vector databases (lessons 61-64, capstone 11): `hermes_lite/data/` has an
  ingestion pipeline of pure, versioned stages with lineage and drop reasons, boilerplate learned by frequency,
  layered PII redaction (regexes plus known names), ACL metadata and incremental sync that propagates deletions;
  exact and MinHash/LSH near-duplicate detection, quality heuristics and data contracts; and dataset engineering
  (synthetic QA with filters and round-trip checks, Cohen's kappa, group, time and near-duplicate-aware splits,
  n-gram contamination). `rag/vectordb.py` is a small vector database with payload indexes, upserts, tombstones and
  compaction, pre-, post- and filtered search with a selectivity planner, tenant views, aliases and re-embedding
  migrations. `python -m hermes_lite.data` measures what the lessons quote; `tests/test_data.py` has 24 tests.
- Part 12, fine-tuning on private data (lessons 65-67, capstone 12): `corpus.chat_logs` generates support chats
  with ground truth; `data/sft.py` builds an SFT set (selection, credential drops, keyed HMAC pseudonyms with
  disjoint surrogate pools, ChatML template with assistant-only loss masks, length limits, canned-reply caps,
  first-fit-decreasing packing, lineage, dataset card); `data/privacy.py` has an n-gram language model, canary
  exposure, a loss-threshold membership-inference attack, DP-SGD and an approximate accountant; `data/ft_ops.py` has a
  per-slice release gate with paired bootstrap, LoRA adapter memory maths and erasure plans through lineage.
  `python -m hermes_lite.data.ft_demo` measures what the lessons quote; `tests/test_finetune_data.py` has 12 tests.
- Python in depth (P10-P15): iterators and generators, decorators and metaprogramming, asyncio, threads and
  processes, typing and pydantic, and internals with interview classics, each with exercises and tests.
- Capstones: one per part (1-10), built by the student from an empty repository and reviewed. Specs in
  `docs/capstones/` (PR review agent, GPT-2 inference engine, LLM gateway, FinanceBench RAG, eval and red-team
  harness, distil-serve-route, merged open-source PRs, agent job platform, document intake with a data flywheel,
  and a browser-agent or GRPO track), each with milestones and "done when" checks, a required measurement,
  stretch goals, review questions and a resume bullet. `REVIEWING.md` defines design check-ins, the hint ladder
  for getting unstuck, full reviews with a scored rubric and interview drill, and the report format;
  `SUBMISSION.md` is the template. `progress/` records reviews; `CLAUDE.md` tells Claude sessions to follow the
  process. The website shows each capstone at the end of its part, with a tutor that gives hints, not solutions.

### Changed
- Parts reordered by topic: graph engineering is now Part 10 (lessons 55-60, capstone 10), right after the workflow
  and multi-agent lessons it builds on; data engineering and vector databases Part 11 (lessons 61-64, capstone 11);
  fine-tuning on private data Part 12 (lessons 65-67, capstone 12); and frontier engineering Part 13 (lessons
  68-74, capstone 13). Files, links, lesson and capstone references were renumbered to match.
- Lesson 27 is now "Extension projects": smaller projects on the course codebase, distinct from the capstones.
- Every result quoted from lesson 13 on is labelled with where it came from (measured, synthetic, simulated, toy
  model, analytical, illustrative, worked, reference), and simulated figures repeated in prose, key takeaways,
  interview answers and quiz explanations say so. `devtools/lesson_check.py` enforces it, and checks the numbers in
  each result block against the output of the demo that produces them; `devtools/lesson_demos.py` reproduces the
  tables of lessons that had no demo (`python -m hermes_lite.devtools.lesson_demos 41`).
- Every lesson (00-45) rewritten in depth: each now walks through the real code, shows real output from
  running it, works through the numbers, and adds common mistakes, key takeaways, answered interview
  questions and harder exercises. Claims that turned out to be wrong when checked against the code were
  corrected (for example: a timed-out command's captured output can be `None`, not `b""`;
  a deferred `BEGIN` in the limiter and job queue causes lock errors rather than overspending).
- The retrieval benchmark (`rag/bench.py`) runs on a frozen snapshot corpus in `evals/retrieval/corpus/`,
  so editing lessons no longer changes lesson 19's benchmark numbers.

### Added
- Part 13, frontier engineering: lessons 68-74 on context engineering, reasoning models, computer-use and browser
  agents, sandboxing, RL post-training with GRPO, red-teaming and the failure-to-regression loop, and provider APIs
  and remote MCP. New modules `context_engineering.py`, `reasoning.py`, `computer_use.py`, `sandbox.py` (Docker and
  bubblewrap backends, `HERMES_SANDBOX`), `providers.py`, `internals/grpo.py`, `evals/redteam.py` (36-task suite in
  `evals/redteam/`) and `evals/from_traces.py`. `HERMES_REASONING_EFFORT` sends reasoning parameters to the provider.
- Lesson 41: prefix caching, chunked prefill and speculative decoding (`scaling/inference_opt.py`); MoE, MLA, FP8
  and H200/B200/MI300X presets in `scaling/gpu_math.py`.
- Eval suite grown from 8 to 50 tasks; 22 carry reference solutions that `tests/test_eval_tasks.py` runs through
  the graders (checks must fail on the starting files and pass on the reference). New checks `answer_not_contains`,
  `tool_not_used`, `memory_not_contains`.
- Interview preparation: DSA for AI engineers (17 problems with solutions in `internals/dsa.py` and tests), 16 bug
  postmortems with re-break drills, a behavioural story-bank guide, a take-home and work-trial guide, mock interview
  scripts with rubrics, question bank §14 (Part 13), and a 16-week study plan.
- Course site: Part 13 lessons and quizzes, and the new interview pages.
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
- Question bank §14 and three bug-story links still used the frontier lessons' numbers from before the reorder
  (55-61 instead of 68-74).
- Lesson numbers that had drifted from the code, found by the new check: the FP8 70B serving cost (lesson 41,
  $0.40 vs $0.81 per 1M, was $0.35 vs $0.69), binary and PQ m=8 recall (40), the paired-bootstrap interval (20,
  [−12, +20], was [−12, +24]), a squared singular value (25), GPU counts rounded down (45, now 55 H100s), and the
  noise sensitivity of the scaling-law fit (44: seeds 1-4 move the floor far more than the one seed shown).
- Compression could never run inside one long autonomous turn (no later user message to cut at); it now falls back
  to an assistant boundary and clears old tool results when the kept tail is still too big.
- `repair_history` put tool results before their calls once two turns had been interrupted.
- Knowledge base: indexing a second folder deleted the first; a string-prefix check swept sibling folders
  (`docs` vs `docs2`); FTS5 deletes passed the wrong text and corrupted the index after edit-then-delete. Old
  indexes are migrated.
- Skill writes are screened for persistent prompt injection like memory writes, and agent-written skills are
  marked as unreviewed.
- Subagents share the parent's token budget instead of each getting a fresh one.
- Server: per-user tokens (`HERMES_SERVER_TOKENS`) with isolated sessions, memory and workspaces; a cached agent is
  rebuilt when another replica has added messages to its session.
- Structured outputs send a strict-mode-compatible schema, and a rejected format steps down one mode at a time.
- The tenant limiter charges token overruns as debt instead of forgiving them.
- Open-loop load tests time requests from their scheduled arrival and count dropped requests as errors.
- The half-open circuit breaker admits one expiring trial instead of every caller.
- MCP tool and parameter descriptions are screened for injected instructions.
- Quizzes: the correct option was the longest in 206 of 224 questions and the site's shuffle was biased; distractors
  were rewritten, the shuffle is Fisher-Yates, and `tests/test_quizzes.py` guards the distribution.
- `tests/test_regressions.py` reproduces each bug above; `docs/interview/bug-stories.md` explains them.
- `terminal`: a command that timed out after printing output crashed with `TypeError` (bytes + str). Found by mypy.

## [0.3.0] - 2026-12-02
### Added
- Parts 2-6: LLM internals, structured outputs, resilience, tracing, RAG (hybrid search, HNSW), agent evals,
  LLM-as-judge, security, MCP, HTTP serving, fine-tuning data, routing and caching; interview prep.

## [0.2.0] - 2026-11-30
### Added
- Part 1: the agent (lessons 0-12): tool loop, memory, skills, session search, learning loop, compression, subagents.

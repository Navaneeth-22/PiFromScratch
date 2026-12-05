# ☤ Hermes Lite

**Build a self-improving AI agent from scratch in Python, take it to production depth, then learn
to contribute to real open-source projects like Hermes Agent, to scale AI systems to millions
of users, and to deploy them inside a customer's business as a forward deployed engineer. 15 quick
prerequisite modules, 87 lessons, 13 capstone projects you build yourself, and interview prep.**

Hermes Lite re-implements the core ideas of [Hermes Agent](https://github.com/NousResearch/hermes-agent)
by Nous Research: an agent that works in your terminal, **remembers you across sessions**, **writes
its own skills**, **searches its past conversations** and **delegates to subagents**. Then it adds
what real systems and interviews need: LLM internals, structured outputs, retries and fallbacks,
tracing, hybrid RAG with a from-scratch HNSW index, an eval harness with proper statistics,
LLM-as-judge, prompt-injection defenses, an MCP client, an HTTP API with SSE streaming, fine-tuning
data pipelines, and cost routing. Part 7 teaches open-source contribution: reading large codebases,
git for contributors, debugging and testing other people's code, the PR lifecycle, a map of the real
Hermes Agent codebase, and a local practice lab with a strict maintainer bot. Part 8 covers scaling:
capacity planning and queueing, async concurrency, multi-tenant rate limits and fair scheduling,
durable job queues, vector compression and IVF, GPU serving and continuous batching, agent budgets,
load testing against SLOs, and scaling laws. Part 9 covers what AI engineering jobs ask for beyond that: workflow
patterns and multi-agent systems, prompt engineering and management, guardrails and responsible AI, text-to-SQL,
multimodal documents and voice, LLMOps (A/B tests, feedback, drift), classical ML fundamentals, and a map of the job
market. Part 10 covers graph engineering: a LangGraph-style engine built from scratch (supersteps, reducers, joins,
map-reduce, checkpoints with resume and time travel, human-in-the-loop interrupts), loop engineering, and agent
architectures as graphs, measured. Part 11 covers data engineering for AI: ingestion pipelines with lineage, PII
redaction and permissions, incremental sync with deletions, MinHash dedup and quality filters, vector databases
(filtered search, tombstones, multi-tenancy, re-embedding migrations), and leak-free eval datasets. Part 12 covers
fine-tuning on private data: de-identified SFT sets with keyed pseudonyms, loss masks and lineage, memorisation
measured with canaries and membership inference, DP-SGD, release gates by slice, multi-LoRA serving and deletion
requests. Part 13 covers the frontier topics 2026 interviews probe: context engineering, reasoning models,
computer-use agents, sandboxing, RL post-training (GRPO, built and measured), red-teaming, and provider APIs and
remote MCP. Part 14 is a forward deployed engineering (FDE) track: discovery and business cases, messy
customer data, PII governance, text-to-SQL on a customer's database, document extraction you can trust,
integrations, deploying into a customer's VPC, security reviews and audit logs, demos, pilots, and a full simulated
customer engagement to practise on.

- Runs on **free** model APIs (Groq, Gemini, OpenRouter) or fully offline with Ollama.
- Every lesson is runnable code + a guide in [`docs/`](docs/) with interview questions and exercises.
- **540 tests**, ruff and mypy in CI; tests run against a scripted fake OpenAI-compatible server: no API key, no network.
- **Honest numbers.** Every result a lesson quotes says where it came from: *measured*, *synthetic data*,
  *simulated* (rates set in code), *toy model*, *analytical*, *illustrative*, *worked* arithmetic or a named
  *reference*. Most of these lessons run on fake models and generated data, so treat their numbers as showing how a
  method behaves, not as benchmarks. `tests/test_lesson_numbers.py` reruns the code behind every quoted table and fails
  if a lesson drifts from it (`uv run python -m hermes_lite.devtools.lesson_check`).
- Plain Python, few dependencies (`openai`, `pyyaml`, `numpy`, `pydantic`; `fastapi` for serving).

> Independent educational project, not affiliated with Nous Research. Hermes Agent is MIT-licensed;
> this follows its design (`AIAgent.run_conversation`, `MEMORY.md`/`USER.md`, `SKILL.md`,
> `session_search`), but every line is written from scratch.

## Learn it interactively

**[Hermes Lite Academy](https://claude.ai/artifact/KNQVHYuQ9y6PkrSfR4M167)** is the course as a website:
every lesson, hands-on labs (agent loop stepper, BPE tokenizer, sampling, cost curves, backoff,
RRF, pass@k, prompt injection, git bisect), quizzes, private progress tracking, and a Claude tutor
beside each lesson. The site's source is in [`site/`](site/). For long open-ended sessions, set up
a [Claude Project](docs/claude-project.md) with the repository as knowledge.

## Quickstart

```bash
git clone https://github.com/Navaneeth-22/PiFromScratch && cd PiFromScratch
uv sync                                    # or: pip install -e ".[server]"
uv run pytest                              # everything passes without a key

export GROQ_API_KEY=...                    # free: https://console.groq.com/keys  (others: docs/00-setup.md)
uv run hermes-lite                         # chat with the agent
uv run hermes-lite -q "what's in this directory?"
```

Fully offline instead: install [Ollama](https://ollama.com), `ollama pull qwen3:8b`, `export HERMES_PROVIDER=ollama`.

```bash
uv run hermes-lite index docs/ && uv run hermes-lite search "circuit breaker"   # RAG
uv run hermes-lite eval run evals/tasks -n 3                                     # agent evals
uv run hermes-lite serve                                                         # HTTP API with SSE
uv run hermes-lite traces                                                        # what happened in the last turn
uv run hermes-lite export sft.jsonl                                              # fine-tuning data
uv run hermes-lite repomap ~/code/some-big-repo                                  # orient in any codebase
uv run hermes-lite lab init ~/oss-lab                                            # contribution practice lab
uv run hermes-lite fde case ~/harbor                                             # FDE practice engagement (Part 14)
uv run hermes-lite fde profile ~/harbor/claims_export.csv                        # profile a customer's data export
./scripts/check.sh                                                               # everything CI runs
```

## The course

### Part 0: Prerequisites and Python in depth (optional, about 12 hours in total)
Short refreshers on the skills every lesson assumes, each with a practice file graded by automated checks
(`uv run pytest prereqs/tests/test_p1_bash.py`). Skip any you already know. [How they work](docs/prereqs/README.md).

| # | Module | Practice |
|---|---|---|
| P1 | [The terminal and bash](docs/prereqs/p1-terminal.md) | `prereqs/exercises/p1_bash.sh` |
| P2 | [Git essentials](docs/prereqs/p2-git.md) | `prereqs/exercises/p2_git.sh` |
| P3 | [Python core: functions and data](docs/prereqs/p3-python-core.md) | `prereqs/exercises/p3_python.py` |
| P4 | [Python for real programs: classes, exceptions, files, JSON](docs/prereqs/p4-python-programs.md) | `prereqs/exercises/p4_programs.py` |
| P5 | [Python power tools: generators, decorators, context managers, regex](docs/prereqs/p5-python-power-tools.md) | `prereqs/exercises/p5_power_tools.py` |
| P6 | [Tooling, testing and debugging](docs/prereqs/p6-tooling-testing.md) | `prereqs/exercises/p6_testing.py` |
| P7 | [HTTP, APIs and async](docs/prereqs/p7-http-apis.md) | `prereqs/exercises/p7_http.py` |
| P8 | [Maths and numpy for AI engineers](docs/prereqs/p8-math-numpy.md) | `prereqs/exercises/p8_math.py` |
| P9 | [SQL in 40 minutes](docs/prereqs/p9-sql.md) | `prereqs/exercises/p9_sql.py` |
| **Python in depth** | *interview-level Python, about 6 more hours* | |
| P10 | [Iteration in depth: iterators, generators, send/close, yield from, async generators](docs/prereqs/p10-iteration.md) | `prereqs/exercises/p10_iteration.py` |
| P11 | [Decorators, closures and functools in depth: async-aware decorators, tool schemas from hints](docs/prereqs/p11-decorators.md) | `prereqs/exercises/p11_decorators.py` |
| P12 | [asyncio in depth: tasks, TaskGroup, cancellation, timeouts, queues, hedging](docs/prereqs/p12-asyncio.md) | `prereqs/exercises/p12_asyncio.py` |
| P13 | [Concurrency and parallelism: threads, locks, processes, the GIL, contextvars](docs/prereqs/p13-concurrency.md) | `prereqs/exercises/p13_concurrency.py` |
| P14 | [Type hints and data modelling: Protocol, TypedDict, Annotated, dataclasses, pydantic](docs/prereqs/p14-typing.md) | `prereqs/exercises/p14_typing.py` |
| P15 | [Python internals, performance and interview classics](docs/prereqs/p15-internals.md) | `prereqs/exercises/p15_internals.py` |

### Part 1: Build the agent
| # | Lesson | Code |
|---|---|---|
| 0 | [Setup: free providers](docs/00-setup.md) | `config.py` |
| 1 | [Talk to a model](docs/01-hello.md) | `lessons/01_hello.py` |
| 2 | [Chat, context, streaming](docs/02-chat.md) | `lessons/02_chat.py` |
| 3 | [The agent loop](docs/03-agent-loop.md) | `lessons/03_agent_loop.py` |
| 4 | [Tools and the registry](docs/04-tools.md) | `tools/` |
| 5 | [AIAgent and the CLI](docs/05-agent.md) | `agent.py`, `llm.py`, `prompt_builder.py`, `cli.py` |
| 6 | [Persistent memory](docs/06-memory.md) | `memory.py` |
| 7 | [Skills](docs/07-skills.md) | `skills.py` |
| 8 | [Sessions and search](docs/08-sessions.md) | `sessions.py` |
| 9 | [The learning loop](docs/09-learning-loop.md) | `review.py` |
| 10 | [Context compression](docs/10-compression.md) | `compression.py` |
| 11 | [Subagents](docs/11-subagents.md) | `tools/delegate_tool.py` |
| 12 | [Recap and roadmap](docs/12-next-steps.md) | |
| C1 | [**Capstone:** a PR review agent that learns your team's conventions](docs/capstones/01-pr-review-agent.md) | your repo |

### Part 2: How LLMs work
| # | Lesson | Code |
|---|---|---|
| 13 | [LLM internals: BPE, attention, KV cache, sampling, cost math](docs/13-llm-internals.md) | `internals/` |
| C2 | [**Capstone:** a GPT-2 inference engine from scratch](docs/capstones/02-inference-engine.md) | your repo |

### Part 3: Production engineering
| # | Lesson | Code |
|---|---|---|
| 14 | [Structured outputs: validate and repair](docs/14-structured-outputs.md) | `structured.py` |
| 15 | [Resilience: backoff, circuit breakers, rate limits, fallbacks](docs/15-resilience.md) | `resilience.py` |
| 16 | [Observability: tracing an agent](docs/16-observability.md) | `tracing.py` |
| C3 | [**Capstone:** an LLM gateway: reliable, observable, OpenAI-compatible](docs/capstones/03-llm-gateway.md) | your repo |

### Part 4: Retrieval
| # | Lesson | Code |
|---|---|---|
| 17 | [RAG foundations: chunking, embeddings, vector search](docs/17-rag-foundations.md) | `rag/chunking.py`, `rag/embeddings.py`, `rag/knowledge.py` |
| 18 | [Hybrid search, HNSW from scratch, reranking, query rewriting](docs/18-advanced-retrieval.md) | `rag/hnsw.py`, `rag/rerank.py` |
| 19 | [Evaluating RAG](docs/19-rag-evaluation.md) | `rag/metrics.py`, `rag/bench.py` |
| C4 | [**Capstone:** a financial filings analyst, measured on FinanceBench](docs/capstones/04-filings-rag.md) | your repo |

### Part 5: Quality and safety
| # | Lesson | Code |
|---|---|---|
| 20 | [Agent evals: pass@k, pass^k, bootstrap, graders](docs/20-agent-evals.md) | `evals/runner.py`, `evals/stats.py`, `evals/tasks/` |
| 21 | [LLM-as-judge and calibration](docs/21-llm-as-judge.md) | `evals/judge.py` |
| 22 | [Security: prompt injection, permissions, secrets](docs/22-security.md) | `security.py` |
| C5 | [**Capstone:** an eval and red-team harness that gates CI](docs/capstones/05-eval-redteam-harness.md) | your repo |

### Part 6: Platform
| # | Lesson | Code |
|---|---|---|
| 23 | [MCP client and server from scratch](docs/23-mcp.md) | `mcp_client.py`, `examples/mcp_demo_server.py` |
| 24 | [Serving: HTTP, SSE, concurrency](docs/24-serving.md) | `server.py` |
| 25 | [Fine-tuning: when, LoRA, training data](docs/25-fine-tuning.md) | `trajectories.py`, `internals/lora.py` |
| 26 | [Cost and latency: caching, routing, cascades](docs/26-cost-routing-caching.md) | `routing.py` |
| 27 | [Extension projects for the course codebase](docs/27-capstone.md) | yours |
| C6 | [**Capstone:** distil a frontier model into a small one, serve it, route between them](docs/capstones/06-distill-serve-route.md) | your repo |

### Part 7: Open source contribution
| # | Lesson | Code |
|---|---|---|
| 28 | [How open source works: roles, licences, CLA/DCO, what maintainers want](docs/28-how-open-source-works.md) | |
| 29 | [Reading an unfamiliar codebase](docs/29-reading-codebases.md) | `devtools/repo_map.py` |
| 30 | [Git and GitHub for contributors: fork flow, rebase, bisect, conflicts](docs/30-git-for-contributors.md) | |
| 31 | [Debugging and testing someone else's code](docs/31-debugging-and-testing.md) | |
| 32 | [Meeting upstream quality bars: lint, types, compatibility, security](docs/32-upstream-quality.md) | `scripts/check.sh` |
| 33 | [The pull request lifecycle](docs/33-pull-request-lifecycle.md) | |
| 34 | [Contributing to Hermes Agent](docs/34-contributing-to-hermes.md) | |
| 35 | [The contribution lab + 30 days to your first merged PRs](docs/35-contribution-lab.md) | `devtools/oss_lab.py` |
| C7 | [**Capstone:** three merged pull requests in real projects](docs/capstones/07-open-source-prs.md) | upstream |

### Part 8: Scaling AI systems
| # | Lesson | Code |
|---|---|---|
| 36 | [Capacity planning: Little's law, TPM, cost, queueing](docs/36-capacity-planning.md) | `scaling/capacity.py`, `hermes-lite capacity` |
| 37 | [Async concurrency and backpressure](docs/37-async-concurrency.md) | `scaling/async_runner.py` |
| 38 | [Multi-tenant rate limiting and fair scheduling](docs/38-rate-limits-fairness.md) | `scaling/limiter.py`, `scaling/fair_queue.py` |
| 39 | [Queues and durable long-running work](docs/39-queues-durable-work.md) | `scaling/jobs.py` |
| 40 | [Retrieval at scale: quantization, IVF, sharding](docs/40-retrieval-at-scale.md) | `rag/quantize.py`, `rag/ivf.py` |
| 41 | [Self-hosted inference: GPUs, batching, the KV cache](docs/41-self-hosted-inference.md) | `scaling/gpu_math.py`, `scaling/inference_sim.py` |
| 42 | [Scaling the agent: parallel tools, budgets, stateless serving](docs/42-scaling-agents.md) | `agent.py` |
| 43 | [SLOs, load testing and finding the limit](docs/43-slos-load-testing.md) | `scaling/loadtest.py`, `hermes-lite loadtest` |
| 44 | [Scaling laws and test-time compute](docs/44-scaling-laws-test-time-compute.md) | `internals/scaling_laws.py` |
| 45 | [Case study: Hermes Lite for a million users](docs/45-case-study-scaling.md) | all of the above |
| C8 | [**Capstone:** a durable, fair, load-tested agent job platform](docs/capstones/08-agent-job-platform.md) | your repo |

### Part 9: AI engineering on the job
| # | Lesson | Code |
|---|---|---|
| 46 | [Workflow patterns: chains, routers, parallel steps, human approval](docs/46-workflow-patterns.md) | `workflows.py` |
| 47 | [Multi-agent systems](docs/47-multi-agent-systems.md) | `multiagent.py` |
| 48 | [Prompt engineering and prompt management](docs/48-prompt-engineering.md) | `prompts.py`, `prompt_library/` |
| 49 | [Guardrails, PII and responsible AI](docs/49-guardrails.md) | `guardrails.py` |
| 50 | [Text-to-SQL and structured-data agents](docs/50-text-to-sql.md) | `sql_agent.py` |
| 51 | [Multimodal: documents, images and voice](docs/51-multimodal.md) | `multimodal.py` |
| 52 | [LLMOps: experiments, feedback, data flywheel, drift](docs/52-llmops.md) | `experiments.py` |
| 53 | [ML fundamentals for AI engineers](docs/53-ml-fundamentals.md) | `internals/ml_basics.py` |
| 54 | [The AI engineering landscape and job-skills map](docs/54-ai-engineering-landscape.md) | none |
| C9 | [**Capstone:** document intake with human review and a data flywheel](docs/capstones/09-document-intake.md) | your repo |

### Part 10: Graph engineering
| # | Lesson | Code |
|---|---|---|
| 55 | [From agent loops to state graphs: loop engineering, supersteps, validation](docs/55-loops-to-graphs.md) | `graph/engine.py` |
| 56 | [State, reducers and supersteps: joins, Send, Command, subgraphs](docs/56-state-and-supersteps.md) | `graph/state.py` |
| 57 | [Checkpoints and durable execution: resume, idempotency, time travel](docs/57-checkpoints-and-durability.md) | `graph/checkpoint.py` |
| 58 | [Human in the loop: interrupts, the re-run rule, approval design](docs/58-human-in-the-loop.md) | `graph/engine.py` |
| 59 | [Agent architectures as graphs, measured](docs/59-architectures-as-graphs.md) | `graph/patterns.py` |
| 60 | [Graphs in production, frameworks, and a deep-research agent](docs/60-production-graphs.md) | `graph/patterns.py` |
| C10 | [**Capstone:** a durable research agent on your own graph engine](docs/capstones/10-graph-agent.md) | your repo |

### Part 11: Data engineering and vector databases
| # | Lesson | Code |
|---|---|---|
| 61 | [Ingestion pipelines: stages, lineage, PII, permissions, incremental sync](docs/61-ingestion-pipelines.md) | `data/ingest.py` |
| 62 | [Deduplication and quality filtering: MinHash, LSH, heuristics, data contracts](docs/62-dedup-and-quality.md) | `data/dedup.py`, `data/quality.py` |
| 63 | [Vector databases: filtered search, updates, tenancy, migrations](docs/63-vector-databases.md) | `rag/vectordb.py` |
| 64 | [Building datasets: synthetic QA, labels, leak-free splits, contamination](docs/64-datasets.md) | `data/datasets_eng.py` |
| C11 | [**Capstone:** a permission-aware company knowledge pipeline](docs/capstones/11-knowledge-pipeline.md) | your repo |

### Part 12: Fine-tuning on private data
| # | Lesson | Code |
|---|---|---|
| 65 | [From company data to a fine-tuning set: selection, keyed pseudonyms, loss masks, packing, lineage](docs/65-private-finetuning-data.md) | `data/sft.py` |
| 66 | [Memorisation, privacy attacks and differential privacy](docs/66-memorisation-and-privacy.md) | `data/privacy.py` |
| 67 | [Shipping, serving and governing private fine-tunes: gates, multi-LoRA, deletion](docs/67-shipping-private-finetunes.md) | `data/ft_ops.py` |
| C12 | [**Capstone:** a private-data fine-tune, from raw logs to a gated adapter](docs/capstones/12-private-finetune.md) | your repo |

### Part 13: Frontier engineering
| # | Lesson | Code |
|---|---|---|
| 68 | [Context engineering: budgets, cache-friendly ordering, offloading, tool selection](docs/68-context-engineering.md) | `context_engineering.py` |
| 69 | [Reasoning models in production](docs/69-reasoning-models.md) | `reasoning.py` |
| 70 | [Computer-use and browser agents](docs/70-computer-use-agents.md) | `computer_use.py` |
| 71 | [Sandboxing agents: Docker, bubblewrap, egress allowlists](docs/71-sandboxing.md) | `sandbox.py` |
| 72 | [RL post-training and GRPO](docs/72-rl-post-training.md) | `internals/grpo.py` |
| 73 | [Red-teaming and the failure-to-regression loop](docs/73-red-teaming.md) | `evals/redteam.py`, `evals/from_traces.py` |
| 74 | [Provider APIs, agent SDKs and remote MCP](docs/74-provider-apis-and-sdks.md) | `providers.py` |
| C13 | [**Capstone:** a sandboxed browser agent, or GRPO from scratch (choose a track)](docs/capstones/13-frontier-agent-or-rl.md) | your repo |

### Part 14: Forward deployed engineering
| # | Lesson | Code |
|---|---|---|
| 75 | [The forward deployed engineer: the role, the engagement lifecycle](docs/75-the-fde-role.md) | |
| 76 | [Discovery, scoping and the business case](docs/76-discovery-scoping.md) | `fde/roi.py`, `hermes-lite fde roi` |
| 77 | [Messy customer data: profiling and normalising](docs/77-messy-data.md) | `fde/profiling.py`, `hermes-lite fde profile` |
| 78 | [Personal data and data governance](docs/78-pii-governance.md) | `fde/pii.py`, `hermes-lite fde redact` |
| 79 | [Agents over customer databases](docs/79-sql-on-customer-data.md) | `fde/sql.py`, `tools/sql_tool.py` |
| 80 | [Document extraction in production: field evals, confidence, routing](docs/80-document-extraction.md) | `fde/extraction.py`, `hermes-lite fde extract\|score` |
| 81 | [Integrating with customer systems: webhooks, idempotency, OAuth](docs/81-integrations.md) | `fde/integrations.py` |
| 82 | [Deploying into the customer's environment](docs/82-deployment.md) | `Dockerfile`, `docker-compose.yml`, `fde/preflight.py` |
| 83 | [Security reviews and audit trails](docs/83-security-audit.md) | `fde/audit.py` |
| 84 | [Prototypes and demos](docs/84-prototypes-demos.md) | `fde/demo.html` (served at `/demo`) |
| 85 | [Pilots, adoption and stakeholders](docs/85-pilots-adoption.md) | `fde/pilot.py`, `hermes-lite fde pilot` |
| 86 | [Capstone: the Harbor Mutual engagement](docs/86-capstone-engagement.md) | `fde/case.py`, `hermes-lite fde case` |

Lesson 41 also gained prefix caching, chunked prefill and speculative decoding (`scaling/inference_opt.py`) and
MoE, MLA and FP8 serving maths (`scaling/gpu_math.py`).

### Capstones: build it yourself
Parts 1-13 each end with a capstone that you build on your own (Part 14 ends with lesson 86's simulated customer engagement), from an empty repository, with no
starter code: a real project with a measured result, designed to stand out on a resume. You submit
it, and a Claude session reviews it: it runs your code, reproduces your numbers, scores it against
a rubric, and drills you with interview questions about your own code. When you're stuck you get
graded hints rather than answers. Start with [the capstones guide](docs/capstones/README.md) and
[how reviews and help work](docs/capstones/REVIEWING.md); your reviews are tracked in
[`progress/`](progress/README.md).

### Interview prep
[Study plan](docs/interview/README.md) · [FDE interview guide](docs/interview/fde.md) · [Question bank (~196 Q&A)](docs/interview/questions.md) ·
[System design (8 worked designs)](docs/interview/system-design.md) · [20 coding drills](docs/interview/coding-drills.md) ·
[DSA for AI engineers](docs/interview/dsa-for-ai-engineers.md) · [16 bug postmortems](docs/interview/bug-stories.md) ·
[Behavioural story bank](docs/interview/behavioural.md) · [Take-homes and work trials](docs/interview/take-home-guide.md) ·
[Mock interviews with rubrics](docs/interview/mock-interviews.md)

## Architecture

```mermaid
flowchart TD
    UI["cli.py (REPL) · server.py (HTTP + SSE)"] -->|user message| AG

    subgraph AG["AIAgent.run_conversation (agent.py)"]
        direction TB
        P["prompt_builder: SOUL + security + memory snapshot + skills index + AGENTS.md (frozen per session)"]
        L{{"loop: call model → tool calls? → policy → dispatch → redact → spotlight → append"}}
        C["compression.py: summarise the middle when the context fills"]
        P --> L
        C --> L
    end

    L -->|chat completions| RL["resilience.py: retries + jitter, circuit breaker, rate limit, provider fallback"]
    RL --> LLM["any OpenAI-compatible API: Groq · Gemini · OpenRouter · Ollama"]
    L --> SEC["security.py: permission policy (allow/ask/deny), redaction, spotlighting"]
    SEC --> REG["tools/registry.py"]
    REG --> T1["terminal · read_file · write_file · patch · search_files"]
    REG --> T2["memory"] --> MEM[("MEMORY.md / USER.md")]
    REG --> T3["skills_list · skill_view · skill_manage"] --> SK[("skills/*/SKILL.md")]
    REG --> T4["session_search"] --> DB[("state.db: SQLite + FTS5")]
    REG --> T5["knowledge_search"] --> KB[("knowledge.db: BM25 + vectors, RRF")]
    REG --> T6["mcp__server__tool"] --> MCP["MCP servers (stdio JSON-RPC)"]
    REG --> T7["delegate_task"] -->|fresh AIAgent per task| AG
    AG -->|every message| DB
    AG -.->|after complex turns| REV["review.py: background fork saves memories & skills"]
    AG -.->|spans| TR["tracing.py → traces/*.jsonl"]
    EV["evals/: harness, stats, judge"] -.->|drives| AG
```

What the agent knows about you is plain files you can read and edit, under `~/.hermes-lite/`:
`SOUL.md` (personality), `memories/MEMORY.md` and `memories/USER.md`, `skills/<name>/SKILL.md`,
`state.db` (all sessions), `knowledge.db` (your indexed docs), `traces/` (spans), `mcp.json`,
`permissions.yaml`.

## Design decisions (and the lesson that explains each)

- **The loop is tiny; tools carry the weight.** New abilities are new tool files; the loop never changes. (3-5)
- **Tools never raise.** Every failure becomes an error the model can read and fix. (4)
- **The system prompt is frozen per session** so the prompt cache stays valid; agent loops cost O(n²) without it. (5, 13)
- **Memory is small on purpose.** A hard limit forces curation; nothing is dropped silently. (6)
- **Skills load progressively**: one line each in the prompt, full text on demand. (7)
- **Learning happens after the answer**, in a fork that shares the parent's cached prefix and can only touch memory and skills. (9)
- **Compression never splits a tool call from its result**, and the database keeps the full history. (10)
- **One layer owns retries** (jitter, Retry-After, circuit breaker, fallback); SDK retries are off. (15)
- **Traces use OpenTelemetry GenAI attribute names** and propagate context into worker threads. (16)
- **Hybrid retrieval with RRF**, measured on a labelled benchmark, including where it doesn't win. (18-19)
- **Evals report uncertainty**: multiple trials, pass@k vs pass^k, paired bootstrap; graders are validated against reference solutions. (20)
- **Security is enforced in code, not prompts**: policy, redaction (including tool-call arguments), spotlighting; tested with a staged injection attack. (22)
- **Stateless servers, stateful database**: sessions resume on any replica. (24)
- **Tests use a real HTTP fake** speaking the OpenAI wire format (streaming, errors, embeddings), so the real SDK is exercised for free. (all)

## Project layout

```
hermes_lite/
├── agent.py  llm.py  prompt_builder.py  cli.py  config.py     # Part 1 core
├── memory.py  skills.py  sessions.py  review.py  compression.py
├── tools/              # registry + terminal, files, memory, skills, session_search, knowledge, delegate
├── internals/          # bpe, attention (KV cache), sampling, costs, bm25, lora, scaling_laws, ml_basics, grpo, dsa
├── structured.py  resilience.py  tracing.py                   # Part 3
├── rag/                # chunking, embeddings, knowledge (hybrid), hnsw, ivf, quantize, rerank, metrics, bench
├── evals/              # runner, stats, judge, redteam, from_traces
├── security.py  mcp_client.py  server.py  trajectories.py  routing.py
├── devtools/           # repo_map, oss_lab, lesson_check + lesson_demos (keep lesson numbers honest)
├── scaling/            # capacity, async_runner, limiter, fair_queue, jobs, gpu_math, inference_sim, inference_opt, loadtest
├── workflows.py  multiagent.py  prompts.py  guardrails.py      # Part 9
├── sql_agent.py  multimodal.py  experiments.py  datasets.py  fakes.py
├── context_engineering.py  reasoning.py  computer_use.py      # Part 13
├── sandbox.py  providers.py
├── fde/                # Part 14: roi, profiling, pii, sql, extraction, integrations, preflight, audit, pilot, case, demo.html
└── bundled_skills/
lessons/       standalone scripts for lessons 1-3
prereqs/       Part 0 practice: exercises/ to fill in, tests/ that grade them, solutions/
evals/         eval tasks (YAML, 50 with validated reference solutions for 22), red-team suite, retrieval set
examples/      MCP demo server
tests/         pytest suite + fake OpenAI-compatible server
docs/          the 87 lessons, prereqs/ (Part 0), capstones/ (specs and review process) and interview prep
progress/      your capstone reviews and progress table
scripts/       check.sh: ruff + mypy + pytest, exactly what CI runs
Dockerfile     one image for SaaS, customer VPC or on-prem; docker-compose.yml runs it air-gapped with Ollama (lesson 82)
```

Contributor files, as a well-run open-source project has them: [CONTRIBUTING.md](CONTRIBUTING.md),
[SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CHANGELOG.md](CHANGELOG.md),
PR and issue templates in `.github/`, pre-commit hooks. Contributions are welcome.

## License

MIT

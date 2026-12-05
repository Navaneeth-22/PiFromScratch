# ☤ Hermes Lite

**Build a self-improving AI agent from scratch in Python, take it to production depth, then learn
to contribute to real open-source projects like Hermes Agent, to scale AI systems to millions
of users, and to deploy them inside a customer's business as a forward deployed engineer.
58 lessons plus interview prep.**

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
load testing against SLOs, and scaling laws. Part 9 is a forward deployed engineering (FDE) track:
discovery and business cases, messy customer data, PII, safe text-to-SQL, document extraction you can
trust, integrations, deploying into a customer's VPC, security reviews and audit logs, demos, pilots,
and a full simulated customer engagement to practise on.

- Runs on **free** model APIs (Groq, Gemini, OpenRouter) or fully offline with Ollama.
- Every lesson is runnable code + a guide in [`docs/`](docs/) with interview questions and exercises.
- **176 tests**, ruff and mypy in CI; tests run against a scripted fake OpenAI-compatible server: no API key, no network.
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
uv run hermes-lite fde case ~/harbor                                             # FDE practice engagement (Part 9)
uv run hermes-lite fde profile ~/harbor/claims_export.csv                        # profile a customer's data export
./scripts/check.sh                                                               # everything CI runs
```

## The course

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

### Part 2: How LLMs work
| # | Lesson | Code |
|---|---|---|
| 13 | [LLM internals: BPE, attention, KV cache, sampling, cost math](docs/13-llm-internals.md) | `internals/` |

### Part 3: Production engineering
| # | Lesson | Code |
|---|---|---|
| 14 | [Structured outputs: validate and repair](docs/14-structured-outputs.md) | `structured.py` |
| 15 | [Resilience: backoff, circuit breakers, rate limits, fallbacks](docs/15-resilience.md) | `resilience.py` |
| 16 | [Observability: tracing an agent](docs/16-observability.md) | `tracing.py` |

### Part 4: Retrieval
| # | Lesson | Code |
|---|---|---|
| 17 | [RAG foundations: chunking, embeddings, vector search](docs/17-rag-foundations.md) | `rag/chunking.py`, `rag/embeddings.py`, `rag/knowledge.py` |
| 18 | [Hybrid search, HNSW from scratch, reranking, query rewriting](docs/18-advanced-retrieval.md) | `rag/hnsw.py`, `rag/rerank.py` |
| 19 | [Evaluating RAG](docs/19-rag-evaluation.md) | `rag/metrics.py`, `rag/bench.py` |

### Part 5: Quality and safety
| # | Lesson | Code |
|---|---|---|
| 20 | [Agent evals: pass@k, pass^k, bootstrap, graders](docs/20-agent-evals.md) | `evals/runner.py`, `evals/stats.py`, `evals/tasks/` |
| 21 | [LLM-as-judge and calibration](docs/21-llm-as-judge.md) | `evals/judge.py` |
| 22 | [Security: prompt injection, permissions, secrets](docs/22-security.md) | `security.py` |

### Part 6: Platform
| # | Lesson | Code |
|---|---|---|
| 23 | [MCP client and server from scratch](docs/23-mcp.md) | `mcp_client.py`, `examples/mcp_demo_server.py` |
| 24 | [Serving: HTTP, SSE, concurrency](docs/24-serving.md) | `server.py` |
| 25 | [Fine-tuning: when, LoRA, training data](docs/25-fine-tuning.md) | `trajectories.py`, `internals/lora.py` |
| 26 | [Cost and latency: caching, routing, cascades](docs/26-cost-routing-caching.md) | `routing.py` |
| 27 | [Capstone projects](docs/27-capstone.md) | yours |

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

### Part 9: Forward deployed engineering
| # | Lesson | Code |
|---|---|---|
| 46 | [The forward deployed engineer: the role, the engagement lifecycle](docs/46-the-fde-role.md) | |
| 47 | [Discovery, scoping and the business case](docs/47-discovery-scoping.md) | `fde/roi.py`, `hermes-lite fde roi` |
| 48 | [Messy customer data: profiling and normalising](docs/48-messy-data.md) | `fde/profiling.py`, `hermes-lite fde profile` |
| 49 | [Personal data and data governance](docs/49-pii-governance.md) | `fde/pii.py`, `hermes-lite fde redact` |
| 50 | [Agents over customer databases: safe text-to-SQL](docs/50-text-to-sql.md) | `fde/sql.py`, `tools/sql_tool.py` |
| 51 | [Document extraction in production: field evals, confidence, routing](docs/51-document-extraction.md) | `fde/extraction.py`, `hermes-lite fde extract\|score` |
| 52 | [Integrating with customer systems: webhooks, idempotency, OAuth](docs/52-integrations.md) | `fde/integrations.py` |
| 53 | [Deploying into the customer's environment](docs/53-deployment.md) | `Dockerfile`, `docker-compose.yml`, `fde/preflight.py` |
| 54 | [Security reviews and audit trails](docs/54-security-audit.md) | `fde/audit.py` |
| 55 | [Prototypes and demos](docs/55-prototypes-demos.md) | `fde/demo.html` (served at `/demo`) |
| 56 | [Pilots, adoption and stakeholders](docs/56-pilots-adoption.md) | `fde/pilot.py`, `hermes-lite fde pilot` |
| 57 | [Capstone: the Harbor Mutual engagement](docs/57-capstone-engagement.md) | `fde/case.py`, `hermes-lite fde case` |

### Interview prep
[FDE interview guide](docs/interview/fde.md) · [Question bank (~120 Q&A)](docs/interview/questions.md) · [System design (7 worked designs)](docs/interview/system-design.md) ·
[20 coding drills](docs/interview/coding-drills.md) · [Pitching this project](docs/interview/project-pitch.md) ·
[6-week plan](docs/interview/README.md)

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
├── internals/          # bpe, attention (KV cache), sampling, costs, bm25, lora, scaling_laws (numpy)
├── structured.py  resilience.py  tracing.py                   # Part 3
├── rag/                # chunking, embeddings, knowledge (hybrid), hnsw, ivf, quantize, rerank, metrics, bench
├── evals/              # runner, stats, judge
├── security.py  mcp_client.py  server.py  trajectories.py  routing.py
├── devtools/           # repo_map (codebase orientation), oss_lab (contribution practice)
├── scaling/            # capacity, async_runner, limiter, fair_queue, jobs, gpu_math, inference_sim, loadtest
├── fde/                # roi, profiling, pii, sql, extraction, integrations, preflight, audit, pilot, case, demo.html
└── bundled_skills/
lessons/       standalone scripts for lessons 1-3
evals/         eval tasks (YAML) and the labelled retrieval set
examples/      MCP demo server
tests/         pytest suite + fake OpenAI-compatible server
docs/          the 58 lessons + interview prep
scripts/       check.sh: ruff + mypy + pytest, exactly what CI runs
Dockerfile     one image for SaaS, customer VPC or on-prem; docker-compose.yml runs it air-gapped with Ollama (lesson 53)
```

Contributor files, as a well-run open-source project has them: [CONTRIBUTING.md](CONTRIBUTING.md),
[SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CHANGELOG.md](CHANGELOG.md),
PR and issue templates in `.github/`, pre-commit hooks. Contributions are welcome.

## License

MIT

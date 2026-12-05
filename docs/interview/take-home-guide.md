# Take-homes, work trials and AI-assisted rounds

Many AI startups replace some live rounds with a take-home (2–8 hours, on your own time), a paid work
trial (one to five days on a real problem with the team), or a live round where AI coding tools are
allowed. All three test the same thing more directly than a whiteboard: **can you ship a small LLM system
that works, show that it works, and explain your decisions?** This page is a playbook for each.

## What graders actually look at

In rough order of how often they decide the outcome:

1. **Does it run?** One command, from a clean checkout, following your README. Many submissions fail here.
   Test it in a fresh clone or container before you send it.
2. **Is there evidence it works?** A small eval set and its results, not *"it seems to work well"*. This
   is the single biggest differentiator for LLM take-homes, because most candidates skip it.
3. **Are the decisions explained?** A short write-up: what you built, what you chose not to build, the
   trade-offs, what you'd do with another week.
4. **Is the scope right?** A focused, finished core beats a sprawling half-finished system. Graders
   notice gold-plating as much as gaps.
5. **Is the code clean?** Readable structure, types where they help, no dead code, secrets in env vars.
6. **Failure handling.** What happens when the model returns invalid JSON, the API times out, or the
   input is empty or adversarial.

## The time budget for a 4-hour LLM take-home

| Time | Do |
|---|---|
| 0:00–0:20 | Read the brief twice. Write down the requirements, the ambiguities, and your assumption for each. Email a clarifying question if it's allowed, then proceed on your assumption. |
| 0:20–0:40 | Build **the eval set first**: 15–30 inputs with expected outputs or checks, including edge cases and a few adversarial ones. This defines "done". |
| 0:40–2:15 | Build the simplest version end to end, then run the evals. Iterate on what the evals show, not on what you guess. |
| 2:15–3:00 | Failure handling: retries with backoff, validation and repair for structured output, timeouts, empty input. Add tests for the non-LLM logic. |
| 3:00–3:40 | Write-up: README (setup, run, results table), DECISIONS (trade-offs, what you cut and why, cost and latency per request, next steps). |
| 3:40–4:00 | Fresh-clone test. Remove dead code. Check that no API keys are committed. |

If the brief says four hours, keep to roughly four hours and say so. Graders compare like with like, and a
40-hour submission for a 4-hour brief can count against you as poor scoping or a misrepresentation.

## A README skeleton that graders like

```markdown
# <Project>: <one line on what it does>

## Run it
uv sync && cp .env.example .env   # add your key
uv run python -m app "example input"
uv run pytest -q                  # unit tests, no API key needed
uv run python -m app.evals        # eval suite, needs a key, ~2 min, ~$0.05

## Results
| Approach | Accuracy (n=25) | p50 latency | Cost / 1k requests |
|---|---|---|---|
| Baseline: single prompt | 68% | 1.9 s | $0.40 |
| + structured output + retrieval | 88% | 2.6 s | $0.85 |
Failures that remain: 3 of 25, all multi-hop questions (examples in evals/failures.md).

## Decisions
- Model: <which, and why: quality vs cost vs latency, measured above>.
- Not built: <X>, because <reason>. With another week: <Y>.
- Assumptions: <each ambiguity in the brief and what you assumed>.
```

## Common LLM take-home briefs, and the trap in each

| Brief | The trap | What a strong submission does |
|---|---|---|
| "Build a RAG chatbot over these documents" | No retrieval evaluation, so answer quality is anecdotal | Measures retrieval (recall@k on 20 questions) separately from answers; cites sources; says "I don't know" when retrieval finds nothing (lessons 17–19) |
| "Extract structured data from these PDFs/emails" | Trusting the model's JSON | Validates with a schema, repairs or retries, reports per-field accuracy on a labelled set (lesson 14) |
| "Build an agent that can use these tools" | Unbounded loops, no handling for tool errors | Iteration and cost caps, tool errors returned to the model as results, a trace of every step, tests with a fake LLM (lessons 3–5, 16, 20) |
| "Classify these support tickets" | Reporting only accuracy | Confusion matrix, per-class precision and recall, a baseline (keywords or a small classifier) the LLM has to beat (lesson 53) |
| "Summarise these meetings/documents" | No way to tell a good summary from a bad one | A rubric with an LLM judge calibrated on a few hand-graded examples, plus factuality checks (lesson 21) |
| "Improve this existing LLM feature" | Rewriting everything | Measuring first, one change at a time, a before/after table (lessons 20, 52) |

## Paid work trials

A work trial is a few days embedded with the team on a real problem. It tests how you work: communication,
judgement, and speed of learning a new codebase.

- **Day 1: ask for and write down the success criteria.** "By Friday, what would make this a clear yes?"
- **Ship something small on day 1 or 2**, such as a fix, a test or an eval, so there's early evidence and
  you learn the review process.
- **Over-communicate in writing.** Post a short status at the end of each day: done, next, blocked,
  questions. Teams judge whether they'd want to work with you as much as the code.
- **Read before you write.** Use lesson 29's codebase-reading method: entry points, the main loop,
  the tests. Ask one good question rather than ten shallow ones.
- **Leave it better documented than you found it.** A clear PR description with how you tested it is the
  artifact people will remember.

## Rounds where AI coding tools are allowed

More companies now allow (or require) AI assistants in some rounds, because that's how the job is done.
The bar moves from *"can you write it"* to *"can you direct, verify and own it"*. What interviewers watch:

- **You decompose before prompting.** Sketch the design yourself, then ask for one piece at a time. One
  giant prompt that produces 300 lines you then try to understand is a red flag.
- **You read every line.** Interviewers will point at generated code and ask why it does something. "The
  AI wrote it" is the worst possible answer. You're responsible for all of it.
- **You write or specify the tests yourself.** Tests are your specification and your check on the tool.
  A good pattern is to write the test first, then have the assistant implement against it.
- **You catch its mistakes.** Hallucinated APIs, wrong library versions, off-by-one errors, swallowed
  exceptions, plausible but wrong maths. Saying "this looks wrong because..." out loud scores well.
- **You know when to stop using it.** For a 5-line function or a subtle invariant, typing it yourself is
  faster than prompting and checking.

**Practise it.** Do two of this course's eval tasks (`evals/tasks/`) with an assistant, talking out loud
and recording yourself. Then watch the recording and count the lines you accepted without reading.

## Before you hit send

- [ ] Fresh clone + README steps work on a machine without your environment
- [ ] No secrets in the repo or its git history (`git log -p | grep -i "sk-\|api_key"`)
- [ ] Unit tests run without an API key (fake the LLM, as `tests/fake_llm.py` does)
- [ ] An eval set with results in the README, including failures and why they happen
- [ ] DECISIONS: trade-offs, what was cut, assumptions, cost and latency
- [ ] Time spent is stated honestly
- [ ] You can explain every line in a follow-up call, because there usually is one

# Lesson 20: Evaluating agents

**Code:** [`evals/runner.py`](../hermes_lite/evals/runner.py) · [`evals/stats.py`](../hermes_lite/evals/stats.py) · tasks in [`evals/tasks/`](../evals/tasks/) · **Tests:** `tests/test_quality_safety.py`

```bash
uv run hermes-lite eval run evals/tasks -n 3                 # every task, 3 trials each
uv run hermes-lite eval run evals/tasks/fix-bug.yaml -n 5    # one task
uv run hermes-lite eval compare evals/results/A.json evals/results/B.json
```

"I tried it and it seemed better" is how most LLM features ship, and why most of them regress
silently. Evals are the unit tests of AI engineering: **you can't improve what you don't measure**.
This is the topic that most separates senior candidates in interviews.

## Anatomy of a task

```yaml
id: fix-off-by-one
files:                       # starting state of the workspace
  stats.py: |
    def average(xs): ...
  test_stats.py: ...
prompt: The tests in test_stats.py fail. Find and fix the bug in stats.py without changing the tests.
checks:
  - type: command            # run the agent's code: the strongest check there is
    run: python3 -c "import test_stats; test_stats.test_average()"
  - type: file_contains      # guard against "fixing" by editing the test
    path: test_stats.py
    text: "assert average([2, 4, 6]) == 4"
```

The eight sample tasks cover coding, debugging, search, data transformation, refactoring,
terminal use, **multi-session memory** (`remember-preference` runs two sessions sharing one home:
does session 2 know what session 1 learned?) and an LLM-judged explanation.

## Isolation

Every trial gets a fresh temp working directory **and a fresh `HERMES_HOME`**. Without that, trial
2 would find trial 1's files, memories and skills, and you'd measure contamination, not the agent.
Directories are deleted afterwards, and a crash counts as a failed trial, not a crashed eval run.

## What to check, in order of trust

1. **Outcome, by execution**: run the tests, import the module, parse the JSON. Hard to game.
2. **State**: files exist or contain text, memory contains the fact.
3. **Answer text**: regex or contains. Brittle; keep patterns loose (`\b12\b`).
4. **Trajectory**: `tool_used`, `max_tool_calls`. Did it take a sensible path? Efficiency is a
   metric too: two agents with the same pass rate, one needing 3x the tool calls, aren't equal.
5. **LLM judge**: only for what code can't check (lesson 21).

**Validate your graders.** `test_task_checks_accept_a_reference_solution` runs a known-good
solution through every task's checks. A grader that rejects correct work (or accepts wrong work)
silently corrupts every number you report. Also read failing transcripts: often the "failure" is a
bad task.

## Metrics: capability vs reliability

| Metric | Meaning | Formula |
|---|---|---|
| pass rate | mean success over trials | c / n |
| **pass@k** | P(at least one of k tries works): *capability* | 1 − C(n−c, k) / C(n, k) (Chen et al. 2021, unbiased) |
| **pass^k** | P(all k tries work): *reliability* | C(c, k) / C(n, k) (τ-bench, Yao et al. 2024) |

A task that passes 7/10 times has pass@3 ≈ 0.99 but pass^3 ≈ 0.29. For an agent that runs
unattended, or a workflow with several steps, **pass^k is what users feel**. Plus cost (tokens
from traces), latency p50/p95, tool calls per trial, and error count.

## Is the difference real? (`stats.py`)

LLM agents are noisy. 12/20 vs 14/20 is well within noise.

- **Bootstrap CI**: resample tasks with replacement 5,000 times; the 2.5th-97.5th percentile of the
  resampled means is the 95% interval. No normality assumption.
- **Paired bootstrap**: when comparing A and B on the *same* tasks, resample per-task
  *differences*. Task difficulty cancels out, so it detects much smaller real improvements than
  comparing two separate intervals. `eval compare` reports the mean difference, CI and
  `significant`.
- **Multiple trials per task** (`-n 3` or more) make per-task pass rates meaningful.
- **Variance sources** to control: temperature, provider-side nondeterminism, model version
  changes (pin them), flaky checks.

## The eval-driven development loop

```
collect failures (prod traces, user reports) ─► turn each into a task ─► run suite (baseline)
       ▲                                                                       │
       └──── ship if significantly better and no regressions ◄── change prompt/tool/model ◄──┘
```

Keep a **regression set** (things that once broke) and a **capability set** (things you want
to be able to do). Run the cheap programmatic suite in CI on every prompt change; run the
expensive judged suite nightly.

## Interview questions

1. How would you evaluate a coding agent? A customer-support bot? A RAG system?
2. Explain pass@k vs pass^k. Which matters for an autonomous agent, and why?
3. Your new prompt scores 64% vs 60%. Do you ship it?
4. How do you build an eval set when you have no data yet? (Write tasks yourself from expected
   use, then replace them with real failures as they come in; LLM-generated variations reviewed
   by a human.)
5. How do you stop your eval set from going stale or leaking into prompts you tune against it?
   (Held-out test split; refresh with recent production cases.)

## Exercises

1. Run the suite against two models and `compare` them. Is the difference significant?
2. Add a task for the `knowledge_search` tool: index a docs folder in `files`, ask a question,
   check the answer cites the right file.
3. Add `--parallel N` to run trials concurrently (mind your rate limits, lesson 15).

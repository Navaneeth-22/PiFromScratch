# Lesson 20: Evaluating agents

**Code:** [`evals/runner.py`](../hermes_lite/evals/runner.py) · [`evals/stats.py`](../hermes_lite/evals/stats.py) · tasks in [`evals/tasks/`](../evals/tasks/) · **Tests:** `tests/test_quality_safety.py`

```bash
uv run hermes-lite eval run evals/tasks -n 3                 # every task, 3 trials each
uv run hermes-lite eval run evals/tasks/fix-bug.yaml -n 5    # one task
uv run hermes-lite eval compare evals/results/A.json evals/results/B.json
```

"I tried it and it seemed better" is how most LLM features ship, and why most of them regress
silently. You change a prompt to fix one case and break three others you didn't try; a provider
updates its model and your tool-calling success rate drops 10 points with no error anywhere. Evals
are the unit tests of AI engineering: **you can't improve what you don't measure**. This is the topic
that most separates senior candidates in interviews.

Lesson 0 split testing in two: deterministic tests for the harness (the fake LLM) and statistical
evals for the model's behaviour. This lesson builds the second half: a task format, an isolated
runner, checks ordered by how much to trust them, and the statistics to tell a real improvement from
noise.

## What you'll learn

- How an eval task is specified, and how to write checks that are hard to game.
- Why every trial needs a fresh workspace *and* a fresh agent home.
- Which kinds of checks to trust, and how to validate the graders themselves.
- pass rate, pass@k and pass^k, and why reliability is what users feel.
- Bootstrap and paired bootstrap confidence intervals, with a worked "should we ship?" example.
- The eval-driven development loop, and how to keep an eval set honest.

## 1. Anatomy of a task

```yaml
id: fix-off-by-one
tags: [coding, debugging]
files:                       # starting state of the workspace
  stats.py: |
    def average(xs):
        total = 0
        for i in range(len(xs) - 1):
            total += xs[i]
        return total / len(xs)
  test_stats.py: |
    from stats import average
    def test_average():
        assert average([2, 4, 6]) == 4
        assert average([5]) == 5
prompt: The tests in test_stats.py fail. Find and fix the bug in stats.py without changing the tests.
checks:
  - type: command            # run the agent's code: the strongest check there is
    run: python3 -c "import test_stats; test_stats.test_average()"
  - type: file_contains      # guard against "fixing" by editing the test
    path: test_stats.py
    text: "assert average([2, 4, 6]) == 4"
```

A task has a starting state (`files`), what the user says (`prompt`, or `turns` for several messages
in one session, or `sessions` for several sessions sharing one home), and **checks** that decide pass
or fail. Every check must pass (a skipped judge doesn't count against the trial).

Notice the second check. Agents find shortcuts: the fastest way to make a failing test pass is to
change the test. A good task anticipates the obvious cheat and checks for it. When you write a task,
ask "how could an agent pass this without doing what I meant?"

The eight sample tasks cover coding (`fib-function`), debugging (`fix-bug`), search
(`find-config-value`), data transformation (`json-transform`), refactoring (`refactor-rename`),
terminal use (`count-lines`), **multi-session memory** (`remember-preference` runs two sessions
sharing one home: does session 2 know what session 1 learned?) and an LLM-judged explanation
(`explain-code`).

## 2. Isolation

```python
def run_trial(task, trial, make_agent, judge=None, keep_transcripts=False):
    workdir = Path(tempfile.mkdtemp(prefix=f"eval-{task.id}-"))
    home = Path(tempfile.mkdtemp(prefix="eval-home-"))
    ...
    for session in task.sessions:
        agent = make_agent(workdir, home, task.max_iterations)   # a new agent per session, same home
        for turn in session:
            answer = agent.run_conversation(turn)
```

Every trial gets a fresh temp working directory **and a fresh `HERMES_HOME`**. Without the second,
trial 2 would find trial 1's memories, skills and session history, and pass because it *remembered*
the answer. You'd measure contamination, not the agent. For the same reason, the eval agent factory
disables background review threads (reviews run in the foreground instead) so a trial's learning
finishes before its checks run.

Other details:

- **Directories are deleted afterwards**, and the agent can never touch your real files.
- **A crash is a failed trial, not a crashed eval run.** An exception inside the agent is recorded as
  `error` and the suite moves on: one broken task shouldn't cost you the other 50 results.
- **Dangerous commands are auto-denied** (`AgentCallbacks()` defaults `approve` to deny), so an
  unattended eval can't run `rm -rf`.
- **Metrics come from traces.** The runner attaches an `InMemoryExporter` (lesson 16) for the trial,
  then sums input and output tokens from the `llm.chat` spans. Cost and latency are measured, not
  estimated.

## 3. What to check, in order of trust

1. **Outcome, by execution**: run the tests, import the module, parse the JSON (`command`). Hard to
   game, and it checks what users care about: does it work?
2. **State**: files exist or contain text (`file_exists`, `file_contains`), memory contains the fact
   (`memory_contains`).
3. **Answer text**: `answer_contains` (case-insensitive, `any_of` for synonyms) or `answer_regex`.
   Brittle: the agent may say "twelve" instead of 12. Keep patterns loose (`\b12\b`).
4. **Trajectory**: `tool_used`, `max_tool_calls`. Did it take a sensible path? Efficiency is a metric
   too: two agents with the same pass rate, one needing 3× the tool calls, aren't equal.
5. **LLM judge**: only for what code can't check, like the quality of an explanation (lesson 21).

**Validate your graders.** `test_task_checks_accept_a_reference_solution` runs a known-good solution
through every task's checks. A grader that rejects correct work (or accepts wrong work) silently
corrupts every number you report. Also read failing transcripts (`keep_transcripts=True`): often the
"failure" is a bad task, such as an ambiguous prompt or a check that's too strict.

## 4. Metrics: capability vs reliability

Run each task `n` times (`-n 5`): agents are stochastic, and one trial per task tells you little.
With `c` successes out of `n` trials:

| Metric | Meaning | Formula |
|---|---|---|
| pass rate | mean success over trials | c / n |
| **pass@k** | P(at least one of k tries works): *capability* | 1 − C(n−c, k) / C(n, k) (Chen et al. 2021, unbiased) |
| **pass^k** | P(all k tries work): *reliability* | C(c, k) / C(n, k) (τ-bench, Yao et al. 2024) |

Worked example: a task passes 7 of 10 trials.

<!-- result: lesson20 | worked | ignore=7/10 120 35 21 252 -->
```
pass rate = 7/10                                  = 0.70
pass@3    = 1 − C(3,3)/C(10,3) = 1 − 1/120        = 0.99
pass^3    = C(7,3)/C(10,3)     = 35/120           = 0.29
pass^5    = C(7,5)/C(10,5)     = 21/252           = 0.08
```
<!-- /result -->

The same agent looks excellent by pass@3 and poor by pass^3. Which matters depends on how it's used:

- **pass@k** fits when a human picks the best of several attempts, or a verifier (tests) can select a
  working one: code generation with tests, for example.
- **pass^k** fits an agent that runs unattended, or a workflow with several dependent steps. If each
  step works 70% of the time, five steps all work 17% of the time. **pass^k is what users feel.**

Why the combinatorial formulas rather than (c/n)^k? They're *unbiased* estimators computed from the n
samples without replacement, and they stay correct for small n.

Alongside pass metrics, `summarize` reports cost (mean input/output tokens), latency p50/p95, tool
calls per trial, error count, and a per-task breakdown.

## 5. Is the difference real? (`stats.py`)

LLM agents are noisy. 12/20 vs 14/20 is well within noise. Two techniques make the comparison
defensible:

- **Bootstrap CI**: resample tasks with replacement 5,000 times; the 2.5th-97.5th percentile of the
  resampled means is the 95% interval. No normality assumption, works for any metric.

```python
def bootstrap_ci(values, iters=5000, alpha=0.05, seed=0):
    means = sorted(mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(iters))
    return mean(values), means[int(iters * alpha / 2)], means[int(iters * (1 - alpha / 2)) - 1]
```

- **Paired bootstrap**: when comparing A and B on the *same* tasks, resample per-task *differences*.
  Task difficulty cancels out (a hard task is hard for both), so it detects much smaller real
  improvements than comparing two separate intervals. `eval compare` reports the mean difference, its
  CI and `significant` (the CI excludes 0).

### Worked example: "Your new prompt scores 64% vs 60%. Do you ship it?"

25 tasks, one trial each. A passes 15 (60%); B passes 16 (64%): B fixes 3 tasks A failed and breaks 2
that A passed.

<!-- result: lesson20 | worked -->
```
A: 60%  95% CI [40%, 80%]
B: 64%  95% CI [44%, 84%]
paired: mean diff +4 points, 95% CI [−12, +20], p_better 0.59, significant: False
```
<!-- /result -->

Not yet. The interval spans everything from a 12-point regression to a 20-point improvement, and B
*broke two tasks that used to work*. Next steps: run more trials per task (`-n 5`) to reduce
per-task noise, add tasks, and look at the two regressions; if they're important cases, B isn't
shippable whatever the average says.

### Variance sources to control

Temperature (lower it for evals unless you're measuring the production setting), provider-side
nondeterminism (lesson 13), model version changes (pin them, and re-baseline when they change), and
flaky checks (a `command` check depending on the network or the time of day).

## 6. The eval-driven development loop

```
collect failures (prod traces, user reports) ─► turn each into a task ─► run suite (baseline)
       ▲                                                                       │
       └──── ship if significantly better and no regressions ◄── change prompt/tool/model ◄──┘
```

Keep a **regression set** (things that once broke, which must keep passing) and a **capability set**
(things you want to be able to do, which can start at 0%). Run the cheap programmatic suite in CI on
every prompt change; run the expensive judged suite nightly.

Keeping the set honest:

- **Overfitting.** If you tune prompts against the same 30 tasks for months, you'll eventually pass
  them without the agent getting better in general. Keep a held-out split you look at rarely.
- **Staleness.** Refresh with recent production failures; usage drifts.
- **Leakage.** Don't paste eval tasks into prompts or skills as examples.

## Interview questions

1. **How would you evaluate a coding agent? A customer-support bot? A RAG system?** Coding: execution
   checks (tests) in isolated workspaces, plus trajectory efficiency. Support: a mix of programmatic
   checks (correct policy, correct tool used), LLM-judged tone and resolution, and online metrics
   (escalation rate, CSAT). RAG: retrieval metrics with labels plus judged faithfulness (lesson 19).
2. **Explain pass@k vs pass^k. Which matters for an autonomous agent, and why?** pass^k: an unattended
   agent gets one attempt per step, and failures compound across steps.
3. **Your new prompt scores 64% vs 60%. Do you ship it?** See the worked example: check significance
   with a paired comparison, and look at the regressions.
4. **How do you build an eval set when you have no data yet?** Write tasks yourself from expected use,
   then replace them with real failures as they come in; LLM-generated variations reviewed by a human.
5. **How do you stop your eval set from going stale or leaking into prompts you tune against it?**
   Held-out test split; refresh with recent production cases.

## Exercises

1. Run the suite against two models and `compare` them. Is the difference significant?
2. Add a task for the `knowledge_search` tool: index a docs folder in `files`, ask a question, check
   the answer cites the right file.
3. Add `--parallel N` to run trials concurrently (mind your rate limits, lesson 15).
4. Write a task that a lazy agent could pass by cheating, then add the check that catches the cheat.
5. Run `fix-bug` with `-n 10` and compute pass@3 and pass^3 by hand from the per-task counts. Then
   check them against the report.

Next: [Lesson 21: LLM-as-judge](21-llm-as-judge.md)

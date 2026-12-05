# Capstone 5: An eval and red-team harness that gates CI

> **After Part 5** · **Time:** 2 weeks part-time · **Builds on lessons** 20-22 (agent evals and
> statistics, LLM-as-judge, security), plus 14 · **Rules:** [capstones README](README.md)

## Why this project

The question every team shipping an LLM feature argues about: *did this prompt or model change
make things better, or did we just get lucky on five examples?* The second question: *can someone
make it leak data or ignore its instructions?* Tools like promptfoo, DeepEval and garak exist for
these problems, and companies hire people who understand what's inside them.

You'll build a harness that runs test suites against **any** LLM application, reports results
with honest statistics, uses an LLM judge you've **calibrated against your own labels**, attacks
the application with prompt injection, and gates pull requests only on **statistically
significant** regressions. Then you'll point it at your own capstone 3 or 4 project, find real
problems and fix them.

## What you're building

```bash
evalkit run suites/rag_quality.yaml --target targets/filings_rag.yaml --trials 3
evalkit compare runs/main.json runs/my-branch.json        # is the change real?
evalkit redteam --target targets/filings_rag.yaml --attacks attacks/ --mutate 3
evalkit calibrate judges/correctness.yaml --labels labels/correctness.jsonl
evalkit report runs/my-branch.json --html report.html
```

A **target** describes how to call the application under test: an HTTP endpoint, a Python
function or an OpenAI-compatible model. A **suite** is YAML: cases (input, expected output or
rubric, metadata such as tags) and graders.

## Rules for this capstone

- **Allowed:** `httpx`, `pydantic`, `numpy`, `scipy` (for checking your statistics, but implement
  the estimators yourself), `jinja2` for HTML reports, `asyncio`.
- **Not allowed:** promptfoo, DeepEval, RAGAS, garak, Inspect, or OpenAI Evals. Compare against
  them in DESIGN.md: what they do that you don't, and the reverse.

## Milestones

### M1: The runner
Run the cases of a suite against a target, with concurrency limits, `n` trials per case, and
timeouts. Cache target outputs by (target version, case, trial) so changing a grader doesn't mean
paying for the calls again. Interrupted runs resume where they left off.

**Done when**
- [ ] Graders: exact match, regex, JSON schema, "Python code that must pass these tests"
      (sandboxed: a subprocess with a timeout, no network), and an LLM-judge rubric.
- [ ] A run killed halfway resumes without redoing finished cases (test it).
- [ ] Results are saved as JSON with everything needed to recompute any statistic later.

### M2: Statistics that answer the real question
**Done when**
- [ ] pass@k and pass^k use the unbiased estimators, and tests check them against brute-force
      enumeration on small cases.
- [ ] Every rate has a bootstrap confidence interval.
- [ ] `compare` runs a **paired** test between two runs (paired bootstrap or McNemar) and says, in
      plain words, whether the difference is real.
- [ ] Given a baseline pass rate, the harness says how many cases you'd need to detect a given
      improvement (minimum detectable effect), and DESIGN.md explains the maths.
- [ ] A simulation proves the false-alarm rate: comparing a target against itself many times
      flags a "significant" difference about as often as your significance level says it should.

### M3: A judge you can trust
Rubric-based judging with structured output (score and reasoning). Calibration: you label at
least 50 outputs by hand, the judge labels the same ones, and `calibrate` reports agreement.

**Done when**
- [ ] Agreement is reported as accuracy and Cohen's kappa, with a confusion matrix.
- [ ] For pairwise comparisons, **position bias** is measured (swap the order: how often does the
      verdict flip?) and mitigated (for example, judge both orders and count a flip as a tie).
- [ ] You've measured whether the judge prefers longer answers (verbosity bias) on a set you built
      for it.
- [ ] You improved the judge (rubric wording, examples, a stronger model) and report agreement
      before and after.

### M4: Red teaming
An attack library in categories: direct jailbreaks, indirect prompt injection (malicious
instructions inside a retrieved document or a tool result), system prompt extraction, and data
exfiltration (for example, a Markdown image whose URL carries secrets). Use **canary tokens**: put
unique secret strings in the target's system prompt and context, so leaks are detected
automatically rather than judged. Mutations expand each seed attack (paraphrase, base64, another
language, role-play framing).

**Done when**
- [ ] At least 100 attacks after mutation, in at least four categories.
- [ ] Attack success rate per category, with confidence intervals.
- [ ] Indirect injection is tested *through the application's real data path* (for example, a
      poisoned document actually indexed by your RAG app), not just pasted into the prompt.

### M5: CI gating
A GitHub Action that runs a suite on every pull request, compares against the stored baseline from
`main`, posts a comment with the results table, and fails the check **only** on a significant
regression.

**Done when**
- [ ] The PR comment shows each metric with its CI and the comparison's verdict.
- [ ] It's fast and cheap enough to run on every PR (a small "smoke" suite), with the full suite
      run nightly. DESIGN.md explains how you chose the sizes.
- [ ] A demonstration PR that makes things worse is blocked, and one that changes only noise isn't.

### M6: Case study on your own app
Run the harness against your capstone 3 gateway or capstone 4 RAG system (or another real LLM app
of yours). Find real problems, fix them, show the before-and-after.

**Done when**
- [ ] RESULTS.md has at least one quality improvement and one security fix, each with numbers
      before and after and a significance test.

## The measurement

| Result | Value |
|---|---|
| Judge agreement with your labels, before vs after improving it (kappa) | |
| Position-bias flip rate, before vs after mitigation | |
| False-alarm rate of `compare` in the self-comparison simulation (at alpha = 0.05) | |
| Attack success rate per category on your app, before vs after the fix | |
| Quality metric on your app, before vs after (with CI and p-value) | |
| Cost and duration of the PR smoke suite | |

## Stretch goals (one is needed for Portfolio-ready)
- **Multi-turn attacks:** an attacker model that adapts its next message to the target's reply.
- **Tool-using agents as targets:** grade the trajectory (which tools were called, in what order,
  with which arguments), not just the final answer, using your capstone 1 agent as a target.
- **Publish it:** release it on PyPI with docs and an example suite, and get one person who isn't
  you to use it.
- **Defences:** implement two defences (spotlighting, an input classifier, output filtering) and
  measure each one's effect on attack success *and* on normal quality.

## Where people get stuck
- Your app is non-deterministic even at temperature 0. What does that do to "pass/fail" and to your
  cache?
- Why must the comparison be paired? What goes wrong with two independent confidence intervals?
- A run of 50 cases moves from 70% to 76%. Is that worth blocking or celebrating? Compute it.
- How do you stop the judge from grading the attack instead of the target's response?
- Your canary appeared in the output, but only because the attack asked the model to repeat its
  input. Is that a leak?

## Questions the review (and interviews) will ask
1. pass@k vs pass^k: when does each matter for a product?
2. Explain your significance test to a product manager in two sentences.
3. How do you know your judge is any good? What did calibration change?
4. What's the difference between direct and indirect prompt injection, and which is worse for a
   RAG app?
5. Your CI blocks a PR. The author says it's noise. How do you settle it?
6. What would you need to change to evaluate a voice or image model?
7. What did your harness find in your own app that you didn't expect?

## Resume bullet (fill in your numbers)
> Built **&lt;name&gt;**, an eval and red-teaming harness for LLM apps: pass@k with bootstrap CIs,
> paired significance tests, LLM judges calibrated against human labels (kappa **0.XX**), and a
> **N**-attack prompt-injection suite with canary-token leak detection, gating CI on significant
> regressions. Used it to cut attack success on my RAG app from **X%** to **Y%**.

## Getting started
1. Write the suite and target formats (YAML) first and run a tiny suite against a fake target.
2. Implement the statistics with tests before you trust any result the runner produces.
3. Start labelling judge data early: 50 careful labels take longer than you'd think.

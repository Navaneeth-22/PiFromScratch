# Lesson 52: LLMOps: experiments, feedback, data flywheel and drift

**Code:** [`experiments.py`](../hermes_lite/experiments.py) · **Tests:** `tests/test_experiments.py` · **Run:** `uv run python -m hermes_lite.experiments`

Offline evaluation (lessons 19–21) answers one question: is version B better than version A on a fixed dataset?
Once a feature is live, the questions change:
- Is B better for real users?
- Is today's traffic still like the dataset we evaluated on?
- What are users telling us, and how much of it can we believe?
- Which of yesterday's 200,000 conversations should a person look at?
- How do we ship B to everyone without betting the product on it?

Answering these is LLMOps, and it's a large part of the day-to-day job. Interviewers probe it with questions like
"your thumbs-up rate dropped, what do you do?" and "how would you A/B test a new prompt?". This lesson builds the
statistics behind each answer and checks every one by simulation, because the classic mistakes here (peeking,
trusting raw feedback, comparing on the wrong unit) produce confident, wrong decisions.

## What you'll learn

- The production loop, and what to log so the loop can work.
- A/B tests on rates: the z-test, confidence intervals and sample sizes.
- Why checking a test every day breaks it, measured.
- Why thumbs-up rates mislead, and two ways to correct them.
- The data flywheel: choosing which production samples to label.
- Drift: detecting when production inputs stop looking like your eval set.
- Rollouts: shadow traffic, canaries and automated rollback rules.

## 1. The loop

```text
         +--> monitor (quality, cost, latency, drift) --> alert
         |
 users --+--> logs and traces --> sample --> label (people, LLM judge) --> eval sets, fine-tuning data
         |                                                                         |
         +--> feedback (explicit, implicit)                                        v
                                                         new version --> offline evals --> shadow --> canary --> everyone
```

Everything in the loop depends on logging the right things (lesson 16 built the tracing). For every request:
- the prompt version and its hash (lesson 48), and the model name and version
- retrieved document ids, tool calls and their results
- tokens, cost and latency per step
- the guardrail decisions (lesson 49)
- the experiment arm
- any user feedback, joined back to the trace by id

Without the prompt hash and model version you can't tell which change caused a regression. Without the
experiment arm you can't analyse the experiment. And redact before logging, since logs are where personal data
goes to live forever.

## 2. A/B tests on rates

Most LLM product metrics are rates: task success, resolution without escalation, thumbs-up share, conversion.
`ztest_two_proportions(successes_a, n_a, successes_b, n_b)` compares two:

<!-- result: experiments | illustrative -->
> **Illustrative.** Hypothetical success counts; the statistics on them are computed by real code.

| Experiment | Rates | Difference | 95% CI | p-value |
|---|---|---|---|---|
| 4,000 conversations per arm | 0.620 → 0.650 | +0.030 | (+0.009, +0.051) | 0.0053 |
| 400 conversations per arm | 0.620 → 0.650 | +0.030 | (−0.037, +0.097) | 0.378 |
<!-- /result -->

Same rates, opposite conclusions. With 400 per arm, the interval runs from "3.7 points worse" to "9.7 points
better", so the experiment can't tell. The interval is more useful than the p-value: it says how big the effect
could plausibly be, which is what the decision needs.

Plan the size before starting. `sample_size_per_arm(p_base, mde)` gives the users per arm needed to detect a
minimum detectable effect (MDE) with 5% false positives and 80% power, from the hypothetical 62% baseline above:

| Absolute change to detect | Per arm |
|---|---|
| +10 points | 346 |
| +5 points | 1,437 |
| +2 points | 9,147 |
| +1 point | 36,791 |

Halving the effect you want to detect multiplies the sample by about four. Most prompt and model changes move
product metrics by a point or two, which needs tens of thousands of users per arm. That's why online tests are
reserved for changes that matter, and why offline evals (cheap, paired, low variance) do most of the filtering
first.

Design details that decide whether the result means anything:

- **Randomise by user, not by request.** A user who sees both versions contaminates both, and requests from one
  user aren't independent. Analyse at the same unit you randomised.
- **One primary metric, chosen in advance**, plus guardrail metrics that must not get worse: latency, cost,
  escalation rate, complaint rate, safety flags. Testing twenty metrics and reporting the one that moved is the
  winner's curse from lesson 48 again.
- **Watch for novelty effects.** Users click on new things. Run for at least a full week to cover weekly cycles,
  and check whether the effect fades.
- **Compare offline and online results.** If offline eval gains don't predict online gains, your eval set doesn't
  represent users, and fixing that is worth more than any single experiment.

## 3. Peeking

Everyone wants to check the dashboard every day and stop when it's significant. `peeking_false_positive_rate`
runs 2,000 **A/A tests**: both arms are identical, so every "significant" result is a false positive. Each test
has 200 users per arm per day for 20 days:

<!-- result: experiments | simulated -->
> **Simulated.** Monte Carlo A/A tests: the inflation is a property of the procedure, not of any product.

| Procedure | False-positive rate |
|---|---|
| Test once, at the planned end | 5.0% |
| Test every day, stop the first time p < 0.05 | 25.3% |
<!-- /result -->

Checking daily and stopping on the first significant result turns a 5% error rate into 25%. One in four
"winning" changes would be noise. The p-value fluctuates as data arrives, and if you stop at the first dip below
0.05 you're picking the luckiest moment. Fixes:

- **Fixed horizon:** compute the sample size, run to it, test once.
- **Sequential tests designed for continuous monitoring** (always-valid p-values, group-sequential designs with
  spending functions). Experimentation platforms such as Statsig, Optimizely and GrowthBook offer these.
- Look at the dashboard to catch breakage, which is what canaries (section 7) are for, but don't make the
  ship decision until the planned end.

## 4. User feedback: what thumbs really measure

`feedback_estimates` simulates a product whose answers are good 80% of the time. Users rarely vote, and unhappy
users vote six times as often as happy ones (12% vs 2%), a pattern commonly seen with feedback buttons:

<!-- result: experiments | simulated -->
> **Simulated.** Quality and voting rates are set in code.

| Estimate | Value |
|---|---|
| True quality | 80% |
| Users who vote | 3.8% |
| Thumbs-up share on the dashboard | **43.1%** |
| Thumbs reweighted by voting propensity | 82.0% |
| From implicit signals | 80.7% |
<!-- /result -->

The dashboard says the product is mostly bad; it's mostly good. Raw thumbs are a biased sample of a small
sample. Two ways to get a real number:

1. **Reweight by propensity.** Each down-vote represents 1 / 0.12 users like it, and each up-vote 1 / 0.02
   (inverse propensity weighting, with the voting rates assumed in the simulation). That gives 82.0%. You need to know the voting rates, and you get them by having
   people label a random sample of conversations and comparing with who voted.
2. **Use implicit signals.** These are behaviours that happen for most users without them choosing to give
   feedback: regenerating the answer, rephrasing the question, copying the answer, escalating to a human,
   abandoning the session. They're noisy (a regenerate can mean "show me another" rather than "that was wrong"),
   but with a known noise rate they recovered 80.7%.

In practice, use raw thumbs as **pointers to examples**, not as a quality metric. Track the trend of thumbs at a
stable voting rate. Get your quality number from an LLM judge (lesson 21) or human review on a random sample of
traffic.

## 5. The data flywheel

Production produces far more conversations than anyone can read. The flywheel turns a small, well-chosen
fraction into labelled data. Labelled conversations become eval cases (lesson 20), fine-tuning data (lesson 25),
few-shot examples (lesson 48) and fixed bugs. Which ones to label? `labeling_yield` simulates 10,000 logged
answers, 10% of them wrong, with a model confidence score and a negative-signal flag. It reports errors found
per 100 labels:

<!-- result: experiments | simulated -->
> **Simulated.** Error rate, confidence scores and signals are generated in code.

| Sampling strategy | Errors found per 100 labels |
|---|---|
| Random | 9.0 |
| Lowest confidence | 80.0 |
| Has a negative signal (regenerate, thumbs down) | 52.0 |
<!-- /result -->

Targeted sampling finds 6 to 9 times as many failures for the same labelling budget. But a targeted sample
can't tell you the overall error rate, because it's chosen to be bad. So keep two streams:

- **A random sample** for unbiased measurement: the overall quality number, per-segment rates, drift checks.
- **Targeted samples** (low confidence, negative signals, guardrail flags, new topics found by drift detection) for
  finding and fixing failures.

Then:
- deduplicate
- redact personal data
- label with clear guidelines, and measure agreement between labellers (lesson 21)
- add the hard cases to the eval set, so every bug you fix stays fixed

One caution: if you train on conversations your model produced and labels your LLM judge produced, the judge's
biases become the model's. Keep people in the labelling loop for a slice of the data.

## 6. Drift

The eval set was a snapshot. Production keeps moving:
- **Input drift.** Users ask different things: a new product launch, a price change, a new market, a holiday.
- **Concept drift.** The right answer changes: a policy update, new prices.
- **Upstream changes.** The provider updates a model behind an alias, a retrieval index is rebuilt, a tool's API
  changes.

The first is the one you detect statistically.

**Population Stability Index** compares two distributions over bins: PSI = Σ (actual% − expected%) ×
ln(actual% / expected%). The usual rule of thumb is below 0.1 stable, 0.1 to 0.25 a moderate shift, above 0.25 a
large shift. On the support-ticket data:

<!-- result: experiments | synthetic -->
> **Synthetic data.** The course's generated support tickets.

| Comparison | PSI |
|---|---|
| Intent mix, next week vs this week | 0.010 |
| Intent mix after a price rise (more cancellations, fewer shipping questions) | 0.169 |
| Ticket length, next week | 0.007 |
| Ticket length, tickets in phrasings the baseline never contained | 0.023 |
<!-- /result -->

The intent mix caught the price rise. Ticket length didn't notice that every ticket was now worded differently.
Simple statistics catch simple changes. For changes in *what* people say, compare embeddings
(`embedding_drift`):

<!-- result: experiments | synthetic -->
> **Synthetic data.** Same generated tickets, embedded with the course's local embedder.

| Comparison | Centroid cosine | "Novel" inputs (nearest-neighbour test) | Same-sample neighbours (k-NN test) |
|---|---|---|---|
| Next week | 0.991 | 2.6% | 0.510 |
| New phrasings | 0.853 | 1.8% | 0.791 |
<!-- /result -->

Three measures, three outcomes:

- **Centroid cosine** dropped, but how much drop matters has no natural scale, so you need a history to set an
  alert threshold.
- **The nearest-neighbour novelty test failed.** It flags an input as novel if its closest baseline input is
  unusually far away (beyond the 5th percentile of normal inputs, calibrated on a held-out half of the baseline).
  New-phrasing tickets still share openers, closers and distracting sentences with *some* old ticket, so
  each one has a close neighbour. One neighbour is weak evidence.
- **The k-NN two-sample test worked.** Pool both samples. For each ticket, check what share of its 10 nearest
  neighbours come from its own sample. With no drift that's 0.5, and on the synthetic tickets it's 0.510. With drift, tickets cluster
  with their own kind: 0.791. The statistic has a natural scale and a known no-drift value, and it's a cheap
  version of the "classifier two-sample test" (train a model to tell old from new traffic: if it can, they
  differ).

When drift is detected:
- look at the drifted cluster, sampled for labelling (section 5)
- add representative cases to the eval set
- re-run evals to see whether quality held

Schedule it: weekly PSI on the intent mix and key numeric features, a weekly embedding two-sample test, and
alerts on large shifts. Pin model versions rather than floating aliases, so the provider can't change your
system without a release (lesson 48).

## 7. Shipping safely

A release of an LLM feature is a **bundle**: prompt version, model version, retrieval index, tool definitions,
guardrail settings. Version them together, so "roll back" means one thing.

- **Offline evals first** (lessons 19–21): the cheap filter.
- **Shadow traffic:** run the new version on a copy of live requests without showing its output to users. Compare
  cost, latency, error rate and judge scores with no user risk. Watch for side effects: a shadow agent must not
  call tools that change anything.
- **Canary:** route a small share (for example 1%, then 5%, 25%...) of users to the new version with automated checks.
  `canary_check` compares canary metrics with control against allowed regressions:

  | Canary | Samples | Decision |
  |---|---|---|
  | Healthy | 180 | continue (180/500 samples) |
  | Healthy | 900 | promote (all metrics within limits) |
  | p95 latency 2,400 → 3,100 ms, cost 0.011 → 0.016 | 900 | rollback (both over their limits) |

  The rule rolls back on a clear regression immediately, even before the minimum sample, and promotes only
  after enough data. Canary checks protect against breakage. They're not the A/B test that decides whether the
  change is better (sections 2–3).
- **Feature flags and a kill switch**, so turning a feature off takes seconds and no deploy.

Tools in this space: tracing and evaluation platforms (Langfuse, LangSmith, Arize Phoenix, W&B Weave, Braintrust),
the OpenTelemetry semantic conventions for generative AI (a vendor-neutral trace format), and experimentation and
feature-flag platforms (Statsig, GrowthBook, LaunchDarkly). Knowing one well, and what it does underneath, matters
more than knowing all of them.

## Common mistakes

- **Shipping on offline evals alone.** If offline gains don't predict online gains, your eval set is wrong.
- **Under-powered A/B tests.** 400 per arm can't detect a 3-point change (CI −3.7 to +9.7).
- **Peeking and stopping early.** 25.3% false positives instead of 5%.
- **Randomising by request.** Users see both versions; observations aren't independent.
- **Reporting the metric that moved.** Choose the primary metric in advance and keep guardrail metrics.
- **Treating thumbs-up share as quality.** In the simulation, 43% on the dashboard for an 80% product.
- **Labelling only random samples, or only targeted ones.** Random measures; targeted finds failures. You need both.
- **Monitoring only simple statistics.** Ticket length missed a complete change in wording.
- **Floating model aliases.** The provider can change your system without a release.
- **Rolling back one component of a bundle.** Prompt v7 with model B was never tested.

## Key takeaways

- Log prompt hash, model version, experiment arm, retrieval, tools, cost, latency and feedback for every request.
- Size A/B tests in advance; small effects need tens of thousands of users per arm. Read the confidence interval.
- Don't stop a test when it first looks significant; use a fixed horizon or a sequential method.
- Raw feedback is biased. Reweight it, use implicit signals, and measure quality on random samples with judges or
  people.
- Label a random stream for measurement and targeted streams for finding failures, and feed both into evals.
- Detect drift with PSI on categories and features, and with two-sample tests on embeddings.
- Ship bundles through shadow, canary with automated rollback, then the full rollout behind a kill switch.

## Interview questions

1. **How would you A/B test a new prompt for a support assistant?** Randomise by user. Choose one primary metric
   (resolution without escalation) and guardrails (latency, cost, CSAT, safety flags). Size the test for the
   minimum effect worth shipping, run full weeks, test once at the end or use a sequential method, report the
   difference with a confidence interval, and check segments for regressions.
2. **Your thumbs-up rate dropped from 70% to 60% this week. What do you do?** Check whether the voting rate or
   the user mix changed (a new segment, or a UI change that moved the button) before assuming quality fell. Look
   at the downvoted conversations by cluster. Compare against quality measured on a random sample by a judge,
   check for drift, and check what changed in the bundle: prompt, model, index, tools, or the provider's model.
3. **What's wrong with checking an experiment every day?** Each look is another chance for noise to cross the
   threshold. Stopping at the first significant result raised false positives from 5% to 25% in simulation. Use a
   fixed horizon or a sequential test built for continuous monitoring.
4. **How do you decide which production conversations to label?** Two streams: a random sample for unbiased
   quality estimates, and targeted samples (low confidence, negative signals, guardrail flags, drifted clusters)
   that find 6 to 9 times as many failures per label. Deduplicate, redact, write labelling guidelines, measure
   agreement, and add hard cases to evals.
5. **How do you detect that production inputs have drifted from your eval set?** PSI on categorical and numeric
   features (intent mix, length, language), and an embedding two-sample test (k-NN or classifier) between eval
   and recent traffic. Then inspect the drifted cluster, label samples, extend the eval set and re-run evals.
6. **How do you roll out a new model safely?** Version the whole bundle, run offline evals, shadow live traffic
   without side effects, canary with automated rollback on quality, error, latency and cost limits, ramp up
   gradually, keep a kill switch, and pin model versions.
7. **Why might offline eval improvements not show up online?** The eval set doesn't represent real traffic (drift,
   missing segments), the metric doesn't match what users value, the effect is too small for the online sample, or
   there are latency and UX effects offline evals don't see. Measure the offline-online correlation and fix the eval
   set.

## Exercises

1. Implement a group-sequential test with five equally spaced looks and an O'Brien-Fleming-style boundary (very
   strict early, close to 1.96 at the end). Re-run the A/A simulation and confirm the false-positive rate is near 5%.
2. Add a "voting rate changed" scenario to `feedback_estimates`: halfway through, a UI change doubles the up-vote
   rate. Show the raw thumbs-up share jumping while quality stays flat, then detect the change by monitoring
   the voting rate itself.
3. Replace the k-NN test with a classifier two-sample test: train a logistic regression (lesson 53) to tell
   baseline from current embeddings and report held-out AUC. Compare its sensitivity with k-NN as the share of
   new-phrasing tickets in the current sample goes from 0% to 50%.
4. Write `release_bundle.yaml` for Hermes Lite naming prompt, model, index and guardrail versions, and a check
   that refuses a deploy if any component differs from what the last eval run tested.
5. Simulate a canary where the new version is 1 point worse on task success (too small for the canary limit). How
   many users per arm would the A/B test need to detect it? What does that tell you about relying on canaries?

Next: [Lesson 53: ML fundamentals for AI engineers](53-ml-fundamentals.md)

# Lesson 44: Scaling laws and test-time compute

**Code:** [`internals/scaling_laws.py`](../hermes_lite/internals/scaling_laws.py) · **Tests:** `tests/test_scaling.py` (`test_power_law_*`, `test_chinchilla_*`, `test_test_time_compute`)

"Scaling" has a second meaning in AI: how model quality changes as you spend more compute, either when training
or when answering. You probably won't train frontier models. But these results come up in interviews, and they
explain decisions you make every week: which model size to deploy, whether to sample more than once, how much a
judge model is worth, and why coding agents run tests.

The lesson has two halves. The first covers training scaling laws: power laws, the 6ND rule, Chinchilla, and why
deployed models deliberately break Chinchilla. The second covers test-time compute: best-of-n, majority voting
and imperfect verifiers, with exact numbers from `scaling_laws.py`, including the formula for how much a
verifier can ever give you.

## What you'll learn

- What a scaling law is, how to fit one (and why the floor term matters), and how far to trust an extrapolation.
- Training FLOPs ≈ 6ND, with worked examples in GPU-days.
- Chinchilla's compute-optimal rule, and why inference volume pushes deployed models far past it.
- What scaling laws *don't* predict.
- Coverage (best-of-n with a perfect verifier) and how many samples you need.
- Majority voting: when it helps, and when it makes things worse as n grows.
- Imperfect verifiers: the exact accuracy, and the precision ceiling no number of samples can pass.
- pass@k vs pass^k: capability vs reliability.

## 1. Training scaling laws

Kaplan et al. (2020) found that a language model's loss falls as a **power law** in parameters N, training tokens
D and compute C, over many orders of magnitude:

```
L(C) ≈ E + A · C^(−α)
```

E is the **irreducible loss**: the entropy of text itself, which no model can predict away. Take logs and
`log(L − E) = log A − α log C`, a straight line. That straightness is what makes these laws useful: train a few
small, cheap models, fit the line, and **extrapolate** to predict a big run's loss before paying for it.

### Fitting one, and why the floor matters

`fit_power_law_with_floor` searches over candidate floors E, fits a straight line to `log(L − E)` for each, and
keeps the best fit. Generate synthetic "small runs" from a known law, `L = 1.7 + 400 · C^−0.12`, at 10^18 to 10^22 FLOPs,
then predict 10^24, a hundred times past the largest run:

<!-- result: lesson44 | synthetic -->
> **Synthetic data.** Losses generated from a known law (seed 0 for the noisy row), so the fit can be checked against the truth.

```
losses at 1e18..1e22:  4.467  3.799  3.292  2.908  2.616

fit with floor:        E = 1.694, A = 393.4, α = 0.1196   → predicts 2.2258 at 1e24   (true 2.2273)
fit without floor:     α = 0.0581                          → predicts 1.9651 at 1e24   (12% too optimistic)
with 0.5% noise:       E = 1.637, α = 0.1159               → predicts 2.2082 at 1e24
```
<!-- /result -->

Three lessons are in those numbers:

- **The floor matters.** On the synthetic runs, a plain power law (`fit_power_law`, no E) bends the line to fit, gets the exponent badly
  wrong (0.058 vs 0.12), and promises far more improvement than the bigger run will deliver. Losses approach E,
  not zero.
- **Extrapolation is sensitive.** Half a percent of noise per run shifted the floor estimate by 0.06 and the
  prediction by about 1% with the noise drawn from seed 0. Re-run with seeds 1 to 4 (the lesson's demo prints
  them) and the floor lands anywhere from 1.42 to 1.89 and the prediction from 3% too low to 2.5% too high: five
  points is not enough to pin down three parameters. Labs fit on many runs across several orders of magnitude,
  and still treat predictions more than 10-100× out as estimates.
- **It predicts loss, not ability.** More on that in section 4.

### Training FLOPs ≈ 6ND

Training costs about **6 FLOPs per parameter per token**: 2 for the forward pass (a multiply and an add per
weight) and 4 for the backward pass (gradients with respect to both activations and weights). `training_flops`:

<!-- result: lesson44 | worked | ignore=70 1.4 -->
```
70B params × 1.4T tokens:   6 × 70e9 × 1.4e12 = 5.88e23 FLOPs
 7B params × 2T tokens:     8.4e22 FLOPs
 8B params × 15T tokens:    7.2e23 FLOPs
```
<!-- /result -->

Converted to hardware with lesson 41's numbers (H100, 989 TFLOPS bf16, 40% utilisation): 7.2e23 / (3.96e14 ×
86,400) ≈ **21,000 H100-days**, about 2,000 GPUs for 10 days. Inference, for comparison, costs about **2N FLOPs
per token** (forward pass only), which is what lesson 41's prefill formula used.

## 2. Chinchilla: compute-optimal training

For a fixed compute budget C = 6ND, should you train a bigger model on less data or a smaller one on more?
Hoffmann et al. (2022, "Chinchilla") found the loss-optimal split is roughly **20 tokens per parameter**, so N
and D should grow together. Solving C = 6 · N · 20N gives `chinchilla_optimal`:

<!-- result: lesson44 | analytical -->
> **Analytical.** Chinchilla's rule of thumb (20 tokens per parameter) applied to C = 6ND; the real optimum depends on the data and recipe.

| Budget (FLOPs) | Optimal params | Optimal tokens |
|---|---|---|
| 1e22 | 9.1B | 0.18T |
| 1e23 | 28.9B | 0.58T |
| 1e24 | 91.3B | 1.83T |
| 1e25 | 288.7B | 5.77T |
<!-- /result -->

Each 10× of compute buys about 3.2× parameters and 3.2× data (√10 each). By this measure, earlier models like
GPT-3 (175B on 300B tokens, 1.7 tokens per parameter) were badly undertrained: the same compute spent on a
smaller model with more data would have gone further.

## 3. Why deployed models break the Chinchilla rule

Chinchilla minimises *training* compute for a given loss. But a deployed model is trained once and then serves
an enormous number of tokens, so **lifetime cost is dominated by inference**.

Take the 8B-on-15T model above: 1,875 tokens per parameter, almost 100× past Chinchilla. Its training budget,
7.2e23 FLOPs, would be "optimally" spent on a **77B** model with 1.55T tokens. Now compare serving costs at
2N FLOPs per token:

<!-- result: lesson44 | worked -->
```
8B:   1.6e10 FLOPs per token served
77B:  1.55e11 FLOPs per token served          (~10× more, every token, forever)
after 10T tokens served, the difference is 1.4e24 FLOPs, twice the whole training budget
```
<!-- /result -->

The small model also fits on one GPU instead of four (lesson 41), with lower latency and more users per GPU.
Training it past "optimal" costs extra compute once, and that extra is repaid by every request afterwards. That's
the trade an AI engineer cares about, and it's why the open models you deploy are small and heavily trained, and
why distilling or fine-tuning a small model for your task (lesson 25) is standard practice. For a product, the
right question is "which model meets my quality bar at the lowest serving cost?", not "which is
compute-optimal?".

## 4. What scaling laws don't tell you

- **They predict loss, not your task's accuracy.** Next-token loss falls smoothly. Some downstream abilities
  improve smoothly too. Others seem to jump at some scale, though part of that "emergence" comes from all-or-nothing
  metrics (exact match) hiding smooth underlying progress.
- **Data quality shifts the curve.** Better-filtered data gives a lower curve at the same compute. The constants
  are specific to a dataset and recipe.
- **Fine-tuning and post-training change behaviour** in ways pretraining loss doesn't capture.

So for your product, the scaling law that matters is **your eval** (lesson 20) plotted against model size and
cost per task. That's a curve you can actually measure.

## 5. Test-time compute: buying accuracy per question

You can also spend more compute *per question* at inference time. Say a model solves a task with probability
p = 0.3 per attempt. What can n attempts buy?

### Best-of-n with a perfect verifier (coverage)

Sample n answers. If you can *check* answers (unit tests, a math checker, a compiler, a schema validator), return
one that passes. You succeed if at least one sample is right:

<!-- result: lesson44 | worked -->
```
coverage(p, n) = 1 − (1 − p)^n

n            1      4      16     64
coverage    0.30   0.76   0.997  1.000
```
<!-- /result -->

This is pass@k from lesson 20 (`pass_at_k` estimates it from n trials with c successes; the test checks the two
agree). How many samples do you need?

<!-- result: lesson44 | worked | ignore=0.90 0.99 0.1 -->
```
samples_for(p, target) = ⌈ log(1 − target) / log(1 − p) ⌉

samples_for(0.3, 0.90) = 7     samples_for(0.3, 0.99) = 13     samples_for(0.1, 0.90) = 22
```
<!-- /result -->

Going from 90% to 99% coverage takes about twice the samples, and a model three times weaker needs about three
times as many. If p is 0, no number of samples helps: `samples_for(0, 0.9)` is infinite. Test-time compute
multiplies the model's ability, but it can't create it.

### Majority vote (self-consistency)

With no verifier, sample n answers and return the most common one. `majority_vote` simulates it (20,000
trials). It helps **only if the right answer is the single most likely answer**:

<!-- result: lesson44 | simulated -->
> **Simulated.** The answer distributions are set in code; 20,000 trials each.

| n | p(right)=0.4; wrong answers 0.3 / 0.2 / 0.1 | p(right)=0.3; one wrong answer at 0.45, another 0.25 |
|---|---|---|
| 1 | 0.402 | 0.297 |
| 5 | 0.497 | 0.269 |
| 15 | 0.623 | 0.210 |
| 45 | 0.781 | **0.113** |
<!-- /result -->

In the first case the right answer is the most common (0.4 against at most 0.3), so voting grows it towards
certainty. In the second case one wrong answer is *more* common than the right one (0.45 against 0.3), and voting
converges on the common mistake with growing confidence: 45 samples are worse than 1. **Voting amplifies the
model's mode, whatever it is.** It works on tasks where the model is mostly right with scattered errors, like
arithmetic. It backfires on tasks with a typical misconception, a trick question the model usually gets wrong the
same way.

### Best-of-n with an imperfect verifier

Most real verifiers are imperfect: a reward model, an LLM judge, a heuristic. `verified_best_of_n` computes the
exact accuracy when the verifier accepts a correct answer with probability `tpr` and a wrong one with probability
`fpr`, picks uniformly among accepted samples, and falls back to a random sample if it accepts none:

<!-- result: lesson44 | analytical -->
> **Analytical.** Exact probabilities for an assumed p = 0.3 and assumed verifier error rates.

| n | Good verifier (tpr 0.95, fpr 0.05) | Weak verifier (tpr 0.70, fpr 0.40) |
|---|---|---|
| 1 | 0.300 | 0.300 |
| 4 | 0.705 | 0.412 |
| 16 | 0.889 | 0.429 |
| 64 | 0.891 | 0.429 |
<!-- /result -->

Both curves flatten, and the plateau has a closed form. With many samples, you are picking uniformly from the
pool of accepted samples, so accuracy approaches the verifier's **precision** on that pool:

<!-- result: lesson44 | worked -->
```
ceiling = p · tpr / (p · tpr + (1 − p) · fpr)

good verifier:  0.3 × 0.95 / (0.3 × 0.95 + 0.7 × 0.05) = 0.285 / 0.320 = 0.891
weak verifier:  0.3 × 0.70 / (0.3 × 0.70 + 0.7 × 0.40) = 0.210 / 0.490 = 0.429
```
<!-- /result -->

That's exactly where the tables level off. **The verifier caps the gain, and no number of samples gets past the
cap.** A weak verifier caps you at 43% however much you spend. Note what drives the ceiling: the false-positive
rate, weighted by how common wrong answers are. When the model is usually wrong (low p), even a small fpr floods
the accepted pool with wrong answers.

This is the most practical result in the lesson:

- **Coding agents run tests** because a good test suite is a nearly perfect verifier (fpr close to 0), so extra
  attempts turn into extra accuracy. That's also why "write a failing test first" (lesson 31) makes agents
  better: it builds the verifier before the attempts.
- **For tasks without a checker, invest in the verifier before the samples.** Lowering a judge's false-positive
  rate from 0.4 to 0.05 moved the ceiling from 0.43 to 0.89. Validate the judge against human labels and measure
  its tpr and fpr (lesson 21), and you can calculate in advance whether more samples will help.
- **Reasoning models** ("thinking" tokens) are test-time compute *inside* one sample. The model writes a longer
  chain of reasoning before answering, trained with reinforcement learning against verifiable rewards (tests,
  checkers), the same verifiers as above, used during training. You pay for those tokens at output prices and in
  latency.

### pass@k vs pass^k: capability vs reliability

Coverage answers "can it *ever* solve this, given k tries and a checker?". Users usually ask the opposite
question: "will it solve this *every* time I ask?". That's **pass^k**, the chance that all k independent attempts
succeed (`pass_hat_k` in `evals/stats.py`, lesson 20):

<!-- result: lesson44 | worked -->
```
p = 0.3:  pass@4 = 1 − 0.7^4 = 0.76      pass^4 = 0.3^4 = 0.008
p = 0.9:  pass@4 = 0.9999                pass^4 = 0.9^4 = 0.66
```
<!-- /result -->

A model that's 90% reliable per attempt fails at least once in a third of 4-attempt sequences. For agents that
must complete multi-step tasks unattended, pass^k is the honest metric, and test-time compute with a verifier is
how you push p itself up.

## 6. The cost side

n samples cost about n times the output tokens. The shared prompt can be cached, and many APIs accept an `n=`
parameter that shares one prefill across samples. Latency need not grow if the samples run in parallel (lesson
37), but cost does. The economical patterns:

- **Cascades** (lesson 26): one sample from a cheap model, check it, and spend more (more samples or a bigger
  model) only when the verifier rejects it. Most questions are settled by the first sample.
- **Adaptive n**: stop sampling as soon as the verifier accepts, or as soon as votes reach a clear majority.
- **Compare on your eval, with cost.** "One call to a big model" vs "five calls to a small model plus a verifier"
  has no general answer. Run both on your eval and compare accuracy per dollar and p95 latency.

## Common mistakes

- **Fitting a scaling law without a floor.** On synthetic runs it predicted 1.97 where the truth was 2.23: big runs disappoint.
- **Treating far extrapolations as facts.** 0.5% noise moved the floor estimate by 0.06.
- **Choosing a model size by Chinchilla.** It optimises training compute. Deployment is about serving cost at
  your quality bar.
- **Assuming more samples always help.** Voting got *worse* with n when a wrong answer was the mode.
- **Spending on samples when the verifier is the bottleneck.** With fpr 0.4, accuracy is capped at 43%.
- **Reporting pass@k as reliability.** 76% pass@4 can be 0.8% pass^4.

## Key takeaways

- Loss ≈ E + A · C^−α: fit on small runs with a floor, extrapolate carefully, and remember it predicts loss,
  not your task.
- Training ≈ 6ND FLOPs, inference ≈ 2N per token. Chinchilla's rule is about 20 tokens per parameter for
  compute-optimal training.
- Deployed models train far past Chinchilla (8B on 15T is about 1,900 tokens per parameter) because inference
  volume dominates lifetime cost.
- With a perfect verifier, coverage = 1 − (1 − p)^n: 0.3 → 0.76 → 0.997 for n = 1, 4, 16.
- Majority voting amplifies the mode: it helps only when the right answer is the most likely one.
- An imperfect verifier caps accuracy at its precision, p·tpr / (p·tpr + (1−p)·fpr). Improve the verifier
  before adding samples.
- pass@k measures capability with a checker. pass^k measures reliability, which is what users experience.

## Interview questions

1. **What is a scaling law, and how would you use one to decide whether to train a bigger model?** An empirical
   power law, loss ≈ E + A · C^−α, that holds across orders of magnitude. Train several small models across 2-3
   orders of magnitude of compute, fit with a floor, extrapolate the loss at the proposed budget, and check the
   predicted gain against what your evals need, allowing for extrapolation error.
2. **Training FLOPs for a 7B model on 2T tokens? Is that Chinchilla-optimal? Why might you deliberately train
   longer?** 6 × 7e9 × 2e12 = 8.4e22 FLOPs. Chinchilla would put 7B at about 140B tokens, so this is about 14×
   past optimal. You do it on purpose: a smaller, longer-trained model reaches a quality bar with far cheaper
   inference, which dominates lifetime cost.
3. **pass@k vs majority vote: when does sampling more help, and when can it hurt?** With a verifier, more samples
   always raise coverage, up to the verifier's precision ceiling. Without one, voting helps only when the right
   answer is the most likely single answer. If a wrong answer is the mode, voting converges on it (0.30 → 0.11
   at n = 45 in the lesson's simulation).
4. **Why do coding agents benefit more from extra samples than open-ended writing tasks do?** Code has a near
   perfect verifier: tests, compilers, type checkers with very low false-positive rates. So extra samples turn
   into accuracy almost up to coverage. Writing has only weak verifiers (judges), whose false-positive rate caps
   the gain.
5. **Fixed inference budget: one call to a big model, or five to a small one with a verifier. How do you
   decide?** Estimate first: small-model p, the verifier's tpr and fpr, then coverage and the precision ceiling.
   Then measure both on your eval, comparing accuracy, cost and p95 latency, and include the verifier's own cost.
6. **A judge accepts 70% of correct answers and 40% of wrong ones. Your model is right 30% of the time. What's the
   best accuracy best-of-n can reach?** 0.3 × 0.7 / (0.3 × 0.7 + 0.7 × 0.4) ≈ 0.43, whatever n is. To do better,
   improve the judge (mainly its false-positive rate) or the model.

## Exercises

1. Run your eval suite (lesson 20) at n = 1, 2, 4, 8 trials per task. Fit a power law to the failure rate as a
   function of n. Which tasks have p = 0, where no n will ever help?
2. Add a `best_of_n` mode to the eval runner that uses a task's `checks` as the verifier. Compare measured
   accuracy with `coverage(p, n)` using each task's measured p.
3. Plot majority-vote accuracy against n for p from 0.2 to 0.6 with a fixed wrong-answer distribution. Find the
   crossover p where voting stops hurting, and explain it.
4. Measure an LLM judge's tpr and fpr against 50 human-labelled answers (lesson 21). Predict the best-of-n
   ceiling with the precision formula, then check it by running best-of-n.
5. Re-run the floor-fit experiment with 1% and 2% noise and 100 random seeds. How wide is the spread of
   predictions at 10^24, and how does it change if you add a run at 10^23?

Next: [Lesson 45: Case study: Hermes Lite for a million users](45-case-study-scaling.md)

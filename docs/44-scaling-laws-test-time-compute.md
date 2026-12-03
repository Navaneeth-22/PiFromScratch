# Lesson 44: Scaling laws and test-time compute

**Code:** [`internals/scaling_laws.py`](../hermes_lite/internals/scaling_laws.py) · **Tests:** `tests/test_scaling.py` (`test_power_law_*`, `test_chinchilla_*`, `test_test_time_compute`)

"Scaling" has a second meaning in AI: how model quality changes as you spend more compute, either
in training or at inference time. You won't train frontier models, but you'll be asked about
these results in interviews, and they explain decisions you make every week: which model size to
use, whether to sample more than once, and why coding agents run tests.

## Training scaling laws

Kaplan et al. (2020) found that a language model's loss falls as a **power law** in parameters
N, training tokens D and compute C, over many orders of magnitude:

```
L(C) ≈ E + A · C^(-α)
```

E is the **irreducible loss** (the entropy of text itself). On log-log axes, `L - E` is a straight
line, which is what makes these laws useful: fit them on small, cheap runs, then **extrapolate**
to predict a big run before paying for it. `fit_power_law_with_floor` does exactly this:
`test_power_law_fit_recovers_exponent_and_floor` generates losses from a known law, recovers the
exponent and floor, and predicts an unseen larger budget within 1%.

Two rules of thumb to memorise:

- **Training compute ≈ 6 · N · D** FLOPs (2 for the forward pass, 4 for the backward pass, per
  parameter per token). A 70B model on 1.4T tokens: 6 × 70e9 × 1.4e12 ≈ 5.9e23 FLOPs.
- **Chinchilla** (Hoffmann et al. 2022): for a fixed compute budget, the loss-optimal split is
  roughly **20 tokens per parameter**, so N and D grow together. `chinchilla_optimal(1e24)` gives
  ~91B parameters on ~1.8T tokens. Earlier models (GPT-3: 175B on 300B tokens) were
  undertrained by this measure.

### Why modern small models break the Chinchilla rule

Chinchilla optimises *training* compute. But a model is trained once and then serves billions of
tokens, so **inference cost** dominates over its lifetime. A smaller model trained on far more
data (8B on 15T tokens: ~1,900 tokens per parameter) costs more to train than "optimal" but is
cheaper and faster for every request afterwards, which is exactly the trade an AI engineer cares
about (lesson 41: an 8B model fits one GPU; 70B needs four). This is also why distillation and
fine-tuning small models (lesson 25) are standard practice.

### What scaling laws don't tell you

They predict **loss** (next-token prediction), not your task's accuracy. Some abilities improve
smoothly with scale; others appear to jump. Data quality shifts the whole curve. So for your
product, the "scaling law" that matters is your eval (lesson 20) plotted against model size and cost.

## Test-time compute: spend more at inference

You can also buy accuracy per question by sampling more. Say a model solves a task with
probability p = 0.3 per attempt.

**Best-of-n with a perfect verifier.** Sample n answers; if you can *check* answers (unit tests,
a math checker, a compiler), pick one that passes. P(success) = coverage = 1 - (1 - p)^n:

```
n           1      4      16     64
coverage   0.30   0.76   0.997  1.0
```

This equals pass@k from lesson 20. You need `samples_for(0.3, 0.99)` = 13 samples for 99%
coverage, `samples_for(0.1, 0.9)` = 22 for a weaker model.

**Majority vote (self-consistency).** No verifier: sample n, return the most common answer. It
helps **only if the right answer is the single most likely answer**:

```
p(right)=0.4, wrong answers 0.3/0.2/0.1:    n=1: 0.40   n=5: 0.50   n=15: 0.62   n=45: 0.78
p(right)=0.3, one wrong answer at 0.45:     n=1: 0.30   n=5: 0.27   n=15: 0.21
```

In the second case voting makes things **worse** as n grows: it converges confidently on the
common mistake. Voting amplifies whatever the model's mode is.

**Best-of-n with an imperfect verifier** (a reward model, an LLM judge). `verified_best_of_n`
computes the exact accuracy when the verifier accepts correct answers with probability `tpr` and
wrong ones with `fpr`:

```
good verifier (tpr 0.95, fpr 0.05):   n=1: 0.30   n=4: 0.71   n=16: 0.89
weak verifier (tpr 0.70, fpr 0.40):   n=1: 0.30   n=4: 0.41   n=16: 0.43
```

**The verifier caps the gain.** With a weak verifier, 16 samples buy almost nothing over 4. This
is the most practical lesson here:

- **Coding agents run tests** because the test suite is a near-perfect verifier: it turns extra
  attempts into extra accuracy. That's why "write a failing test first" (lesson 31) also makes
  agents better.
- For tasks without a checker, invest in the verifier (a calibrated judge, lesson 21, validated
  against human labels) before you invest in more samples.
- **Reasoning models** ("thinking" tokens) are test-time compute inside a single sample: the model
  generates a longer chain of reasoning, trained with reinforcement learning against verifiable
  rewards. You pay for those tokens (output price) and in latency.

### The cost side

n samples cost n times the output tokens (the shared prompt can be cached, and `n=` in one
request shares the prefill). Lesson 26's cascade is the economical version: one sample from a
cheap model, more samples or a bigger model only when the verifier rejects it.

## Interview questions

1. What is a scaling law, and how would you use one to decide whether to train a bigger model?
2. Training FLOPs for a 7B model on 2T tokens? Is that Chinchilla-optimal? Why might you
   deliberately train longer?
3. pass@k vs majority vote: when does sampling more help, and when can it hurt?
4. Why do coding agents benefit more from extra samples than open-ended writing tasks do?
5. You have a fixed inference budget: one call to a big model, or five to a small one with a
   verifier. How do you decide? (Answer: measure both on your eval, with the cost.)

## Exercises

1. Run your eval suite (lesson 20) at n = 1, 2, 4, 8 trials per task and fit a power law to the
   failure rate as a function of n.
2. Add a `best_of_n` mode to the eval runner that uses a task's `checks` as the verifier.
3. Plot majority-vote accuracy against n for p from 0.2 to 0.6 with a fixed wrong-answer
   distribution. Where's the crossover?

Next: [Lesson 45: Case study: Hermes Lite for a million users](45-case-study-scaling.md)

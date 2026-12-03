"""Scaling laws and test-time compute (lesson 44).

"Scaling" also means the other thing: how model quality scales with
compute. Two results every AI engineer should be able to reason with:

**Training scaling laws** (Kaplan et al. 2020; Hoffmann et al. 2022,
"Chinchilla"). Loss falls as a power law in parameters N, data D and
compute C, down to an irreducible floor:

    L(C) ~ E + A * C^(-alpha)          (a straight line on log-log axes, minus E)
    C    ~ 6 * N * D                   training FLOPs: ~6 per parameter per token
    compute-optimal: D ~ 20 * N        (Chinchilla: ~20 tokens per parameter)

So a 70B model is "compute-optimal" at ~1.4T tokens. Modern small models
train far past that (e.g. 8B on 15T tokens) on purpose: training once costs
more, but every inference afterwards is cheaper. Inference volume, not just
training compute, decides model size.

**Test-time compute.** You can also buy quality at inference time by
sampling more:

    best-of-n with a perfect verifier  P(success) = 1 - (1 - p)^n   (coverage, = pass@n)
    majority vote (self-consistency)   helps only when the right answer is the
                                       most likely single answer; can hurt otherwise
    best-of-n with a reward model      capped by how good the verifier is

Coverage grows fast with n, but only if you can *recognise* the right answer
(tests for code, a checker for math). Without a verifier you're limited to
voting. This is why coding agents run tests: the test suite is the verifier
that turns extra samples into extra accuracy.
"""

from __future__ import annotations

import math

import numpy as np


def fit_power_law(x: list[float], y: list[float]) -> tuple[float, float]:
    """Fit y = a * x^(-b) by least squares on log-log axes. Returns (a, b)."""
    lx, ly = np.log(np.asarray(x, dtype=float)), np.log(np.asarray(y, dtype=float))
    slope, intercept = np.polyfit(lx, ly, 1)
    return float(math.exp(intercept)), float(-slope)


def fit_power_law_with_floor(x: list[float], y: list[float], grid: int = 200) -> tuple[float, float, float]:
    """Fit y = E + a * x^(-b): search the floor E, fit a power law to y - E, keep the best fit."""
    ys = np.asarray(y, dtype=float)
    xs = np.asarray(x, dtype=float)
    best = (math.inf, 0.0, 0.0, 0.0)
    for e in np.linspace(0, ys.min() * 0.999, grid):
        a, b = fit_power_law(list(xs), list(ys - e))
        err = float(((a * xs ** (-b) + e - ys) ** 2).sum())
        if err < best[0]:
            best = (err, float(e), a, b)
    return best[1], best[2], best[3]


def predict(e: float, a: float, b: float, x: float) -> float:
    return e + a * x ** (-b)


def training_flops(params: float, tokens: float) -> float:
    """~6 FLOPs per parameter per token: 2 forward, 4 backward."""
    return 6 * params * tokens


def chinchilla_optimal(compute_flops: float, tokens_per_param: float = 20.0) -> tuple[float, float]:
    """Compute-optimal (params, tokens) for a FLOP budget: C = 6ND with D = r*N."""
    n = math.sqrt(compute_flops / (6 * tokens_per_param))
    return n, tokens_per_param * n


def coverage(p: float, n: int) -> float:
    """Best-of-n with a perfect verifier: the chance at least one of n samples is right."""
    return 1 - (1 - p) ** n


def samples_for(p: float, target: float) -> float:
    """How many samples to reach a target coverage (inf if p is 0)."""
    if p <= 0:
        return math.inf
    if p >= 1:
        return 1
    return math.ceil(math.log(1 - target) / math.log(1 - p))


def majority_vote(p: float, n: int, wrong_answers: list[float] | None = None, trials: int = 20_000, seed: int = 0) -> float:
    """Accuracy of self-consistency (majority vote over n samples), by simulation.

    p is the chance one sample gives the right answer; wrong_answers is how the remaining
    1 - p splits across distinct wrong answers (default: three wrong answers taking 60%,
    30% and 10% of it). Ties are broken at random.
    """
    if wrong_answers is None:
        wrong_answers = [(1 - p) * 0.6, (1 - p) * 0.3, (1 - p) * 0.1]
    probs = np.array([p, *wrong_answers])
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, probs, size=trials)  # (trials, answers)
    top = draws.max(axis=1, keepdims=True)
    winners = draws == top
    # Correct when answer 0 is among the winners; ties split evenly.
    return float((winners[:, 0] / winners.sum(axis=1)).mean())


def verified_best_of_n(p: float, n: int, tpr: float, fpr: float) -> float:
    """Best-of-n with an imperfect verifier: pick a sample the verifier accepts (uniformly).

    tpr = P(accept | correct), fpr = P(accept | wrong). With no accepted sample, fall back to
    a random sample. Exact: sums over how many samples are correct and how many of each are accepted.
    """
    def binom(m: int, q: float) -> list[float]:
        return [math.comb(m, i) * q**i * (1 - q) ** (m - i) for i in range(m + 1)]

    total = 0.0
    for k, pk in enumerate(binom(n, p)):  # k of the n samples are correct
        acc_c, acc_w = binom(k, tpr), binom(n - k, fpr)  # how many of each the verifier accepts
        for a, pa in enumerate(acc_c):
            for b, pb in enumerate(acc_w):
                if a + b:
                    total += pk * pa * pb * a / (a + b)  # pick uniformly among accepted
                else:
                    total += pk * pa * pb * k / n  # nothing accepted: pick any sample
    return total

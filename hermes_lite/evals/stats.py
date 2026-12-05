"""Statistics for evals (lesson 20): is a difference real or noise?

LLM agents are stochastic. "Version B passed 14/20, version A passed 12/20"
means almost nothing on its own. The tools below turn pass/fail results into
statements you can defend.

pass@k   P(at least one of k attempts succeeds). Unbiased estimator from the
         Codex paper (Chen et al. 2021), computed from n >= k samples with c
         successes: 1 - C(n-c, k) / C(n, k). Measures *capability*.
pass^k   P(all k attempts succeed). If the true success rate is p, that's p^k; from n
         samples with c successes the UNBIASED estimate is C(c, k) / C(n, k), which is
         a little lower than (c/n)^k (7/10 at k=3: 0.29 vs 0.34). Measures
         *reliability*: an agent that works 70% of the time fails a 5-step
         workflow 83% of the time. From tau-bench (Yao et al. 2024).
bootstrap CI   resample tasks with replacement many times; the spread of the
               resampled means is your uncertainty. No distribution assumptions.
paired bootstrap   compare two runs on the SAME tasks by resampling per-task
                   differences. Much more sensitive than comparing two separate CIs.
"""

from __future__ import annotations

import random
from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of P(k independent attempts ALL succeed): C(c, k) / C(n, k)."""
    if k > n:
        raise ValueError("need at least k samples")
    return comb(c, k) / comb(n, k)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci(values: list[float], iters: int = 5000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high) of a 1-alpha bootstrap confidence interval over per-task scores."""
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(iters))
    return mean(values), means[int(iters * alpha / 2)], means[int(iters * (1 - alpha / 2)) - 1]


def paired_bootstrap(a: dict[str, float], b: dict[str, float], iters: int = 5000, seed: int = 0) -> dict:
    """Compare per-task scores of two runs on the same tasks.

    Returns the mean difference (b - a), its 95% CI, and p_better = fraction of
    resamples where b beat a. If the CI excludes 0, the difference is unlikely to be noise.
    """
    tasks = sorted(set(a) & set(b))
    diffs = [b[t] - a[t] for t in tasks]
    if not diffs:
        return {"tasks": 0}
    rng = random.Random(seed)
    n = len(diffs)
    resampled = sorted(mean([diffs[rng.randrange(n)] for _ in range(n)]) for _ in range(iters))
    return {
        "tasks": n,
        "mean_diff": mean(diffs),
        "ci95": (resampled[int(iters * 0.025)], resampled[int(iters * 0.975) - 1]),
        "p_better": sum(d > 0 for d in resampled) / iters,
        "significant": resampled[int(iters * 0.025)] > 0 or resampled[int(iters * 0.975) - 1] < 0,
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))
    return s[idx]

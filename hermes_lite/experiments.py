"""LLMOps: online experiments, user feedback, the data flywheel and drift (lesson 52).

Offline evals (lessons 19-21) tell you whether a change is better on a fixed
dataset. Production asks different questions: is it better for real users, is
the traffic still like the eval set, and how do you turn what users do into the
next round of improvements? This module provides the statistics for those
questions, each checked by simulation:

* ``ztest_two_proportions`` / ``sample_size_per_arm``: A/B tests on rates.
* ``peeking_false_positive_rate``: what checking a test every day does to its
  error rate.
* ``feedback_estimates``: why thumbs-up rates mislead, and how to correct them.
* ``psi`` / ``embedding_drift``: detect when production inputs drift away from
  what you evaluated on.
* ``labeling_yield``: which production samples to send for labelling.
* ``canary_check``: an automated go / no-go rule for a gradual rollout.

    uv run python -m hermes_lite.experiments
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# ---- A/B testing --------------------------------------------------------------------------------------


def normal_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def normal_ppf(p: float) -> float:
    """Inverse of normal_cdf by bisection (accurate to ~1e-9, plenty for planning)."""
    lo, hi = -10.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if normal_cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2


@dataclass
class ZTest:
    rate_a: float
    rate_b: float
    diff: float
    ci95: tuple[float, float]
    z: float
    p_value: float


def ztest_two_proportions(succ_a: int, n_a: int, succ_b: int, n_b: int) -> ZTest:
    """Two-sided test that two success rates differ (pooled standard error for z, unpooled for the interval)."""
    pa, pb = succ_a / n_a, succ_b / n_b
    pool = (succ_a + succ_b) / (n_a + n_b)
    se_pool = math.sqrt(pool * (1 - pool) * (1 / n_a + 1 / n_b)) or 1e-12
    z = (pb - pa) / se_pool
    se = math.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    return ZTest(pa, pb, pb - pa, (pb - pa - 1.96 * se, pb - pa + 1.96 * se), z, 2 * (1 - normal_cdf(abs(z))))


def sample_size_per_arm(p_base: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per arm to detect an absolute change of `mde` from `p_base` with the given error rates."""
    p_new = p_base + mde
    z_a, z_b = normal_ppf(1 - alpha / 2), normal_ppf(power)
    p_bar = (p_base + p_new) / 2
    n = (z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(p_base * (1 - p_base) + p_new * (1 - p_new))) ** 2 / mde**2
    return math.ceil(n)


def peeking_false_positive_rate(p: float = 0.3, n_per_day: int = 200, days: int = 20, trials: int = 2000,
                                seed: int = 0) -> tuple[float, float]:
    """A/A tests (no real difference). Returns (false-positive rate checking once at the end,
    false-positive rate stopping the first day p < 0.05)."""
    rng = np.random.default_rng(seed)
    end_only = peeking = 0
    for _ in range(trials):
        a = rng.binomial(n_per_day, p, days).cumsum()
        b = rng.binomial(n_per_day, p, days).cumsum()
        ns = n_per_day * np.arange(1, days + 1)
        stopped = False
        for d in range(days):
            if ztest_two_proportions(int(a[d]), int(ns[d]), int(b[d]), int(ns[d])).p_value < 0.05:
                stopped = True
                break
        peeking += stopped
        end_only += ztest_two_proportions(int(a[-1]), int(ns[-1]), int(b[-1]), int(ns[-1])).p_value < 0.05
    return end_only / trials, peeking / trials


# ---- feedback -----------------------------------------------------------------------------------------
@dataclass
class FeedbackSim:
    true_quality: float
    response_rate: float
    thumbs_up_share: float  # what the dashboard shows: ups / (ups + downs)
    corrected: float  # thumbs reweighted by how likely each kind of user is to vote
    implicit_quality: float  # 1 - rate of "bad" implicit signals (regenerate, rephrase, abandon)


def feedback_estimates(true_quality: float = 0.8, n: int = 20000, p_vote_if_good: float = 0.02,
                       p_vote_if_bad: float = 0.12, implicit_noise: float = 0.1, seed: int = 0) -> FeedbackSim:
    """Users vote rarely, and unhappy users vote far more often than happy ones."""
    rng = random.Random(seed)
    ups = downs = implicit_bad = 0
    for _ in range(n):
        good = rng.random() < true_quality
        if rng.random() < (p_vote_if_good if good else p_vote_if_bad):
            ups, downs = ups + good, downs + (not good)
        # An implicit signal (regenerate / rephrase / abandon) fires for most bad answers and a few good ones.
        if rng.random() < ((1 - implicit_noise) if not good else implicit_noise / 2):
            implicit_bad += 1
    votes = ups + downs
    # Inverse propensity weighting: each vote stands for 1/p_vote users like it.
    w_up, w_down = ups / p_vote_if_good, downs / p_vote_if_bad
    implicit_rate = implicit_bad / n
    # Invert the noise model: rate = (1 - q) * (1 - noise) + q * noise / 2
    implicit_q = (1 - implicit_noise - implicit_rate) / (1 - implicit_noise - implicit_noise / 2)
    return FeedbackSim(true_quality, votes / n, ups / max(1, votes), w_up / (w_up + w_down), implicit_q)


# ---- drift --------------------------------------------------------------------------------------------
def psi(expected: Sequence[float] | Sequence[str], actual: Sequence[float] | Sequence[str], bins: int = 10) -> float:
    """Population Stability Index: sum over bins of (a - e) * ln(a / e). Rule of thumb: < 0.1 stable,
    0.1-0.25 moderate shift, > 0.25 large shift. Numbers are binned by the expected data's deciles."""
    if isinstance(expected[0], str):
        cats = sorted({str(v) for v in expected} | {str(v) for v in actual})
        ce, ca = Counter(map(str, expected)), Counter(map(str, actual))
        e = np.array([ce[c] for c in cats], float)
        a = np.array([ca[c] for c in cats], float)
    else:
        edges = np.quantile(np.asarray(expected, float), np.linspace(0, 1, bins + 1)[1:-1])
        e = np.bincount(np.searchsorted(edges, expected), minlength=bins).astype(float)
        a = np.bincount(np.searchsorted(edges, actual), minlength=bins).astype(float)
    e = np.clip(e / e.sum(), 1e-4, None)
    a = np.clip(a / a.sum(), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


@dataclass
class EmbeddingDrift:
    centroid_similarity: float  # cosine between the mean embeddings of the reference and current samples
    novel_share: float  # share of current inputs farther from the reference than `percentile`% of normal inputs
    threshold: float
    same_sample_neighbours: float  # k-NN two-sample test: 0.5 = indistinguishable, 1.0 = completely separate


def embedding_drift(baseline: list[str], current: list[str], percentile: float = 5.0) -> EmbeddingDrift:
    """Split the baseline in two: one half is the reference index, the other calibrates what 'normal' distance
    looks like. A current input is novel if its nearest reference neighbour is less similar than the
    `percentile`-th percentile of normal inputs, so about `percentile`% of inputs are novel when nothing changed."""
    from hermes_lite.rag.embeddings import HashingEmbedder

    emb = HashingEmbedder(512)
    ref, calib = emb.embed(baseline[::2]), emb.embed(baseline[1::2])
    threshold = float(np.percentile((calib @ ref.T).max(1), percentile))
    cur = emb.embed(current)
    cr, cc = ref.mean(0), cur.mean(0)
    cos = float(cr @ cc / (np.linalg.norm(cr) * np.linalg.norm(cc)))
    return EmbeddingDrift(cos, float(((cur @ ref.T).max(1) < threshold).mean()), threshold, knn_two_sample(ref, cur))


def knn_two_sample(a: np.ndarray, b: np.ndarray, k: int = 10) -> float:
    """Pool two samples of embeddings; for each point, what share of its k nearest neighbours come from its own
    sample? With equal-sized samples from the same distribution that's about 0.5; drift pushes it towards 1."""
    n = min(len(a), len(b))
    x = np.vstack([a[:n], b[:n]])
    y = np.r_[np.zeros(n), np.ones(n)]
    sims = x @ x.T
    np.fill_diagonal(sims, -np.inf)
    nn = np.argpartition(-sims, k, axis=1)[:, :k]
    return float((y[nn] == y[:, None]).mean())


# ---- the data flywheel: what to label -------------------------------------------------------------------
def labeling_yield(n: int = 10000, budget: int = 200, seed: int = 0) -> dict[str, float]:
    """Errors found per 100 labels, by sampling strategy. Each logged answer has a model confidence; wrong answers
    tend to have lower confidence and to come with negative signals (regenerate, thumbs down)."""
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        wrong = rng.random() < 0.1
        conf = min(1.0, max(0.0, rng.gauss(0.55 if wrong else 0.8, 0.15)))
        signal = rng.random() < (0.5 if wrong else 0.05)
        items.append((wrong, conf, signal))
    random_pick = rng.sample(items, budget)
    low_conf = sorted(items, key=lambda x: x[1])[:budget]
    flagged = [x for x in items if x[2]]
    signal_pick = rng.sample(flagged, min(budget, len(flagged)))
    rate = lambda picks: 100 * sum(x[0] for x in picks) / len(picks)  # noqa: E731
    return {"random": rate(random_pick), "lowest confidence": rate(low_conf), "negative signal": rate(signal_pick)}


# ---- rollout ----------------------------------------------------------------------------------------
@dataclass
class CanaryDecision:
    action: str  # continue | promote | rollback
    reasons: list[str]


def canary_check(control: dict[str, float], canary: dict[str, float], n_canary: int, min_samples: int = 500,
                 max_regression: dict[str, float] | None = None) -> CanaryDecision:
    """Compare canary metrics with control. `max_regression` gives the worst acceptable change per metric
    (negative = lower is worse, e.g. task_success: -0.02; positive = higher is worse, e.g. p95_latency_ms: 300)."""
    limits = max_regression or {"task_success": -0.02, "error_rate": 0.01, "p95_latency_ms": 300, "cost_per_task": 0.002}
    reasons = []
    for metric, limit in limits.items():
        delta = canary[metric] - control[metric]
        if (limit < 0 and delta < limit) or (limit > 0 and delta > limit):
            reasons.append(f"{metric} {control[metric]:g} -> {canary[metric]:g} (limit {limit:+g})")
    if reasons:
        return CanaryDecision("rollback", reasons)  # roll back on a clear regression even before min_samples
    if n_canary < min_samples:
        return CanaryDecision("continue", [f"{n_canary}/{min_samples} samples"])
    return CanaryDecision("promote", ["all metrics within limits"])


# ---- demo -----------------------------------------------------------------------------------------------
def _demo() -> None:  # pragma: no cover
    print("== A/B test: new prompt vs old, task success over 4,000 conversations each")
    t = ztest_two_proportions(2480, 4000, 2600, 4000)
    print(f"  {t.rate_a:.3f} -> {t.rate_b:.3f}: diff {t.diff:+.3f}, 95% CI ({t.ci95[0]:+.3f}, {t.ci95[1]:+.3f}), p = {t.p_value:.4f}")
    t = ztest_two_proportions(248, 400, 260, 400)
    print(f"  same rates with 400 each: diff {t.diff:+.3f}, 95% CI ({t.ci95[0]:+.3f}, {t.ci95[1]:+.3f}), p = {t.p_value:.3f}")
    print("== users needed per arm (alpha 0.05, power 0.8), baseline success 62%")
    for mde in (0.10, 0.05, 0.02, 0.01):
        print(f"  detect {mde:+.0%} absolute: {sample_size_per_arm(0.62, mde):>7,} per arm")

    print("== peeking: 2,000 A/A tests (no real difference), 200 users per arm per day for 20 days")
    end, peek = peeking_false_positive_rate()
    print(f"  check once at the end: {end:.1%} false positives;  stop on the first day p < 0.05: {peek:.1%}")

    print("== user feedback: true quality 80%")
    f = feedback_estimates()
    print(f"  {f.response_rate:.1%} of users vote; thumbs-up share {f.thumbs_up_share:.1%}; "
          f"reweighted by voting propensity {f.corrected:.1%}; from implicit signals {f.implicit_quality:.1%}")

    print("== drift")
    from hermes_lite.datasets import support_tickets
    base = support_tickets(1000, seed=0)
    same = support_tickets(1000, seed=1)
    shifted = support_tickets(1000, seed=2, templates=(6, 8))  # phrasings the baseline never contained
    rng = random.Random(0)
    launch = [(t, lab) for t, lab in same if lab != "shipping" or rng.random() < 0.3]
    launch += [(t, "cancellation") for t, lab in support_tickets(400, seed=3) if lab == "cancellation"]
    labels = lambda d: [lab for _, lab in d]  # noqa: E731
    lengths = lambda d: [len(t.split()) for t, _ in d]  # noqa: E731
    print(f"  intent mix PSI: next week {psi(labels(base), labels(same)):.3f};  after a price rise "
          f"(more cancellations, fewer shipping) {psi(labels(base), labels(launch)):.3f}")
    print(f"  ticket length PSI: next week {psi(lengths(base), lengths(same)):.3f};  new phrasings "
          f"{psi(lengths(base), lengths(shifted)):.3f}")
    for name, cur in [("next week", same), ("new phrasings", shifted)]:
        d = embedding_drift([t for t, _ in base], [t for t, _ in cur])
        print(f"  embeddings, {name:<14} centroid cosine {d.centroid_similarity:.3f}, novel inputs {d.novel_share:.1%}, "
              f"same-sample neighbours {d.same_sample_neighbours:.3f}")

    print("== which logged answers to label: errors found per 100 labels (10% of answers are wrong)")
    for k, v in labeling_yield().items():
        print(f"  {k:<18} {v:5.1f}")

    print("== canary decisions")
    control = {"task_success": 0.62, "error_rate": 0.010, "p95_latency_ms": 2400, "cost_per_task": 0.011}
    for name, canary, n in [("healthy, early", {**control, "task_success": 0.63}, 180),
                            ("healthy, enough data", {**control, "task_success": 0.63}, 900),
                            ("slower and pricier", {**control, "p95_latency_ms": 3100, "cost_per_task": 0.016}, 900)]:
        dec = canary_check(control, canary, n)
        print(f"  {name:<22} -> {dec.action:<9} {'; '.join(dec.reasons)}")


if __name__ == "__main__":  # pragma: no cover
    _demo()

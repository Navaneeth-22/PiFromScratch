"""Lesson 52: LLMOps: experiments, feedback, drift and rollout."""

from __future__ import annotations

import random

import numpy as np

from hermes_lite.datasets import support_tickets
from hermes_lite.experiments import (
    canary_check,
    embedding_drift,
    feedback_estimates,
    knn_two_sample,
    labeling_yield,
    normal_cdf,
    normal_ppf,
    peeking_false_positive_rate,
    psi,
    sample_size_per_arm,
    ztest_two_proportions,
)


def test_normal_helpers():
    assert abs(normal_cdf(1.96) - 0.975) < 1e-3 and abs(normal_ppf(0.975) - 1.95996) < 1e-4


def test_ztest_significance_depends_on_sample_size():
    big = ztest_two_proportions(2480, 4000, 2600, 4000)
    small = ztest_two_proportions(248, 400, 260, 400)
    assert abs(big.diff - 0.03) < 1e-9 and big.p_value < 0.01 and big.ci95[0] > 0
    assert small.p_value > 0.3 and small.ci95[0] < 0 < small.ci95[1]


def test_ztest_false_positive_rate_is_about_alpha():
    rng = random.Random(1)
    hits = 0
    for _ in range(2000):
        a = sum(rng.random() < 0.3 for _ in range(300))
        b = sum(rng.random() < 0.3 for _ in range(300))
        hits += ztest_two_proportions(a, 300, b, 300).p_value < 0.05
    assert 0.03 < hits / 2000 < 0.07


def test_sample_size_scales_with_inverse_square_of_effect():
    n5, n1 = sample_size_per_arm(0.62, 0.05), sample_size_per_arm(0.62, 0.01)
    assert 1300 < n5 < 1600 and 20 < n1 / n5 < 30


def test_peeking_inflates_false_positives():
    end, peek = peeking_false_positive_rate(trials=600, days=15)
    assert end < 0.08 and peek > 2 * end


def test_feedback_is_biased_and_reweighting_fixes_it():
    f = feedback_estimates(true_quality=0.8)
    assert f.response_rate < 0.06
    assert f.thumbs_up_share < 0.55  # dashboards show ~43% for an 80% product
    assert abs(f.corrected - 0.8) < 0.05 and abs(f.implicit_quality - 0.8) < 0.05


def test_psi_categorical_and_numeric():
    base = ["a"] * 500 + ["b"] * 300 + ["c"] * 200
    assert psi(base, base) < 1e-9
    assert psi(base, ["a"] * 200 + ["b"] * 300 + ["c"] * 500) > 0.25
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 5000)
    assert psi(x, rng.normal(0, 1, 5000)) < 0.02 and psi(x, rng.normal(0.7, 1, 5000)) > 0.25


def test_knn_two_sample_detects_shifted_embeddings():
    rng = np.random.default_rng(0)

    def unit(m):
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    a, b = unit(rng.normal(size=(300, 16))), unit(rng.normal(size=(300, 16)))
    shifted = unit(rng.normal(size=(300, 16)) + 3.0 * np.eye(16)[0])
    assert abs(knn_two_sample(a, b) - 0.5) < 0.05 and knn_two_sample(a, shifted) > 0.75


def test_embedding_drift_on_new_phrasings():
    base = [t for t, _ in support_tickets(600, seed=0)]
    same = embedding_drift(base, [t for t, _ in support_tickets(600, seed=1)])
    new = embedding_drift(base, [t for t, _ in support_tickets(600, seed=2, templates=(6, 8))])
    assert same.same_sample_neighbours < 0.56 < 0.7 < new.same_sample_neighbours
    assert new.centroid_similarity < same.centroid_similarity


def test_targeted_labelling_finds_more_errors():
    y = labeling_yield()
    assert y["random"] < 15 and y["lowest confidence"] > 4 * y["random"] and y["negative signal"] > 3 * y["random"]


def test_canary_decisions():
    control = {"task_success": 0.62, "error_rate": 0.01, "p95_latency_ms": 2400, "cost_per_task": 0.011}
    assert canary_check(control, control, 100).action == "continue"
    assert canary_check(control, control, 1000).action == "promote"
    bad = canary_check(control, {**control, "task_success": 0.55}, 100)
    assert bad.action == "rollback" and "task_success" in bad.reasons[0]  # clear regressions roll back early

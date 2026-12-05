"""Lesson 53: ML fundamentals for AI engineers."""

from __future__ import annotations

import numpy as np

from hermes_lite.datasets import LABELS, split, support_tickets
from hermes_lite.internals.ml_basics import (
    KNNClassifier,
    LogisticRegression,
    TfidfVectorizer,
    average_precision,
    classification_report,
    confusion_matrix,
    expected_calibration_error,
    fit_temperature,
    grouped_split,
    kfold_scores,
    precision_at_recall,
    roc_auc,
    softmax,
    tokenize,
    train_eval,
)


def test_confusion_matrix_and_report_by_hand():
    y = ["a", "a", "a", "b", "b", "c"]
    p = ["a", "a", "b", "b", "c", "c"]
    m = confusion_matrix(y, p, ["a", "b", "c"])
    assert m.tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    r = classification_report(y, p, ["a", "b", "c"])
    assert r.per_class["a"]["precision"] == 1.0 and abs(r.per_class["a"]["recall"] - 2 / 3) < 1e-9
    assert r.per_class["b"]["precision"] == 0.5 and r.per_class["c"]["precision"] == 0.5
    assert abs(r.accuracy - 4 / 6) < 1e-9 and r.micro_f1 == r.accuracy
    f1 = [r.per_class[k]["f1"] for k in "abc"]
    assert abs(r.macro_f1 - np.mean(f1)) < 1e-9
    assert abs(r.weighted_f1 - (3 * f1[0] + 2 * f1[1] + f1[2]) / 6) < 1e-9


def test_roc_auc_matches_pairwise_definition_and_handles_ties():
    y = [1, 0, 1, 0, 1, 0]
    s = [0.9, 0.8, 0.7, 0.7, 0.2, 0.1]
    pairs = [(a, b) for a, ya in zip(s, y, strict=True) if ya for b, yb in zip(s, y, strict=True) if not yb]
    expected = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs) / len(pairs)
    assert abs(roc_auc(y, s) - expected) < 1e-12
    assert roc_auc([1, 1, 0, 0], [4, 3, 2, 1]) == 1.0 and roc_auc([1, 1, 0, 0], [1, 2, 3, 4]) == 0.0


def test_average_precision_and_precision_at_recall():
    assert average_precision([1, 0, 1, 0], [4, 3, 2, 1]) == (1 / 1 + 2 / 3) / 2
    prec, threshold = precision_at_recall([1, 0, 1, 0], [4, 3, 2, 1], 1.0)
    assert abs(prec - 2 / 3) < 1e-9 and threshold == 2


def test_rare_positives_hurt_average_precision_not_roc_auc():
    rng = np.random.default_rng(0)

    def run(rate):
        n_pos = int(10000 * rate)
        y = np.r_[np.ones(n_pos, int), np.zeros(10000 - n_pos, int)]
        s = np.r_[rng.normal(1.5, 1, n_pos), rng.normal(0, 1, 10000 - n_pos)]
        return roc_auc(y, s), average_precision(y, s)

    (auc_bal, ap_bal), (auc_rare, ap_rare) = run(0.5), run(0.01)
    assert abs(auc_bal - auc_rare) < 0.05 and ap_rare < ap_bal / 4


def test_tfidf_rows_are_normalised_and_rare_terms_dropped():
    vec = TfidfVectorizer(min_df=2).fit(["refund my order", "refund please", "app crashes"])
    assert "refund" in vec.vocab and "crashes" not in vec.vocab
    x = vec.transform(["refund refund", "nothing known"])
    assert abs(np.linalg.norm(x[0]) - 1) < 1e-9 and np.linalg.norm(x[1]) == 0
    assert "my_order" in tokenize("my order")


def test_logistic_regression_learns_and_softmax_is_stable():
    train, test = split(support_tickets(500), (0.7, 0.3))
    vec = TfidfVectorizer().fit([t for t, _ in train])
    model = LogisticRegression().fit(vec.transform([t for t, _ in train]), [lab for _, lab in train])
    pred = model.predict(vec.transform([t for t, _ in test]))
    assert np.mean([p == lab for p, (_, lab) in zip(pred, test, strict=True)]) > 0.95
    probs = model.predict_proba(vec.transform([t for t, _ in test]))
    assert np.allclose(probs.sum(1), 1)
    assert np.allclose(softmax(np.array([[1000.0, 1001.0]])), softmax(np.array([[0.0, 1.0]])))


def test_knn_classifier():
    x = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    knn = KNNClassifier(k=1).fit(x, ["a", "a", "b", "b"])
    assert knn.predict(np.array([[0.95, 0.05], [0.05, 0.95]])) == ["a", "b"]


def test_ece_and_temperature_scaling():
    y = np.array([0, 1] * 50)
    perfect = np.eye(2)[y]
    assert expected_calibration_error(perfect, y) == 0.0
    # Overconfident logits on a 70%-accurate predictor: temperature scaling must soften them.
    rng = np.random.default_rng(0)
    pred = np.where(rng.random(1000) < 0.7, np.tile([0, 1], 500), 1 - np.tile([0, 1], 500))
    logits = np.eye(2)[pred] * 8.0
    yy = np.tile([0, 1], 500)
    t = fit_temperature(logits, yy)
    assert t > 3
    before = expected_calibration_error(softmax(logits), yy)
    after = expected_calibration_error(softmax(logits / t), yy)
    assert after < before / 3
    assert (softmax(logits / t).argmax(1) == softmax(logits).argmax(1)).all()  # predictions unchanged


def test_grouped_split_keeps_groups_apart():
    items = list(range(100))
    groups = [i // 10 for i in items]
    train, test = grouped_split(items, groups, 0.3)
    assert {i // 10 for i in train}.isdisjoint({i // 10 for i in test}) and len(test) == 30


def test_random_split_leaks_phrasings_unseen_phrasings_do_not():
    everything = support_tickets(600)
    r_train, r_test = split(everything, (0.7, 0.3))
    _, random_test_acc = train_eval(r_train, r_test)
    _, unseen_acc = train_eval(support_tickets(600, templates=(0, 6)), support_tickets(200, seed=7, templates=(6, 8)))
    assert random_test_acc > 0.97 and unseen_acc < 0.7
    assert np.mean(kfold_scores([t for t, _ in r_train], [lab for _, lab in r_train], k=3)) > 0.97


def test_labels_constant_is_used_consistently():
    assert set(LABELS) == {lab for _, lab in support_tickets(200)}

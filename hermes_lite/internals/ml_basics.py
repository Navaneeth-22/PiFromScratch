"""Classical ML fundamentals an AI engineer is expected to know, from scratch in numpy (lesson 53).

AI engineering interviews still test the basics: metrics, overfitting,
calibration, leakage, imbalanced classes, and when a small trained classifier
beats calling an LLM. This module implements each from scratch so the numbers
in the lesson come from code you can read:

* ``confusion_matrix`` / ``classification_report``: per-class precision, recall,
  F1, with macro, weighted and micro averages.
* ``roc_auc`` / ``average_precision``: ranking metrics, and why ROC-AUC flatters
  rare-positive problems.
* ``TfidfVectorizer`` / ``LogisticRegression`` / ``KNNClassifier``: a text
  classifier pipeline in about 100 lines.
* ``expected_calibration_error`` / ``fit_temperature``: are the probabilities
  honest, and the one-parameter fix.
* ``grouped_split``: the split that prevents near-duplicate leakage.

    uv run python -m hermes_lite.internals.ml_basics
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# ---- metrics ------------------------------------------------------------------------------------------


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str], labels: list[str]) -> np.ndarray:
    """Rows are true labels, columns are predicted labels."""
    idx = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), int)
    for t, p in zip(y_true, y_pred, strict=True):
        m[idx[t], idx[p]] += 1
    return m


@dataclass
class Report:
    per_class: dict[str, dict[str, float]]  # label -> precision, recall, f1, support
    accuracy: float
    macro_f1: float  # unweighted mean over classes: every class counts equally
    weighted_f1: float  # mean weighted by support: dominated by big classes
    micro_f1: float  # from pooled counts; equals accuracy for single-label classification


def classification_report(y_true: Sequence[str], y_pred: Sequence[str], labels: list[str]) -> Report:
    m = confusion_matrix(y_true, y_pred, labels)
    per = {}
    for i, lab in enumerate(labels):
        tp, fp, fn = m[i, i], m[:, i].sum() - m[i, i], m[i, :].sum() - m[i, i]
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per[lab] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "support": int(m[i].sum())}
    support = np.array([per[lab]["support"] for lab in labels], float)
    f1s = np.array([per[lab]["f1"] for lab in labels])
    acc = float(np.trace(m) / m.sum())
    return Report(per, acc, float(f1s.mean()), float((f1s * support).sum() / support.sum()), acc)


def roc_auc(y: Sequence[int], scores: Sequence[float]) -> float:
    """Probability that a random positive scores above a random negative (ties count half)."""
    y_arr, s = np.asarray(y), np.asarray(scores, float)
    order = s.argsort()
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):  # average ranks over ties
        tie = s == v
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    pos = y_arr == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the precision-recall curve (mean precision at each positive, ranked by score)."""
    y_arr = np.asarray(y)[np.argsort(-np.asarray(scores, float))]
    hits = np.cumsum(y_arr)
    precision_at = hits / np.arange(1, len(y_arr) + 1)
    return float((precision_at * y_arr).sum() / max(1, y_arr.sum()))


def precision_at_recall(y: Sequence[int], scores: Sequence[float], recall: float) -> tuple[float, float]:
    """(precision, threshold) at the highest threshold that reaches the target recall."""
    s = np.asarray(scores, float)
    order = np.argsort(-s)
    y_arr = np.asarray(y)[order]
    hits = np.cumsum(y_arr)
    k = int(np.searchsorted(hits, math.ceil(recall * y_arr.sum())))
    return float(hits[k] / (k + 1)), float(s[order][k])


# ---- a text classifier from scratch -------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]  # unigrams + bigrams


class TfidfVectorizer:
    """Term frequency x inverse document frequency, L2-normalised rows. Words seen in fewer than
    `min_df` training documents are dropped."""

    def __init__(self, min_df: int = 2) -> None:
        self.min_df = min_df
        self.vocab: dict[str, int] = {}
        self.idf = np.zeros(0)

    def fit(self, texts: Sequence[str]) -> TfidfVectorizer:
        df = Counter(t for text in texts for t in set(tokenize(text)))
        terms = sorted(t for t, c in df.items() if c >= self.min_df)
        self.vocab = {t: i for i, t in enumerate(terms)}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in terms])
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        x = np.zeros((len(texts), len(self.vocab)))
        for i, text in enumerate(texts):
            for t, c in Counter(tokenize(text)).items():
                if t in self.vocab:
                    x[i, self.vocab[t]] = c
        x *= self.idf
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.where(norms == 0, 1, norms)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class LogisticRegression:
    """Multinomial logistic regression by full-batch gradient descent with L2 regularisation `l2`."""

    def __init__(self, l2: float = 1e-3, lr: float = 2.0, epochs: int = 300) -> None:
        self.l2, self.lr, self.epochs = l2, lr, epochs
        self.labels: list[str] = []
        self.w = np.zeros((0, 0))
        self.b = np.zeros(0)

    def fit(self, x: np.ndarray, y: Sequence[str]) -> LogisticRegression:
        self.labels = sorted(set(y))
        idx = {lab: i for i, lab in enumerate(self.labels)}
        onehot = np.eye(len(self.labels))[[idx[v] for v in y]]
        n, d = x.shape
        self.w, self.b = np.zeros((d, len(self.labels))), np.zeros(len(self.labels))
        for _ in range(self.epochs):
            grad = softmax(x @ self.w + self.b) - onehot  # d(cross-entropy)/d(logits)
            self.w -= self.lr * (x.T @ grad / n + self.l2 * self.w)
            self.b -= self.lr * grad.mean(0)
        return self

    def logits(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w + self.b

    def predict_proba(self, x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        return softmax(self.logits(x) / temperature)

    def predict(self, x: np.ndarray) -> list[str]:
        return [self.labels[i] for i in self.logits(x).argmax(1)]


class KNNClassifier:
    """Majority vote of the k most similar training rows (cosine on normalised vectors)."""

    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.x = np.zeros((0, 0))
        self.y: list[str] = []

    def fit(self, x: np.ndarray, y: Sequence[str]) -> KNNClassifier:
        self.x, self.y = x, list(y)
        return self

    def predict(self, x: np.ndarray) -> list[str]:
        nn = np.argsort(-(x @ self.x.T), axis=1)[:, : self.k]
        return [Counter(self.y[j] for j in row).most_common(1)[0][0] for row in nn]


# ---- calibration ---------------------------------------------------------------------------------------
def expected_calibration_error(probs: np.ndarray, y_idx: np.ndarray, bins: int = 10) -> float:
    """Bin predictions by confidence; ECE = sum over bins of (share of predictions) x |accuracy - confidence|."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = pred == y_idx
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def nll(probs: np.ndarray, y_idx: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-12, None)).mean())


def fit_temperature(logits: np.ndarray, y_idx: np.ndarray) -> float:
    """Temperature scaling: one number T dividing every logit, chosen to minimise validation log loss.
    It changes confidence, never the predicted class."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    return float(min(grid, key=lambda t: nll(softmax(logits / t), y_idx)))


# ---- splits --------------------------------------------------------------------------------------------
def grouped_split(items: list, groups: list, test_fraction: float = 0.3, seed: int = 0) -> tuple[list, list]:
    """Put whole groups (e.g. all tickets from one template, one customer, one document) on one side only."""
    uniq = sorted(set(groups), key=str)
    random.Random(seed).shuffle(uniq)
    test_groups = set(uniq[: max(1, round(test_fraction * len(uniq)))])
    train = [it for it, g in zip(items, groups, strict=True) if g not in test_groups]
    test = [it for it, g in zip(items, groups, strict=True) if g in test_groups]
    return train, test


def kfold_scores(texts: list[str], labels: list[str], k: int = 5, seed: int = 0, l2: float = 1e-3) -> list[float]:
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    folds = [order[i::k] for i in range(k)]
    scores = []
    for f in folds:
        held = set(f)
        tr = [i for i in order if i not in held]
        vec = TfidfVectorizer().fit([texts[i] for i in tr])
        model = LogisticRegression(l2=l2).fit(vec.transform([texts[i] for i in tr]), [labels[i] for i in tr])
        pred = model.predict(vec.transform([texts[i] for i in f]))
        scores.append(float(np.mean([p == labels[i] for p, i in zip(pred, f, strict=True)])))
    return scores


def train_eval(train: list[tuple[str, str]], test: list[tuple[str, str]], l2: float = 1e-3) -> tuple[float, float]:
    """(train accuracy, test accuracy) for TF-IDF + logistic regression."""
    vec = TfidfVectorizer().fit([t for t, _ in train])
    model = LogisticRegression(l2=l2).fit(vec.transform([t for t, _ in train]), [lab for _, lab in train])
    acc = lambda d: float(np.mean([p == lab for p, (_, lab) in zip(model.predict(vec.transform([t for t, _ in d])), d, strict=True)]))  # noqa: E731
    return acc(train), acc(test)


# ---- demo -------------------------------------------------------------------------------------------------
def _demo() -> None:  # pragma: no cover
    from hermes_lite.datasets import LABELS, split, support_tickets

    acc = lambda pred, d: float(np.mean([p == lab for p, (_, lab) in zip(pred, d, strict=True)]))  # noqa: E731
    everything = support_tickets(1500, seed=0)
    r_train, r_test = split(everything, (0.7, 0.3))
    seen = support_tickets(1500, seed=0, templates=(0, 6))  # 6 of the 8 phrasings per class
    train, val, test = split(seen, (0.6, 0.2, 0.2))
    unseen = support_tickets(600, seed=7, templates=(6, 8))  # the other 2 phrasings
    calib_new, eval_new = unseen[:200], unseen[200:]
    print(f"data: {len(train)} train / {len(val)} val / {len(test)} test (6 phrasings per class); "
          f"{len(unseen)} tickets in the 2 unseen phrasings")

    print("== leakage: what a random split hides")
    tr_acc, te_acc = train_eval(r_train, r_test)
    texts_tr = {t for t, _ in r_train}
    print(f"  random split over all phrasings: train {tr_acc:.3f}, test {te_acc:.3f}  "
          f"({sum(t in texts_tr for t, _ in r_test)} of {len(r_test)} test tickets appear word for word in train)")
    scores = kfold_scores([t for t, _ in r_train], [lab for _, lab in r_train])
    print(f"  5-fold cross-validation, random folds: {np.mean(scores):.3f} +/- {np.std(scores):.3f}")
    tr_acc, te_acc = train_eval(train, eval_new)
    print(f"  train on 6 phrasings, test on the 2 unseen ones: train {tr_acc:.3f}, test {te_acc:.3f}")

    print("== TF-IDF + logistic regression vs k-NN")
    vec = TfidfVectorizer().fit([t for t, _ in train])
    xtr, xva, xte = (vec.transform([t for t, _ in d]) for d in (train, val, test))
    xnew, xcal = vec.transform([t for t, _ in eval_new]), vec.transform([t for t, _ in calib_new])
    ytr = [lab for _, lab in train]
    lr = LogisticRegression().fit(xtr, ytr)
    knn = KNNClassifier(5).fit(xtr, ytr)
    models: list[tuple[str, LogisticRegression | KNNClassifier]] = [("logistic regression", lr), ("k-NN, k=5", knn)]
    for name, model in models:
        print(f"  {name:<20} same phrasings {acc(model.predict(xte), test):.3f}   "
              f"unseen phrasings {acc(model.predict(xnew), eval_new):.3f}")
    print(f"  vocabulary {len(vec.vocab):,} terms (unigrams + bigrams); {lr.w.size:,} weights")

    print("== per-class report on unseen phrasings (logistic regression)")
    y_new = [lab for _, lab in eval_new]
    pred_new = lr.predict(xnew)
    rep = classification_report(y_new, pred_new, LABELS)
    for lab, r in rep.per_class.items():
        print(f"  {lab:<13} precision {r['precision']:.2f}  recall {r['recall']:.2f}  f1 {r['f1']:.2f}  support {r['support']}")
    print(f"  accuracy {rep.accuracy:.3f}   macro F1 {rep.macro_f1:.3f}   weighted F1 {rep.weighted_f1:.3f}")
    print("  confusion matrix (rows true, columns predicted): " + " ".join(LABELS))
    for lab, row in zip(LABELS, confusion_matrix(y_new, pred_new, LABELS), strict=True):
        print(f"    {lab:<13} {row}")

    print("== learning curve and regularisation (test = unseen phrasings)")
    rng = random.Random(0)
    for n in (10, 25, 50, 100, 200, 450):
        runs = [train_eval(rng.sample(train, n), eval_new) for _ in range(5)]
        same = [train_eval(rng.sample(train, n), test)[1] for _ in range(5)]
        print(f"  {n:>4} training examples (mean of 5 draws): train {np.mean([r[0] for r in runs]):.3f}  "
              f"same-phrasing test {np.mean(same):.3f}  unseen test {np.mean([r[1] for r in runs]):.3f}")
    for l2 in (0.0, 1e-3, 1e-2, 1e-1):
        tr_acc, te_acc = train_eval(train, eval_new, l2=l2)
        print(f"  l2 = {l2:<6g} train {tr_acc:.3f}  test {te_acc:.3f}")

    print("== calibration: do the probabilities mean what they say?")
    idx = lambda d: np.array([lr.labels.index(lab) for _, lab in d])  # noqa: E731
    y_te, y_va, y_nw, y_cl = idx(test), idx(val), idx(eval_new), idx(calib_new)
    t_val = fit_temperature(lr.logits(xva), y_va)
    t_new = fit_temperature(lr.logits(xcal), y_cl)
    for name, x, y, t in [("same phrasings, raw", xte, y_te, 1.0), ("same phrasings, T fitted on val", xte, y_te, t_val),
                          ("unseen phrasings, raw", xnew, y_nw, 1.0), ("unseen, T fitted on val", xnew, y_nw, t_val),
                          ("unseen, T fitted on 200 new tickets", xnew, y_nw, t_new)]:
        p = lr.predict_proba(x, t)
        print(f"  {name:<36} T {t:5.2f}  mean confidence {p.max(1).mean():.3f}  accuracy {np.mean(p.argmax(1) == y):.3f}  "
              f"ECE {expected_calibration_error(p, y):.3f}")

    print("== rare positives: the same scorer at different positive rates")
    rng_np = np.random.default_rng(0)
    for rate in (0.5, 0.1, 0.01):
        n_pos = int(20000 * rate)
        yb = np.r_[np.ones(n_pos, int), np.zeros(20000 - n_pos, int)]
        sc = np.r_[rng_np.normal(1.5, 1, n_pos), rng_np.normal(0, 1, 20000 - n_pos)]
        prec, _ = precision_at_recall(yb, sc, 0.8)
        print(f"  {rate:>5.0%} positive: ROC-AUC {roc_auc(yb, sc):.3f}  average precision {average_precision(yb, sc):.3f}  "
              f"precision at 80% recall {prec:.3f}  'always negative' accuracy {1 - rate:.3f}")


if __name__ == "__main__":  # pragma: no cover
    _demo()

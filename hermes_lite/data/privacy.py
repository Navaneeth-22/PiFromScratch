"""Memorisation and privacy, measured on toy models (lesson 66).

Large models memorise rare sequences they see during training, and repeated ones much more. The tools here measure
that on models small enough to run in a test:

    NGramLM          a word-level n-gram language model with add-k smoothing: the simplest model that memorises
    exposure         Carlini et al.'s "secret sharer" metric: how much more likely the model finds a planted canary
                     than random alternatives of the same format (log2 of the candidate space at most)
    loss_attack      a loss-threshold membership-inference attack: are training members' losses lower?
    dp_sgd_logreg    logistic regression trained with DP-SGD (per-example clipping plus Gaussian noise), the
                     algorithm Opacus and TensorFlow Privacy implement for real models
    approx_epsilon   an approximate privacy accountant for DP-SGD (leading-order moments-accountant bound)

Toy models exaggerate some effects (an n-gram model memorises a single copy readily) and miss others, so the lesson
uses them for the shape of each trade-off, not for the size of real-model effects.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from hermes_lite.internals.ml_basics import roc_auc


class NGramLM:
    """P(w | previous n-1 tokens) = (count(h, w) + k) / (count(h) + k |V|). No backoff, so it's easy to reason about."""

    def __init__(self, n: int = 3, k: float = 0.1) -> None:
        self.n, self.k = n, k
        self.ctx: Counter[tuple[str, ...]] = Counter()
        self.grams: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        self.vocab: set[str] = set()

    def fit(self, docs: Sequence[Sequence[str]]) -> NGramLM:
        for toks in docs:
            padded = ["<s>"] * (self.n - 1) + list(toks)
            self.vocab.update(toks)
            for i in range(self.n - 1, len(padded)):
                h = tuple(padded[i - self.n + 1:i])
                self.ctx[h] += 1
                self.grams[h][padded[i]] += 1
        return self

    def logp(self, history: Sequence[str], w: str) -> float:
        h = tuple(history[-(self.n - 1):]) if self.n > 1 else ()
        v = len(self.vocab) + 1
        return math.log((self.grams[h][w] + self.k) / (self.ctx[h] + self.k * v)) if h in self.ctx else -math.log(v)

    def loss(self, toks: Sequence[str]) -> float:
        """Mean negative log-likelihood per token."""
        padded = ["<s>"] * (self.n - 1) + list(toks)
        lps = [self.logp(padded[:i], padded[i]) for i in range(self.n - 1, len(padded))]
        return -sum(lps) / max(len(lps), 1)


def exposure(model: NGramLM, prefix: Sequence[str], secret: str, alphabet: str = "0123456789") -> float:
    """log2(|candidates|) - log2(rank of the secret among all candidates of its length), scored by the model.

    Exposure near 1 means the model has no preference for the real secret; the maximum, log2 of the candidate space
    (about 19.9 for six digits), means it ranks the real secret first, i.e. it could be extracted by search."""
    L, A = len(secret), len(alphabet)
    grids = np.indices((A,) * L).reshape(L, -1)  # (L, A**L): every candidate, digit indices
    scores = np.zeros(grids.shape[1])
    for i in range(L):
        w = min(i, model.n - 1) + 1  # digits of this candidate that the model sees at position i
        table = np.empty((A,) * w)
        for key in itertools.product(range(A), repeat=w):
            hist = list(prefix) + [alphabet[j] for j in key[:-1]]
            table[key] = model.logp(hist, alphabet[key[-1]])
        scores += table[tuple(grids[i - w + 1:i + 1])]
    target = scores[int("".join(str(alphabet.index(ch)) for ch in secret), A)]
    ties = int(np.isclose(scores, target, rtol=0, atol=1e-9).sum()) - 1
    rank = 1 + int((scores > target + 1e-9).sum()) + ties / 2  # expected rank among equally scored candidates
    return math.log2(A ** L) - math.log2(rank)


def loss_attack(member_losses: Sequence[float], nonmember_losses: Sequence[float]) -> float:
    """AUC of guessing 'member' when the loss is low. 0.5 = the attack learns nothing; 1.0 = it always knows."""
    y = [1] * len(member_losses) + [0] * len(nonmember_losses)
    return roc_auc(y, [-x for x in [*member_losses, *nonmember_losses]])


# ---- DP-SGD --------------------------------------------------------------------------------------------
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def dp_sgd_logreg(X: np.ndarray, y: np.ndarray, epochs: int = 60, lr: float = 0.5, batch: int = 25,
                  clip: float | None = 1.0, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Binary logistic regression trained with DP-SGD when clip and noise are set (plain SGD when clip is None).

    Each step: compute every example's gradient, scale it to L2 norm at most `clip`, sum, add N(0, (noise*clip)^2)
    to each coordinate, divide by the batch size. Clipping bounds what any one example can do to the model; the
    noise hides whether it was there at all."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = np.zeros(d)
    q = batch / n
    for _ in range(epochs * max(1, n // batch)):
        idx = np.flatnonzero(rng.random(n) < q)  # Poisson sampling, which the privacy accounting assumes
        if len(idx) == 0:
            continue
        g = (_sigmoid(X[idx] @ w) - y[idx])[:, None] * X[idx]  # per-example gradients
        if clip is not None:
            norms = np.linalg.norm(g, axis=1, keepdims=True)
            g = g / np.maximum(1.0, norms / clip)
        total = g.sum(0)
        if clip is not None and noise > 0:
            total = total + rng.normal(0, noise * clip, d)
        w -= lr * total / batch
    return w


def logreg_losses(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(_sigmoid(X @ w), 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def approx_epsilon(noise: float, q: float, steps: int, delta: float = 1e-5) -> float:
    """Approximate epsilon for DP-SGD with Poisson sampling rate q, noise multiplier `noise` and `steps` steps.

    Uses the leading term of the moments accountant (Abadi et al., 2016): Renyi DP of order a is about
    q^2 a / ((1 - q) noise^2) per step, valid for noise >= 1 and small q; then eps = min_a steps*rdp(a) +
    log(1/delta)/(a - 1). Good for intuition and rough planning; use Opacus's or TF Privacy's accountant for a
    number you report."""
    best = math.inf
    for a in np.linspace(1.5, 256, 2000):
        rdp = steps * q * q * a / ((1 - q) * noise * noise)
        best = min(best, rdp + math.log(1 / delta) / (a - 1))
    return best


DIGIT_RUN = re.compile(r"(?<![\d+])\d{6,}(?!\d)")


def mask_digit_runs(text: str) -> tuple[str, int]:
    """Replace unformatted runs of six or more digits (codes, account numbers, one-time passwords) with [number].
    Document-level dedup can't remove a secret that appears in many *different* documents; a scanner like this can.
    Formatted values the policy already handles (phones in groups, card numbers in fours) are left alone."""
    return DIGIT_RUN.subn("[number]", text)

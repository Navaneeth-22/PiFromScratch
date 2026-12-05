"""Building datasets (lesson 58): synthetic questions, labelling agreement, leak-free splits, contamination checks.

Every AI system needs datasets it doesn't have yet: eval questions for a new RAG index, labelled examples for a
classifier, training conversations for a fine-tune. This module covers the four steps that decide whether those
datasets can be trusted:

    synthesise   generate questions from your own documents with a model, then FILTER: keep a question only if it
                 retrieves its source (round-trip), isn't generic, and isn't a near-copy of another question
    label        measure agreement between annotators (Cohen's kappa) before trusting any label
    split        split by group (customer, document, conversation, time), never by row, or the test set leaks
    decontaminate  check eval items for n-gram overlap with training data before believing a score
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from hermes_lite.data.dedup import exact_key, jaccard, shingles
from hermes_lite.structured import extract_json

T = TypeVar("T")
GENERIC = re.compile(r"\b(this|the) (document|text|article|page|passage)\b|^what is (this|it) about", re.I)


@dataclass
class QA:
    question: str
    answer: str
    source_id: str
    kept: bool = True
    reason: str = ""


def generate_questions(model: Any, chunks: Sequence[dict[str, Any]], per_chunk: int = 2) -> list[QA]:
    """Ask the model for questions a user might ask that this chunk answers, with the answer. One call per chunk."""
    out: list[QA] = []
    for c in chunks:
        msg = [{"role": "system", "content": f"Write {per_chunk} questions a customer might ask that this passage answers, "
                                             "in their own words, with short answers. Return {\"items\": [{\"q\": ..., \"a\": ...}]}."},
               {"role": "user", "content": c["text"]}]
        raw = model.complete(msg).content or "{}"
        try:
            items = json.loads(extract_json(raw)).get("items", [])
        except (ValueError, AttributeError):
            items = []
        out += [QA(str(it.get("q", "")), str(it.get("a", "")), c["id"]) for it in items if isinstance(it, dict)]
    return out


def filter_questions(qas: list[QA], retrieve: Callable[[str], list[str]], k: int = 5,
                     near_dup: float = 0.6) -> list[QA]:
    """Mark each QA kept or dropped, with a reason. Order matters: cheap checks first.

    generic     "What is this document about?" is unanswerable without the document
    leaks       the answer is copied into the question
    duplicate   near-identical to a question already kept (word 3-gram Jaccard)
    not_found   round-trip: retrieving with the question doesn't return its source chunk in the top k. Either the
                question is bad, or retrieval is: both are worth knowing, but neither belongs in a gold set
    """
    kept_shingles: list[set[str]] = []
    for qa in qas:
        sh = shingles(qa.question, 3)
        if not qa.question.strip() or GENERIC.search(qa.question):
            qa.kept, qa.reason = False, "generic"
        elif qa.answer and len(qa.answer) > 12 and qa.answer.lower() in qa.question.lower():
            qa.kept, qa.reason = False, "leaks_answer"
        elif any(jaccard(sh, other) >= near_dup for other in kept_shingles):
            qa.kept, qa.reason = False, "duplicate"
        elif qa.source_id not in retrieve(qa.question)[:k]:
            qa.kept, qa.reason = False, "not_found"
        else:
            kept_shingles.append(sh)
    return qas


def question_types(qas: Sequence[QA]) -> Counter[str]:
    """First word of each kept question: a crude diversity check (all "What..." is a warning sign)."""
    return Counter((q.question.split() or ["?"])[0].lower().strip("?,") for q in qas if q.kept)


# ---- labelling ---------------------------------------------------------------------------------------
def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Agreement beyond chance between two annotators: (p_observed - p_chance) / (1 - p_chance).
    Rough reading: < 0.4 the guidelines are broken; 0.6-0.8 good; > 0.8 excellent."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def confusion_pairs(a: Sequence[Hashable], b: Sequence[Hashable], top: int = 3) -> list[tuple[tuple[Hashable, Hashable], int]]:
    """The label pairs annotators disagree on most: where the guidelines need an example."""
    return Counter((x, y) if str(x) < str(y) else (y, x) for x, y in zip(a, b, strict=True) if x != y).most_common(top)


# ---- splits ----------------------------------------------------------------------------------------------
def random_split(items: Sequence[T], test_frac: float = 0.2, seed: int = 0) -> tuple[list[T], list[T]]:
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    cut = round(len(idx) * (1 - test_frac))
    return [items[i] for i in idx[:cut]], [items[i] for i in idx[cut:]]


def group_split(items: Sequence[T], group: Callable[[T], Hashable], test_frac: float = 0.2,
                seed: int = 0) -> tuple[list[T], list[T]]:
    """Every group (a customer, a document, a conversation) goes entirely to train or entirely to test.
    Groups are shuffled, then added to test until it holds about test_frac of the ITEMS."""
    by: dict[Hashable, list[T]] = defaultdict(list)
    for it in items:
        by[group(it)].append(it)
    keys = sorted(by, key=str)
    random.Random(seed).shuffle(keys)
    test: list[T] = []
    train: list[T] = []
    target = test_frac * len(items)
    for key in keys:
        (test if len(test) < target else train).extend(by[key])
    return train, test


def merge_groups(keys: Sequence[Hashable], linked: Sequence[tuple[int, int]]) -> list[int]:
    """One group id per item, merging items that share a key (the same customer) OR are linked (near-duplicates).
    Splitting on these groups keeps both the customer and every near-copy of a test item out of training."""
    parent = list(range(len(keys)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first: dict[Hashable, int] = {}
    for i, k in enumerate(keys):
        if k in first:
            parent[find(i)] = find(first[k])
        else:
            first[k] = i
    for i, j in linked:
        parent[find(j)] = find(i)
    return [find(i) for i in range(len(keys))]


def time_split(items: Sequence[T], when: Callable[[T], str], cutoff: str) -> tuple[list[T], list[T]]:
    """Train on the past, test on the future: the only honest split when the data drifts."""
    return [i for i in items if when(i) < cutoff], [i for i in items if when(i) >= cutoff]


def group_leakage(train: Sequence[T], test: Sequence[T], group: Callable[[T], Hashable]) -> float:
    """Fraction of test items whose group also appears in train."""
    seen = {group(t) for t in train}
    return sum(group(t) in seen for t in test) / max(len(test), 1)


# ---- contamination -----------------------------------------------------------------------------------
def ngrams(text: str, n: int = 8) -> set[str]:
    return shingles(text, n)


def contaminated(train_texts: Sequence[str], eval_texts: Sequence[str], n: int = 8,
                 threshold: float = 0.5) -> list[int]:
    """Eval items whose n-grams overlap the training data by at least threshold (the GPT-3 / Llama style check,
    with n=8-13 on large corpora). Exact duplicates are always contaminated."""
    train_grams: set[str] = set()
    train_keys = set()
    for t in train_texts:
        train_grams |= ngrams(t, n)
        train_keys.add(exact_key(t))
    out = []
    for i, e in enumerate(eval_texts):
        g = ngrams(e, n)
        if exact_key(e) in train_keys or (g and len(g & train_grams) / len(g) >= threshold):
            out.append(i)
    return out

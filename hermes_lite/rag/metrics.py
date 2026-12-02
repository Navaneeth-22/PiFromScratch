"""Retrieval metrics (lesson 19): measure retrieval separately from generation.

When a RAG answer is wrong, there are two very different causes: the right
passage wasn't retrieved, or it was retrieved and the model ignored or misread
it. Measure them separately. For retrieval you need a labelled set of
(query, relevant documents) pairs, then:

  hit_rate@k   did ANY relevant doc make the top k?          (answerable at all?)
  recall@k     what fraction of the relevant docs are in top k?
  precision@k  what fraction of the top k is relevant?      (noise in the prompt)
  MRR          1 / rank of the first relevant doc, averaged  (is it near the top?)
  nDCG@k       rank-aware, supports graded relevance          (the IR standard)

The single most useful number for RAG is usually hit_rate@k (or recall@k) at
the k you actually put in the prompt.
"""

from __future__ import annotations

import math
from typing import Sequence


def hit_rate_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(r in relevant for r in retrieved[:k]) else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    top = retrieved[:k]
    return sum(1 for r in top if r in relevant) / k if k else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    for i, r in enumerate(retrieved, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevance: dict[str, float], k: int) -> float:
    """relevance maps doc -> gain (e.g. 2 = perfect, 1 = partial). Binary relevance: use 1.0."""
    def dcg(gains: list[float]) -> float:
        return sum(g / math.log2(i + 2) for i, g in enumerate(gains))

    actual = dcg([relevance.get(r, 0.0) for r in retrieved[:k]])
    ideal = dcg(sorted(relevance.values(), reverse=True)[:k])
    return actual / ideal if ideal else 0.0


def dedupe(seq: Sequence[str]) -> list[str]:
    """Several chunks can come from one file; for file-level metrics keep the first occurrence."""
    seen, out = set(), []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def evaluate(runs: list[tuple[list[str], set[str]]], k: int = 5) -> dict[str, float]:
    """runs: [(retrieved ids best-first, relevant ids)]. Returns mean metrics."""
    n = len(runs) or 1
    return {
        f"hit_rate@{k}": sum(hit_rate_at_k(r, rel, k) for r, rel in runs) / n,
        f"recall@{k}": sum(recall_at_k(r, rel, k) for r, rel in runs) / n,
        f"precision@{k}": sum(precision_at_k(r, rel, k) for r, rel in runs) / n,
        "mrr": sum(reciprocal_rank(r, rel) for r, rel in runs) / n,
        f"ndcg@{k}": sum(ndcg_at_k(r, {d: 1.0 for d in rel}, k) for r, rel in runs) / n,
    }

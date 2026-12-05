"""Deduplication (lesson 56): exact hashes, then MinHash and locality-sensitive hashing for near-duplicates.

Duplicates hurt both RAG and training. In retrieval, five copies of one page fill the top 5 and push out the
answer; when the copies disagree (a legacy page with an old price), the model sees contradictions. In training,
repeated text is memorised far more than text seen once (lesson 73 measures it), and duplicated eval items
inflate scores.

    exact        sha256 of normalised text: free, catches copies, misses a one-word edit
    MinHash      a signature of `num_perm` minimums of hashed word shingles; the fraction of equal minimums
                 estimates the Jaccard similarity of the two shingle sets, without comparing the sets
    LSH          split each signature into b bands of r rows; documents sharing any whole band become
                 candidate pairs. P(candidate) = 1 - (1 - s^r)^b, an S-curve with its threshold near
                 (1/b)^(1/r). Only candidates are compared, so it's near-linear instead of n^2/2

This is what large-scale training pipelines (the GPT-3 and Llama data pipelines, the FineWeb and Dolma
datasets) use, scaled out. ``datasketch`` and ``text-dedup`` are the libraries; this is the idea in 100 lines.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import combinations

import numpy as np

_WORD = re.compile(r"\w+")
_PRIME = (1 << 31) - 1  # a Mersenne prime; a * h stays below 2^62, so uint64 arithmetic never overflows


def normalise_for_hash(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def exact_key(text: str) -> str:
    return hashlib.sha256(normalise_for_hash(text).encode()).hexdigest()


def exact_duplicates(texts: Sequence[str]) -> list[list[int]]:
    """Groups (of indices) with identical normalised text; singletons omitted."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(texts):
        groups[exact_key(t)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def shingles(text: str, k: int = 5) -> set[str]:
    words = _WORD.findall(text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


class MinHasher:
    def __init__(self, num_perm: int = 128, k: int = 5, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.k = k
        self.a = rng.integers(1, _PRIME, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _PRIME, num_perm, dtype=np.uint64)

    def signature(self, text: str) -> np.ndarray:
        sh = shingles(text, self.k)
        if not sh:
            return np.full(len(self.a), np.iinfo(np.uint64).max, dtype=np.uint64)
        h = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") % _PRIME
                      for s in sh], dtype=np.uint64)
        perms = (np.outer(self.a, h) + self.b[:, None]) % _PRIME  # (a*h + b) mod p: one "permutation" per row
        return perms.min(axis=1)

    @staticmethod
    def estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        return float((sig_a == sig_b).mean())


def candidate_probability(s: float, bands: int, rows: int) -> float:
    """Probability that two documents with Jaccard similarity s share at least one band."""
    return 1 - (1 - s ** rows) ** bands


class LSH:
    def __init__(self, bands: int = 16, rows: int = 8) -> None:
        self.bands, self.rows = bands, rows
        self.buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(bands)]

    def add(self, idx: int, sig: np.ndarray) -> None:
        if len(sig) != self.bands * self.rows:
            raise ValueError("signature length must equal bands * rows")
        for b in range(self.bands):
            self.buckets[b][sig[b * self.rows:(b + 1) * self.rows].tobytes()].append(idx)

    def candidate_pairs(self) -> set[tuple[int, int]]:
        pairs: set[tuple[int, int]] = set()
        for table in self.buckets:
            for members in table.values():
                if len(members) > 1:
                    pairs.update(combinations(sorted(members), 2))
        return pairs


def near_duplicates(texts: Sequence[str], threshold: float = 0.7, num_perm: int = 128, bands: int = 32,
                    k: int = 5, seed: int = 0) -> tuple[list[tuple[int, int, float]], int]:
    """Pairs (i, j, estimated Jaccard) above threshold, and how many candidate pairs were compared."""
    rows = num_perm // bands
    mh, lsh = MinHasher(num_perm, k, seed), LSH(bands, rows)
    sigs = [mh.signature(t) for t in texts]
    for i, s in enumerate(sigs):
        lsh.add(i, s)
    cands = lsh.candidate_pairs()
    found = [(i, j, MinHasher.estimate(sigs[i], sigs[j])) for i, j in sorted(cands)]
    return [(i, j, e) for i, j, e in found if e >= threshold], len(cands)


def clusters(pairs: Iterable[tuple[int, int, float]], n: int) -> list[list[int]]:
    """Union-find over duplicate pairs: each cluster keeps one representative (the first index)."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _ in pairs:
        parent[find(j)] = find(i)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return [sorted(g) for g in groups.values() if len(g) > 1]

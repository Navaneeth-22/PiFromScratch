"""Vector compression for retrieval at scale (lesson 40).

A float32 embedding of 1024 dimensions is 4 KB. 100 million of them is 400 GB:
more RAM than one machine has, and every search scans memory. Compression
is how vector search scales, and each method trades a little recall for a
lot of memory:

    method          bytes per 1024-d vector   x smaller   how
    float32         4096                      1
    int8 (scalar)   1024                      4           one byte per dimension, per-dim scale
    binary          128                       32          one bit per dimension (its sign)
    PQ (m=64)       64                        64          each 16-d chunk -> nearest of 256 centroids

The standard trick that makes aggressive compression safe is **oversample,
then rescore**: search the compressed vectors for, say, 4k candidates, then
re-rank only those few with the full-precision vectors (kept on disk or in a
cheaper tier). You get most of the memory savings and almost all the recall.

Product quantization (Jégou et al., 2011) is the workhorse of FAISS and
most vector databases: split each vector into m sub-vectors, learn 256
centroids per sub-space with k-means, store each sub-vector as the 1-byte id
of its nearest centroid. At query time, precompute a small table of
distances from the query's sub-vectors to every centroid (m x 256), and the
distance to any stored vector is just m table lookups added up:
"asymmetric distance computation" (ADC).
"""

from __future__ import annotations

import numpy as np


def kmeans(x: np.ndarray, k: int, iters: int = 15, seed: int = 0) -> np.ndarray:
    """Plain Lloyd's k-means with k-means++-lite init (random distinct points). Returns centroids (k, d)."""
    rng = np.random.default_rng(seed)
    k = min(k, len(x))
    centroids = x[rng.choice(len(x), size=k, replace=False)].astype(np.float32).copy()
    for _ in range(iters):
        assign = nearest(x, centroids)
        for j in range(k):
            members = x[assign == j]
            if len(members):
                centroids[j] = members.mean(axis=0)
            else:  # an empty cluster steals a random point, so no centroid is wasted
                centroids[j] = x[rng.integers(len(x))]
    return centroids


def sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared L2 distance between every row of a and every row of b: |a|^2 - 2ab + |b|^2."""
    return (a * a).sum(1)[:, None] - 2 * a @ b.T + (b * b).sum(1)[None, :]


def nearest(x: np.ndarray, centroids: np.ndarray, chunk: int = 4096) -> np.ndarray:
    out = np.empty(len(x), dtype=np.int64)
    for i in range(0, len(x), chunk):  # chunked so the distance matrix stays small
        out[i : i + chunk] = sq_dists(x[i : i + chunk], centroids).argmin(1)
    return out


def exact_search(data: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """Brute-force ground truth: ids of the k nearest rows (L2) for each query."""
    return np.argsort(sq_dists(queries, data), axis=1)[:, :k]


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    """Fraction of the true top-k that the approximate search returned."""
    hits = sum(len(set(f.tolist()) & set(t.tolist())) for f, t in zip(found, truth, strict=True))
    return hits / truth.size


class Int8Quantizer:
    """Symmetric scalar quantization: x ~ code * scale, one scale per dimension."""

    def fit(self, x: np.ndarray) -> Int8Quantizer:
        self.scale = np.maximum(np.abs(x).max(axis=0), 1e-12) / 127.0
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        return np.clip(np.round(x / self.scale), -127, 127).astype(np.int8)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return codes.astype(np.float32) * self.scale

    def search(self, codes: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
        return exact_search(self.decode(codes), queries, k)


class BinaryQuantizer:
    """One bit per dimension: the sign. Distances become Hamming distances (XOR + popcount).
    Works best on normalised embeddings from models trained with it in mind."""

    def encode(self, x: np.ndarray) -> np.ndarray:
        return np.packbits(x > 0, axis=1)

    def hamming(self, codes: np.ndarray, qcodes: np.ndarray) -> np.ndarray:
        xor = np.bitwise_xor(qcodes[:, None, :], codes[None, :, :])
        return np.unpackbits(xor, axis=2).sum(axis=2)

    def search(self, codes: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
        return np.argsort(self.hamming(codes, self.encode(queries)), axis=1, kind="stable")[:, :k]


class ProductQuantizer:
    def __init__(self, m: int = 8, ks: int = 256, seed: int = 0) -> None:
        if ks > 256:
            raise ValueError("ks <= 256 so each code fits in one byte")
        self.m, self.ks, self.seed = m, ks, seed

    def fit(self, x: np.ndarray, iters: int = 15) -> ProductQuantizer:
        d = x.shape[1]
        if d % self.m:
            raise ValueError(f"dimension {d} is not divisible by m={self.m}")
        self.dsub = d // self.m
        self.codebooks = np.stack(
            [kmeans(self._sub(x, j), self.ks, iters, seed=self.seed + j) for j in range(self.m)]
        )  # (m, ks, dsub)
        return self

    def _sub(self, x: np.ndarray, j: int) -> np.ndarray:
        return x[:, j * self.dsub : (j + 1) * self.dsub]

    def encode(self, x: np.ndarray) -> np.ndarray:
        return np.stack([nearest(self._sub(x, j), self.codebooks[j]) for j in range(self.m)], axis=1).astype(np.uint8)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return np.concatenate([self.codebooks[j][codes[:, j]] for j in range(self.m)], axis=1)

    def distance_tables(self, queries: np.ndarray) -> np.ndarray:
        """(n_queries, m, ks): squared distance from each query sub-vector to every centroid."""
        return np.stack([sq_dists(self._sub(queries, j), self.codebooks[j]) for j in range(self.m)], axis=1)

    def adc(self, codes: np.ndarray, queries: np.ndarray) -> np.ndarray:
        """Approximate squared distances (n_queries, n_codes) by table lookup: m adds per vector."""
        tables = self.distance_tables(queries)
        return sum(tables[:, j, codes[:, j]] for j in range(self.m))  # type: ignore[return-value]

    def search(self, codes: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
        return np.argsort(self.adc(codes, queries), axis=1)[:, :k]


def rescore(candidates: np.ndarray, data: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """Re-rank each query's candidate ids with full-precision vectors; keep the best k."""
    out = []
    for q, ids in zip(queries, candidates, strict=True):
        d = ((data[ids] - q) ** 2).sum(1)
        out.append(ids[np.argsort(d)[:k]])
    return np.array(out)


def bytes_per_vector(dim: int, method: str, m: int = 8) -> float:
    return {"float32": 4 * dim, "float16": 2 * dim, "int8": dim, "binary": dim / 8, "pq": m}[method]


def synthetic_vectors(n: int, dim: int = 64, clusters: int = 200, spread: float = 0.7, seed: int = 0) -> np.ndarray:
    """Clustered Gaussian data with overlapping clusters: a cheap stand-in for real embeddings.
    Lesson 40's numbers come from n=20,000, dim=64 with 200 extra vectors as queries."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(clusters, dim)) * spread
    return (centers[rng.integers(clusters, size=n)] + rng.normal(size=(n, dim))).astype(np.float32)

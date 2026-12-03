"""IVF: the inverted-file index (lesson 40).

HNSW (lesson 18) is a graph that lives in RAM. At hundreds of millions of
vectors, the other classic design wins on memory and is easy to shard:

    train   k-means the data into `nlist` clusters (the "coarse quantizer")
    add     put each vector in the list of its nearest centroid
    search  find the `nprobe` centroids nearest the query, scan only those lists

With nlist = 1024 and nprobe = 16, a search scans about 16/1024 = 1.6% of
the data. `nprobe` is the recall/latency dial: probe more lists, find more
true neighbours, spend more time. A true neighbour is missed only when it
sits in a cluster the query didn't probe, which happens near cluster
borders.

IVF composes with compression: store PQ codes in the lists instead of raw
vectors ("IVF-PQ", FAISS's IndexIVFPQ), and rescore the top candidates
with full vectors. That combination is how billion-scale search runs on a
handful of machines. Rule of thumb: nlist around sqrt(N) to 4*sqrt(N).
"""

from __future__ import annotations

import numpy as np

from hermes_lite.rag.quantize import ProductQuantizer, kmeans, nearest, sq_dists


class IVFIndex:
    def __init__(self, nlist: int = 64, pq: ProductQuantizer | None = None, seed: int = 0) -> None:
        self.nlist, self.pq, self.seed = nlist, pq, seed
        self.lists: list[np.ndarray] = []

    def train(self, x: np.ndarray) -> IVFIndex:
        self.centroids = kmeans(x, self.nlist, seed=self.seed)
        if self.pq is not None and not hasattr(self.pq, "codebooks"):
            self.pq.fit(x)
        return self

    def add(self, x: np.ndarray) -> None:
        self.data = x
        self.codes = self.pq.encode(x) if self.pq is not None else None
        assign = nearest(x, self.centroids)
        self.lists = [np.flatnonzero(assign == j) for j in range(len(self.centroids))]

    def search(self, queries: np.ndarray, k: int = 10, nprobe: int = 8) -> tuple[np.ndarray, float]:
        """Returns (ids of shape (n_queries, k), mean fraction of the data scanned)."""
        probes = np.argsort(sq_dists(queries, self.centroids), axis=1)[:, :nprobe]
        out = np.full((len(queries), k), -1, dtype=np.int64)
        scanned = 0
        for qi, q in enumerate(queries):
            ids = np.concatenate([self.lists[c] for c in probes[qi]])
            scanned += len(ids)
            if not len(ids):
                continue
            if self.codes is not None and self.pq is not None:
                d = self.pq.adc(self.codes[ids], q[None, :])[0]
            else:
                d = ((self.data[ids] - q) ** 2).sum(1)
            top = ids[np.argsort(d)[:k]]
            out[qi, : len(top)] = top
        return out, scanned / (len(queries) * len(self.data))

    def list_sizes(self) -> np.ndarray:
        return np.array([len(ids) for ids in self.lists])

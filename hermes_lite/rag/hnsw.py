"""HNSW: approximate nearest-neighbour search, from scratch (lesson 18).

Brute force compares the query with every vector: O(n). Fine for 100k chunks
(a matrix multiply), too slow for 100M. Vector databases (pgvector, Qdrant,
Weaviate, Milvus, FAISS, Lucene) mostly use **HNSW**, Hierarchical Navigable
Small World graphs:

* Every vector is a node in a graph, linked to ~M of its nearest neighbours.
* Nodes are also randomly promoted to higher layers with exponentially
  decreasing probability (like a skip list), so upper layers are sparse
  "highways" and layer 0 holds everything.
* Search: start at the top layer's entry point, greedily walk to the closest
  node, drop a layer, repeat; on layer 0 do a wider beam search (``ef``)
  and return the best k.

Knobs and trade-offs (interview material):
  M                links per node: more = better recall, more memory
  ef_construction  beam width while building: more = better graph, slower build
  ef_search        beam width at query time: more = better recall, slower query
It's *approximate*: recall@10 of 0.95-0.99 is typical, tuned with ef_search.
Deletes are hard (graphs need repair), which is why many stores mark-and-rebuild.

This is a readable reference implementation, not a fast one: pure Python
graph walking with numpy for distances.
"""

from __future__ import annotations

import heapq
import math
import random

import numpy as np


class HNSW:
    def __init__(self, dim: int, M: int = 16, ef_construction: int = 100, seed: int = 0) -> None:
        self.dim, self.M, self.M0 = dim, M, 2 * M  # layer 0 gets twice the links (as in the paper)
        self.ef_construction = ef_construction
        self.ml = 1 / math.log(M)  # level multiplier: P(level >= l) = M^-l
        self.rng = random.Random(seed)
        self.vectors: list[np.ndarray] = []
        self.layers: list[dict[int, list[int]]] = []  # layer -> node -> neighbour ids
        self.entry: int | None = None

    def __len__(self) -> int:
        return len(self.vectors)

    def _dist(self, q: np.ndarray, ids: list[int]) -> np.ndarray:
        return 1.0 - np.stack([self.vectors[i] for i in ids]) @ q  # cosine distance (vectors normalised)

    def _search_layer(self, q: np.ndarray, entries: list[int], ef: int, layer: int) -> list[tuple[float, int]]:
        """Beam search on one layer. Returns up to ef (distance, id) pairs, closest first."""
        visited = set(entries)
        d0 = self._dist(q, entries)
        candidates = [(float(d), i) for d, i in zip(d0, entries, strict=True)]  # min-heap: closest first
        heapq.heapify(candidates)
        best = [(-d, i) for d, i in candidates]  # max-heap of the ef best found so far
        heapq.heapify(best)
        while candidates:
            d, node = heapq.heappop(candidates)
            if d > -best[0][0] and len(best) >= ef:
                break  # the closest unexplored candidate is worse than our worst result: done
            fresh = [n for n in self.layers[layer].get(node, []) if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            for nd, n in zip(self._dist(q, fresh), fresh, strict=True):
                nd = float(nd)
                if len(best) < ef or nd < -best[0][0]:
                    heapq.heappush(candidates, (nd, n))
                    heapq.heappush(best, (-nd, n))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-d, i) for d, i in best)

    def _select(self, candidates: list[tuple[float, int]], m: int) -> list[int]:
        """Neighbour selection heuristic: prefer candidates that aren't already covered by a closer pick.
        Keeps links pointing in diverse directions, which keeps the graph navigable."""
        picked: list[int] = []
        for d, c in candidates:
            if len(picked) >= m:
                break
            if all(d < float(1.0 - self.vectors[c] @ self.vectors[p]) for p in picked):
                picked.append(c)
        for _, c in candidates:  # top up with the plain nearest if the heuristic was too strict
            if len(picked) >= m:
                break
            if c not in picked:
                picked.append(c)
        return picked

    def add(self, vector: np.ndarray) -> int:
        q = np.asarray(vector, dtype=np.float32)
        node = len(self.vectors)
        self.vectors.append(q)
        level = int(-math.log(1 - self.rng.random()) * self.ml)
        while len(self.layers) <= level:
            self.layers.append({})
        for layer in range(level + 1):
            self.layers[layer][node] = []
        if self.entry is None:
            self.entry = node
            return node

        entries = [self.entry]
        top = max(i for i, layer in enumerate(self.layers) if self.entry in layer)
        for layer in range(top, level, -1):  # greedy descent through layers above the new node's level
            entries = [self._search_layer(q, entries, 1, layer)[0][1]]
        for layer in range(min(level, top), -1, -1):
            found = self._search_layer(q, entries, self.ef_construction, layer)
            max_links = self.M0 if layer == 0 else self.M
            neighbours = self._select(found, self.M)
            self.layers[layer][node] = neighbours
            for n in neighbours:  # links are bidirectional; prune neighbours that now have too many
                links = self.layers[layer][n]
                links.append(node)
                if len(links) > max_links:
                    ds = self._dist(self.vectors[n], links)
                    self.layers[layer][n] = self._select(sorted(zip(ds.tolist(), links, strict=True)), max_links)
            entries = [i for _, i in found]
        if level > top:
            self.entry = node
        return node

    def search(self, query: np.ndarray, k: int = 10, ef_search: int = 50) -> list[tuple[int, float]]:
        """Return [(id, cosine similarity)] of the (approximately) k nearest vectors."""
        if self.entry is None:
            return []
        q = np.asarray(query, dtype=np.float32)
        entries = [self.entry]
        for layer in range(len(self.layers) - 1, 0, -1):
            if self.entry in self.layers[layer] or entries[0] in self.layers[layer]:
                entries = [self._search_layer(q, entries, 1, layer)[0][1]]
        found = self._search_layer(q, entries, max(ef_search, k), 0)
        return [(i, 1.0 - d) for d, i in found[:k]]


def recall_at_k(index: HNSW, data: np.ndarray, queries: np.ndarray, k: int = 10, ef_search: int = 50) -> float:
    """Fraction of the true top-k (brute force) that HNSW returns: the standard ANN quality metric."""
    hits = 0
    for q in queries:
        exact = set(np.argsort(-(data @ q))[:k].tolist())
        approx = {i for i, _ in index.search(q, k, ef_search)}
        hits += len(exact & approx)
    return hits / (k * len(queries))


if __name__ == "__main__":
    import time

    rng = np.random.default_rng(0)
    data = rng.normal(size=(3000, 48)).astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    queries = data[rng.choice(len(data), 50)] + rng.normal(scale=0.1, size=(50, 48)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    t = time.time()
    index = HNSW(48, M=12, ef_construction=80)
    for v in data:
        index.add(v)
    print(f"built HNSW over {len(data)} vectors in {time.time() - t:.1f}s, {len(index.layers)} layers")
    for ef in (10, 20, 50, 100):
        t = time.time()
        r = recall_at_k(index, data, queries, 10, ef)
        print(f"ef_search={ef:<4} recall@10={r:.3f}  ({(time.time() - t) / len(queries) * 1000:.1f} ms/query incl. brute-force check)")

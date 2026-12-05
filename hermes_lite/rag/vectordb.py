"""A small vector database: what Qdrant, pgvector, Pinecone and Milvus do around the index (lesson 57).

Lessons 17, 18 and 40 built the *index*: brute force, HNSW, IVF, quantization. A vector *database* is everything
around it that production needs, and that interviews ask about:

    points       id + vector + payload (metadata: tenant, source, ACL groups, dates, the text itself)
    upsert       insert or replace by id; a replaced or deleted row is a tombstone until compaction
    filters      {"tenant": "acme", "year": {"gte": 2024}, "groups": {"any": ["eng"]}}, with $and / $or / $not
    strategies   how a filter combines with approximate search, the part most people get wrong:
                   post      ANN top k*oversample, then drop non-matching hits (recall collapses on selective filters)
                   pre       find matching rows first (payload index), then exact search over just those
                   filtered  walk the ANN index but score only matching rows, widening until k are found
                   auto      estimate selectivity; pre when the filter is selective, filtered otherwise
    fresh rows   rows added after the index was built are searched brute force until the next rebuild
                 (Milvus calls them growing segments; every DB has some version of this)
    tenancy      TenantView: every read and write is scoped to one tenant, and unscoped access is impossible
    aliases      queries go to an alias ("docs") that points at a collection ("docs_v2"), so a re-embedding
                 migration builds the new collection in the background and swaps the alias atomically

Everything is numpy and dicts, in memory, so the behaviour is easy to read and measure. Distances are cosine
similarity on L2-normalised vectors (a dot product).

    uv run python -m hermes_lite.data      # lesson 57's measurements are in the Part 10 demo
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hermes_lite.rag.quantize import kmeans, nearest

Filter = Mapping[str, Any]


# ---- filters ------------------------------------------------------------------------------------
def matches(payload: Mapping[str, Any], flt: Filter | None) -> bool:
    """Evaluate a filter against one payload.

    {"field": value}                         equality (for a list field: the list contains value)
    {"field": {"in": [...]}}                 one of
    {"field": {"any": [...]}}                list field shares at least one value (ACL groups, tags)
    {"field": {"gte": x, "lt": y}}           range: gt, gte, lt, lte
    {"field": {"ne": v}}  {"field": {"exists": True}}
    {"$and": [f, ...]}  {"$or": [f, ...]}  {"$not": f}
    """
    if not flt:
        return True
    for key, cond in flt.items():
        if key == "$and":
            if not all(matches(payload, f) for f in cond):
                return False
            continue
        if key == "$or":
            if not any(matches(payload, f) for f in cond):
                return False
            continue
        if key == "$not":
            if matches(payload, cond):
                return False
            continue
        value = payload.get(key)
        if isinstance(cond, Mapping):
            for op, arg in cond.items():
                if not _op(op, value, arg):
                    return False
        elif isinstance(value, (list, tuple, set)):
            if cond not in value:
                return False
        elif value != cond:
            return False
    return True


def _op(op: str, value: Any, arg: Any) -> bool:
    if op == "exists":
        return (value is not None) == bool(arg)
    if op == "ne":
        return value != arg
    if op == "in":
        return value in arg
    if op == "any":
        return isinstance(value, (list, tuple, set)) and bool(set(value) & set(arg))
    if value is None:
        return False
    if op == "gt":
        return bool(value > arg)
    if op == "gte":
        return bool(value >= arg)
    if op == "lt":
        return bool(value < arg)
    if op == "lte":
        return bool(value <= arg)
    raise ValueError(f"unknown filter operator {op!r}")


# ---- the collection -----------------------------------------------------------------------------
@dataclass
class Point:
    id: str
    vector: np.ndarray
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    id: str
    score: float
    payload: dict[str, Any]


@dataclass
class SearchStats:
    strategy: str
    scored: int  # vectors whose similarity was computed: the dominant cost of a search
    candidates: int  # rows that passed the filter and were considered


class Collection:
    """Points with payloads, an optional IVF index, payload indexes on chosen keyword fields, and tombstones."""

    def __init__(self, name: str, dim: int, index_fields: Iterable[str] = ()) -> None:
        self.name, self.dim = name, dim
        self.index_fields = tuple(index_fields)
        self._vecs = np.zeros((0, dim), dtype=np.float32)
        self._ids: list[str] = []
        self._payloads: list[dict[str, Any]] = []
        self._alive = np.zeros(0, dtype=bool)
        self._row: dict[str, int] = {}
        self._pindex: dict[str, dict[Any, set[int]]] = {f: {} for f in self.index_fields}
        self._centroids: np.ndarray | None = None
        self._lists: list[np.ndarray] = []
        self._indexed_upto = 0  # rows [0, _indexed_upto) are in the IVF lists; later rows are "fresh"
        self._lock = threading.RLock()
        self.last_stats = SearchStats("none", 0, 0)

    # ---- writes ---------------------------------------------------------------------------------
    def upsert(self, points: Iterable[Point]) -> dict[str, int]:
        """Insert new ids, replace existing ones. A replaced row becomes a tombstone and the new version is
        appended (log-structured, like most vector DBs' segments), so readers never see a half-written row."""
        stats = {"inserted": 0, "updated": 0}
        pts = list({p.id: p for p in points}.values())  # the same id twice in one batch: the last one wins
        if not pts:
            return stats
        vecs = np.stack([_unit(np.asarray(p.vector, dtype=np.float32)) for p in pts])
        if vecs.shape[1] != self.dim:
            raise ValueError(f"{self.name}: expected {self.dim}-dim vectors, got {vecs.shape[1]}")
        with self._lock:
            start = len(self._ids)
            for i, p in enumerate(pts):
                old = self._row.get(p.id)
                if old is not None:
                    self._tombstone(old)
                    stats["updated"] += 1
                else:
                    stats["inserted"] += 1
                self._row[p.id] = start + i
                self._ids.append(p.id)
                payload = dict(p.payload)
                self._payloads.append(payload)
                for f in self.index_fields:
                    for v in _as_values(payload.get(f)):
                        self._pindex[f].setdefault(v, set()).add(start + i)
            self._vecs = np.vstack([self._vecs, vecs])
            self._alive = np.concatenate([self._alive, np.ones(len(pts), dtype=bool)])
        return stats

    def delete(self, ids: Iterable[str]) -> int:
        n = 0
        with self._lock:
            for pid in ids:
                row = self._row.pop(pid, None)
                if row is not None:
                    self._tombstone(row)
                    n += 1
        return n

    def delete_where(self, flt: Filter) -> int:
        """Delete every point matching a filter: how a source document, a user (erasure request) or a whole
        tenant is removed. Deletion must reach the index, or "deleted" data keeps showing up in answers."""
        with self._lock:
            doomed = [self._ids[r] for r in self._matching_rows(flt)]
        return self.delete(doomed)

    def _tombstone(self, row: int) -> None:
        self._alive[row] = False
        for f in self.index_fields:
            for v in _as_values(self._payloads[row].get(f)):
                self._pindex[f].get(v, set()).discard(row)

    # ---- reads ----------------------------------------------------------------------------------
    def get(self, pid: str) -> Point | None:
        row = self._row.get(pid)
        return None if row is None else Point(pid, self._vecs[row].copy(), dict(self._payloads[row]))

    def count(self, flt: Filter | None = None) -> int:
        return len(self._matching_rows(flt))

    def scroll(self, flt: Filter | None = None) -> list[Point]:
        return [Point(self._ids[r], self._vecs[r].copy(), dict(self._payloads[r])) for r in self._matching_rows(flt)]

    def tombstones(self) -> int:
        return int((~self._alive).sum())

    def _matching_rows(self, flt: Filter | None) -> np.ndarray:
        """Alive rows matching the filter. Equality conditions on indexed fields narrow the candidates through the
        payload index first (a set intersection); the rest of the filter is checked row by row."""
        alive = np.flatnonzero(self._alive)
        if not flt:
            return alive
        rows: set[int] | None = None
        for key, cond in flt.items():
            if key in self._pindex and not isinstance(cond, Mapping):
                hit = self._pindex[key].get(cond, set())
            elif key in self._pindex and isinstance(cond, Mapping) and set(cond) <= {"in", "any"}:
                hit = set().union(*(self._pindex[key].get(v, set()) for v in next(iter(cond.values()))))
            else:
                continue
            rows = set(hit) if rows is None else rows & hit
        cand = np.array(sorted(rows), dtype=np.int64) if rows is not None else alive
        cand = cand[self._alive[cand]] if len(cand) else cand
        return np.array([r for r in cand if matches(self._payloads[r], flt)], dtype=np.int64)

    # ---- the ANN index --------------------------------------------------------------------------
    def build_index(self, nlist: int = 64, seed: int = 0) -> None:
        """Train IVF on the alive rows. Call compact() first to drop tombstones from the lists."""
        with self._lock:
            alive = np.flatnonzero(self._alive)
            if len(alive) < nlist:
                raise ValueError("need at least nlist alive points to build an index")
            self._centroids = kmeans(self._vecs[alive], nlist, seed=seed)
            assign = nearest(self._vecs, self._centroids)
            self._lists = [np.flatnonzero(assign == j) for j in range(nlist)]
            self._indexed_upto = len(self._ids)

    def compact(self) -> int:
        """Rewrite storage without tombstones (and drop the index, which refers to old row numbers)."""
        with self._lock:
            keep = np.flatnonzero(self._alive)
            removed = len(self._ids) - len(keep)
            ids, payloads = [self._ids[r] for r in keep], [self._payloads[r] for r in keep]
            self._vecs, self._ids, self._payloads = self._vecs[keep], ids, payloads
            self._alive = np.ones(len(keep), dtype=bool)
            self._row = {pid: i for i, pid in enumerate(ids)}
            self._pindex = {f: {} for f in self.index_fields}
            for i, p in enumerate(payloads):
                for f in self.index_fields:
                    for v in _as_values(p.get(f)):
                        self._pindex[f].setdefault(v, set()).add(i)
            self._centroids, self._lists, self._indexed_upto = None, [], 0
            return removed

    # ---- search ---------------------------------------------------------------------------------
    def search(self, query: np.ndarray, k: int = 10, flt: Filter | None = None, strategy: str = "auto",
               nprobe: int = 8, oversample: int = 4, selectivity_threshold: float = 0.2) -> list[Hit]:
        q = _unit(np.asarray(query, dtype=np.float32))
        with self._lock:
            if self._centroids is None and strategy in ("post", "filtered", "auto"):
                strategy = "exact"  # no index yet: everything is brute force
            if strategy == "auto":
                n_alive = int(self._alive.sum()) or 1
                selectivity = (len(self._matching_rows(flt)) / n_alive) if flt else 1.0
                strategy = "pre" if selectivity < selectivity_threshold else "filtered"
            if strategy == "exact":
                rows = self._matching_rows(flt)
                return self._top(q, rows, k, "exact", scored=len(rows), candidates=len(rows))
            if strategy == "pre":
                rows = self._matching_rows(flt)
                return self._top(q, rows, k, "pre", scored=len(rows), candidates=len(rows))
            if strategy == "post":
                rows = self._ann_rows(q, nprobe)
                rows = rows[self._alive[rows]]
                scores = self._vecs[rows] @ q
                order = rows[np.argsort(-scores)[: k * oversample]]
                kept = np.array([r for r in order if matches(self._payloads[r], flt)], dtype=np.int64)
                return self._top(q, kept, k, "post", scored=len(rows), candidates=len(kept), rescore=False)
            if strategy == "filtered":
                allowed = self._matching_rows(flt) if flt else np.flatnonzero(self._alive)
                mask = np.zeros(len(self._ids), dtype=bool)
                mask[allowed] = True
                probes = nprobe
                while True:  # widen the probes until k * oversample matching rows are in reach (or everything is)
                    rows = self._ann_rows(q, probes)
                    rows = rows[mask[rows]]
                    if len(rows) >= k * oversample or probes >= len(self._lists):
                        break
                    probes *= 2
                return self._top(q, rows, k, "filtered", scored=len(rows), candidates=len(allowed))
            raise ValueError(f"unknown strategy {strategy!r}")

    def _ann_rows(self, q: np.ndarray, nprobe: int) -> np.ndarray:
        assert self._centroids is not None
        closeness = 2 * (self._centroids @ q) - (self._centroids ** 2).sum(1)  # = -||c - q||^2 + const
        probes = np.argsort(-closeness)[:nprobe]
        indexed = np.concatenate([self._lists[c] for c in probes]) if len(probes) else np.zeros(0, dtype=np.int64)
        fresh = np.arange(self._indexed_upto, len(self._ids))  # not in the index yet: always scanned
        return np.concatenate([indexed, fresh]).astype(np.int64)

    def _top(self, q: np.ndarray, rows: np.ndarray, k: int, strategy: str, scored: int, candidates: int,
             rescore: bool = True) -> list[Hit]:
        self.last_stats = SearchStats(strategy, scored, candidates)
        if not len(rows):
            return []
        scores = self._vecs[rows] @ q
        order = np.argsort(-scores)[:k]
        return [Hit(self._ids[rows[i]], float(scores[i]), dict(self._payloads[rows[i]])) for i in order]


# ---- the database: collections, aliases, tenants ------------------------------------------------
class VectorDB:
    def __init__(self) -> None:
        self.collections: dict[str, Collection] = {}
        self.aliases: dict[str, str] = {}
        self._lock = threading.Lock()

    def create_collection(self, name: str, dim: int, index_fields: Iterable[str] = ()) -> Collection:
        if name in self.collections or name in self.aliases:
            raise ValueError(f"{name!r} already exists")
        self.collections[name] = Collection(name, dim, index_fields)
        return self.collections[name]

    def collection(self, name: str) -> Collection:
        """Resolve an alias or a collection name. Applications should only ever use aliases."""
        with self._lock:
            target = self.aliases.get(name, name)
        if target not in self.collections:
            raise KeyError(f"no collection or alias {name!r}")
        return self.collections[target]

    def set_alias(self, alias: str, target: str) -> str | None:
        """Point an alias at a collection, atomically. Returns the previous target (keep it for rollback)."""
        if target not in self.collections:
            raise KeyError(target)
        if alias in self.collections:
            raise ValueError("an alias can't have the name of a collection")
        with self._lock:
            previous = self.aliases.get(alias)
            self.aliases[alias] = target
        return previous

    def drop(self, name: str) -> None:
        if name in self.aliases.values():
            raise ValueError(f"{name!r} is still behind an alias: move the alias first")
        del self.collections[name]


class TenantView:
    """One tenant's view of a shared collection. Every write is stamped with the tenant, and every read, count and
    delete is ANDed with a tenant filter, so a forgotten filter can't leak another tenant's data. Build the view
    from the authenticated identity on the server, never from a client-supplied field."""

    def __init__(self, collection: Collection, tenant: str, field: str = "tenant") -> None:
        self.c, self.tenant, self.field = collection, tenant, field

    def _scope(self, flt: Filter | None) -> dict[str, Any]:
        return {self.field: self.tenant, **({"$and": [flt]} if flt else {})}

    def upsert(self, points: Iterable[Point]) -> dict[str, int]:
        pts = list(points)
        for p in pts:
            if p.payload.get(self.field, self.tenant) != self.tenant:
                raise PermissionError(f"tenant {self.tenant!r} can't write points for {p.payload[self.field]!r}")
            existing = self.c.get(p.id)
            if existing is not None and existing.payload.get(self.field) != self.tenant:
                raise PermissionError(f"point {p.id!r} belongs to another tenant")
        return self.c.upsert(Point(p.id, p.vector, {**p.payload, self.field: self.tenant}) for p in pts)

    def search(self, query: np.ndarray, k: int = 10, flt: Filter | None = None, **kw: Any) -> list[Hit]:
        return self.c.search(query, k, self._scope(flt), **kw)

    def count(self, flt: Filter | None = None) -> int:
        return self.c.count(self._scope(flt))

    def delete_where(self, flt: Filter | None = None) -> int:
        return self.c.delete_where(self._scope(flt))


def acl_filter(user_groups: Iterable[str], field: str = "groups") -> dict[str, Any]:
    """Document-level permissions: a chunk is visible if it shares a group with the user, or is public."""
    return {"$or": [{field: {"any": sorted(set(user_groups))}}, {"public": True}]}


def reembed(src: Collection, dst: Collection, embed: Callable[[list[str]], np.ndarray], batch: int = 256,
            text_field: str = "text") -> int:
    """Backfill dst from src's stored texts with a new embedding model. Payloads (including the text) are copied
    unchanged; only vectors change. Run it while src keeps serving, with new writes going to both (dual-write)."""
    points = src.scroll()
    for i in range(0, len(points), batch):
        part = points[i : i + batch]
        vecs = embed([p.payload[text_field] for p in part])
        dst.upsert(Point(p.id, v, p.payload) for p, v in zip(part, vecs, strict=True))
    return len(points)


def recall(found: list[str], truth: list[str]) -> float:
    return len(set(found) & set(truth)) / len(truth) if truth else 1.0


def _unit(v: np.ndarray) -> np.ndarray:
    if v.ndim == 1:
        n = float(np.linalg.norm(v))
        return v / n if n else v
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _as_values(v: Any) -> list[Any]:
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple, set)) else [v]

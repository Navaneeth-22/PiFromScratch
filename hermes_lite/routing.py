"""Cost and latency optimisation: caching and model routing (lesson 26).

Three levers, from safest to riskiest:

1. **Exact cache.** Same model + same messages + same params -> same answer.
   Keyed by a hash of the canonical request. Free wins for repeated
   requests (retries, re-renders, evals reruns). Never wrong, rarely hit.

2. **Semantic cache.** Embed the query; if a previous query is similar
   enough (cosine >= threshold), return its answer. Hits paraphrases
   ("reset my password" ~ "how do I change my password?"), but a too-low
   threshold returns the wrong answer to a *different* question. Scope it:
   per tenant, per model, per system prompt; only for stateless FAQ-like
   requests, never for personal or time-sensitive ones.

3. **Routing / cascades.** Most requests are easy. Send them to a small,
   cheap, fast model and only the hard ones to the big model:
     router   classify first (rules or a cheap LLM), then pick a model
     cascade  try the cheap model, check the result (validator, schema,
              judge, confidence); escalate only if it fails
   Done well, it cuts costs several-fold at nearly the same quality, but only
   an eval (lesson 20) can tell you whether "nearly" holds.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from hermes_lite.rag.embeddings import Embedder


def request_key(model: str, messages: list[dict], **params) -> str:
    """Canonical JSON (sorted keys) so logically identical requests hash identically."""
    canonical = json.dumps({"model": model, "messages": messages, "params": params}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


class ExactCache:
    def __init__(self, path: Path, ttl_s: float = 7 * 24 * 3600, clock: Callable[[], float] = time.time):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT, created REAL)")
        self.ttl, self.clock = ttl_s, clock
        self.hits = self.misses = 0
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value, created FROM cache WHERE key=?", (key,)).fetchone()
        if row and self.clock() - row[1] < self.ttl:
            self.hits += 1
            return row[0]
        self.misses += 1
        return None

    def put(self, key: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", (key, value, self.clock()))


@dataclass
class SemanticHit:
    answer: str
    similarity: float
    cached_query: str


class SemanticCache:
    def __init__(self, embedder: Embedder, threshold: float = 0.9, max_entries: int = 10_000):
        self.embedder, self.threshold, self.max_entries = embedder, threshold, max_entries
        self._vectors: dict[str, list[np.ndarray]] = {}  # scope -> vectors
        self._entries: dict[str, list[tuple[str, str]]] = {}  # scope -> (query, answer)
        self._lock = threading.Lock()

    def lookup(self, query: str, scope: str = "default") -> SemanticHit | None:
        vectors = self._vectors.get(scope)
        if not vectors:
            return None
        q = self.embedder.embed([query])[0]
        sims = np.stack(vectors) @ q
        best = int(np.argmax(sims))
        if sims[best] >= self.threshold:
            cached_query, answer = self._entries[scope][best]
            return SemanticHit(answer, float(sims[best]), cached_query)
        return None

    def store(self, query: str, answer: str, scope: str = "default") -> None:
        with self._lock:
            vectors = self._vectors.setdefault(scope, [])
            entries = self._entries.setdefault(scope, [])
            vectors.append(self.embedder.embed([query])[0])
            entries.append((query, answer))
            if len(vectors) > self.max_entries:  # FIFO eviction keeps memory bounded
                vectors.pop(0)
                entries.pop(0)


# ---- routing --------------------------------------------------------------------------------
HARD_SIGNALS = re.compile(
    r"\b(debug|refactor|architect|design|prove|optimi[sz]e|race condition|deadlock|migrat|security|"
    r"step by step|trade-?offs?|why does|compare)\b",
    re.IGNORECASE,
)


def heuristic_difficulty(query: str) -> str:
    """Cheap, transparent baseline router. Beat it with a trained classifier, measured on evals."""
    score = 0
    score += len(query) > 400
    score += "```" in query or bool(re.search(r"\b(def|class|function|SELECT|import)\b", query))
    score += len(HARD_SIGNALS.findall(query))
    return "hard" if score >= 2 else "easy"


@dataclass
class RouteDecision:
    model: str
    reason: str


class ModelRouter:
    def __init__(self, cheap: str, strong: str, classify: Callable[[str], str] = heuristic_difficulty):
        self.cheap, self.strong, self.classify = cheap, strong, classify
        self.counts = {"cheap": 0, "strong": 0}

    def route(self, query: str) -> RouteDecision:
        difficulty = self.classify(query)
        tier = "strong" if difficulty == "hard" else "cheap"
        self.counts[tier] += 1
        return RouteDecision(self.strong if tier == "strong" else self.cheap, f"classified {difficulty}")


@dataclass
class CascadeResult:
    answer: str
    model: str
    escalated: bool
    attempts: list[str]


def cascade(query: str, models: list[str], generate: Callable[[str, str], str], accept: Callable[[str, str], bool]) -> CascadeResult:
    """Try models cheapest-first; return the first answer `accept(query, answer)` approves.

    `accept` is where the quality lives: a schema validation, unit tests, a
    confidence threshold (token logprobs), or an LLM judge. A weak acceptance
    check makes the cascade return cheap, wrong answers.
    """
    attempts = []
    answer = ""
    for i, model in enumerate(models):
        answer = generate(model, query)
        attempts.append(model)
        if accept(query, answer) or i == len(models) - 1:
            return CascadeResult(answer, model, escalated=i > 0, attempts=attempts)
    return CascadeResult(answer, models[-1], True, attempts)

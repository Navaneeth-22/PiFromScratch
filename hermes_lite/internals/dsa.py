"""Data structures and algorithms as AI engineering interviews ask them (docs/interview/dsa-for-ai-engineers.md).

Coding rounds at AI companies still test DSA, but the problems come dressed as LLM-system tasks: top-k
retrieval is a heap, a rate limiter is a sliding window, a workflow is a topological sort, word error rate
is edit distance, a streaming stop sequence is string matching across chunk boundaries. Each function here
is a reference solution with the complexity in its docstring; `tests/test_dsa.py` checks them, including
the edge cases interviewers probe. Practise each from a blank file first.
"""

from __future__ import annotations

import asyncio
import bisect
import hashlib
import heapq
import json
import random
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import Any, TypeVar

T = TypeVar("T")


# ---- heaps ------------------------------------------------------------------------------------


def top_k_stream(items: Iterable[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    """Top-k by score from a stream too big to sort (scoring a million chunks). Min-heap of size k:
    O(n log k) time, O(k) memory. Ties keep the earlier item."""
    if k <= 0:
        return []
    heap: list[tuple[float, int, str]] = []
    for i, (doc, score) in enumerate(items):
        entry = (score, -i, doc)  # -i: on equal scores, the EARLIER item ranks higher and survives
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    return [(doc, score) for score, _, doc in sorted(heap, reverse=True)]


def merge_ranked(lists: Sequence[Sequence[tuple[str, float]]], k: int) -> list[tuple[str, float]]:
    """Merge per-shard result lists (each sorted by score, descending) into a global top-k, keeping each
    doc's best score once. Heap of list heads: O(k log m) for m shards, without concatenating everything."""
    heap = [(-lst[0][1], i, 0) for i, lst in enumerate(lists) if lst]
    heapq.heapify(heap)
    out: list[tuple[str, float]] = []
    seen: set[str] = set()
    while heap and len(out) < k:
        neg, i, j = heapq.heappop(heap)
        doc = lists[i][j][0]
        if doc not in seen:
            seen.add(doc)
            out.append((doc, -neg))
        if j + 1 < len(lists[i]):
            heapq.heappush(heap, (-lists[i][j + 1][1], i, j + 1))
    return out


def beam_search(step: Callable[[tuple[str, ...]], dict[str, float]], width: int, max_len: int, end: str = "</s>") -> list[tuple[tuple[str, ...], float]]:
    """Beam search over log-probabilities. step(prefix) -> {token: logprob}. Finished beams (ending in
    `end`) are kept aside; returns all finished and unfinished beams by score. O(max_len * width * V log)."""
    beams: list[tuple[float, tuple[str, ...]]] = [(0.0, ())]
    done: list[tuple[float, tuple[str, ...]]] = []
    for _ in range(max_len):
        candidates = [(score + lp, prefix + (tok,)) for score, prefix in beams for tok, lp in step(prefix).items()]
        beams = []
        for score, seq in heapq.nlargest(width, candidates):
            (done if seq[-1] == end else beams).append((score, seq))
        if not beams:
            break
    return [(seq, score) for score, seq in sorted(done + beams, reverse=True)]


# ---- sliding windows and queues ---------------------------------------------------------------


class SlidingWindowLimiter:
    """At most `limit` events in any `window` seconds (a sliding log). Exact, unlike fixed windows, which
    allow 2x the limit across a boundary. O(1) amortised per call; memory O(limit)."""

    def __init__(self, limit: int, window: float) -> None:
        self.limit, self.window = limit, window
        self.events: deque[float] = deque()

    def allow(self, now: float) -> bool:
        while self.events and self.events[0] <= now - self.window:
            self.events.popleft()
        if len(self.events) < self.limit:
            self.events.append(now)
            return True
        return False


def reservoir_sample(stream: Iterable[T], k: int, rng: random.Random) -> list[T]:
    """Uniform sample of k items from a stream of unknown length (sampling traces for human review).
    Algorithm R: item i (0-based) replaces a random slot with probability k/(i+1). O(n) time, O(k) memory."""
    sample: list[T] = []
    for i, item in enumerate(stream):
        if i < k:
            sample.append(item)
        else:
            j = rng.randint(0, i)
            if j < k:
                sample[j] = item
    return sample


# ---- dynamic programming ----------------------------------------------------------------------


def edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Levenshtein distance with O(min(n, m)) memory (two rows). Works on characters or words."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER for speech-to-text evals (lesson 51): word-level edit distance / reference length."""
    ref = reference.split()
    if not ref:
        return 0.0 if not hypothesis.split() else 1.0
    return edit_distance(ref, hypothesis.split()) / len(ref)


def rouge_l(reference: str, candidate: str) -> float:
    """ROUGE-L F1: longest common subsequence of words. O(n*m) time, O(m) memory."""
    r, c = reference.split(), candidate.split()
    if not r or not c:
        return 0.0
    prev = [0] * (len(c) + 1)
    for x in r:
        cur = [0]
        for j, y in enumerate(c, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(c), lcs / len(r)
    return 2 * p * rec / (p + rec)


def pack_context(chunks: Sequence[tuple[str, int, float]], budget: int) -> tuple[list[str], float]:
    """Choose chunks (id, tokens, relevance) maximising total relevance within a token budget: 0/1
    knapsack, O(n * budget). Greedy by relevance-per-token is the usual approximation and can be far off;
    the test has a case where it is."""
    best = [0.0] * (budget + 1)
    keep = [[False] * (budget + 1) for _ in chunks]
    for i, (_, cost, value) in enumerate(chunks):
        for b in range(budget, cost - 1, -1):
            if best[b - cost] + value > best[b]:
                best[b] = best[b - cost] + value
                keep[i][b] = True
    chosen, b = [], budget
    for i in range(len(chunks) - 1, -1, -1):
        if keep[i][b]:
            chosen.append(chunks[i][0])
            b -= chunks[i][1]
    return chosen[::-1], best[budget]


def pack_context_greedy(chunks: Sequence[tuple[str, int, float]], budget: int) -> tuple[list[str], float]:
    chosen, total, used = [], 0.0, 0
    for cid, cost, value in sorted(chunks, key=lambda c: -c[2] / max(1, c[1])):
        if used + cost <= budget:
            chosen.append(cid)
            used += cost
            total += value
    return chosen, total


# ---- graphs -----------------------------------------------------------------------------------


def parallel_levels(deps: dict[str, set[str]]) -> list[list[str]]:
    """Kahn's algorithm, by levels: each level's steps depend only on earlier levels, so a workflow
    engine can run each level in parallel (lesson 46). Raises ValueError on a cycle. O(V + E)."""
    nodes = set(deps) | {d for ds in deps.values() for d in ds}
    indeg = {n: 0 for n in nodes}
    users: dict[str, list[str]] = {n: [] for n in nodes}
    for n, ds in deps.items():
        for d in ds:
            indeg[n] += 1
            users[d].append(n)
    level = sorted(n for n in nodes if indeg[n] == 0)
    out, seen = [], 0
    while level:
        out.append(level)
        seen += len(level)
        nxt = []
        for n in level:
            for u in users[n]:
                indeg[u] -= 1
                if indeg[u] == 0:
                    nxt.append(u)
        level = sorted(nxt)
    if seen != len(nodes):
        raise ValueError(f"cycle among: {sorted(n for n in nodes if indeg[n] > 0)}")
    return out


class HashRing:
    """Consistent hashing for sticky session routing (lesson 24): adding or removing a server moves only
    ~1/N of the keys. Virtual nodes smooth the load. Lookup O(log(N * vnodes))."""

    def __init__(self, nodes: Iterable[str], vnodes: int = 100) -> None:
        self.vnodes = vnodes
        self.ring: list[tuple[int, str]] = []
        for n in nodes:
            self.add(n)

    @staticmethod
    def _h(s: str) -> int:
        return int.from_bytes(hashlib.md5(s.encode()).digest()[:8], "big")

    def add(self, node: str) -> None:
        for v in range(self.vnodes):
            bisect.insort(self.ring, (self._h(f"{node}#{v}"), node))

    def remove(self, node: str) -> None:
        self.ring = [e for e in self.ring if e[1] != node]

    def get(self, key: str) -> str:
        if not self.ring:
            raise LookupError("empty ring")
        i = bisect.bisect(self.ring, (self._h(key), "￿")) % len(self.ring)
        return self.ring[i][1]


# ---- strings and streams ----------------------------------------------------------------------


class StopSequenceFilter:
    """Apply stop sequences to a token stream whose chunks can split a stop string ("<|end" + "|>").
    Emit text as soon as it can't be the start of a stop sequence; hold back only a possible partial
    match. O(total chars * longest stop)."""

    def __init__(self, stops: Sequence[str]) -> None:
        self.stops = [s for s in stops if s]
        self.buffer = ""
        self.stopped = False

    def feed(self, chunk: str) -> str:
        if self.stopped:
            return ""
        self.buffer += chunk
        hits = [i for i in (self.buffer.find(s) for s in self.stops) if i != -1]
        if hits:
            out, self.buffer, self.stopped = self.buffer[: min(hits)], "", True
            return out
        hold = 0  # longest suffix of the buffer that is a prefix of some stop sequence
        for s in self.stops:
            for n in range(min(len(s) - 1, len(self.buffer)), 0, -1):
                if self.buffer.endswith(s[:n]):
                    hold = max(hold, n)
                    break
        out = self.buffer[: len(self.buffer) - hold]
        self.buffer = self.buffer[len(self.buffer) - hold :]
        return out

    def flush(self) -> str:
        out, self.buffer = ("" if self.stopped else self.buffer), ""
        return out


def complete_partial_json(prefix: str) -> Any:
    """Parse the JSON prefix a model has streamed so far (tool arguments, structured output) by closing
    whatever is open: strings, arrays, objects. A dangling key or comma is dropped. Lets a UI show partial
    results. O(n) with a stack. Raises ValueError if the prefix can't be completed."""
    stack: list[str] = []
    in_str = escape = False
    for ch in prefix:
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                raise ValueError("mismatched bracket")
    text = prefix
    if in_str:
        if escape:
            text = text[:-1]  # drop a dangling backslash, or it would escape our closing quote
        text += '"'
    candidates = [text]
    stripped = text.rstrip()
    if stripped.endswith((",", ":")):
        candidates.append(stripped[:-1])
    # a dangling key: {"a": 1, "b"  -> drop it back to the last comma or brace
    cut = max(stripped.rfind(","), stripped.rfind("{"))
    if cut != -1:
        candidates.append(stripped[: cut + 1].rstrip(","))
    for cand in candidates:
        try:
            return json.loads(cand + "".join(reversed(stack)))
        except json.JSONDecodeError:
            continue
    raise ValueError("cannot complete this prefix")


def merge_spans(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching [start, end) spans: citation highlights, redaction ranges. O(n log n)."""
    out: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


# ---- near-duplicate detection -----------------------------------------------------------------


def shingles(text: str, n: int = 5) -> set[str]:
    words = text.lower().split()
    return {" ".join(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}


def minhash(items: set[str], num_perm: int = 128, seed: int = 0) -> list[int]:
    """MinHash signature: for each of num_perm hash functions, the minimum hash over the set. The fraction
    of equal positions between two signatures estimates their Jaccard similarity (dedup of training data
    and RAG corpora at scale; LSH buckets signatures to avoid comparing all pairs)."""
    sig = []
    for p in range(num_perm):
        salt = f"{seed}:{p}:".encode()
        sig.append(min((int.from_bytes(hashlib.blake2b(salt + s.encode(), digest_size=8).digest(), "big") for s in items), default=0))
    return sig


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def minhash_similarity(sa: list[int], sb: list[int]) -> float:
    return sum(x == y for x, y in zip(sa, sb, strict=True)) / len(sa)


# ---- binary search on the answer --------------------------------------------------------------


def max_feasible(ok: Callable[[int], bool], lo: int, hi: int) -> int | None:
    """Largest x in [lo, hi] with ok(x) True, for a monotone predicate (True then False): e.g. the largest
    batch size whose p95 latency meets the SLO. O(log(hi - lo)) evaluations. None if none is feasible."""
    if not ok(lo):
        return None
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


# ---- concurrency ------------------------------------------------------------------------------


async def bounded_gather(factories: Sequence[Callable[[], Awaitable[T]]], limit: int) -> list[T]:
    """Run coroutine factories with at most `limit` in flight; results in input order (lesson 37).
    Factories, not coroutines, so nothing starts before a slot is free."""
    sem = asyncio.Semaphore(limit)

    async def run(f: Callable[[], Awaitable[T]]) -> T:
        async with sem:
            return await f()

    return list(await asyncio.gather(*(run(f) for f in factories)))


class SingleFlight:
    """Coalesce concurrent identical calls: while a call for `key` is in flight, later callers await the
    same result instead of starting their own (cache stampede protection for an LLM cache, lesson 26)."""

    def __init__(self) -> None:
        self.inflight: dict[str, asyncio.Future] = {}
        self.calls = 0

    async def do(self, key: str, fn: Callable[[], Awaitable[T]]) -> T:
        if key in self.inflight:
            return await self.inflight[key]
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self.inflight[key] = fut
        self.calls += 1
        try:
            result = await fn()
            fut.set_result(result)
            return result
        except BaseException as exc:
            fut.set_exception(exc)
            fut.exception()  # mark retrieved: with no waiters asyncio would log "never retrieved"
            raise
        finally:
            del self.inflight[key]

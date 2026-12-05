"""Ingestion pipelines for AI systems (lesson 68): from raw company data to clean, chunked, permissioned records.

Most RAG and fine-tuning failures are data failures: navigation text in every chunk, a deleted document still
answering questions, a customer's card number in the index, two copies of a page disagreeing. This module builds
the pipeline that prevents them, as small stages you can test one at a time:

    parse        HTML -> text with headings kept; scripts, nav, footers and cookie banners dropped
    normalise    Unicode NFKC, zero-width and control characters, hyphenated line breaks, whitespace
    boilerplate  lines repeated across many documents of a source (learned from the corpus, not hard-coded)
    PII          redact, pseudonymise or drop, per source policy, plus known names from structured fields
    quality      drop records that fail quality rules (quality.py), with a reason
    chunk        split, and copy the metadata every chunk needs: source, title, ACL groups, dates, lineage

Each stage is named and versioned, and every record carries its lineage (which stage versions touched it), so a
buggy stage can be traced to exactly the records it produced. ``sync`` makes indexing incremental and correct:
content hashes decide what changed, and deletions in the source become deletions in the index.

    uv run python -m hermes_lite.data       # lesson 68's measurements
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from hermes_lite.guardrails import find_pii
from hermes_lite.rag.chunking import chunk_text


@dataclass
class Record:
    id: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)
    lineage: list[str] = field(default_factory=list)


class Drop(Exception):  # noqa: N818 - it's a signal, not an error
    """Raised by a stage to drop a record; the reason is counted in the pipeline report."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


Stage = Callable[[Record], Record]


def stage(name: str, version: str = "1") -> Callable[[Stage], Stage]:
    """Name and version a stage. The pipeline appends "name@version" to each record's lineage."""

    def wrap(fn: Stage) -> Stage:
        fn.stage_name = f"{name}@{version}"  # type: ignore[attr-defined]
        return fn
    return wrap


@dataclass
class PipelineReport:
    seen: int = 0
    kept: int = 0
    dropped: Counter[str] = field(default_factory=Counter)  # reason -> count
    errors: list[tuple[str, str]] = field(default_factory=list)  # (record id, error) for the dead-letter queue


class Pipeline:
    """Run records through stages in order. A stage returns the (new) record or raises Drop. An unexpected exception
    sends the record to ``report.errors`` (a dead-letter list) instead of killing the whole batch."""

    def __init__(self, stages: list[Stage], version: str = "1") -> None:
        self.stages, self.version = stages, version

    def run(self, records: Iterable[Record]) -> tuple[list[Record], PipelineReport]:
        out: list[Record] = []
        report = PipelineReport()
        for r in records:
            report.seen += 1
            try:
                for st in self.stages:
                    r = st(r)
                    r.lineage.append(getattr(st, "stage_name", getattr(st, "__name__", "stage")))
            except Drop as d:
                report.dropped[d.reason] += 1
                continue
            except Exception as exc:  # noqa: BLE001 - one bad record shouldn't stop the batch
                report.errors.append((r.id, f"{type(exc).__name__}: {exc}"))
                continue
            r.meta["pipeline_version"] = self.version
            out.append(r)
            report.kept += 1
        return out, report


# ---- parsing and normalisation --------------------------------------------------------------------
class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "noscript", "svg"}
    BLOCK = {"p", "div", "li", "br", "tr", "section", "article", "h1", "h2", "h3", "h4", "table"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in ("h1", "h2", "h3", "h4") and not self.skip:
            self.parts.append("\n" + "#" * int(tag[1]) + " ")
        elif tag in self.BLOCK and not self.skip:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCK and not self.skip:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self.skip:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    """(title, text): headings become "# ..." lines; script, style, nav, header and footer are dropped."""
    p = _TextExtractor()
    p.feed(html)
    text = re.sub(r"\n\s*\n+", "\n\n", "".join(p.parts)).strip()
    return p.title.strip(), text


_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"))


def normalize_text(text: str) -> str:
    """NFKC (full-width letters, ligatures), invisible and control characters, hyphenated line breaks
    ("inter-\\nnational"), and runs of spaces. Done once at ingestion so hashing, dedup and search agree."""
    text = unicodedata.normalize("NFKC", text).translate(_INVISIBLE)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r" *\n *", "\n", text).strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---- boilerplate learned from the corpus ------------------------------------------------------------
class Boilerplate:
    stage_name = "boilerplate@1"
    """Lines that appear in more than ``min_share`` of a source's documents are boilerplate: cookie banners, "Was this
    helpful?", copyright lines. Learned per source from the data, so a new template doesn't need new code."""

    def __init__(self, min_share: float = 0.5, min_docs: int = 5) -> None:
        self.min_share, self.min_docs = min_share, min_docs
        self.lines: dict[str, set[str]] = {}

    def fit(self, records: Iterable[Record]) -> Boilerplate:
        by_source: dict[str, list[set[str]]] = {}
        for r in records:
            by_source.setdefault(r.meta.get("source", ""), []).append({ln.strip() for ln in r.text.splitlines() if ln.strip()})
        for src, docs in by_source.items():
            if len(docs) < self.min_docs:
                continue
            counts = Counter(ln for d in docs for ln in d)
            self.lines[src] = {ln for ln, c in counts.items() if c / len(docs) > self.min_share}
        return self

    def __call__(self, r: Record) -> Record:
        return self.strip(r)

    def strip(self, r: Record) -> Record:
        bp = self.lines.get(r.meta.get("source", ""), set())
        kept = [ln for ln in r.text.splitlines() if ln.strip() not in bp]
        r.meta["boilerplate_lines_removed"] = r.meta.get("boilerplate_lines_removed", 0) + len(r.text.splitlines()) - len(kept)
        r.text = "\n".join(kept).strip()
        return r


# ---- PII ------------------------------------------------------------------------------------------------
def redact_pii(text: str, known_names: Iterable[str] = (), kinds: set[str] | None = None) -> tuple[str, Counter[str]]:
    """Replace PII with [KIND] markers. Regexes catch patterns (emails, cards, phones); they can't catch names, so
    names known from structured fields (the CRM's customer name on the ticket) are replaced too. Free-text names
    nobody recorded need an NER model (Presidio, spaCy), and that's measured in lesson 68."""
    counts: Counter[str] = Counter()
    out, last = [], 0
    for s in find_pii(text):
        if kinds and s.kind not in kinds:
            continue
        out += [text[last:s.start], f"[{s.kind}]"]
        last = s.end
        counts[s.kind] += 1
    text = "".join(out) + text[last:]
    for name in known_names:
        for part in sorted({name, *name.split()}, key=len, reverse=True):
            if len(part) > 2:
                text, n = re.subn(rf"\b{re.escape(part)}\b", "[NAME]", text)
                counts["NAME"] += n
    return text, counts


# ---- chunking with inherited metadata ---------------------------------------------------------------
CHUNK_FIELDS = ("source", "title", "groups", "public", "updated_at", "created_at", "customer_id", "tenant")


def chunk_record(r: Record, max_chars: int = 600) -> list[dict[str, Any]]:
    """Chunks as vector-DB payloads. Ids are deterministic (doc id + index), so re-running the pipeline overwrites
    instead of duplicating; every chunk carries the permissions and provenance of its document."""
    chunks = chunk_text(r.text, r.id, max_chars=max_chars, overlap=0)
    h = content_hash(r.text)
    return [{"id": f"{r.id}#{i}", "doc_id": r.id, "chunk": i, "text": c.text, "content_hash": h,
             "lineage": list(r.lineage), "pipeline_version": r.meta.get("pipeline_version"),
             **{k: r.meta[k] for k in CHUNK_FIELDS if k in r.meta}} for i, c in enumerate(chunks)]


# ---- incremental sync ------------------------------------------------------------------------------------
@dataclass
class SyncPlan:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.__dict__.items()}


def plan_sync(current: dict[str, str], state: dict[str, str]) -> SyncPlan:
    """current: {doc id: content hash} as the source lists it now; state: what the index was built from.
    Deletions are the step most pipelines forget: a document removed from the source must leave the index."""
    plan = SyncPlan()
    for doc_id, h in sorted(current.items()):
        if doc_id not in state:
            plan.added.append(doc_id)
        elif state[doc_id] != h:
            plan.updated.append(doc_id)
        else:
            plan.unchanged.append(doc_id)
    plan.deleted = sorted(set(state) - set(current))
    return plan


def save_state(state: dict[str, str]) -> str:
    return json.dumps(state, sort_keys=True)

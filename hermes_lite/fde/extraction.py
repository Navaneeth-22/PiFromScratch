"""Document extraction you can put into production (lesson 51).

The most common enterprise AI workload isn't chat: it's turning documents
(claims, invoices, contracts, emails, forms) into fields a system of record
can use. Lesson 14 made the output parse. This lesson makes it trustworthy:

1. **Field-level evaluation.** "92% accurate" means nothing. Per field:
   precision (when we fill it, is it right?) and recall (when it's there, do
   we find it?), after normalising both sides (``$1,200.00`` == ``1200``).
   Customers care about specific fields: a wrong amount costs money, a wrong
   description costs nothing.
2. **Confidence you can act on.** Models' self-reported confidence is poorly
   calibrated. Better signals: agreement between several samples
   (self-consistency), and validation rules (dates in range, totals add up,
   the policy number exists in the database).
3. **Routing.** Above a confidence threshold, a document goes straight
   through (STP, straight-through processing); below it, to a human review
   queue. ``choose_threshold`` picks the threshold that maximises STP while
   keeping the auto-processed documents at the accuracy the customer requires,
   using a Wilson lower bound so a lucky small sample doesn't fool you.

The trade-off you present to the customer is a curve, not a number: "at
99% accuracy we automate 45% of claims; at 97%, 70%".
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel

from hermes_lite.fde.profiling import parse_date, parse_money
from hermes_lite.structured import generate_structured

T = TypeVar("T", bound=BaseModel)
EMPTY: tuple[Any, ...] = (None, "", [], {})


def normalize_value(value: Any) -> Any:
    """The comparison form of an extracted value: numbers rounded, dates ISO, text case/space-folded."""
    if value in EMPTY:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    s = " ".join(str(value).split())
    if not s:
        return None
    d = parse_date(s)
    if d is not None:
        return d.isoformat()
    m = parse_money(s)
    if m is not None:
        return round(m, 2)
    return re.sub(r"[^\w\s]", "", s).casefold().strip() or s.casefold()


def compare_field(gold: Any, pred: Any) -> str:
    """correct | wrong | missed (gold has it, pred doesn't) | spurious (pred invented it) | empty (neither has it)."""
    g, p = normalize_value(gold), normalize_value(pred)
    if g is None and p is None:
        return "empty"
    if g is None:
        return "spurious"
    if p is None:
        return "missed"
    return "correct" if g == p else "wrong"


@dataclass
class FieldScore:
    field: str
    correct: int = 0
    wrong: int = 0
    missed: int = 0
    spurious: int = 0
    empty: int = 0

    @property
    def precision(self) -> float:
        filled = self.correct + self.wrong + self.spurious
        return self.correct / filled if filled else 1.0

    @property
    def recall(self) -> float:
        present = self.correct + self.wrong + self.missed
        return self.correct / present if present else 1.0

    @property
    def accuracy(self) -> float:
        total = self.correct + self.wrong + self.missed + self.spurious + self.empty
        return (self.correct + self.empty) / total if total else 1.0


@dataclass
class ExtractionReport:
    fields: dict[str, FieldScore]
    documents: int
    exact_documents: int  # every field right
    errors: list[tuple[str, str, Any, Any]]  # (doc id, field, gold, pred) for error analysis

    @property
    def document_accuracy(self) -> float:
        return self.exact_documents / self.documents if self.documents else 0.0

    def render(self) -> str:
        out = [f"{self.documents} documents · {self.document_accuracy:.0%} fully correct",
               f"  {'field':<20} {'precision':>9} {'recall':>7} {'accuracy':>8}  wrong missed spurious"]
        for f in self.fields.values():
            out.append(f"  {f.field:<20} {f.precision:>9.0%} {f.recall:>7.0%} {f.accuracy:>8.0%}  {f.wrong:>5} {f.missed:>6} {f.spurious:>8}")
        if self.errors:
            out.append("errors (first 10):")
            out += [f"  {d}  {f}: expected {g!r}, got {p!r}" for d, f, g, p in self.errors[:10]]
        return "\n".join(out)


def score_extractions(golds: dict[str, dict], preds: dict[str, dict], fields: list[str] | None = None) -> ExtractionReport:
    """Compare predictions to gold labels, keyed by document id. A missing prediction counts as all-missed."""
    fields = fields or sorted({k for g in golds.values() for k in g})
    scores = {f: FieldScore(f) for f in fields}
    exact, errors = 0, []
    for doc_id, gold in golds.items():
        pred = preds.get(doc_id) or {}
        all_ok = True
        for f in fields:
            outcome = compare_field(gold.get(f), pred.get(f))
            setattr(scores[f], outcome, getattr(scores[f], outcome) + 1)
            if outcome not in ("correct", "empty"):
                all_ok = False
                errors.append((doc_id, f, gold.get(f), pred.get(f)))
        exact += all_ok
    return ExtractionReport(scores, len(golds), exact, errors)


# ---- confidence -----------------------------------------------------------------------------
def consensus(samples: list[dict], fields: list[str]) -> tuple[dict, dict[str, float]]:
    """Majority value per field across samples, and the share of samples that agreed with it."""
    result, agreement = {}, {}
    for f in fields:
        votes = Counter(normalize_value(s.get(f)) for s in samples)
        top, n = votes.most_common(1)[0] if votes else (None, 0)
        # Report the first raw value that normalises to the winner (keeps the original formatting).
        result[f] = next((s.get(f) for s in samples if normalize_value(s.get(f)) == top), None)
        agreement[f] = n / len(samples) if samples else 0.0
    return result, agreement


def extract_with_consensus(client, model: str, text: str, schema: type[T], instructions: str = "",
                           samples: int = 3, temperature: float = 0.7) -> tuple[dict, dict[str, float], float]:
    """Extract `samples` times and vote. Returns (fields, per-field agreement, document confidence = min agreement).

    With samples=1 confidence is always 1.0: there's nothing to compare. Cost scales with samples; a
    common pattern is 1 sample at temperature 0, and 3 more only when validation rules flag a problem.
    """
    messages = [{"role": "user", "content": (instructions + "\n\n" if instructions else "") + "Document:\n" + text}]
    outs = [generate_structured(client, model, messages, schema, temperature=temperature if samples > 1 else 0.0).model_dump()
            for _ in range(samples)]
    fields = list(schema.model_fields)
    values, agreement = consensus(outs, fields)
    return values, agreement, min(agreement.values()) if agreement else 0.0


# ---- routing ----------------------------------------------------------------------------------
def wilson_lower(successes: int, n: int, z: float = 1.96) -> float:
    """Lower end of the 95% Wilson interval: what accuracy you can claim from n checked documents."""
    if n == 0:
        return 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / denom


@dataclass(frozen=True)
class Threshold:
    threshold: float
    stp_rate: float  # share of documents processed with no human
    auto_accuracy: float  # accuracy among those
    auto_accuracy_lower: float  # Wilson lower bound of that accuracy
    n_auto: int


def stp_curve(confidences: list[float], correct: list[bool]) -> list[Threshold]:
    """For each distinct confidence used as a threshold: how much goes straight through, and how accurate it is."""
    pairs = sorted(zip(confidences, correct, strict=True), reverse=True)
    n, out, ok = len(pairs), [], 0
    for i, (c, good) in enumerate(pairs):
        ok += good
        if i + 1 < n and pairs[i + 1][0] == c:
            continue  # include every document tied at this confidence
        k = i + 1
        out.append(Threshold(c, k / n, ok / k, wilson_lower(ok, k), k))
    return out


def choose_threshold(confidences: list[float], correct: list[bool], target_accuracy: float, conservative: bool = True) -> Threshold | None:
    """The lowest threshold (most automation) whose auto-processed documents meet `target_accuracy`.

    conservative=True requires the Wilson lower bound to meet the target, not the point estimate.
    With 20 checked documents, 20/20 correct only supports ~84% accuracy at 95% confidence:
    you need a few hundred labelled documents to promise 99%. Returns None if no threshold works.
    """
    ok = [t for t in stp_curve(confidences, correct)
          if (t.auto_accuracy_lower if conservative else t.auto_accuracy) >= target_accuracy]
    return max(ok, key=lambda t: t.stp_rate) if ok else None

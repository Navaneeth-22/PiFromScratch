"""Data quality (lesson 62): heuristic filters with reasons, and data contracts between pipeline stages.

Quality filters decide what reaches your index or your training set. The rules below are the kind used by the
Gopher, C4 and FineWeb pipelines, simplified: cheap, explainable, and tuned by looking at what they drop. Each
rule returns a reason, so the pipeline report says *why* 40 records were dropped, and a person can audit a sample
of each reason. A rule nobody has audited is a rule that may be quietly deleting your best data.

Contracts check the *shape* of data where one system hands it to another: required fields, types, allowed values,
freshness. A contract violation stops the pipeline (or quarantines the batch) before bad data spreads, in the same
way a type checker stops bad code.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

_WORD = re.compile(r"[A-Za-z]+")
STOPWORDS = {"the", "a", "an", "and", "or", "to", "of", "in", "is", "it", "for", "on", "with", "you", "your",
             "be", "are", "this", "that", "if", "not", "can", "we", "i", "my", "was", "at", "by", "from", "as"}


def signals(text: str) -> dict[str, float]:
    words = text.split()
    alpha = _WORD.findall(text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    n = max(len(words), 1)
    return {
        "words": float(len(words)),
        "alpha_word_ratio": len(alpha) / n,
        "stopword_ratio": sum(w.lower() in STOPWORDS for w in alpha) / max(len(alpha), 1),
        "mean_word_len": sum(map(len, alpha)) / max(len(alpha), 1),
        "symbol_ratio": sum(not (c.isalnum() or c.isspace()) for c in text) / max(len(text), 1),
        "dup_line_ratio": 1 - len(set(lines)) / max(len(lines), 1),
        "top_word_ratio": (Counter(w.lower() for w in alpha).most_common(1)[0][1] / max(len(alpha), 1)) if alpha else 1.0,
    }


DEFAULT_RULES: list[tuple[str, Callable[[dict[str, float]], bool]]] = [
    ("too_short", lambda s: s["words"] < 12),
    ("not_prose", lambda s: s["alpha_word_ratio"] < 0.6),
    ("no_stopwords", lambda s: s["stopword_ratio"] < 0.06),
    ("symbol_heavy", lambda s: s["symbol_ratio"] > 0.15),
    ("repetitive_lines", lambda s: s["dup_line_ratio"] > 0.3),
    ("one_word_dominates", lambda s: s["top_word_ratio"] > 0.25 and s["words"] > 20),
]


def check(text: str, rules: list[tuple[str, Callable[[dict[str, float]], bool]]] = DEFAULT_RULES) -> str | None:
    """The first failing rule's name, or None if the text passes."""
    s = signals(text)
    return next((name for name, fails in rules if fails(s)), None)


# ---- data contracts ------------------------------------------------------------------------------------
@dataclass
class FieldRule:
    type: type | tuple[type, ...]
    required: bool = True
    allowed: set[Any] | None = None
    check: Callable[[Any], bool] | None = None


@dataclass
class Contract:
    name: str
    fields: dict[str, FieldRule]
    max_violation_rate: float = 0.0  # above this, the whole batch is rejected
    violations: list[tuple[int, str]] = field(default_factory=list)

    def validate(self, rows: Iterable[Mapping[str, Any]]) -> tuple[bool, list[tuple[int, str]]]:
        out: list[tuple[int, str]] = []
        n = 0
        for i, row in enumerate(rows):
            n += 1
            for fname, rule in self.fields.items():
                if fname not in row or row[fname] is None:
                    if rule.required:
                        out.append((i, f"{fname}: missing"))
                    continue
                v = row[fname]
                if not isinstance(v, rule.type):
                    out.append((i, f"{fname}: expected {rule.type}, got {type(v).__name__}"))
                elif rule.allowed is not None and v not in rule.allowed:
                    out.append((i, f"{fname}: {v!r} not allowed"))
                elif rule.check is not None and not rule.check(v):
                    out.append((i, f"{fname}: failed check"))
        bad_rows = len({i for i, _ in out})
        self.violations = out
        return bad_rows <= self.max_violation_rate * max(n, 1), out

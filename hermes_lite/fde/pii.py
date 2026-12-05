"""Personal data: find it, keep it away from the model, put it back (lesson 49).

Enterprise customers ask one question before any other: "where does our
customers' data go?" Often the honest best answer is "the model never sees
it". Pseudonymisation makes that possible for many workflows:

    "Jane Roe (jane@roe.com, 555-201-7788) says her card 4111 1111 1111 1111 was charged twice"
      -> "<PERSON_1> (<EMAIL_1>, <PHONE_1>) says her card <CARD_1> was charged twice"

The model can still reason ("the same customer emailed twice", "the card
was charged twice") because the same value always maps to the same token.
After the call, `restore` swaps tokens back for the user who is allowed to
see them. The mapping never leaves your boundary.

What regexes can and can't do:
  * Structured identifiers (emails, phones, cards, SSNs, IBANs, IPs) are
    reliable with validation: Luhn for cards, mod-97 for IBANs, range rules
    for SSNs. Validation is what keeps "order 4111111111111112" from being
    flagged as a card.
  * **Names and addresses are not.** Use the customer's own data: names from
    their CRM passed as `known_terms` catch most of them in practice, and a
    NER model (spaCy, Presidio) catches more. Measure recall on a labelled
    sample from the customer: a missed name is a data leak, so recall
    matters far more than precision here.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class PIIMatch:
    kind: str
    start: int
    end: int
    value: str


def luhn_ok(digits: str) -> bool:
    total, double = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if double:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        double = not double
    return total % 10 == 0


def iban_ok(value: str) -> bool:
    s = value.replace(" ", "").upper()
    if not 15 <= len(s) <= 34:
        return False
    rearranged = s[4:] + s[:4]
    try:
        return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1
    except ValueError:
        return False


def _ssn_ok(value: str) -> bool:
    area, group, serial = value.split("-")
    return area not in ("000", "666") and not area.startswith("9") and group != "00" and serial != "0000"


def _ipv4_ok(value: str) -> bool:
    return all(0 <= int(p) <= 255 for p in value.split("."))


Detector = tuple[str, re.Pattern, Callable[[str], bool] | None]

DETECTORS: list[Detector] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), None),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b"), iban_ok),
    ("CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b"), lambda v: luhn_ok(re.sub(r"\D", "", v))),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), _ssn_ok),
    ("PHONE", re.compile(r"(?<![\w+])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}\b"), None),
    ("IP", re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), _ipv4_ok),
    ("DOB", re.compile(r"(?i)\b(?:dob|date of birth|born)[:\s]+(\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}-\d{2}-\d{2})"), None),
]


def find_pii(text: str, known_terms: dict[str, str] | None = None) -> list[PIIMatch]:
    """All PII matches, non-overlapping, in order. `known_terms` maps exact strings to a kind,
    e.g. {"Jane Roe": "PERSON"} from the customer's CRM. Earlier and longer matches win."""
    found: list[PIIMatch] = []
    for kind, pattern, check in DETECTORS:
        for m in pattern.finditer(text):
            group = 1 if pattern.groups else 0  # DOB: redact the date, keep the label
            value = m.group(group)
            if check is None or check(value):
                found.append(PIIMatch(kind, m.start(group), m.end(group), value))
    for term, kind in (known_terms or {}).items():
        if term:
            for m in re.finditer(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, flags=re.IGNORECASE):
                found.append(PIIMatch(kind, m.start(), m.end(), m.group(0)))
    found.sort(key=lambda p: (p.start, -(p.end - p.start)))
    out: list[PIIMatch] = []
    for p in found:
        if not out or p.start >= out[-1].end:
            out.append(p)
    return out


@dataclass
class Pseudonymizer:
    """Consistent, reversible tokens for PII within one scope (a session, a document batch).

    The same value always gets the same token, so the model can still tell entities apart. Keep
    one instance per scope: sharing across customers would leak which values co-occur.
    """

    known_terms: dict[str, str] = field(default_factory=dict)
    kinds: set[str] | None = None  # only these kinds (None = all)
    _forward: dict[tuple[str, str], str] = field(default_factory=dict)
    _reverse: dict[str, str] = field(default_factory=dict)
    _counts: Counter = field(default_factory=Counter)

    def _token(self, kind: str, value: str) -> str:
        key = (kind, value.casefold() if kind in ("EMAIL", "PERSON") else re.sub(r"\W", "", value))
        if key not in self._forward:
            self._counts[kind] += 1
            token = f"<{kind}_{self._counts[kind]}>"
            self._forward[key] = token
            self._reverse[token] = value
        return self._forward[key]

    def redact(self, text: str) -> str:
        parts, last = [], 0
        for m in find_pii(text, self.known_terms):
            if self.kinds is not None and m.kind not in self.kinds:
                continue
            parts += [text[last:m.start], self._token(m.kind, m.value)]
            last = m.end
        parts.append(text[last:])
        return "".join(parts)

    def restore(self, text: str) -> str:
        return re.sub(r"<[A-Z]+_\d+>", lambda m: self._reverse.get(m.group(0), m.group(0)), text)

    @property
    def mapping(self) -> dict[str, str]:
        """token -> original. This is sensitive data: store it like the originals, or not at all."""
        return dict(self._reverse)


def pii_report(texts: list[str], known_terms: dict[str, str] | None = None) -> Counter:
    """How much personal data of each kind is in a sample: put this in the data review with the customer."""
    return Counter(m.kind for t in texts for m in find_pii(t, known_terms))


def redacting_chat(client, model: str, messages: list[dict], pseudonymizer: Pseudonymizer, **kwargs) -> str:
    """One chat call where the provider sees only tokens; the answer comes back with real values.

    Redacts every user/system/tool message's text, calls the model, restores the reply. Use the
    same pseudonymizer for a whole conversation so tokens stay consistent across turns.
    """
    safe = [{**m, "content": pseudonymizer.redact(m["content"])} if isinstance(m.get("content"), str) else m for m in messages]
    response = client.chat.completions.create(model=model, messages=safe, **kwargs)
    return pseudonymizer.restore(response.choices[0].message.content or "")

"""Profile and clean messy customer data (lesson 48).

The first file a customer sends you is an export from a system nobody fully
understands: mixed date formats, "N/A" and "-" for missing, the same category
spelled four ways, amounts as text, duplicate rows from a re-run job, a
cp1252 encoding. Models are forgiving about mess; your joins, metrics and
evals are not.

So before building anything: **profile the data and show the customer what
you found.** A profile answers, per column: what type is it really, how much
is missing, what are the formats, which values don't fit, and is there
personal data in it. Half the "AI accuracy problems" in a pilot turn out to
be data problems you could have seen on day two.

    profile = profile_csv(Path("claims.csv"))
    print(profile.render())

Normalisers (`parse_date`, `parse_money`, `normalize_phone`, `canonical`) turn
the common messes into one representation, and `find_duplicates` groups rows
that are the same record under normalisation.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

NULL_TOKENS = {"", "na", "n/a", "null", "none", "nil", "-", "--", "?", "unknown", "nan", "#n/a"}

_DATE_FORMATS = [
    ("%Y-%m-%d", "iso"), ("%Y/%m/%d", "iso"), ("%Y-%m-%dT%H:%M:%S", "iso"), ("%Y-%m-%d %H:%M:%S", "iso"),
    ("%d %b %Y", "text"), ("%d %B %Y", "text"), ("%b %d, %Y", "text"), ("%B %d, %Y", "text"), ("%b %d %Y", "text"),
]
_SLASHED = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{2}|\d{4})$")
_MONEY = re.compile(r"^\(?-?\s*(?:(?:USD|EUR|GBP|CAD|AUD)\s*)?[$€£]?\s*-?[\d,]*\.?\d+\s*(?:USD|EUR|GBP|CAD|AUD|[$€£])?\)?$")
_EMAIL = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
_PHONE_CHARS = re.compile(r"^[+()\d\s.-]{7,}$")


def is_null(value: str | None) -> bool:
    return value is None or value.strip().lower() in NULL_TOKENS


def canonical(value: str) -> str:
    """The comparison form of a category: trimmed, case-folded, single spaces."""
    return " ".join(value.split()).casefold()


def parse_date(value: str, dayfirst: bool | None = None) -> date | None:
    """Parse the date formats exports actually contain. Returns None if it isn't a date.

    Slashed dates are ambiguous: 03/04/2026 is 3 April in Europe and 4 March in the US. If one
    part is > 12 the order is clear; otherwise `dayfirst` decides, and if that's None the date
    is treated as month-first (US). `date_format_report` tells you which convention a column uses.
    """
    s = value.strip()
    if not s:
        return None
    m = _SLASHED.match(s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        y += 2000 if y < 100 and len(m.group(3)) == 2 else 0
        if a > 12 and b <= 12:
            day, month = a, b
        elif b > 12 and a <= 12:
            month, day = a, b
        else:
            day, month = (a, b) if dayfirst else (b, a)
        try:
            return date(y, month, day)
        except ValueError:
            return None
    for fmt, _ in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def slashed_order(value: str) -> str | None:
    """'dmy' or 'mdy' if a slashed date proves its order (a part > 12), 'ambiguous' if not, None if not slashed."""
    m = _SLASHED.match(value.strip())
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    if a > 12 >= b:
        return "dmy"
    if b > 12 >= a:
        return "mdy"
    return "ambiguous"


def parse_money(value: str) -> float | None:
    """'$1,234.50', 'USD 1200', '1 200,00 €' (no), '(500.00)' -> -500.0. None if it isn't an amount.

    Decimal commas (European '1.234,50') are deliberately NOT guessed: ask the customer which
    locale the export uses rather than silently mis-reading thousands as decimals.
    """
    s = value.strip()
    if not s or not _MONEY.match(s):
        return None
    negative = s.startswith("(") and s.endswith(")") or "-" in s
    digits = re.sub(r"[^\d.]", "", s)
    if digits.count(".") > 1 or not digits.strip("."):
        return None
    amount = float(digits)
    return -amount if negative else amount


def normalize_phone(value: str, default_country: str = "1") -> str | None:
    """A phone number as +<country><number> digits, or None if it doesn't look like one."""
    s = value.strip()
    if not _PHONE_CHARS.match(s):
        return None
    digits = re.sub(r"\D", "", s)
    if s.startswith("+"):
        return "+" + digits if 8 <= len(digits) <= 15 else None
    if s.startswith("00"):
        return "+" + digits[2:] if 8 <= len(digits) - 2 <= 15 else None
    if default_country == "1" and len(digits) == 11 and digits.startswith("1"):
        return "+" + digits
    if default_country == "1" and len(digits) == 10:
        return "+1" + digits
    return None


def infer_kind(value: str) -> str:
    """The most specific kind a single non-null value fits."""
    s = value.strip()
    if re.fullmatch(r"-?\d+", s):
        return "int"
    if re.fullmatch(r"-?\d*\.\d+", s):
        return "float"
    if s.casefold() in {"true", "false", "yes", "no", "y", "n"}:
        return "bool"
    if _EMAIL.match(s):
        return "email"
    if parse_date(s) is not None:
        return "date"
    if parse_money(s) is not None:
        return "money"
    if normalize_phone(s) is not None:
        return "phone"
    return "text"


# int and float values are also valid money; ints are also valid floats.
_COMPATIBLE = {"float": {"int"}, "money": {"int", "float"}, "phone": {"int"}}  # 5552017788 is a phone in a phone column


def shape(value: str, collapse_digits: bool = False) -> str:
    """The format of a value with the content removed: '(555) 201-7788' -> '(999) 999-9999'.
    collapse_digits treats any run of digits as one ('$1,234.50' and '$98.10' are both '$9,9.9' / '$9.9')."""
    s = re.sub(r"\d", "9", value.strip())
    if collapse_digits:
        s = re.sub(r"9+", "9", s)
    return re.sub(r"[A-Za-z]", "a", s)


@dataclass
class ColumnProfile:
    name: str
    count: int
    nulls: int
    distinct: int
    kind: str  # the dominant kind
    kind_share: float  # share of non-null values that fit it
    top: list[tuple[str, int]]
    misfits: list[str]  # examples that don't fit the dominant kind
    variants: dict[str, list[str]] = field(default_factory=dict)  # canonical -> spellings seen (categories)
    date_order: str | None = None  # dmy | mdy | ambiguous | mixed (slashed dates only)
    null_spellings: list[str] = field(default_factory=list)
    formats: list[tuple[str, int]] = field(default_factory=list)  # value shapes, for dates, phones and money

    @property
    def null_rate(self) -> float:
        return self.nulls / self.count if self.count else 0.0

    def issues(self) -> list[str]:
        out = []
        if self.null_rate > 0.2:
            out.append(f"{self.null_rate:.0%} missing")
        if len(self.null_spellings) > 1:
            out.append("missing written as " + ", ".join(repr(s) for s in self.null_spellings))
        if self.misfits:
            out.append(f"{1 - self.kind_share:.0%} don't parse as {self.kind}: " + ", ".join(repr(m) for m in self.misfits[:3]))
        if self.variants:
            ex = next(iter(self.variants.values()))
            out.append(f"{len(self.variants)} categor{'y' if len(self.variants) == 1 else 'ies'} spelled several ways, e.g. "
                       + " / ".join(repr(v) for v in ex[:4]))
        if len(self.formats) > 1:
            out.append(f"{len(self.formats)} formats, e.g. " + ", ".join(repr(f) for f, _ in self.formats[:3]))
        if self.date_order in ("mixed", "ambiguous"):
            out.append(f"slashed dates are {self.date_order} (day-first vs month-first): confirm with the customer")
        if self.kind in ("email", "phone"):
            out.append("personal data (PII): see lesson 49")
        return out


@dataclass
class TableProfile:
    rows: int
    columns: list[ColumnProfile]
    duplicate_rows: int
    encoding: str
    delimiter: str

    def render(self) -> str:
        out = [f"{self.rows:,} rows · {len(self.columns)} columns · encoding {self.encoding} · delimiter {self.delimiter!r}"
               + (f" · {self.duplicate_rows} exact duplicate rows" if self.duplicate_rows else "")]
        width = max((len(c.name) for c in self.columns), default=6)
        for c in self.columns:
            out.append(f"  {c.name:<{width}}  {c.kind:<6} {c.kind_share:>4.0%} fit  {c.null_rate:>4.0%} null  {c.distinct:>5} distinct")
            for issue in c.issues():
                out.append(f"  {'':<{width}}  ! {issue}")
        return "\n".join(out)


def profile_column(name: str, values: list[str]) -> ColumnProfile:
    nulls = [v for v in values if is_null(v)]
    present = [v.strip() for v in values if not is_null(v)]
    kinds = Counter(infer_kind(v) for v in present)
    kind, share = "text", 1.0
    if present:
        # Pick the kind that the most values are compatible with.
        best = max(kinds, key=lambda k: (kinds[k] + sum(kinds[c] for c in _COMPATIBLE.get(k, ())), k != "text"))
        fits = kinds[best] + sum(kinds[c] for c in _COMPATIBLE.get(best, ()))
        kind, share = best, fits / len(present)
    ok = {kind, *_COMPATIBLE.get(kind, ())}
    misfits = list(dict.fromkeys(v for v in present if infer_kind(v) not in ok))[:5]

    variants: dict[str, list[str]] = {}
    distinct = set(present)
    if kind == "text" and present and len(distinct) <= max(20, len(present) // 5):  # looks categorical
        groups: dict[str, set[str]] = {}
        for v in values:  # raw values: a trailing space is exactly the kind of variant that breaks a GROUP BY
            if not is_null(v):
                groups.setdefault(canonical(v), set()).add(v)
        variants = {k: sorted(v) for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1])) if len(v) > 1}

    date_order = None
    if kind == "date":
        orders = {o for o in (slashed_order(v) for v in present) if o}
        decided = orders - {"ambiguous"}
        date_order = "mixed" if len(decided) > 1 else (decided.pop() if decided else ("ambiguous" if orders else None))

    formats = Counter(shape(v, collapse_digits=kind == "money") for v in present).most_common() if kind in ("date", "phone", "money") else []
    return ColumnProfile(
        name=name, count=len(values), nulls=len(nulls), distinct=len(distinct), kind=kind, kind_share=share,
        top=Counter(present).most_common(5), misfits=misfits, variants=variants, date_order=date_order,
        null_spellings=sorted({v.strip() for v in nulls}, key=str.lower), formats=formats,
    )


def profile_rows(header: list[str], rows: list[list[str]], encoding: str = "utf-8", delimiter: str = ",") -> TableProfile:
    cols = [profile_column(h, [r[i] if i < len(r) else "" for r in rows]) for i, h in enumerate(header)]
    dupes = len(rows) - len({tuple(r) for r in rows})
    return TableProfile(rows=len(rows), columns=cols, duplicate_rows=dupes, encoding=encoding, delimiter=delimiter)


def read_text_any(path: Path) -> tuple[str, str]:
    """Read a file in the first encoding that works. Exports from Windows tools are often cp1252."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise ValueError("undecodable")  # latin-1 decodes anything, so this is unreachable


def read_csv(path: Path) -> tuple[list[str], list[list[str]], str, str]:
    text, enc = read_text_any(path)
    try:
        delimiter = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|").delimiter
    except csv.Error:
        delimiter = ","
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return [], [], enc, delimiter
    return [h.strip() for h in rows[0]], rows[1:], enc, delimiter


def profile_csv(path: Path) -> TableProfile:
    header, rows, enc, delim = read_csv(path)
    return profile_rows(header, rows, enc, delim)


def find_duplicates(records: list[dict], key_fields: list[str]) -> list[list[int]]:
    """Groups of record indexes that are the same under normalisation of `key_fields`.

    Exact-duplicate checks miss 'ACME Corp ' vs 'acme corp' and '$1,200' vs '1200.00'. Normalise
    each key field (money, date, phone, then canonical text) and group.
    """

    def norm(v: str | None) -> str:
        if v is None or is_null(v):
            return ""
        for fn in (parse_money, parse_date, normalize_phone):
            parsed = fn(v)
            if parsed is not None:
                return str(parsed)
        return canonical(v)

    groups: dict[tuple, list[int]] = {}
    for i, rec in enumerate(records):
        groups.setdefault(tuple(norm(rec.get(f)) for f in key_fields), []).append(i)
    return [g for g in groups.values() if len(g) > 1]

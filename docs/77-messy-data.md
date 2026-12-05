# Lesson 77: Messy customer data

**Code:** [`fde/profiling.py`](../hermes_lite/fde/profiling.py), `hermes-lite fde profile` · **Tests:** `tests/test_fde.py`

The first data a customer sends is never what the demo used. It's an export from a system older
than some of their staff, produced by a tool nobody owns, with every classic problem at once. Models
are forgiving about mess; your joins, metrics, evals and integrations are not. This lesson is the
habit that saves weeks: **profile before you build, and show the customer what you found.**

Part 11 built the data side at scale: ingestion with lineage (lesson 61), deduplication and quality
filters (lesson 62). This lesson is the step before any pipeline: the first hour with one customer's
export, when you don't yet know what's in it and need to write it down for them.

## What you'll find

<!-- figures: illustrative -->
> **Illustrative.** Typical examples of each problem; the Harbor export below has most of them.

| problem | example | what breaks |
|---|---|---|
| encoding | `Muñoz` arrives as `MuÃ±oz`; a cp1252 file read as UTF-8 crashes | parsing, names, matching |
| many spellings of "missing" | `""`, `N/A`, `-`, `TBD`, `null`, `unknown` | null counts, averages |
| category variants | `Auto`, `auto `, `AUTO`, `Motor` | GROUP BY, filters, metrics |
| date formats | `2026-11-03`, `11/03/2026`, `03/11/2026`, `3 Nov 2026` | everything time-based |
| ambiguous dates | is `03/04/2026` 3 April or 4 March? | silently wrong by months |
| numbers as text | `$1,234.50`, `USD 1,200`, `(500.00)`, `1.234,50` | sums, comparisons |
| duplicates | a nightly job re-run appends rows twice; a record re-keyed by hand | counts, totals |
| phone formats | `(555) 201-7788`, `555.201.7788`, `+1 5552017788` | matching to CRM |
| PII where you didn't expect it | SSNs in a "notes" column | compliance (lesson 78) |
<!-- /figures -->

## Profile it

```bash
hermes-lite fde case ~/harbor            # the practice engagement, if you haven't made it
hermes-lite fde profile ~/harbor/claims_export.csv --dupes "Claim ID,Claimant,Amount"
```
<!-- result: lesson77 | synthetic -->
> **Synthetic data.** Harbor Mutual is a fictional engagement generated from a fixed seed (`hermes-lite fde case`), so your numbers match these; a real customer's data is messier in ways no generator anticipates.

```
94 rows · 10 columns · encoding cp1252 · delimiter ',' · 3 exact duplicate rows
  Claim ID   text   100% fit    0% null     90 distinct
  Policy #   text   100% fit    0% null     63 distinct
  Claimant   text   100% fit    0% null     53 distinct
  Email      email  100% fit    6% null     51 distinct
             ! missing written as '', 'n/a'
             ! personal data (PII): see lesson 78
  Phone      phone  100% fit    0% null     90 distinct
             ! 4 formats, e.g. '999-999-9999', '(999) 999-9999', '9999999999'
             ! personal data (PII): see lesson 78
  Loss Date  date   100% fit    0% null     90 distinct
             ! 4 formats, e.g. '99/99/9999', '99 aaa 9999', '9999-99-99'
  Type       text   100% fit    0% null     15 distinct
             ! 6 categories spelled several ways, e.g. 'AUTO' / 'Auto' / 'Auto ' / 'auto'
  Amount     money   99% fit    3% null     88 distinct
             ! missing written as '', '-', 'N/A'
             ! 1% don't parse as money: 'TBD'
             ! 7 formats, e.g. '9.9', '9', 'aaa 9,9'
  Status     text   100% fit    0% null      9 distinct
             ! 2 categories spelled several ways, e.g. 'Closed' / 'closed'
  Adjuster   int    100% fit    0% null      5 distinct

4 near-duplicate group(s) on Claim ID,Claimant,Amount (data rows, 1-based): 5,91; 18,92; 23,94; 41,93
```
<!-- /result -->

Read it like a data findings memo:

- **Encoding cp1252.** A Windows tool made it. Reading it as UTF-8 would crash or mangle accented
  names (`read_text_any` tries UTF-8, then cp1252, then latin-1).
- **90 claim IDs in 94 rows**: 3 exact duplicates (a job re-run) and 1 near-duplicate: the same
  claim re-keyed by hand with the name in capitals and the amount without `$`. `find_duplicates`
  normalises each key field (money, date, phone, then case and spacing) before grouping. An exact
  comparison misses the fourth.
- **15 distinct "types" for 5 real ones.** `canonical()` (trim, case-fold, collapse spaces) merges
  `Auto`/`auto `/`AUTO`, but not `Motor`: synonyms need a mapping table *the customer approves*.
- **Dates in 4 formats.** `parse_date` handles them all, but slashed dates need a convention.
  `slashed_order` checks each value: a part > 12 proves the order (`13/11/2026` must be day-first).
  If a column proves both orders, the profile says `mixed`, and you must ask how the export was made.
- **`TBD` in an amount column.** Not a number, not quite missing. Ask what it means: "estimate
  pending" is information you may want to keep.

## How the profiler works

`profile_column` infers a kind for each non-null value (`int`, `float`, `bool`, `email`, `date`,
`money`, `phone`, `text`), picks the kind most values are compatible with (ints are valid money;
10-digit ints in a phone column are phones), and reports the values that don't fit. It also
records each value's **shape** (digits → 9, letters → a): `(555) 201-7788` → `(999) 999-9999`.
Counting shapes is the quickest way to see format diversity without reading 10,000 rows.

None of this needs a model, and that's the point: profiling is deterministic, cheap, and repeatable
on every new export. Use a model afterwards for the genuinely fuzzy parts (mapping `Motor` → `auto`,
reading free-text notes), with the profile telling you where those parts are.

## Normalise once, at the boundary

Clean data **where it enters your system**, into one canonical form, and keep the raw value:

```python
record = {
    "loss_date": parse_date(raw["Loss Date"]).isoformat(),   # 2026-11-03
    "amount": parse_money(raw["Amount"]),                    # 1234.5, or None
    "phone": normalize_phone(raw["Phone"]),                  # +15552017788
    "type": TYPE_MAP[canonical(raw["Type"])],                # approved mapping, KeyError on new values
    "_raw": raw,                                             # for audits and debugging
}
```

- A `KeyError` on an unmapped category is a feature: a new value appearing in production should
  stop and alert, not silently become "other".
- `parse_money` refuses to guess decimal commas (`2.500,75`). Ask the customer's locale; guessing
  wrong turns €2,500 into €2.50.
- Keep the raw value so any disagreement ("your system says $1,200, ours says $12,000") can be traced.

## Show the customer

The output of profiling is a **data findings memo**, sent in week one:

```markdown
## Claims export: findings (Nov 3)
1. 4 of 94 rows are duplicates (3 from a re-run on Oct 28, 1 re-keyed by hand). We'll dedupe on Claim ID.
2. "Type" has 15 spellings of 5 types. Proposed mapping attached: please confirm "Motor" = auto.
3. Dates come in 4 formats. All are month-first. Can you confirm the export tool's locale?
4. Amount: "TBD" appears for pending estimates. We'll treat it as "no estimate yet". OK?
5. Email and phone columns contain personal data; see our data handling plan.
```

This memo does three things: it gets decisions made by the people who own the data, it shows
competence early, and it explains in advance why accuracy on dirty fields might be lower.

## Interview questions

1. You receive a 2 GB CSV from a customer. What do you do before writing any pipeline code?
2. How do you tell whether `03/04/2026` is day-first or month-first in a column?
3. Why keep the raw value next to the normalised one?
4. A new category value appears in production. Should the pipeline map it to "other"? Why or why not?
5. Exact duplicate detection found 0 duplicates, but the customer says there are many. What's happening?

## Exercises

1. Add `--json` output to `hermes-lite fde profile` so the profile can be diffed between exports.
   What changed between this week's export and last week's is often the most useful signal.
2. Add a `TYPE_MAP` for Harbor's claim types and a `clean_export()` function that returns
   normalised records plus a list of rows it couldn't clean, with the reason.
3. Extend `profile_column` to flag columns where >95% of values are unique and the name contains
   "id" but some values repeat: a broken primary key.
4. Write the data findings memo for `claims_export.csv`.

Next: [Lesson 78: Personal data and data governance](78-pii-governance.md)

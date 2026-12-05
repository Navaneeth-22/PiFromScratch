# Capstone 11: A permission-aware company knowledge pipeline

> **After Part 11** · **Time:** 2-3 weeks part-time · **Builds on lessons** 68-71 (ingestion, dedup and quality,
> vector databases, datasets), plus 17-19, 40 and 49 · **Rules:** [capstones README](README.md)

## Why this project

Every company building an internal assistant hits the same wall: the demo on 50 clean PDFs works, and the real
corpus of wikis, tickets and repositories doesn't. Pages are duplicated, permissions are ignored, deleted documents
keep answering, someone's phone number turns up in an answer, and nobody can say whether a change made retrieval
better. The engineers who can fix this are the ones teams hire for "AI platform" and "applied AI" roles.

You'll build the data side of a company knowledge assistant on **real, public, multi-source data that changes over
time**, prove that it stays correct as the sources change, and measure retrieval on an eval set you built and
verified yourself.

## What you're building

Pick an open-source project with a large, active footprint. Kubernetes, PostgreSQL, Rust, Django, or Home Assistant all
work. Treat it as "the company":

- **Docs**: its documentation repository (Markdown or reStructuredText), with **git history**.
- **Tickets**: its GitHub issues and pull-request discussions, through the REST API (cache responses to disk).
- **A third source** of your choice: the forum or Discourse, mailing-list archives, a release-notes feed, or a wiki.

Then simulate a company's permissions. Assign groups by rule (for example, issues labelled `security` or
`area/release` are visible only to `maintainers`, docs are public, and discussions in some categories are
`contributors`-only), and define three or four user personas.

```bash
kb sync --source docs --until 2025-06-01      # replay history: index the docs as they were on that date
kb sync --source docs --until 2025-12-01      # then sync forward: adds, edits, renames and deletions
kb search "how do I drain a node safely" --as contributor
kb erase --author someuser                     # erasure request: every chunk derived from them, gone
kb report                                      # last run: kept, dropped by reason, PII by kind, dedup clusters, cost
```

## Rules for this capstone

- **Allowed:** HTTP clients, HTML, Markdown and PDF parsers (BeautifulSoup, markdown-it, PyMuPDF), a vector database
  (pgvector, Qdrant, or the like) or numpy, an embedding model (API or local), Presidio or spaCy for NER,
  `datasketch` *after* you've written your own MinHash (compare them), an orchestrator (Dagster, Prefect or plain
  cron), pytest.
- **Not allowed:** end-to-end RAG ingestion frameworks that do the pipeline for you (LlamaIndex or LangChain
  ingestion pipelines, Unstructured's hosted platform, managed "knowledge base" products). Parsers and connectors are
  fine. The pipeline, sync logic, dedup and permission handling are yours.

## Milestones

### M1: Raw store and pipeline
Connectors write immutable, dated raw snapshots. Pure, named, versioned stages (parse, normalise, boilerplate,
PII, quality, chunk), lineage on every record, drop reasons, and a dead-letter list.

**Done when**
- [ ] Re-running the pipeline on the same raw data produces byte-identical chunks and ids.
- [ ] Changing one stage's version and re-running reprocesses only that stage's outputs, and lineage shows which
      chunks changed.
- [ ] One malformed record lands in dead letters without stopping the batch, with a test.

### M2: Incremental sync with deletions
Content-hash change detection per source, deletions propagated by `doc_id`, renames handled, and permission
changes re-synced without re-embedding.

**Done when**
- [ ] **Replay test:** sync the docs at 12 points over six months of git history. After each step, the index equals a
      from-scratch build at that date (same chunk ids and hashes), with **zero** chunks from deleted or old versions.
- [ ] A changed permission (an issue gains the `security` label) removes its chunks from contributors' results within
      one sync, without re-embedding (count the embedding calls).

### M3: PII, dedup and quality
A PII policy per source, with regexes, known names from structured fields (issue authors), and an NER model. Exact and
MinHash near-duplicate detection with a canonical copy per cluster. Quality rules with reasons.

**Done when**
- [ ] You label PII in 100 random issue comments yourself, and report precision and recall for each layer (regex,
      known names, NER) and combined.
- [ ] You report duplicate clusters found, show five examples at the threshold boundary, and justify your threshold.
- [ ] You've read and reported a 20-record sample of each quality drop reason, with the false-drop rate.

### M4: Permission-aware retrieval in a vector database
Payload indexes, filtered search with a selectivity-aware strategy, personas enforced server-side, an alias in front
of the collection, and erasure by author.

**Done when**
- [ ] A CI test runs 100 queries as each persona and asserts that no result is outside the persona's permissions.
- [ ] `kb erase --author X` leaves zero chunks derived from X, verified by a scan, and the run is logged.

### M5: The eval set
Synthetic questions per chunk, generated by a different model family from the one you'd answer with, filtered
(generic, leaked, duplicate, round-trip), with question types, including unanswerable ones. Review 100 by hand and
keep a reviewed gold set of at least 200, versioned with a dataset card.

**Done when**
- [ ] The dataset card reports the generation and filter counts, your review's rejection rate by reason, type
      balance, and a contamination check against the chunks used for few-shot examples, if any.

## The measurement

**Experiment 1: what each stage buys.** Hit@5 and MRR on your gold set, adding one stage at a time:

| Pipeline | Hit@5 (95% CI) | MRR | Chunks indexed | Embedding cost |
|---|---|---|---|---|
| Raw text, fixed-size chunks | | | | |
| + parsing and boilerplate removal | | | | |
| + structure-aware chunking with headings | | | | |
| + dedup (canonical copies) | | | | |
| + hybrid search and reranking (lessons 18-19) | | | | |

**Experiment 2: filtered recall.** For each persona's permission filter and for a date-range filter, report recall@10
against exact filtered search for post-filtering, pre-filtering and your auto strategy, with the selectivity of each
filter.

**Experiment 3: sync correctness and cost.** From the replay test: per sync step, documents added, updated, deleted
and unchanged, chunks re-embedded against a full rebuild, wall time, and stale chunks found (target: 0).

## Stretch goals (one is needed for Portfolio-ready)
- **Streaming sync**: GitHub webhooks (or polling the events API) into a queue, with issues searchable within 60 seconds
  of creation, measured.
- **Embedding migration**: move to a second embedding model behind an alias with dual-writes during the backfill, and
  show the eval gate deciding.
- **Model-based quality classifier**: grade 2,000 chunks with an LLM for usefulness, train a small classifier, and
  compare retrieval with and without it.
- **Semantic dedup** with embeddings, compared with MinHash on the same corpus.

## Where people get stuck
- Your replay test fails on a renamed file. Is that a delete and an add, or an update? What does each choice do to
  citations and to cost?
- An issue's text is in the index under two ids, one from the issues API and one from a PR discussion that quotes it.
  Which one should win?
- Post-filtering recall looks fine in your tests. What's different about your test personas' filters compared with
  real ones?
- Half your synthetic questions fail the round-trip check. Are the questions bad, or is retrieval?
- After an erasure, a deleted user's words still appear in an answer. Where else did their text go?

## Questions the review (and interviews) will ask
1. Walk me through what happens, end to end, when a doc page is deleted upstream.
2. How do you know the index is correct after six months of incremental syncs?
3. Which PII layer caught what, and what still gets through?
4. Why that dedup threshold? Show me pairs just above and just below it.
5. What happens to filtered recall for a persona who can see only 0.5% of the corpus?
6. How was the eval set built, and how do you know it measures the right thing?
7. What would change at 100 times the data?

## Resume bullet (fill in your numbers)
> Built **&lt;name&gt;**, a permission-aware knowledge pipeline over **N** documents and tickets from **&lt;project&gt;**:
> versioned ingestion stages with lineage, incremental sync with deletions (**0** stale chunks across a 12-step,
> six-month replay), layered PII handling (**X%** recall on a hand-labelled sample), MinHash dedup and filtered vector
> search. Retrieval hit@5 rose from **A** to **B** on a **200**-question reviewed eval set.

## Getting started
1. Write the docs connector and the replay test first: replaying git history is the backbone of the whole project.
2. Get the pipeline producing deterministic chunk ids before adding PII and dedup.
3. Build a small gold set (30 questions) early, so every stage you add can be measured from the start.

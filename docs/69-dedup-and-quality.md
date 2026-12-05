# Lesson 69: Deduplication and data quality

**Code:** [`data/dedup.py`](../hermes_lite/data/dedup.py), [`data/quality.py`](../hermes_lite/data/quality.py) · **Tests:** `tests/test_data.py` · **Run:** `uv run python -m hermes_lite.data`

Two questions decide whether a dataset is worth using: is each thing in it **once**, and is each thing in it
**worth having**? Duplicates fill retrieval results with copies, put contradictions in front of the model (the legacy
pricing page against the current one), make models memorise text (lesson 73 measures by how much), and inflate eval
scores when a test item has a twin in training. Low-quality records (log dumps, encoding garbage, "coming soon" pages)
waste tokens, crowd out real answers, and teach a fine-tuned model to produce junk.

This lesson builds the tools that every large-scale data pipeline uses, from FineWeb and Dolma for pretraining to a
company's support-ticket fine-tune: exact hashing, **MinHash with locality-sensitive hashing** for near-duplicates,
heuristic quality rules that explain themselves, and **data contracts** that stop bad batches at the boundary.

## What you'll learn

- Exact deduplication, and why normalisation decides what counts as "exact".
- Near-duplicate detection with shingles, Jaccard similarity, MinHash and LSH: how it works, how to tune it, and
  measured accuracy and cost.
- What to do with duplicates once you find them, which is different for RAG, training and evals.
- Heuristic quality filters with reasons, and how to audit them.
- Data contracts: validating the shape of data where one system hands it to another.

## 1. Exact duplicates

Hash the normalised text: lowercase, words only, single spaces. Identical hashes mean identical content.

```python
def exact_key(text):
    return hashlib.sha256(" ".join(re.findall(r"\w+", text.lower())).encode()).hexdigest()
```

Normalisation defines "exact". Without it, `"Hello, World!"` and `"hello world"` are different. With aggressive
normalisation, two tickets that differ only in punctuation collapse into one, which is almost always what you want.
Exact dedup is a dictionary lookup per record, so run it first and everywhere.

## 2. Near-duplicates: shingles, Jaccard, MinHash, LSH

Most duplicates aren't exact: the legacy copy of a page with one word changed, the same ticket template with a
different greeting, a document and its updated version. To compare documents, turn each one into a set of
**shingles** (overlapping word *k*-grams, *k* = 5 here) and measure their overlap with **Jaccard similarity**,
|A ∩ B| / |A ∪ B|.

Comparing every pair is *n*²/2 comparisons of sets, which is 4.5 million for 3,000 documents and 5 × 10¹⁷ for a billion
web pages. Two tricks make it scale.

**MinHash** compresses each shingle set into a short signature. Apply a random hash function to every shingle and keep
the minimum. For two sets, the probability that their minimums are equal is exactly their Jaccard similarity. Do it
with 128 different hash functions, and the fraction of equal positions in the two signatures estimates Jaccard,
without ever comparing the sets.

```python
h = np.array([hash64(s) % P for s in shingles(text)], dtype=np.uint64)
signature = ((np.outer(a, h) + b[:, None]) % P).min(axis=1)    # 128 universal hash functions (a*x + b) mod P
estimate = (sig_x == sig_y).mean()
```

**Locality-sensitive hashing** avoids comparing all pairs of signatures. Cut each signature into *b* bands of *r* rows.
Two documents become a **candidate pair** if any whole band is identical, which you find by hashing each band into a
bucket. Only candidates are compared. The probability of becoming a candidate is an S-curve in the similarity *s*:

P(candidate) = 1 − (1 − *s*^*r*)^*b*, with the steep part near (1/*b*)^(1/*r*)

<!-- result: data | analytical -->
> **Analytical.** Computed from the formula above, not measured.

```text
LSH S-curve b=32 r=4 (threshold ~0.42): s=0.3: 0.229, s=0.5: 0.873, s=0.7: 1.000, s=0.9: 1.000
LSH S-curve b=16 r=8 (threshold ~0.71): s=0.3: 0.001, s=0.5: 0.061, s=0.7: 0.613, s=0.9: 1.000
```
<!-- /result -->

Choosing *b* and *r* is the tuning decision. With *b* = 32 and *r* = 4, pairs at 0.7 similarity are always candidates,
but so are many pairs at 0.3-0.5: high recall and more comparisons. With *b* = 16 and *r* = 8, the curve is steep
around 0.7, so you compare fewer pairs, but 39% of the pairs at exactly 0.7 are missed. Set the threshold of the curve a
little *below* the similarity you care about, then verify candidates with the MinHash estimate (or exact Jaccard).
`near_duplicates` uses 128 permutations in 32 bands, then keeps candidates whose estimate is at least 0.7.

### Results on generated data

<!-- result: data | synthetic -->
> **Synthetic data.** The company corpus is generated, with four planted legacy copies; the 3,000-document set is random
> word sequences with 300 planted copies at 1, 3, 6 or 12 word edits.

```text
near-duplicates (MinHash+LSH, Jaccard >= 0.7): 31 pairs, 4/4 legacy copies found; 1991 candidate pairs compared instead of 32131
3000 docs, 300 planted copies: 162 pairs truly >= 0.7 Jaccard; LSH found 159 of them, 8 false positives; 280 candidates vs 4498500 all pairs
```
<!-- /result -->

On the company data, all four legacy copies are found. The other 27 pairs are tickets written from the same template
("Someone else may have logged into my account", with and without "Hello team,"), which is true and useful: those
tickets would leak across a train/test split (lesson 71). At 3,000 documents, LSH compares 280 candidate pairs instead
of 4.5 million and finds 159 of the 162 true pairs. Of 300 planted copies, only 162 are truly above 0.7: a 12-word edit
in a 120-word document changes so many 5-word shingles that the copy drops below the threshold. That's a
reminder that "near-duplicate" is defined by your shingle size and threshold, so look at pairs near the
threshold before choosing it.

At scale, the same algorithm runs distributed: MinHash in a map step, band buckets as a shuffle, and connected
components over the duplicate pairs. `datasketch` and `text-dedup` are the libraries, and Spark or Ray run them over
billions of documents. Semantic deduplication with embeddings (SemDeDup) catches paraphrases that share no shingles,
at the cost of an embedding per document.

## 3. What to do with duplicates

`clusters()` groups duplicate pairs with union-find. What you do with each cluster depends on where the data is going:

| Destination | Action |
|---|---|
| RAG index | keep one representative per cluster: the newest, the canonical URL, or the most authoritative source. Record the others' URLs on it, so citations still work. Retired copies (legacy pages) should be deleted at the source if possible |
| Training data | keep one, or a few with downweighting. Duplicated training text is memorised and over-weighted |
| Eval sets | remove duplicates within the set, and remove eval items with near-copies in training (decontamination, lesson 71) |
| Retrieval results at query time | collapse near-identical chunks in the top *k* so the context has variety (MMR or a dedup pass, lesson 18) |

The most valuable thing about near-duplicate detection in a company corpus is often what it reveals: two pages that
almost agree are a content problem, with one of them out of date. Send the pairs to the content owners.

## 4. Quality filters with reasons

`quality.check(text)` computes cheap signals and applies rules modelled on the Gopher, C4 and FineWeb filters. Each rule
has a name, so every drop has a reason:

<!-- figures: illustrative -->
> **Illustrative.** These are the thresholds set in `quality.py`, chosen for the generated corpus. Tune them on your own data.

| Rule | Signal | Catches |
|---|---|---|
| `too_short` | fewer than 12 words | placeholders, empty pages, "coming soon" |
| `not_prose` | under 60% of tokens are alphabetic words | log dumps, tables of numbers, code |
| `no_stopwords` | under 6% of words are common function words ("the", "and", "of") | keyword lists, encoding garbage, non-English text |
| `symbol_heavy` | over 15% of characters are symbols | mojibake, markup leftovers |
| `repetitive_lines` | over 30% of lines are repeats | scraped templates, logs |
| `one_word_dominates` | one word is over 25% of the words | spam, filler, "TODO TODO TODO" |
<!-- /figures -->

<!-- result: data | synthetic -->
> **Synthetic data.** Generated junk records are labelled, so the rules can be scored.

```text
quality rules: {'kept': 254, 'no_stopwords': 8, 'not_prose': 4, 'too_short': 2}; junk caught 14, good dropped 0, junk missed 0
```
<!-- /result -->

The rules catch every generated junk record and drop no good one. Don't expect that on real data. The way to tune
quality rules is to **read what they drop**: sample 20 records per reason every time you change a rule or add a
source, and check the false-drop rate. A stopword rule tuned on English silently deletes your French and German
documents. A minimum-length rule deletes the one-line answers in your FAQ. Rules nobody audits delete good data.

Beyond heuristics, three more filtering tools are worth knowing:

- **Language identification** (fastText's `lid.176`, CLD3), to route or drop by language.
- **Model-based quality classifiers.** FineWeb-Edu trained a small classifier on LLM-graded samples ("how
  educational is this page?") and kept the top scorers, which improved models trained on it substantially. For a
  company corpus, the same idea works: have an LLM grade a few thousand records against your definition of useful,
  train a cheap classifier on the grades, and run it on everything.
- **Toxicity and safety classifiers**, for data that will be shown to users or used for training.

## 5. Data contracts

Quality rules judge content. **Contracts** check shape, at the boundary where one system hands data to another: the
ticket export arriving in your pipeline, your pipeline's output arriving in the trainer. A contract lists the
required fields, their types, allowed values and checks, and a tolerance for violations:

```python
contract = Contract("tickets", {
    "customer_id": FieldRule(str, check=lambda v: bool(re.fullmatch(r"C-\d{4}", v))),
    "label":       FieldRule(str, allowed=set(LABELS)),
    "created_at":  FieldRule(str, check=lambda v: v[:4] == "2026"),
}, max_violation_rate=0.01)
ok, violations = contract.validate(rows)
```

<!-- result: data | synthetic -->
> **Synthetic data.** 240 generated tickets plus two broken rows added on purpose.

```text
contract on 242 ticket rows: batch accepted True; violations [(240, 'customer_id: failed check'), (241, "label: 'complaint' not allowed"), (241, 'created_at: missing')]
```
<!-- /result -->

Two bad rows out of 242 is under the 1% tolerance, so the batch is accepted and the violations are logged. If an upstream
change renamed `label` to `category`, every row would fail, and the batch would be rejected before it reached the
index or the trainer. Data contracts are to pipelines what type checks are to code. In production, Great
Expectations, Soda, pandera or dbt tests implement them, and the contract lives in version control next to the
producer's code so changes are reviewed by both sides.

## Common mistakes

- **Exact dedup only.** It misses the legacy copy with one word changed, and every templated ticket.
- **One similarity threshold for everything.** Templates, updated documents and paraphrases need different
  thresholds. Look at pairs near the threshold before choosing it.
- **Deleting duplicates from a RAG index without keeping their URLs.** Citations and links break.
- **Quality rules nobody audits.** They silently drop other languages, short answers and code.
- **Running quality filters on raw HTML.** Navigation and markup skew every signal. Filter after parsing and
  boilerplate removal.
- **No contract at the boundary.** An upstream schema change corrupts the index or the training set, and nobody
  notices until the answers get worse.

## Key takeaways

- Exact dedup is a hash of normalised text: run it first and everywhere.
- MinHash estimates Jaccard from short signatures, and LSH turns all-pairs comparison into near-linear work. On the
  synthetic 3,000-document set, 280 candidate comparisons instead of 4.5 million found 159 of 162 true pairs.
- Tune *b* and *r* so the S-curve's threshold sits a little below the similarity you care about, then verify
  candidates.
- What to do with duplicates depends on the destination: one canonical copy for RAG, deduplicated and downweighted for
  training, decontaminated for evals.
- Quality rules must give reasons, and someone must read what each reason drops.
- Data contracts check shape at system boundaries and reject batches before bad data spreads.

## Interview questions

1. **How would you deduplicate 100 million documents?** Exact dedup with normalised hashes first. Then MinHash
   signatures (128 permutations of 5-word shingles) computed in parallel, LSH bands as a shuffle to find candidate
   pairs, verification by signature estimate, and connected components to form clusters, keeping one representative
   each. Tune bands and rows on a labelled sample near the threshold. On Spark or Ray it's a few map and shuffle stages.
2. **Explain MinHash. Why does it work?** For a random hash function, the minimum hash over a set is equally likely to
   come from any element of it. Two sets have the same minimum exactly when it comes from an element they share, which
   has probability |A ∩ B| / |A ∪ B|, their Jaccard similarity. Averaging over many hash functions estimates it.
3. **What do the bands and rows in LSH control?** The S-curve P = 1 − (1 − s^r)^b. More rows per band make it steeper and
   shift the threshold up (fewer candidates, more misses near the threshold). More bands shift it down (more
   candidates, higher recall).
4. **Your RAG system returns five nearly identical chunks for many queries. What do you do?** Deduplicate at ingestion
   (MinHash over chunks, one canonical copy per cluster, other URLs kept as metadata), and add a diversity step at query
   time (MMR or a near-duplicate collapse of the top *k*). Then tell the content owners: duplicate pages usually mean
   one of them is out of date.
5. **How do you choose and validate quality filters for a new corpus?** Start with heuristic rules that give reasons.
   Sample and read what each rule drops, and measure false drops. Add language ID and, at scale, a model-based quality
   classifier trained on LLM-graded samples. Re-audit whenever a source or rule changes, and track drop rates per reason
   over time.
6. **What's a data contract, and where does it go?** A versioned specification of fields, types, allowed values,
   checks and tolerances, enforced where one system hands data to another. It rejects or quarantines bad batches before
   they reach the index or the trainer, and it's reviewed by both the producer and the consumer.

## Exercises

1. Measure MinHash's estimation error against exact Jaccard for 64, 128 and 256 permutations on 1,000 random pairs,
   and plot the standard deviation against 1/√(num_perm).
2. Add **semantic deduplication**: embed chunks, cluster with k-means, and within each cluster mark pairs above a
   cosine threshold. Compare what it finds on the company corpus with MinHash.
3. Write `canonical(cluster, records)`, which picks the representative of a duplicate cluster by newest `updated_at`,
   then shortest URL, and stores the other URLs in the representative's metadata. Test it.
4. Add a `language` signal using a tiny character n-gram classifier trained on a few sentences per language, and a
   rule that routes non-English records to a separate index instead of dropping them.
5. Write a contract for the chunk payloads that reach the vector DB (id format, `doc_id`, `groups` non-empty unless
   `public`, `pipeline_version` present), and run it in the pipeline before indexing. Break the pipeline on purpose
   and check that the contract catches it.

Next: [Lesson 70: Vector databases in practice](70-vector-databases.md)

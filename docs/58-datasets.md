# Lesson 58: Synthetic data, labelling and dataset hygiene

**Code:** [`data/datasets_eng.py`](../hermes_lite/data/datasets_eng.py) · **Tests:** `tests/test_data.py` · **Run:** `uv run python -m hermes_lite.data`

Every AI feature eventually needs a dataset nobody has: a set of eval questions for the new RAG index, labelled
tickets for a classifier, a few thousand example conversations for a fine-tune. Teams now build most of these with
LLMs, which is fast and cheap and produces datasets that look fine and quietly measure the wrong thing. The
questions are too easy, the labels are inconsistent, and the test set overlaps the training set.

This lesson covers the four steps that make a dataset trustworthy: **generating** synthetic examples and
**filtering** them hard, measuring **label agreement** before trusting labels, **splitting** without leaks, and
checking for **contamination** before believing a score. Each is a few dozen lines in `datasets_eng.py`, measured on
the generated company data from lesson 55.

## What you'll learn

- Generating eval questions from your own documents, and the filters that make them usable: generic questions,
  leaked answers, near-duplicates, and round-trip retrieval.
- Diversity checks for synthetic data, and the ways synthetic sets mislead.
- Labelling workflows: guidelines, Cohen's kappa, finding the disagreements that matter, adjudication.
- Leak-free splits: by group, by time, and by near-duplicate cluster, measured against a random split.
- Contamination checks with n-gram overlap.
- Versioning datasets, and the dataset card every set should have.

## 1. Synthetic questions from your own documents

A RAG system needs eval questions with known answers and known source passages (lesson 19). Writing 300 by hand
takes days, and asking a model to write them from your chunks takes minutes:

```python
qas = generate_questions(model, chunks, per_chunk=2)    # one call per chunk: {"items": [{"q": ..., "a": ...}]}
```

Raw generations are full of problems. Models write questions that only make sense with the document in hand ("What
does this article say about refunds?"), copy the answer into the question, produce the same question five times in
slightly different words, and write questions the passage doesn't actually answer. `filter_questions` drops each
kind, with a reason, cheapest check first:

| Check | Drops | How |
|---|---|---|
| `generic` | questions that refer to "this document" or "the text" | a regex |
| `leaks_answer` | questions that contain their own answer | substring test |
| `duplicate` | near-copies of a question already kept | word 3-gram Jaccard above a threshold (`near_dup`, default six tenths) |
| `not_found` | questions whose source chunk isn't in the top 5 when you search with them | **round-trip retrieval** |

The round-trip check is the important one: if searching with the question doesn't find the chunk it was written from,
either the question is bad or retrieval is. Both are worth knowing, but neither belongs in a gold set without a human
looking at it. (Keep the `not_found` questions in a separate file. Some of them are exactly the hard cases your
retriever fails on, once a person confirms they're valid.)

The demo uses a scripted question writer with faults set in code: 15% generic questions, 10% off-topic ones, and 10%
near-copies of its previous question:

<!-- result: data | simulated -->
> **Simulated.** The question writer is a scripted fake whose fault rates are set in code; retrieval is real (hashing
> embeddings over the generated help pages).

```text
synthetic QA from 14 help chunks: 28 generated; {'duplicate': 4, 'generic': 7, 'kept': 16, 'not_found': 1}
question openings among kept: {'how': 16}
```
<!-- /result -->

Twelve of 28 questions are dropped. The off-topic questions ("How do I contact my bank about a loan?") were caught
by the round-trip check or as duplicates. The last line shows the next problem: all 16 kept questions start with
"How". A real model is more varied than this script, but the pattern is real: synthetic questions cluster around
the phrasings the generator likes.

### Making synthetic sets that measure the right thing

- **Check diversity**: question openings, lengths, question types (factual, how-to, comparison, multi-hop, "not
  answerable"), and coverage of documents. Steer the generator with explicit personas and question types, rather than
  asking for "questions".
- **Include unanswerable questions.** A system that always answers looks perfect on a set where every question has an
  answer. Real users ask things your documents don't cover, and the right response is "I don't know".
- **Avoid the generator-grader loop.** Questions written by model X are easiest for model X to answer, and the
  same applies to judging. Use a different model family to generate, or have humans review, or both.
- **Mix in real traffic.** Synthetic sets are for starting. As soon as you have users, sample real questions (lesson
  52's flywheel), label them, and weight the eval toward them.
- **Have a person review a sample**, every time. Fifty questions take 20 minutes, and you'll find a whole category of
  bad ones.

The same pipeline produces fine-tuning data (lesson 72): generate, filter hard, deduplicate, check diversity, review a
sample.

## 2. Labelling: measure agreement before trusting labels

When people (or models) label data, the first question isn't "how accurate is the classifier?" but "do the labellers
agree with each other?" If two careful annotators agree only 70% of the time, no model can be measured more precisely
than that, and the guidelines are the problem.

**Cohen's kappa** measures agreement beyond chance: κ = (p_observed − p_chance) / (1 − p_chance), where p_chance is the
agreement you'd get if both annotators labelled at random with their own label frequencies. Raw agreement flatters
imbalanced data: if 90% of tickets are "billing", two annotators who always say "billing" agree 90% of the time and
have κ = 0. Rough reading: below 0.4, the guidelines are broken; 0.6 to 0.8 is good; above 0.8 is excellent.

The demo simulates two annotators labelling the 240 tickets. Both make random errors 6% of the time, and annotator B
also files 40% of cancellation tickets under billing (a gap in the guidelines):

<!-- result: data | simulated -->
> **Simulated.** Annotator error rates are set in code; the tickets and their true labels are generated.

```text
labels on 240 tickets: raw agreement 0.87, Cohen's kappa 0.83; top disagreement [(('billing', 'cancellation'), 9)]
after adding a billing-vs-cancellation example to the guidelines: kappa 0.89
```
<!-- /result -->

The overall kappa looks fine, but `confusion_pairs` shows where the disagreements concentrate: billing against
cancellation. That pair is the guideline gap ("a refund request on cancellation is ... which?"). Adding one worked
example to the guidelines raises kappa from 0.83 to 0.89 in this simulation. In real projects, that's the workflow:

1. Write guidelines with a definition and two or three examples per label, plus the hard cases.
2. Have two people (or a person and a model) label the same 50-100 items. Compute kappa and the top confused pairs.
3. Discuss the disagreements, update the guidelines with examples, and repeat until kappa stabilises.
4. Label the rest with periodic overlap (5-10% double-labelled) to watch for drift, and **adjudicate**
   disagreements with a third person.

LLMs as labellers work well for many tasks, if you treat the model as one more annotator: measure its kappa against
humans on a sample before trusting it, exactly as lesson 21 did for judges. For more than two annotators, use
Fleiss' kappa or Krippendorff's alpha. Tools like Label Studio and Argilla handle the workflow.

## 3. Splits that don't leak

A test set is only useful if it's independent of the training set. Random row-level splits break that whenever the
data has groups: several tickets from the same customer, several chunks from one document, several turns of one
conversation, several photos of the same product. The model learns the customer, not the task, and the test score
rewards it.

**Split by group.** `group_split(items, group=customer_id)` puts every group entirely in train or entirely in test. In
the generated tickets, a few heavy customers write many tickets:

<!-- result: data | synthetic -->
> **Synthetic data.** Generated tickets; customer activity follows a long tail set in `corpus.py`.

```text
240 tickets from 51 customers: test items whose customer is also in train: random split 85%, group split 0%
```
<!-- /result -->

With a random split, 85% of test tickets come from a customer who also appears in training. With a group split, none
do. Other groupings to split on:

- **Time**, when the data drifts (almost always, lesson 52): `time_split(items, when, cutoff)` trains on the past
  and tests on the future, which is how the model will be used.
- **Documents**, for RAG and QA datasets: questions about one document go entirely to one side.
- **Conversations**, for chat data: never split the turns of one conversation.
- **Near-duplicate clusters**: covered in the next section.

## 4. Contamination: the overlap you didn't know about

Even a correct group split can leave near-copies on both sides: two customers who both pasted the same error message,
tickets written from the same template, the same FAQ answer quoted in many places. **Contamination checks** look for
overlap directly: an eval item is contaminated if a large fraction of its n-grams appear in the training data. The
GPT-3 and Llama papers used 8- to 13-grams against their training corpora, and the same check works on any dataset.

```python
bad = contaminated(train_texts, eval_texts, n=8, threshold=0.5)    # eval items sharing >= 50% of their 8-grams
```

The demo compares three splits of the generated tickets, with the canned agent replies removed first (identical
replies would make every ticket look contaminated):

<!-- result: data | synthetic -->
> **Synthetic data.** Generated from templates, so overlap is higher than in real tickets.

```text
random split: 21/48 test tickets (44%) share >= 50% of their 8-grams with training tickets
customer groups: 13/58 test tickets (22%) share >= 50% of their 8-grams with training tickets
customer + near-duplicate groups: 12/70 test tickets (17%) share >= 50% of their 8-grams with training tickets
```
<!-- /result -->

Splitting by customer halves contamination. Also merging near-duplicate tickets (MinHash at 0.5, lesson 56) into the
same group with `merge_groups` reduces it further, though not to zero. The remaining overlap is shared template
sentences ("the app crashes every time I open it") across otherwise different tickets. These tickets are generated
from a small set of phrasings, so the honest test for this data is a **phrasing-disjoint** split:
`datasets.support_tickets(templates=(6, 8))` generates tickets from wording never seen in training, and lesson 53
uses it for exactly this reason. In real data, the equivalent is testing on a new product, a new time period or a new
customer segment.

Run contamination checks in three places: between your train and test sets, between your eval sets and any data you
fine-tune on (lesson 72), and, for public benchmarks, between the benchmark and whatever the model was pretrained on,
as far as you can tell. A benchmark score on contaminated items measures memory, not ability.

## 5. Versioning and documenting datasets

A dataset changes: new examples, fixed labels, removed duplicates. An eval score only means something next to the
version of the set it was computed on. Treat datasets like code:

- **Version them.** Store immutable snapshots with a content hash (DVC, lakeFS, Hugging Face dataset revisions, or a
  dated object-store prefix), and record the version with every eval result and every training run.
- **Never edit a test set in place** after you've reported numbers on it. Create a new version and report both.
- **Keep a dataset card** next to each set: where the data came from, the collection dates, how it was filtered and
  deduplicated, the label guidelines and agreement, the split method, known gaps and biases, PII handling, the licence,
  and who may use it for what. Lesson 72's fine-tuning sets need the same card, and auditors will ask for it.

## Common mistakes

- **Unfiltered synthetic questions.** Generic, duplicated and unanswerable questions make a set that measures nothing.
- **Generating and grading with the same model.** It favours its own style. Use another family, or humans, or both.
- **No unanswerable questions in the eval.** A system that never says "I don't know" scores perfectly.
- **Trusting labels without measuring agreement.** If annotators disagree, the label is noise. Measure kappa and fix
  the guidelines first.
- **Random splits of grouped data.** The test set shares customers, documents or conversations with training, and
  the scores are inflated.
- **No contamination check.** Templates, quoted text and duplicates leak across even a careful split.
- **Editing test sets in place.** Earlier scores stop being comparable.

## Key takeaways

- Generate synthetic data fast, then filter it hard: generic questions, leaked answers, near-duplicates and
  round-trip retrieval failures. In the simulated run, 12 of 28 questions were dropped.
- Check diversity, include unanswerable questions, avoid self-grading, and move to real traffic as soon as you have it.
- Measure label agreement with Cohen's kappa and find the confused pairs. In the simulation, one guideline example
  raised kappa from 0.83 to 0.89.
- Split by group (customer, document, conversation, time). On the synthetic tickets, a random split put 85% of test
  items next to their customer's other tickets in training.
- Check contamination with n-gram overlap, and merge near-duplicates into the same split group.
- Version datasets, never edit a test set in place, and write a dataset card.

## Interview questions

1. **How would you build an eval set for a new RAG system with no users yet?** Generate questions per chunk with a model
   (a different family from the one under test), with personas and question types including unanswerable ones. Filter
   generic, leaked, duplicate and round-trip-failing questions. Check diversity and coverage, have a person review a
   sample, and version the set. Replace it with real traffic as soon as possible.
2. **Two annotators agree 90% of the time. Is that good?** It depends on the label distribution. If one class is 90% of
   the data, 90% agreement can be chance (κ ≈ 0). Compute Cohen's kappa, look at the confused label pairs, and fix the
   guidelines where the disagreements concentrate.
3. **Your model scores 95% on the test set and 70% in production. What do you check first?** Leakage and
   contamination: is the split grouped by customer, document or time, and do test items have near-copies in training?
   Then distribution shift between the test set and production traffic.
4. **How do you split conversational data for fine-tuning?** By conversation at minimum, by user if users repeat
   themselves, and by time if behaviour drifts. Deduplicate and merge near-duplicate clusters into one group, then run
   an n-gram contamination check between the splits.
5. **What are the risks of training on synthetic data?** Narrow distributions (everything sounds like the generator),
   errors the generator makes consistently, self-preference when the same model grades, licence terms on some models'
   outputs, and collapse when models are trained repeatedly on their own outputs. Filter hard, mix with real data,
   measure on real held-out data, and record provenance.
6. **What goes in a dataset card?** Sources and collection dates, filtering and dedup steps, label guidelines and
   agreement, split method, size and class balance, known gaps and biases, PII handling, licence and allowed uses, and
   the version.

## Exercises

1. Add **question types** to `generate_questions` (factual, how-to, comparison, unanswerable) and a check that each type
   is at least 15% of the kept set. Make the unanswerable ones pass only if retrieval *doesn't* find a confident match.
2. Implement **Krippendorff's alpha** for several annotators with missing labels, and test it against a published worked
   example.
3. Write an **LLM-as-annotator** check: label 100 generated tickets with a `FunctionModel` (or a real model), compute its
   kappa against the true labels and against each simulated human, and decide whether you'd use it.
4. Build a **phrasing-disjoint** split of `support_tickets` (templates 0-6 for training, 6-8 for testing) and rerun the
   contamination check. What's left?
5. Write a `dataset_card(train, test, meta)` that computes sizes, class balance, group leakage and contamination, and
   renders a Markdown card. Run it on the ticket splits.

## Capstone for Part 10

You've finished Part 10. Now build it yourself: **[a permission-aware company knowledge pipeline](capstones/10-knowledge-pipeline.md)**.
Ingest real public data from several sources, with incremental sync, deletions, PII handling, deduplication and
permission-aware retrieval in a vector database, plus a synthetic eval set you've filtered and verified.
No starter code: design it, build it in your own repository, and submit it for review
([how reviews and help work](capstones/REVIEWING.md)).

Next: [Part 11, Lesson 59: From company data to a fine-tuning set](59-private-finetuning-data.md)

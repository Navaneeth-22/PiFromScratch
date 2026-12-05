# Lesson 19: Evaluating RAG

**Code:** [`rag/metrics.py`](../hermes_lite/rag/metrics.py) · [`rag/bench.py`](../hermes_lite/rag/bench.py) · [`evals/retrieval/queries.jsonl`](../evals/retrieval/queries.jsonl) · [`evals/retrieval/corpus/`](../evals/retrieval/corpus/) · **Tests:** `tests/test_rag.py`

```bash
uv run python -m hermes_lite.rag.bench           # k=3
uv run python -m hermes_lite.rag.bench -k 1
HERMES_EMBEDDINGS=provider HERMES_EMBED_MODEL=nomic-embed-text uv run python -m hermes_lite.rag.bench
```

Lessons 17 and 18 introduced a dozen choices: chunk size, embedding model, BM25 vs vectors vs hybrid,
reranking, query rewriting. Every one of them can help or hurt, and intuition is a poor guide. This
lesson builds the measurement: a labelled query set, standard retrieval metrics, a fixed benchmark,
and the habits that make the numbers trustworthy. Then it covers generation metrics and a debugging
checklist for when answers are wrong.

## What you'll learn

- How to split "the answers are bad" into retrieval failures and generation failures.
- The five standard retrieval metrics, computed by hand on an example.
- How the benchmark works, and how to read its results (including the surprising ones).
- Why a fixed corpus and enough queries matter more than any single number.
- Per-query failure analysis: the step that actually tells you what to fix.
- Generation metrics (faithfulness, relevance, citations) and a debugging checklist.

## 1. Split the problem

"The RAG answers are bad" is not actionable. Split it:

```
wrong answer
├── retrieval failed: the right passage wasn't in the top k       → measure with retrieval metrics
└── generation failed: it was there, but the model ignored it,    → measure faithfulness /
    misread it, or added things that weren't in it                   answer quality (lesson 21)
```

The two halves have different fixes (better chunking or search vs better prompts or models) and
different measurement costs. Retrieval can be measured cheaply and deterministically with labels;
generation usually needs an LLM judge. Measure retrieval first: if the passage isn't retrieved, no
prompt can save the answer.

## 2. Retrieval metrics

You need a **labelled set**: queries plus the documents that answer them.
`evals/retrieval/queries.jsonl` has 24 over this course's docs, many deliberately *paraphrased* so
they share few words with the answer:

```json
{"query": "stop sending traffic to a provider that keeps failing", "relevant": ["15-resilience.md"]}
{"query": "agent forgets things between conversations", "relevant": ["06-memory.md", "08-sessions.md"]}
{"query": "contextvars copy_context thread pool", "relevant": ["16-observability.md"]}
```

| Metric | Question it answers |
|---|---|
| **hit_rate@k** | Is the answer *available* in what I put in the prompt? (usually the key number) |
| **recall@k** | What fraction of the relevant docs did I get? (multi-doc questions) |
| **precision@k** | How much noise did I put in the prompt? |
| **MRR** | How high is the first relevant result? |
| **nDCG@k** | Rank-aware, supports graded relevance (the IR standard) |

### A worked example

Query: "agent forgets things between conversations", relevant = {`06-memory.md`, `08-sessions.md`}.
Suppose retrieval returns, best first: `[05-agent.md, 06-memory.md, 02-chat.md, 08-sessions.md]`.

<!-- result: lesson19 | worked -->
| Metric @ k=3 | Computation | Value |
|---|---|---|
| hit_rate@3 | is any relevant doc in the top 3? `06-memory.md` at rank 2 | 1.0 |
| recall@3 | relevant docs in top 3 / all relevant = 1/2 | 0.5 |
| precision@3 | relevant docs in top 3 / 3 = 1/3 | 0.333 |
| reciprocal rank | 1 / rank of first relevant = 1/2 | 0.5 |
| nDCG@3 | DCG = 0/log₂2 + 1/log₂3 + 0/log₂4 = 0.631; ideal = 1/log₂2 + 1/log₂3 = 1.631 | 0.387 |
<!-- /result -->

nDCG discounts each hit by log₂(rank + 1), so a relevant document at rank 1 counts fully and one at
rank 3 counts half, and normalises by the best possible ordering. It also supports graded relevance
(`2` = perfect answer, `1` = partially relevant) through the `relevance` dict. The averages over all
queries are what `evaluate()` returns; MRR is the mean of the reciprocal ranks.

Which to watch? For RAG, **hit_rate@k (or recall@k) at the k you actually put in the prompt** is
usually the key number: it says whether the model *could* answer. MRR and nDCG matter when only the
top one or two passages get attention, or when you're tuning a reranker. Precision matters when
irrelevant passages distract the model or cost too many tokens.

Note precision@3 can never reach 1.0 for a query with one relevant document: 1/3 is perfect. That's
why the precision column looks low; it's a property of the labels, not a bug.

### File-level relevance

The labels name files, but the index returns chunks, and several top chunks often come from the same
file. `bench.py` maps each chunk to its file name and `dedupe()` keeps the first occurrence, so "the
top 3" means three distinct files. Decide your relevance unit deliberately (file, section, chunk):
chunk-level labels are more precise but break every time you change the chunker.

## 3. The benchmark and how to read its results

`bench.run` indexes the corpus into a temporary knowledge base, runs each query in each mode, and
averages the metrics:

```python
for mode in ("bm25", "vector", "hybrid"):
    for q in queries:
        hits = kb.search(q["query"], k=20, mode=mode)
        files = dedupe([Path(h.chunk.source).name for h in hits])
        runs.append((files, set(q["relevant"])))
    results[mode] = evaluate(runs, k)
```

With the offline hashing embedder over the 28 lesson files (lessons 00-27) frozen in
`evals/retrieval/corpus/`:

<!-- result: lesson19 | measured -->
```
k=3     hit_rate@3   recall@3   precision@3   mrr     ndcg@3
bm25       0.917      0.875       0.319       0.812    0.802
vector     0.833      0.771       0.292       0.796    0.739
hybrid     0.875      0.833       0.319       0.827    0.799

k=1     hit_rate@1   recall@1   precision@1
bm25       0.708      0.646       0.708
vector     0.708      0.646       0.708
hybrid     0.750      0.688       0.750
```
<!-- /result -->

1. **The winner depends on k.** Hybrid is best at k=1 and on MRR (it puts the right file *first* more
   often), while BM25 edges it at k=3. Measure at the k you actually put in the prompt.
2. **The "vector" row is hashing, not semantics.** It's fuzzy keyword matching without BM25's IDF
   weighting (lesson 17), so it rarely beats BM25. With a weak second retriever, fusion can pull a
   mediocre vector-only hit above a good BM25 one. Fusion isn't free.
3. **The misses are the paraphrases** (section 5). "stop sending traffic to a provider that keeps
   failing" shares almost no words with "circuit breaker"; neither lexical method finds it at rank 1.
   That's exactly what a real embedding model is for: rerun with `nomic-embed-text` and watch those
   queries.
4. **The ranking flipped as the corpus grew.** On an earlier, smaller version of these docs, hybrid won
   at k=3 too. Adding documents that mention the same topics (distractors) changed the result.

## 4. Trustworthy numbers: a fixed corpus and enough queries

Point 4 above is the most important lesson here. Two rules follow from it:

- **Freeze the corpus.** `bench.py` indexes a snapshot in `evals/retrieval/corpus/`, restricted to the
  files listed in `corpus.txt`, not the live `docs/` folder. Rewriting a lesson or adding lessons
  28-45 would otherwise have silently changed every number in this table, and you'd attribute the
  change to whatever retrieval tweak you made that day. Change the corpus deliberately, re-baseline,
  and note it.
- **Mind the sample size.** With 24 queries, one query moves hit rate by 1/24 ≈ 4 points. The
  difference between BM25's 0.917 and hybrid's 0.875 at k=3 is *one query*. Before claiming an
  improvement, compute a confidence interval (lesson 20 shows how) or, better, compare the two systems
  query by query (a paired comparison), and grow the set. A few hundred queries is a reasonable
  production target.

### Building the labelled set

This is the real work, and the part teams skip:

1. **Sample real user queries** (from logs, support tickets, search history), not ones you invent.
   Invented queries reuse the documents' vocabulary and make lexical search look great.
2. **Label which documents answer each query.** An LLM can draft labels from the top candidates of
   several retrievers; a human checks them. Label *all* relevant documents, or recall is wrong.
3. **Include hard cases on purpose**: paraphrases, identifiers, multi-document questions, questions
   with no answer in the corpus.
4. **Keep adding the failures you find in production.** Every bad answer that traces back to retrieval
   becomes a new labelled query.

## 5. Per-query failure analysis

Averages tell you *whether* something improved; reading individual failures tells you *what* to fix.
Here are the queries whose first relevant file ranked below 3 in at least one mode (rank shown as
[bm25, vector, hybrid]; `None` means not in the top 20):

```
[2, 8, 4]     how long should my agent wait after the server says it's rate limited   → 15-resilience.md
[3, 7, 6]     stop sending traffic to a provider that keeps failing                   → 15-resilience.md
[2, 4, 2]     follow a request across threads and see timings of each step            → 16-observability.md
[None, 4, 10] agent forgets things between conversations                              → 06-memory.md, 08-sessions.md
[7, 1, 3]     tool result must stay next to its tool call                             → 10-compression.md, 03-agent-loop.md
```

Patterns jump out:

- **Vocabulary mismatch.** "forgets things between conversations" never says "memory" or "session";
  BM25 doesn't find the answer in its top 20 at all. A semantic embedding model, or query rewriting,
  is the fix, not BM25 tuning.
- **Distractors.** Lessons 15 and 16 lose to lessons that *mention* rate limits and threads in passing
  (MCP, fine-tuning, the learning loop). A reranker that reads the query and passage together is the
  usual fix.
- **Retrievers disagree usefully.** For "tool result must stay next to its tool call", the hashing
  vector search ranks a relevant file first while BM25 ranks it seventh. That disagreement is the case
  for fusion, and also shows fusion landing in between (3).

This is the loop to practise: run the benchmark, read the misses, form a hypothesis, change one thing,
re-run, and compare query by query.

## 6. Generation metrics (with LLM-as-judge, lesson 21)

Once the right passages are retrieved, measure what the model does with them:

| Metric | Definition |
|---|---|
| **Faithfulness / groundedness** | Is every claim in the answer supported by the retrieved passages? (hallucination detector) |
| **Answer relevance** | Does it actually answer the question? |
| **Context relevance** | Were the passages relevant? (precision, judged by an LLM instead of labels) |
| **Citation accuracy** | Do the cited passages support the sentences that cite them? |
| **Correctness** | Matches a reference answer (needs references) |

Faithfulness is typically measured by splitting the answer into individual claims and asking a judge
whether each is supported by the passages; the score is the supported fraction. Note that an answer
can be faithful and wrong (the passages were wrong or outdated) or correct and unfaithful (the model
answered from training data). They measure different failures.

Frameworks like RAGAS, TruLens and DeepEval package these. Knowing how to build them yourself is what
interviews test.

In production, add **online signals**: thumbs up/down, whether the user re-asked the same question,
whether they clicked a citation. They're noisy but come from real usage.

## 7. Debugging checklist

1. Not in top-k at any k → chunking or parsing problem (is the text even indexed? search for an exact
   phrase from it) or a vocabulary gap (add BM25 or synonyms; better embeddings; query rewriting).
2. In top-20 but not top-k → ranking problem: add or tune reranking, fusion, or contextual chunk
   headers.
3. In the prompt, answer still wrong → generation: prompt instructions, too many passages, the answer
   buried in the middle, model too weak.
4. Correct but slow or expensive → fewer, better candidates; cache embeddings; smaller reranker.

## Key takeaways

- Separate retrieval failures from generation failures; measure retrieval first, with labels.
- hit_rate@k at your real k is usually the number that matters; MRR and nDCG reward ranking.
- Freeze the benchmark corpus and know how many queries one percentage point represents.
- Build labelled sets from real queries, include hard cases, and keep adding production failures.
- Read the per-query misses: they tell you which fix to try.
- Faithfulness, relevance and citation accuracy measure the generation half.

## Exercises

1. Run the benchmark with `nomic-embed-text` via Ollama and write down how the vector row changes.
   Which of the five failing queries above does it fix?
2. Sweep chunk size (400/800/1,600 chars) and plot recall@3. (Re-index the frozen corpus with each
   size.)
3. Add 10 queries from your own use and check which mode wins on them.
4. Implement a paired bootstrap: resample the 24 queries with replacement 1,000 times and count how
   often hybrid beats BM25 on hit_rate@3. Is the difference meaningful?
5. Write a faithfulness judge for one answer: split it into claims and ask an LLM whether each is
   supported by the passages (preview of lesson 21).

## Capstone for Part 4

You've finished Part 4. Now build it yourself: **[a financial filings analyst, measured on FinanceBench](capstones/04-filings-rag.md)**.
RAG over SEC filings with tables, metadata filters, reranking and cited answers, scored on a public benchmark with ablations.
No starter code: design it, build it in your own repository, and submit it for review
([how reviews and help work](capstones/REVIEWING.md)).

Next: [Lesson 20: Evaluating agents](20-agent-evals.md)

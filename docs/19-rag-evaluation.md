# Lesson 19: Evaluating RAG

**Code:** [`rag/metrics.py`](../hermes_lite/rag/metrics.py) · [`rag/bench.py`](../hermes_lite/rag/bench.py) · [`evals/retrieval/queries.jsonl`](../evals/retrieval/queries.jsonl) · **Tests:** `tests/test_rag.py`

```bash
uv run python -m hermes_lite.rag.bench           # k=3
uv run python -m hermes_lite.rag.bench -k 1
HERMES_EMBEDDINGS=provider HERMES_EMBED_MODEL=nomic-embed-text uv run python -m hermes_lite.rag.bench
```

"The RAG answers are bad" is not actionable. Split it:

```
wrong answer
├── retrieval failed: the right passage wasn't in the top k       → measure with retrieval metrics
└── generation failed: it was there, but the model ignored it,    → measure faithfulness /
    misread it, or added things that weren't in it                   answer quality (lesson 21)
```

## Retrieval metrics

You need a labelled set: queries + the documents that answer them.
`evals/retrieval/queries.jsonl` has 24 over this course's docs, many deliberately *paraphrased*
so they share few words with the answer.

| Metric | Question it answers |
|---|---|
| **hit_rate@k** | Is the answer *available* in what I put in the prompt? (usually the key number) |
| **recall@k** | What fraction of the relevant docs did I get? (multi-doc questions) |
| **precision@k** | How much noise did I put in the prompt? |
| **MRR** | How high is the first relevant result? |
| **nDCG@k** | Rank-aware, supports graded relevance (the IR standard) |

## Our results, and how to read them

With the offline hashing embedder (your numbers will drift as the docs change):

```
k=3     hit_rate@3   recall@3   precision@3   mrr     ndcg@3
bm25       0.917      0.896       0.333       0.883    0.866
vector     0.875      0.812       0.306       0.807    0.762
hybrid     0.958      0.917       0.347       0.872    0.856

k=1     hit_rate@1
bm25       0.833
vector     0.708
hybrid     0.792
```

1. **Hybrid wins where it matters for RAG** (hit rate and recall at the k you put in the prompt):
   the two retrievers find different things.
2. **But hybrid isn't best at k=1.** With a weak second retriever, RRF can pull a mediocre
   vector-only result above a perfect BM25 hit. Fusion isn't free; measure at *your* k.
3. **The "vector" row here is hashing, not semantics.** It loses to BM25 because it's fuzzy
   keyword matching without BM25's IDF weighting. Swap in a real embedding model and the
   paraphrased queries are where it should overtake BM25. That's the experiment to run and
   write up.
4. **24 queries is a small set.** One query flips hit rate by 4 points. Use confidence intervals
   (lesson 20) before claiming an improvement.

Building the labelled set is the real work: sample real user queries, label which docs answer
them (an LLM can draft labels; a human checks them), and keep adding the failures you find in
production.

## Generation metrics (with LLM-as-judge, lesson 21)

| Metric | Definition |
|---|---|
| **Faithfulness / groundedness** | Is every claim in the answer supported by the retrieved passages? (hallucination detector) |
| **Answer relevance** | Does it actually answer the question? |
| **Context relevance** | Were the passages relevant? (precision, judged by an LLM instead of labels) |
| **Citation accuracy** | Do the cited passages support the sentences that cite them? |
| **Correctness** | Matches a reference answer (needs references) |

Frameworks like RAGAS, TruLens and DeepEval package these. Knowing how to build them yourself is
what interviews test.

## Debugging checklist

1. Not in top-k at any k → chunking or parsing problem (is the text even indexed?) or a vocabulary
   gap (add BM25 or synonyms; better embeddings).
2. In top-20 but not top-k → reranking problem.
3. In the prompt, answer still wrong → generation: prompt instructions, too many passages, the
   answer buried in the middle, model too weak.
4. Correct but slow or expensive → fewer, better candidates; cache embeddings; smaller reranker.

## Exercises

1. Run the benchmark with `nomic-embed-text` via Ollama and write down how the vector row changes.
2. Sweep chunk size (400/800/1,600 chars) and plot recall@3.
3. Add 10 queries from your own use and check which mode wins on them.

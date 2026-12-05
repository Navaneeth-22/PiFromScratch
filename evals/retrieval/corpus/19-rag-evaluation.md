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

With the offline hashing embedder over the 28 lesson files pinned in `evals/retrieval/corpus.txt` (lessons 00-27):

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

1. **The winner depends on k.** Hybrid is best at k=1 and on MRR (it puts the right file *first*
   more often), while BM25 edges it at k=3. Measure at the k you actually put in the prompt.
2. **The "vector" row is hashing, not semantics.** It's fuzzy keyword matching without BM25's IDF
   weighting, so it rarely beats BM25. With a weak second retriever, fusion can pull a mediocre
   vector-only hit above a good BM25 one. Fusion isn't free.
3. **The misses are the paraphrases.** "stop sending traffic to a provider that keeps failing"
   shares almost no words with "circuit breaker"; neither lexical method finds it. That's exactly
   what a real embedding model is for: rerun with `nomic-embed-text` and watch those queries.
4. **The ranking flipped as the corpus grew.** On an earlier, smaller version of these docs, hybrid
   won at k=3 too. Adding documents that mention the same topics (distractors) changed the result.
   With 24 queries, one query moves hit rate by 4 points. Use confidence intervals (lesson 20)
   and a corpus that doesn't change between runs before claiming an improvement. That's why
   `bench.py` indexes only the files listed in `corpus.txt`: adding lessons 28-35 later would
   otherwise have silently changed every number in this table.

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

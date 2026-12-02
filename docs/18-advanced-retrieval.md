# Lesson 18: Advanced retrieval: hybrid search, HNSW, reranking, query rewriting

**Code:** [`rag/knowledge.py`](../hermes_lite/rag/knowledge.py) (`rrf`, `search`) · [`rag/hnsw.py`](../hermes_lite/rag/hnsw.py) · [`rag/rerank.py`](../hermes_lite/rag/rerank.py) · **Tests:** `tests/test_rag.py`

```bash
uv run python -m hermes_lite.rag.hnsw    # build an HNSW graph; recall vs ef_search
```

## Hybrid search with Reciprocal Rank Fusion

Keyword search and vector search fail in opposite ways:

| Query | BM25 | Vectors |
|---|---|---|
| `ERR_CONFIG_404` | ✅ exact token | ❌ embeddings blur rare identifiers |
| "stop sending traffic to a provider that keeps failing" | ❌ no shared words with "circuit breaker" | ✅ meaning |

So run both and fuse. Their scores aren't comparable (BM25 is unbounded, cosine is −1..1), so fuse
**ranks**, not scores:

```python
def rrf(rankings, k=60):                  # score(d) = Σ 1 / (k + rank_i(d))
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] += 1 / (k + rank)
```

Documents ranked well by *both* retrievers rise to the top. k=60 (from the original paper) damps
the advantage of rank 1 over rank 5. No training, no calibration, and robust: that's why it's the
default in Elasticsearch, OpenSearch, Weaviate and others. BM25 itself comes free with SQLite
FTS5 (`bm25()`), with Porter stemming.

## HNSW: approximate nearest neighbours

Past a few million vectors, brute force gets slow. Approximate nearest-neighbour (ANN) indexes
trade a little recall for orders of magnitude of speed. `rag/hnsw.py` implements the most popular
one in ~150 readable lines:

```
layer 2:  A ─────────────── F                 sparse "highways"
layer 1:  A ──── C ──── F ──── H
layer 0:  A─B─C─D─E─F─G─H─I─J─K                every vector, ~2M links each
search: greedy walk on the top layer → drop down → … → beam search (ef) on layer 0
```

Run the demo (3,000 random 48-d vectors):

```
ef_search=10   recall@10=0.762
ef_search=20   recall@10=0.856
ef_search=50   recall@10=0.964
ef_search=100  recall@10=0.994
```

That's the ANN trade-off in one table: **`ef_search` buys recall with latency**. Other knobs:
`M` (links per node: recall vs memory) and `ef_construction` (graph quality vs build time).

Things to be able to discuss:
- **Neighbour selection heuristic** (`_select`): prefer neighbours that aren't already "covered"
  by a closer chosen neighbour, so links point in diverse directions and the graph stays navigable.
- **Level assignment** `floor(-ln(U) · 1/ln M)`: exponentially fewer nodes per layer, like a skip list.
- **Deletes** are hard (removing nodes breaks paths), so most systems mark deleted and rebuild.
- **Filtering** ("only docs this user can see") interacts badly with ANN: post-filtering can
  leave you with fewer than k results, so vector DBs implement filtered traversal.
- **Alternatives:** IVF (cluster, then search the nearest clusters), product quantization (PQ:
  compress vectors ~16-64x), DiskANN (SSD-resident graphs). At very large scale: IVF-PQ or
  HNSW+PQ.

## Reranking: retrieve 30, keep 5

Bi-encoders compare query and document *independently*. A **cross-encoder** reads them
*together*, which is much more accurate and much slower, so it's only applied to the first stage's
top candidates:

```
BM25 + vectors (fast, ~ms, whole corpus) ─► top 30 ─► reranker (slow, accurate) ─► top 5 ─► prompt
```

`llm_reranker` uses the LLM as the cross-encoder: all candidates graded 0-10 in **one** structured
call (lesson 14), not 30 calls. In production you'd use a dedicated reranker (bge-reranker, Cohere
Rerank, Jina): smaller, faster, cheaper. Reranking is usually the single biggest precision
improvement in a RAG pipeline after hybrid search.

## Query transformations

- **Rewriting** (`rewrite_query`): turn "and what about the second one?" into a standalone query
  using the conversation. Essential for multi-turn RAG.
- **Multi-query**: generate 3 phrasings, retrieve for each, fuse with RRF.
- **HyDE**: have the LLM write a *hypothetical answer*, and embed that instead of the question.
  Answers look more like documents than questions do.
- **Decomposition**: split "compare X and Y" into two retrievals.

Each one adds an LLM call (latency and cost) before retrieval starts. Measure (lesson 19) before
keeping it.

## Assembling the context

- Deduplicate overlapping chunks, merge adjacent ones from the same file.
- **Order matters**: the best passages go at the start or end, not buried in the middle.
- Budget tokens: k × chunk size + instructions + history must fit, leaving room for the answer.
- Instruct: "answer only from the passages; cite [path:lines]; say if the answer isn't there."
  The last part is what keeps RAG from hallucinating when retrieval fails.

## Exercises

1. Add multi-query retrieval with RRF across the query variants; measure it in lesson 19's benchmark.
2. Plug `HNSW` into `KnowledgeBase.vector()` above 50k chunks; compare recall and latency with brute force.
3. Implement HyDE and compare it with plain query embedding using a real embedding model.

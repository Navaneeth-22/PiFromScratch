# Lesson 18: Advanced retrieval: hybrid search, HNSW, reranking, query rewriting

**Code:** [`rag/knowledge.py`](../hermes_lite/rag/knowledge.py) (`rrf`, `search`) · [`rag/hnsw.py`](../hermes_lite/rag/hnsw.py) · [`rag/rerank.py`](../hermes_lite/rag/rerank.py) · [`internals/bm25.py`](../hermes_lite/internals/bm25.py) · **Tests:** `tests/test_rag.py`

```bash
uv run python -m hermes_lite.rag.hnsw    # build an HNSW graph; recall vs ef_search
```

Lesson 17's pipeline works, but a basic retriever misses in predictable ways: exact identifiers
lost in a vector, paraphrases lost in keyword search, the right chunk at rank 12 when only 5 go into
the prompt, follow-up questions that make no sense on their own. This lesson covers the four
techniques that fix most of those misses (hybrid search, approximate nearest-neighbour indexes,
reranking and query transformations) and how to assemble the final context.

## What you'll learn

- How BM25 scores documents, term by term, and where keyword search fails.
- Why hybrid search fuses *ranks* rather than scores, with a worked RRF example.
- How HNSW finds nearest neighbours without comparing against every vector, and its knobs.
- Two-stage retrieval: why a cross-encoder reranker beats a bi-encoder, and what it costs.
- Query rewriting, multi-query, HyDE and decomposition.
- How to assemble retrieved passages into a prompt that the model uses well.

## 1. BM25: keyword search done properly

BM25 is the classic relevance formula behind search engines, and SQLite FTS5 has it built in
(`bm25()`, used in lessons 8 and 17). `internals/bm25.py` implements it from scratch in 30 lines for
interview practice:

<!-- figures: reference -->
```
score(q, d) = Σ_{t in q} IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
IDF(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
```
<!-- /figures -->

Three ideas, each fixing a flaw of naive word counting:

- **IDF (inverse document frequency)**: a term that appears in few documents is more informative.
  `ERR_CONFIG_404` in 2 of 10,000 chunks is a strong signal; `the` in all of them is none. In a
  3-document toy corpus where "circuit" appears once and "retry" twice, IDF(circuit) ≈ 0.98 and
  IDF(retry) ≈ 0.47.
- **tf saturation** (`k1` ≈ 1.2-2): the 10th occurrence of a word adds much less than the first. A
  document can't win by repeating a keyword.
- **Length normalisation** (`b` ≈ 0.75): `|d|/avgdl` penalises long documents, which contain more
  words by chance.

BM25 is fast, needs no model, and excels at exact terms. Its blind spot is vocabulary: if the query
says "car" and the document says "automobile", the score is zero.

## 2. Hybrid search with Reciprocal Rank Fusion

Keyword search and vector search fail in opposite ways:

| Query | BM25 | Vectors |
|---|---|---|
| `ERR_CONFIG_404` | ✅ exact token | ❌ embeddings blur rare identifiers |
| "stop sending traffic to a provider that keeps failing" | ❌ no shared words with "circuit breaker" | ✅ meaning |

So run both and fuse the results. The obvious approach, adding the scores, doesn't work: BM25 scores
are unbounded (7.3, 21.8, ...) and depend on the query's length and terms, while cosine similarities
sit in −1..1 and cluster differently per model. Any weighting you pick is wrong for some queries. So
fuse **ranks**, not scores:

```python
def rrf(rankings, k=60):                  # score(d) = Σ 1 / (k + rank_i(d))
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores
```

A worked example. BM25 returns chunks `[11, 12, 13, 14, 15]`; vectors return `[13, 21, 11, 22, 23]`:

<!-- result: lesson18 | worked | ignore=61 63 62 64 -->
| Chunk | BM25 rank | Vector rank | RRF score |
|---|---|---|---|
| 11 | 1 | 3 | 1/61 + 1/63 = 0.0323 |
| 13 | 3 | 1 | 1/63 + 1/61 = 0.0323 |
| 12 | 2 | — | 1/62 = 0.0161 |
| 21 | — | 2 | 1/62 = 0.0161 |
| 14 | 4 | — | 1/64 = 0.0156 |
<!-- /result -->

Chunks ranked well by *both* retrievers rise to the top; a chunk that only one retriever found still
appears, below them. `k=60` (from the original paper) damps the advantage of rank 1 over rank 5, so a
single retriever's top pick can't dominate. No training, no calibration, robust: that's why RRF is the
default hybrid method in Elasticsearch, OpenSearch, Weaviate and others.

`KnowledgeBase.search` runs both retrievers for 30 candidates each, fuses them, and records on every
hit which retrievers found it and at what rank (`{"bm25_rank": 1, "vector_rank": 4}`), which is
invaluable when debugging why something did or didn't come back.

A caveat from lesson 19's benchmark: fusion helps when both retrievers are good. With a weak second
retriever (the offline hashing embedder), fusion can pull a mediocre vector-only hit above a good
BM25 hit. Fusion isn't free; measure it.

## 3. HNSW: approximate nearest neighbours

Brute-force vector search compares the query with every vector: O(N). Fine for 100k chunks (one
matrix multiply), too slow for 100 million. **Approximate nearest-neighbour (ANN)** indexes trade a
little recall for orders of magnitude of speed. Most vector databases (pgvector, Qdrant, Weaviate,
Milvus, FAISS, Lucene) use **HNSW**, Hierarchical Navigable Small World graphs. `rag/hnsw.py`
implements it in ~150 readable lines.

### The structure

```
layer 2:  A ─────────────── F                 sparse "highways"
layer 1:  A ──── C ──── F ──── H
layer 0:  A─B─C─D─E─F─G─H─I─J─K                every vector, ~2M links each
search: greedy walk on the top layer → drop down → … → beam search (ef) on layer 0
```

- Every vector is a node linked to about `M` of its nearest neighbours (`2M` on layer 0).
- Each node is also randomly assigned a top level: `level = floor(-ln(U) · 1/ln M)`, so the
  probability of reaching level l is M^-l. With M = 16, roughly 1 in 16 nodes reaches layer 1, 1 in
  256 reaches layer 2. Like a skip list, upper layers are sparse and let a search cross the dataset in
  a few long hops.

### Searching

```python
def search(self, query, k=10, ef_search=50):
    entries = [self.entry]
    for layer in range(len(self.layers) - 1, 0, -1):         # upper layers: greedy, beam width 1
        entries = [self._search_layer(q, entries, 1, layer)[0][1]]
    found = self._search_layer(q, entries, max(ef_search, k), 0)   # layer 0: beam search, width ef
    return [(i, 1.0 - d) for d, i in found[:k]]
```

`_search_layer` is a best-first beam search with two heaps: `candidates` (nodes to explore, closest
first) and `best` (the `ef` closest found so far). It repeatedly expands the closest unexplored
candidate, adds its unvisited neighbours, and stops when the closest unexplored candidate is farther
than the worst of the current best. On the upper layers it only needs the single closest node to use
as the entry point one layer down.

### Building

`add()` inserts a node by searching for its neighbours exactly like a query (with the wider
`ef_construction` beam), linking it to the best `M`, and adding the reverse links. When a neighbour
ends up with too many links, its list is pruned with the **neighbour selection heuristic**:

```python
def _select(self, candidates, m):
    picked = []
    for d, c in candidates:                         # closest first
        if all(d < 1.0 - self.vectors[c] @ self.vectors[p] for p in picked):
            picked.append(c)                        # keep c only if it's closer to the node than to any pick
```

A candidate is skipped if it's closer to an already-picked neighbour than to the node itself: that
direction is already "covered". This keeps links pointing in diverse directions, so a search can reach
every region of the graph instead of circling inside one dense cluster. (Plain "take the M nearest"
builds graphs that fragment on clustered data.)

### The trade-off in one table

The demo builds an index over 3,000 random 48-dimensional vectors (M=12, ef_construction=80) and
measures recall@10, the fraction of the true 10 nearest neighbours (found by brute force) that HNSW
returns:

<!-- result: hnsw | synthetic | ignore=6.8 -->
> **Synthetic data.** Random vectors; the build time depends on your machine.

```
built HNSW over 3000 vectors in 6.8s, 4 layers
ef_search=10   recall@10=0.762
ef_search=20   recall@10=0.856
ef_search=50   recall@10=0.964
ef_search=100  recall@10=0.994
```
<!-- /result -->

**`ef_search` buys recall with latency**: a wider beam explores more nodes. The other knobs:

| Knob | More means | Costs |
|---|---|---|
| `M` | better recall, more robust graph | memory (M links per node), slower inserts |
| `ef_construction` | better graph quality | slower build |
| `ef_search` | better recall per query | slower queries; tunable per query |

Things to be able to discuss:

- **Deletes** are hard: removing a node can disconnect paths through it, so most systems mark nodes
  deleted, skip them in results, and rebuild periodically.
- **Filtering** ("only docs this user can see") interacts badly with ANN: retrieving the top 10 and
  then filtering can leave you with 2 results. Vector databases implement filtered traversal (skip
  disallowed nodes during the walk) or pre-filtering for selective filters.
- **Memory**: HNSW keeps vectors and links in RAM. 100M × 768-dim float32 vectors is ~300 GB before
  links, which is why compression matters at scale.
- **Alternatives**: IVF (cluster vectors, search only the nearest clusters), product quantization (PQ:
  compress vectors 16-64×), DiskANN (SSD-resident graphs). At very large scale: IVF-PQ or HNSW+PQ.
  Lesson 40 implements IVF and quantization.

## 4. Reranking: retrieve 30, keep 5

First-stage retrievers are **bi-encoders** (lesson 17): query and document are encoded
*independently*, then compared. That's what makes them fast, and also what limits them: the document
vector was computed without knowing the question, so it can't focus on the part that matters.

A **cross-encoder** reads query and document *together* and outputs one relevance score. It can see
that "Does the breaker re-open after a failed trial?" is answered by one specific sentence. Much more
accurate, but it must run once per (query, document) pair at query time, so it's far too slow for the
whole corpus. Hence two stages:

```
BM25 + vectors (fast, ~ms, whole corpus) ─► top 30 ─► reranker (slow, accurate) ─► top 5 ─► prompt
```

`llm_reranker` uses the LLM as the cross-encoder, grading all candidates in **one** structured call
(lesson 14), not 30 calls:

```python
class Grade(BaseModel):
    id: int
    score: int = Field(ge=0, le=10, description="0 = irrelevant, 10 = directly answers the query")

listing = "\n\n".join(f"[{i}] {h.chunk.citation}\n{h.chunk.text[:600]}" for i, h in enumerate(hits))
grades = generate_structured(client, model, [{"role": "user", "content": prompt}], Grades)
return sorted(hits, key=lambda h: by_id.get(hits.index(h), 0), reverse=True)   # stable: ties keep fused order
```

Details: each passage is truncated to 600 characters to bound the prompt; missing grades count as 0;
the sort is stable so ties preserve the RRF order; each hit records its `rerank` score in `signals`.

In production you'd use a dedicated reranker model (bge-reranker, Cohere Rerank, Jina): smaller,
faster and cheaper than a general LLM, typically 20-100 ms for 30 candidates. Reranking is usually the
single biggest precision improvement in a RAG pipeline after hybrid search. Its costs: added latency
on every query, and it can only reorder what the first stage found. If the right chunk isn't in the
top 30, no reranker can save it (lesson 19's debugging checklist starts there).

## 5. Query transformations

The user's message is often a poor search query. Each transformation adds an LLM call (latency and
cost) *before* retrieval starts, so measure (lesson 19) before keeping one.

- **Rewriting** (`rewrite_query`): turn "and what about the second one?" into a standalone query using
  the conversation. Essential for multi-turn RAG: without it, the retriever searches for "second one".
  The prompt asks to "keep key terms and identifiers verbatim", because a rewrite that paraphrases
  `ERR_CONFIG_404` destroys BM25's best signal.
- **Multi-query**: generate 3 phrasings, retrieve for each, fuse with RRF. Helps when the user's
  wording differs from the documents'.
- **HyDE** (hypothetical document embeddings): have the LLM write a *hypothetical answer*, and embed
  that instead of the question. Answers look more like documents than questions do, so they land closer
  in embedding space. The risk: a confidently wrong hypothetical retrieves documents about the wrong
  thing.
- **Decomposition**: split "compare X and Y" into two retrievals, one per entity.

In an agentic setup (lesson 17), the agent does many of these naturally: it rewrites queries and
searches again when results look off.

## 6. Assembling the context

Retrieval gives you ranked chunks; the prompt is what the model actually reads:

- **Deduplicate** overlapping chunks (the 1-line overlap from chunking), and **merge adjacent** chunks
  from the same file into one passage.
- **Order matters**: the best passages go at the start or end, not buried in the middle ("lost in the
  middle", lesson 13).
- **Budget tokens**: k × chunk size + instructions + history must fit, leaving room for the answer. 5
  chunks of ~300 tokens is a common starting point; more passages is not always better, as irrelevant
  ones distract.
- **Label every passage** with its citation so the model can cite it.
- **Instruct**: "answer only from the passages; cite [path:lines]; say if the answer isn't there." The
  last part is what keeps RAG from hallucinating when retrieval fails.

## Key takeaways

- BM25 weights rare terms, saturates repeats and normalises length; it nails exact terms and misses
  paraphrases.
- Hybrid search fuses BM25 and vector *ranks* with RRF: no calibration, robust, widely used.
- HNSW is a layered proximity graph searched greedily from the top; `ef_search` trades recall for
  latency.
- Rerank a few dozen first-stage candidates with a cross-encoder for precision; it can't recover what
  the first stage missed.
- Query rewriting is essential for multi-turn RAG; keep identifiers verbatim.
- Order, deduplicate, label and budget the passages; tell the model to admit when the answer isn't
  there.

## Exercises

1. Add multi-query retrieval with RRF across the query variants; measure it in lesson 19's benchmark.
2. Plug `HNSW` into `KnowledgeBase.vector()` above 50k chunks; compare recall and latency with brute
   force.
3. Implement HyDE and compare it with plain query embedding using a real embedding model.
4. Re-run the HNSW demo with `M=4` and `M=32`. How do build time, number of layers and recall at
   `ef_search=20` change?
5. Using `internals/bm25.py`, find a query and two documents where BM25 ranks the clearly less relevant
   document first. What does that tell you about lexical retrieval?

Next: [Lesson 19: RAG evaluation](19-rag-evaluation.md)

# Lesson 17: RAG foundations: chunking, embeddings, vector search

**Code:** [`rag/chunking.py`](../hermes_lite/rag/chunking.py) · [`rag/embeddings.py`](../hermes_lite/rag/embeddings.py) · [`rag/knowledge.py`](../hermes_lite/rag/knowledge.py) · [`tools/knowledge_tool.py`](../hermes_lite/tools/knowledge_tool.py) · **Tests:** `tests/test_rag.py`

```bash
uv run hermes-lite index docs/            # index this course's docs
uv run hermes-lite search "circuit breaker half-open"
uv run hermes-lite                        # the agent now has knowledge_search
```

Retrieval-augmented generation answers questions from *your* data: retrieve the relevant passages,
put them in the prompt, and have the model answer from them with citations. It's the most common
AI engineering system in industry, and the most common system-design interview question.

## Why RAG and not fine-tuning or long context?

| | RAG | Fine-tuning | Stuff everything in context |
|---|---|---|---|
| New/changing data | ✅ re-index in seconds | ❌ retrain | ✅ but cost per query |
| Citations / auditability | ✅ | ❌ | ⚠️ hard |
| Per-user access control | ✅ filter at retrieval | ❌ baked into weights | ⚠️ |
| Teaches style/format/skills | ❌ | ✅ | ❌ |
| Cost per query | low | lowest | high (and "lost in the middle") |

Rule of thumb: **RAG for knowledge, fine-tuning for behaviour**, long context for small, one-off
documents. They combine: fine-tune a model to use retrieved context well.

## The pipeline

```
INGEST (offline)                                    QUERY (online)
files ─► parse ─► chunk ─► embed ─► store           question ─► (rewrite) ─► retrieve top-N ─► (rerank) ─► top-k
                    │                 │  vectors                               │ BM25 + vectors
                    └─► BM25 index ◄──┘  + FTS5                                ▼
                       (SQLite)                         prompt = instructions + passages with citations + question ─► LLM ─► answer [cites]
```

## Chunking: where retrieval quality is decided

| Strategy | Good for | Risk |
|---|---|---|
| Fixed size + overlap | anything, quick baseline | cuts sentences and code in half |
| Recursive (paragraph → line → sentence) | prose | ignores document structure |
| **Structure-aware** (headings, functions) | docs, code | uneven sizes |
| Semantic (split where embedding similarity drops) | long unstructured text | slower, more knobs |
| Parent-child (retrieve small, return the bigger parent) | precise matching *and* full context | more storage, more complexity |

Our `chunk_file` is structure-aware: markdown splits at headings, Python at `def`/`class`, other
text at paragraphs, all packed to ~1,200 chars with line numbers for citations.

**Contextual chunk headers.** A chunk saying "run it with `--force`" is useless alone. We prefix
each chunk's indexed text with its file and heading path (`15-resilience.md | Circuit breaker`).
It's cheap and helps both BM25 and embeddings. (Anthropic's "contextual retrieval" goes further:
an LLM writes a one-sentence context per chunk.)

Size trade-off: small chunks match precisely but lose context; large ones keep context but dilute
the embedding and waste prompt tokens. 200-800 tokens is the usual range. **Tune it with the
lesson 19 benchmark, not by intuition.**

## Embeddings

An embedding model maps text to a vector so that similar meanings are close (cosine similarity).
These are *bi-encoders*: query and document are embedded **separately**, so documents can be
embedded once, ahead of time.

- **Normalise** vectors, and cosine similarity becomes a dot product (fast matrix multiply).
- **Never mix models.** Vectors from two models live in unrelated spaces. `KnowledgeBase` stores
  the embedder name and refuses to open an index built with another one: a real production bug
  class, prevented by 3 lines.
- **Dimensions** (384-3072): more is usually better and costs memory linearly. Matryoshka models
  let you truncate vectors with graceful quality loss.
- **Asymmetric queries**: some models want a prefix (`"search_query: "` vs
  `"search_document: "`, e.g. nomic). Read the model card.
- **Batch** embedding calls (`ProviderEmbedder` sends 64 texts per request).

Our default `HashingEmbedder` hashes words and character trigrams into 512 dimensions. It's
offline, free and deterministic (note `blake2b`, not Python's per-process randomised `hash()`),
but it only measures *surface overlap*. Lesson 19's benchmark shows it losing to BM25, and shows
why. For real semantic search: `HERMES_EMBEDDINGS=provider HERMES_EMBED_MODEL=nomic-embed-text`
with Ollama, both free.

## Vector search

`KnowledgeBase.vector()` is exact brute force: one matrix-vector product over all chunks plus
`argpartition` for the top n. That's ~10ms for 100k chunks with numpy, so **you probably don't
need a vector database** until millions of vectors. Beyond that, see HNSW in lesson 18.

Storage choices in interviews: **pgvector** (vectors in your existing Postgres, with joins and
filters and transactions; usually the right default), **dedicated stores** (Qdrant, Weaviate,
Milvus, Pinecone) for scale, filtering performance and managed ops, **FAISS** as a library.

## Agentic RAG

Instead of retrieving for every message ("naive RAG"), `knowledge_search` is a *tool*: the agent
decides when to search, reformulates bad queries, and searches several times for multi-part
questions. It costs more latency and needs a model that's good with tools. The tool is only
offered when the index is non-empty (`AIAgent.__init__`), so the model isn't tempted into
pointless calls.

## Exercises

1. Index this repo's `hermes_lite/` and ask the agent "where is the retry delay computed?".
2. Implement parent-child retrieval: index sections in small chunks, return the whole section.
3. Add a `metadata` column (author, date, ACL group) and filter on it before ranking.

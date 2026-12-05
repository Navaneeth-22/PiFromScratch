# Lesson 17: RAG foundations: chunking, embeddings, vector search

**Code:** [`rag/chunking.py`](../hermes_lite/rag/chunking.py) · [`rag/embeddings.py`](../hermes_lite/rag/embeddings.py) · [`rag/knowledge.py`](../hermes_lite/rag/knowledge.py) · [`tools/knowledge_tool.py`](../hermes_lite/tools/knowledge_tool.py) · **Tests:** `tests/test_rag.py`

```bash
uv run hermes-lite index docs/            # index this course's docs
uv run hermes-lite search "circuit breaker half-open"
uv run hermes-lite                        # the agent now has knowledge_search
```

Retrieval-augmented generation (RAG) answers questions from *your* data: retrieve the relevant
passages, put them in the prompt, and have the model answer from them with citations. It's the most
common AI engineering system in industry, and the most common system-design interview question.
This lesson builds the ingestion half (parse, chunk, embed, store) and basic retrieval; lesson 18
improves retrieval quality, and lesson 19 measures it.

## What you'll learn

- When RAG is the right tool, compared with fine-tuning and long context.
- The full ingest and query pipeline, and where each piece lives in the code.
- How structure-aware chunking works, line by line, and why chunking decides quality.
- What embeddings are, how the offline hashing embedder works, and why real models are better.
- How the index is stored and updated incrementally in SQLite.
- Brute-force vector search, and why you probably don't need a vector database yet.
- Agentic RAG: retrieval as a tool the agent decides to use.

## 1. Why RAG and not fine-tuning or long context?

| | RAG | Fine-tuning | Stuff everything in context |
|---|---|---|---|
| New/changing data | ✅ re-index in seconds | ❌ retrain | ✅ but cost per query |
| Citations / auditability | ✅ | ❌ | ⚠️ hard |
| Per-user access control | ✅ filter at retrieval | ❌ baked into weights | ⚠️ |
| Teaches style/format/skills | ❌ | ✅ | ❌ |
| Cost per query | low | lowest | high (and "lost in the middle") |

Rule of thumb: **RAG for knowledge, fine-tuning for behaviour**, long context for small, one-off
documents. They combine: fine-tune a model to use retrieved context well.

Why fine-tuning is bad at knowledge deserves a sentence: training adjusts weights to make text more
*likely*, which teaches patterns and style well but stores individual facts unreliably, gives no way
to cite where a fact came from, and goes stale the day after training. Retrieval keeps facts in a
database where they can be updated, filtered by user permissions, and quoted.

## 2. The pipeline

```
INGEST (offline)                                    QUERY (online)
files ─► parse ─► chunk ─► embed ─► store           question ─► (rewrite) ─► retrieve top-N ─► (rerank) ─► top-k
                    │                 │  vectors                               │ BM25 + vectors
                    └─► BM25 index ◄──┘  + FTS5                                ▼
                       (SQLite)                         prompt = instructions + passages with citations + question ─► LLM ─► answer [cites]
```

| Step | In this codebase |
|---|---|
| walk and parse files | `KnowledgeBase._iter_files`, `add_path` |
| chunk | `chunking.chunk_file` → `chunk_markdown` / `chunk_python` / `chunk_text` |
| embed | `embeddings.HashingEmbedder` or `ProviderEmbedder` |
| store | SQLite: `chunks` table (text + vector blob) + `chunks_fts` (BM25) |
| retrieve | `KnowledgeBase.bm25`, `.vector`, `.search` (hybrid, lesson 18) |
| generate with citations | the agent, via the `knowledge_search` tool and its system-prompt guidance |

## 3. Chunking: where retrieval quality is decided

You can't embed a whole 50-page document as one vector (it averages away every specific topic), and
you can't put every document in the prompt. So documents are split into **chunks**, each retrieved
independently. A chunk must be:

- **small enough** that a match means something, and that several fit in the prompt;
- **big enough** to make sense on its own;
- **cut at natural boundaries**: a heading, a function, a paragraph, not mid-sentence.

| Strategy | Good for | Risk |
|---|---|---|
| Fixed size + overlap | anything, quick baseline | cuts sentences and code in half |
| Recursive (paragraph → line → sentence) | prose | ignores document structure |
| **Structure-aware** (headings, functions) | docs, code | uneven sizes |
| Semantic (split where embedding similarity drops) | long unstructured text | slower, more knobs |
| Parent-child (retrieve small, return the bigger parent) | precise matching *and* full context | more storage, more complexity |

`chunk_file` is structure-aware and picks a strategy by file type: markdown splits at headings,
Python at top-level `def`/`class`, other text at paragraphs, and all of them pack lines into chunks of
up to ~1,200 characters (1,500 for Python) with start and end line numbers for citations.

### Markdown, step by step

```python
def chunk_markdown(text, source, max_chars=1200, overlap=1):
    lines = text.splitlines()
    in_code, boundaries = False, []
    for line in lines:
        if line.startswith("```"):
            in_code = not in_code
        boundaries.append(not in_code and bool(HEADING.match(line)))   # '# comment' in code isn't a heading
    for s, e in _sections(boundaries):
        m = HEADING.match(lines[s]) if boundaries[s] else None
        if m:
            level = len(m.group(1))
            path = [p for p in path if p[0] < level] + [(level, m.group(2).strip())]
        heading = " > ".join(t for _, t in path)
        out.extend(_pack(lines[s:e], s + 1, source, heading, max_chars, overlap))
```

1. **Mark boundaries**: every heading line starts a new section, *except* inside code fences, where
   `# install deps` is a shell comment, not a heading. Without the `in_code` flag, every code sample
   full of comments would be shredded.
2. **Track the heading path** with a stack: a `##` heading pops everything at level 2 or deeper and
   pushes itself, so a chunk under `### Half-open` inside `## Circuit breaker` gets the path
   `Lesson 15 > Circuit breaker > Half-open`.
3. **Pack** each section's lines into chunks (`_pack`): greedily add lines until the next would
   exceed `max_chars`, then start a new chunk that repeats the last `overlap` line(s), so a sentence
   spanning a cut appears in both chunks. A single line longer than `max_chars` still becomes its own
   chunk rather than being lost.

Here are the chunks produced for lesson 15's original text (citation, heading path, characters):

```
15-resilience.md:1-23  | Lesson 15: Resilience: ... | 1153
15-resilience.md:24-39 | Lesson 15: Resilience: ... > 1. Retry with exponential backoff and full jitter | 836
15-resilience.md:40-46 | Lesson 15: Resilience: ... > 2. Streaming changes the rules | 351
15-resilience.md:47-60 | Lesson 15: Resilience: ... > 3. Circuit breaker | 708
...
```

One chunk per section, each with a line range for citations and a heading path for context. Python
files get the same treatment at `def`/`class` boundaries, keeping decorators attached to the function
below them, with the function or class name as the heading.

### Contextual chunk headers

A chunk saying "run it with `--force`" is useless alone: run *what*? So what gets indexed isn't the
bare text but `embed_text`:

```python
@property
def embed_text(self):
    return f"{self.source} | {self.heading}\n{self.text}" if self.heading else f"{self.source}\n{self.text}"
```

The file name and heading path are prepended (`15-resilience.md | Lesson 15 > Circuit breaker`). It's
cheap and helps both BM25 (the heading's words become searchable) and embeddings (the vector captures
the topic, not just the local sentence). Anthropic's "contextual retrieval" goes further: an LLM
writes a one-sentence context per chunk at ingest time.

### Size trade-off

Small chunks match precisely but lose context; large ones keep context but dilute the embedding (one
vector for several topics) and waste prompt tokens. 200-800 tokens is the usual range. **Tune it with
the lesson 19 benchmark, not by intuition.**

## 4. Embeddings

An embedding model maps text to a vector (a list of a few hundred to a few thousand numbers) so that
texts with similar meanings are close together. "How do I reset my password?" and "I forgot my login
credentials" share almost no words but land near each other.

Closeness is measured by **cosine similarity**, the cosine of the angle between two vectors:

```
cos(a, b) = (a · b) / (|a| |b|)        1 = same direction, 0 = unrelated, -1 = opposite
```

If every vector is **normalised** to length 1, cosine similarity is just the dot product, so scoring a
query against every chunk is a single matrix-vector multiply. `normalize()` does this to every vector
at embedding time.

These are **bi-encoders**: query and document are embedded **separately**. That's what makes retrieval
fast: documents are embedded once at ingest; at query time only the question is embedded. (Lesson 18's
cross-encoder rerankers read query and document *together*, which is more accurate and far slower.)

Practical points:

- **Never mix models.** Vectors from two models live in unrelated spaces; comparing them returns
  numbers, not errors, so the bug is silent. `KnowledgeBase` stores the embedder's name in a `meta`
  table and refuses to open an index built with another one:
  ```python
  if stored and stored[0] != self.embedder.name:
      raise ValueError(f"Index was built with {stored[0]}, not {self.embedder.name}. Rebuild it with --rebuild.")
  ```
  A real production bug class, prevented by three lines.
- **Dimensions** (384-3072): more is usually better and costs memory linearly. Matryoshka models let
  you truncate vectors with graceful quality loss.
- **Asymmetric queries**: some models want a prefix (`"search_query: "` vs `"search_document: "`, e.g.
  nomic). Read the model card.
- **Batch** embedding calls: `ProviderEmbedder` sends 64 texts per request instead of one request per
  chunk, which matters when indexing 100,000 chunks.

### The offline `HashingEmbedder`

The default embedder uses no model at all, so the whole RAG pipeline runs offline, free, and in tests:

```python
def _features(self, text):
    words = WORD.findall(text.lower())
    grams = [w[i:i+3] for w in words if len(w) > 3 for i in range(len(w) - 2)]
    return words + [f"#{g}" for g in grams]       # words + character trigrams

def embed(self, texts):
    for row, text in enumerate(texts):
        for feature in self._features(text):
            h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
            sign = 1.0 if (h >> 63) & 1 else -1.0
            out[row, h % self.dim] += sign
        out[row] = np.sign(out[row]) * np.log1p(np.abs(out[row]))
    return normalize(out)
```

This is the **hashing trick**: each feature (a word, or a 3-letter piece of a longer word like `#cir`,
`#irc`, `#rcu`) is hashed to one of 512 positions, and that position gets +1 or −1.

- **Trigrams** give partial matching: "retry" and "retrying" share `#ret`, `#etr`, `#try`.
- **A stable hash** (`blake2b`) matters: Python's built-in `hash()` is randomised per process, so the
  same text would get different vectors in each run, and an index built yesterday would be garbage
  today.
- **Signed hashing** (the ±1) means two features colliding on one position tend to cancel rather than
  pile up, reducing collision bias.
- **`log1p`** dampens repeated words, like log-scaled term frequency: a chunk saying "retry" 10 times
  isn't 10× more about retries.

It only measures *surface overlap*, like a fuzzy keyword search, so it can't know that "car" and
"automobile" are related. Lesson 19's benchmark shows it losing to BM25, and shows why. For real
semantic search: `HERMES_EMBEDDINGS=provider HERMES_EMBED_MODEL=nomic-embed-text` with Ollama, both
free.

## 5. Storage and incremental indexing

Everything lives in one SQLite file (`~/.hermes-lite/knowledge.db`):

```sql
CREATE TABLE files (path TEXT PRIMARY KEY, sha TEXT NOT NULL);
CREATE TABLE chunks (id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL, start_line INTEGER, end_line INTEGER, heading TEXT, text TEXT NOT NULL,
    vector BLOB);                                   -- float32 bytes
CREATE VIRTUAL TABLE chunks_fts USING fts5(body, content='chunks', content_rowid='id', tokenize='porter unicode61');
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);   -- which embedder built this index
```

The same FTS5 machinery as lesson 8 provides keyword search; vectors are stored as raw `float32` bytes
next to the text (512 dimensions × 4 bytes = 2 KB per chunk).

Re-indexing a large folder after changing one file shouldn't re-embed everything, so `add_path` is
**incremental**:

```python
sha = hashlib.sha256(text.encode()).hexdigest()
row = self._conn.execute("SELECT sha FROM files WHERE path=?", (rel,)).fetchone()
if row and row[0] == sha:
    stats["unchanged"] += 1
    continue                                          # skip: content identical
stats["updated" if row else "added"] += 1
stats["chunks"] += self._replace_file(rel, sha, chunk_file(path, text, rel))
```

Each file's content hash is stored. Unchanged files are skipped; changed files have *all* their old
chunks deleted (from `chunks` and from the FTS index) and new ones inserted, inside one transaction;
files that disappeared from the folder are removed. Re-running `index` on an unchanged folder does
no embedding at all. Indexing this course's 28 frozen benchmark lessons prints:

```
{'added': 28, 'updated': 0, 'unchanged': 0, 'removed': 0, 'chunks': 188}
```

Hashing content (not modification times) means a `git checkout` that touches timestamps without
changing content costs nothing, and a file edited and reverted is correctly treated as unchanged.

## 6. Vector search

```python
def vector(self, query, n=20):
    if self._matrix is None:                                  # load all vectors once, cache in memory
        rows = self._conn.execute("SELECT id, vector FROM chunks WHERE vector IS NOT NULL ORDER BY id").fetchall()
        self._ids = [r[0] for r in rows]
        self._matrix = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
    scores = self._matrix @ self.embedder.embed([query])[0]  # cosine similarity for every chunk
    top = np.argpartition(-scores, min(n, len(scores) - 1))[:n]
    return [self._ids[i] for i in top[np.argsort(-scores[top])]]
```

Exact brute force: one matrix-vector product over all chunks, then `argpartition`, which finds the top
n in O(N) without sorting all N scores, and a sort of just those n. With numpy that's ~10 ms for 100k
chunks, so **you probably don't need a vector database** until millions of vectors. Beyond that, see
HNSW in lesson 18 and IVF and quantization in lesson 40.

The search output for "circuit breaker half-open" shows each hit's citation, heading path and which
retrievers found it:

```
15-resilience.md:47-60  Lesson 15 ... > 3. Circuit breaker              {'bm25_rank': 1, 'vector_rank': 1}
15-resilience.md:40-46  Lesson 15 ... > 2. Streaming changes the rules  {'bm25_rank': 4, 'vector_rank': 3}
```

Storage choices in interviews: **pgvector** (vectors in your existing Postgres, with joins, filters and
transactions; usually the right default), **dedicated stores** (Qdrant, Weaviate, Milvus, Pinecone) for
scale, filtering performance and managed ops, **FAISS** as an in-process library.

## 7. Generation with citations

Retrieval is half of RAG. The model must then answer *from* the passages and say which ones it used.
`knowledge_search` returns each hit with a citation:

```json
{"query": "circuit breaker half-open", "results": [
  {"citation": "15-resilience.md:47-60", "section": "Lesson 15 ... > 3. Circuit breaker",
   "text": "## 3. Circuit breaker ...", "signals": {"bm25_rank": 1, "vector_rank": 1}}]}
```

and the system prompt's knowledge guidance (lesson 5) tells the agent to "cite the passages you used as
[path:lines]. If the passages don't contain the answer, say so instead of guessing." That last
instruction matters: without it, models fill gaps from training data and present the guess as if it
came from your documents. Lesson 19 measures this as *faithfulness*.

Each passage is capped at 1,500 characters and `k` at 10, so a search can't flood the context.

## 8. Agentic RAG

There are two ways to wire retrieval into an LLM app:

- **Naive RAG**: retrieve for every user message and prepend the passages. Simple and predictable,
  but it retrieves even for "thanks!", can't fix a bad query, and does one search for a question that
  needs three.
- **Agentic RAG**: `knowledge_search` is a *tool*. The agent decides when to search, reformulates bad
  queries ("the description suggests: if results look off, search again with different wording"), and
  searches several times for multi-part questions.

Agentic RAG costs more latency (extra model round trips) and needs a model that's good with tools.
The tool is only offered when the index is non-empty (`AIAgent.__init__`), so the model isn't tempted
into pointless calls.

## Key takeaways

- RAG puts knowledge in a database you can update, filter and cite; fine-tuning shapes behaviour.
- Chunk at natural boundaries, keep line numbers for citations, and prefix each chunk with its
  file and heading path.
- Embeddings make similar meanings close; normalise them and cosine similarity is a dot product.
- Store which embedder built the index and refuse to mix models.
- Index incrementally by content hash.
- Brute-force vector search is fast enough for most corpora under a million chunks.
- Instruct the model to cite and to say when the passages don't contain the answer.

## Exercises

1. Index this repo's `hermes_lite/` and ask the agent "where is the retry delay computed?".
2. Implement parent-child retrieval: index sections in small chunks, return the whole section.
3. Add a `metadata` column (author, date, ACL group) and filter on it before ranking.
4. Change `max_chars` to 400 and to 3,000, re-index the benchmark corpus and run lesson 19's
   benchmark at each size. Which wins, and why?
5. Index a folder, edit one file, re-index, and check the stats show exactly one `updated`.

Next: [Lesson 18: Advanced retrieval](18-advanced-retrieval.md)

# Lesson 70: Vector databases in practice

**Code:** [`rag/vectordb.py`](../hermes_lite/rag/vectordb.py) · **Tests:** `tests/test_data.py` (vector database tests) · **Run:** `uv run python -m hermes_lite.data`

Lessons 17, 18 and 40 built vector **indexes**: brute force, HNSW, IVF, quantization, sharding. An index answers one
question: which stored vectors are nearest to this one? A vector **database** answers the questions production asks:
nearest among the documents *this user may see*, from *this tenant*, updated *this year*. It also handles a
document that was edited, a customer who asked to be deleted, and the migration of 50 million vectors to a new
embedding model without downtime.

These are the questions vector-database interview rounds focus on. "Pre-filtering or post-filtering?",
"How do you do multi-tenancy?" and "How do you change embedding models?" separate people who have run one from
people who have read about one. This lesson builds a small vector database (`rag/vectordb.py`, about 400 lines)
with the features that matter, measures the one that's most often gotten wrong, filtered search, and maps it all
onto pgvector, Qdrant, Pinecone, Weaviate and Milvus.

## What you'll learn

- The data model: points with ids, vectors and payloads, and why the payload carries more of the engineering than
  the vector does.
- Upserts, deletes, tombstones, fresh rows not yet in the index, and compaction.
- Filtered search: post-filtering, pre-filtering and filtered index traversal, measured across filter selectivities,
  and how databases choose between them.
- Multi-tenancy: a collection per tenant, a shared collection with a tenant filter, or partitions, and making
  cross-tenant leaks impossible.
- Re-embedding migrations behind aliases, measured on the course's retrieval benchmark.
- Choosing a vector database, and when you don't need one.

## 1. The data model

A **point** is an id, a vector and a **payload** (Qdrant's word; Pinecone says metadata, pgvector just has columns):

```python
Point("help/refunds#0", vector, {"doc_id": "help/refunds", "text": "...", "tenant": "acme",
                                  "groups": ["billing"], "public": False, "updated_at": "2026-04-13"})
```

The payload does most of the work: it's what you filter on (tenant, permissions, dates, source), what you delete by
(`doc_id`, `customer_id`), what you cite (title, URL), and often the text itself, so the database can return it
without a second lookup. Design it from the queries you need (lesson 68 §5 lists the fields every chunk needs).

`Collection` stores points in arrays, plus a **payload index** on chosen keyword fields (`index_fields=("tenant",)`):
an inverted index from each value to the rows that have it. Filters on indexed fields become set intersections
instead of a scan over every payload. Every real vector DB asks you to declare payload indexes for the same
reason: pgvector uses ordinary B-tree indexes on columns, and Qdrant has `create_payload_index`.

Filters are dicts, with the operators most databases offer:

```python
{"tenant": "acme", "year": {"gte": 2024}, "groups": {"any": ["eng", "ops"]}}
{"$or": [{"groups": {"any": user_groups}}, {"public": True}]}           # acl_filter(user_groups)
{"$not": {"status": "archived"}}
```

## 2. Writes: upserts, tombstones, fresh rows, compaction

**Upsert** inserts a new id or replaces an existing one. Like most vector databases, `Collection` doesn't overwrite
in place. It marks the old row as a **tombstone** and appends the new version, so a concurrent reader never sees a
half-written point, and the index structure (which refers to row positions) stays valid. `delete` and
`delete_where(filter)` also write tombstones. `delete_where({"doc_id": ...})` is how a re-synced document's old chunks
go, and `delete_where({"customer_id": ...})` is how an erasure request is honoured.

Tombstones cost memory and search time: they're skipped, but still stored and still sitting in index lists.
**Compaction** rewrites storage without them and rebuilds the index. Databases do this in the background (Qdrant's
optimizers, Milvus's compaction, Lucene's segment merges in Elasticsearch and OpenSearch), and it's why a
delete-heavy workload can show higher latency and memory than the live point count suggests.

**Fresh rows.** Building an ANN index is expensive, so new points aren't added to it one at a time. `Collection`
keeps rows added after the last `build_index` in a small unindexed tail and always brute-forces that tail in every
search. Milvus calls these growing segments, and every database has some version of this. It means a point is
searchable the moment it's written, and the index catches up later.

## 3. Filtered search: the part most people get wrong

Approximate search returns the nearest neighbours *overall*. Your query wants the nearest neighbours *that match a
filter*. There are three ways to combine them:

- **Post-filtering.** Ask the ANN index for the top *k* × `oversample`, then drop non-matching hits. It's simple, and
  it's how many teams start. When the filter is selective, most candidates fail it, and you return fewer than *k*
  results, or none.
- **Pre-filtering.** Find the matching rows first (via the payload index), then search exactly among only those. It
  has perfect recall, and the cost is proportional to the number of matches: cheap for selective filters, a full
  brute-force scan for broad ones.
- **Filtered traversal.** Walk the ANN index as usual but only score rows that match, widening the search until
  enough matches are found. Qdrant's filterable HNSW, Weaviate's ACORN and pgvector's iterative scans are all
  versions of this.

The demo uses 20,000 vectors in an IVF index, a `bucket` payload field, and range filters keeping 50% down to 0.1% of
the points. It measures recall@10 against the exact filtered answer, and the number of vectors scored, which is the
dominant cost of a search:

<!-- result: data | synthetic -->
> **Synthetic data.** Clustered random vectors (`synthetic_vectors`) with a uniform random filter field. Real
> embeddings and real filters are correlated (a tenant's documents cluster together), which changes these numbers.

```text
filter keeps  50%: recall (vectors scored)  post 0.81 (1,541)   filtered 0.81 (769)   pre 1.00 (10,033)   auto(filtered) 0.81 (769)
filter keeps  10%: recall (vectors scored)  post 0.40 (1,541)   filtered 0.61 (154)   pre 1.00 (2,004)   auto(pre) 1.00 (2,004)
filter keeps   1%: recall (vectors scored)  post 0.04 (1,541)   filtered 0.70 (61)   pre 1.00 (220)   auto(pre) 1.00 (220)
filter keeps 0.1%: recall (vectors scored)  post 0.00 (1,541)   filtered 1.00 (20)   pre 1.00 (20)   auto(pre) 1.00 (20)
```
<!-- /result -->

Read it column by column:

- **Post-filtering collapses** as the filter gets selective. On this synthetic data, recall is 0.81 at 50%, 0.40 at 10%, 0.04 at 1%, and
  nothing at 0.1%. The index found 40 near neighbours, and almost none of them were in the 1%. A bigger `oversample`
  delays the collapse but doesn't prevent it. In a multi-tenant system where each tenant has 1% of the data, post-
  filtering returns almost nothing. This is the most common vector-search bug in production RAG.
- **Pre-filtering is always exact**, and its cost tracks the number of matches: 220 vectors at 1%, but 10,033 (a
  brute-force scan of half the collection) at 50%.
- **Filtered traversal** is cheap at every selectivity but loses recall in the middle (0.61 at 10% on the synthetic
  data). The true
  filtered neighbours sit in IVF cells the query didn't probe, because nearer non-matching points pulled the probes
  elsewhere. Graph indexes have a similar problem when a filter disconnects the HNSW graph, which is why Qdrant adds
  extra edges per payload value and Weaviate built ACORN.
- **The planner** (`strategy="auto"`) estimates selectivity from the payload index and pre-filters below 20%
  matches. That gives perfect recall at 10%, 1% and 0.1% for at most 2,004 vectors scored, and uses filtered
  traversal for broad filters. Real databases do the same kind of cardinality-based planning (Qdrant switches to
  payload-index search below a threshold, and Postgres's planner chooses between the vector index and a B-tree
  index plus exact distance).

In an interview, the strong answer to "pre- or post-filtering?" is: post-filtering only for broad filters, and
pre-filtering or filtered traversal with a planner otherwise. Then measure recall per filter type on your own data,
because the right threshold depends on how your filters correlate with your vectors.

## 4. Multi-tenancy

Three designs, each used in production:

| Design | How | Good | Bad |
|---|---|---|---|
| collection (or index) per tenant | `docs_acme`, `docs_globex` | hard isolation, per-tenant deletion is dropping a collection, per-tenant tuning | thousands of collections strain most databases, and small tenants waste memory |
| shared collection, tenant filter | one collection, `tenant` in every payload, filtered on every query | scales to millions of tenants, simple operations | isolation depends on never forgetting the filter; needs a payload index and a selectivity-aware planner (§3) |
| partitions or namespaces | Pinecone namespaces, Milvus partition keys, Qdrant's tenant-aware sharding, Postgres partitioning | the database routes queries to one tenant's data | features and limits vary by product |

The usual answer: a shared collection with partitioning or tenant-aware sharding for the long tail of small tenants,
and dedicated collections for the few large or regulated tenants who pay for isolation.

With a shared collection, "never forget the filter" can't be a code-review rule. It has to be impossible to break.
`TenantView` wraps a collection for one tenant: every search, count and delete is ANDed with the tenant filter,
every write is stamped with the tenant, and writes to another tenant's ids are refused.

```python
acme = TenantView(shared, "acme")        # built from the authenticated identity, server-side
acme.search(query_vector, 5)             # can only ever see acme's points
```

<!-- result: data | synthetic -->
> **Synthetic data.** Three generated points in a shared collection.

```text
tenancy: acme's search returns ['a1', 'a2'] (globex's nearest point excluded); acme overwriting globex's id blocked: yes; acme count 2, globex count 1
```
<!-- /result -->

Globex's point is the closest to the query vector, and acme still can't see it. Without the check on ids, a tenant
could overwrite another tenant's point by guessing its id, so the view checks ownership on upsert. Add the same tests
to your own system: one tenant's queries never return another's points, and one tenant's writes never change
another's. Run them in CI.

## 5. Changing embedding models without downtime

You'll change embedding models: a better one comes out, you fine-tune your own, or you switch providers. Vectors from
different models live in different spaces, so you can't mix them in one index or compare them, and every stored
vector must be recomputed. The safe procedure:

1. Queries go to an **alias** (`kb`), never to a collection name.
2. Create `kb_v2` with the new model's dimensions. **Dual-write**: new and updated documents go to both collections.
3. **Backfill** `kb_v2` by re-embedding stored texts. This is why the text belongs in the payload, or at least in a
   store you can read in bulk.
4. **Evaluate** both on your golden query set (lesson 19) and gate on the result.
5. **Swap the alias** atomically. Keep `kb_v1` for rollback, then drop it after a while.

The demo migrates the course's frozen retrieval benchmark (lesson 19's 24 queries over 188 chunks) from a deliberately
weak 32-dimensional hashing embedder to the 512-dimensional one, gated on hit rate:

<!-- result: data | measured -->
```text
migration: 188 chunks re-embedded into kb_v2 while kb_v1 served; hit@5 on 24 benchmark queries 0.42 (32-dim) -> 0.92 (512-dim); alias 'kb' moved from kb_v1 to kb_v2, old collection kept for rollback
```
<!-- /result -->

Hit@5 goes from 0.42 to 0.92, the gate passes, and the alias moves. If the new model had been worse, the alias would
have stayed where it was. Queries never see a half-migrated index. Qdrant and Elasticsearch have collection aliases,
Pinecone and Milvus have aliases or namespaces, and with pgvector a view or a column swap in a transaction does the
same job.

Cost matters at scale. Re-embedding 50 million chunks of 400 tokens is 20 billion tokens: at a few cents per million
tokens that's hundreds to low thousands of dollars of API calls, or GPU-days for a self-hosted model. Budget the
backfill, run it at low priority, and pick models you won't need to replace every month.

## 6. Choosing a vector database

| Option | What it is | Choose it when |
|---|---|---|
| **No database**: numpy or FAISS in memory | brute force or an in-process index | up to about a million vectors, one process, rebuilt from a store (lesson 17 measured about 10 ms for 100k chunks) |
| **pgvector** (Postgres) | vectors as a column type, HNSW and IVF indexes, SQL filters and joins, transactions | the default for most teams: data stays next to your other data, permissions are joins, one less system to run. Good into the tens of millions of vectors |
| **Qdrant** | a dedicated vector DB (Rust), rich payload filtering, filterable HNSW, quantization | heavy filtering, multi-tenancy, self-hosting with good performance per node |
| **Pinecone** | fully managed, serverless | you don't want to run anything, and the pricing fits your scale |
| **Weaviate, Milvus** | dedicated, with hybrid search built in; Milvus targets billion scale | large deployments, built-in hybrid search and modules |
| **Elasticsearch / OpenSearch** | Lucene with vector fields | you already run it for keyword search, and want hybrid search (lesson 18) in one engine |
| **LanceDB, Chroma, turbopuffer** | embedded or object-storage-backed stores | local-first apps, prototypes, very large and cheap cold storage |

The questions that decide it: How many vectors, and how fast is that growing? How selective are your filters, and is
filtered recall good on your own data (§3)? How many tenants? Do you need hybrid keyword and vector search? Who
operates it? What does it cost per million vectors stored and per thousand queries? Start with pgvector or an
in-memory index, measure, and move when a number you track says so.

## Common mistakes

- **Post-filtering selective filters.** Tenants, permissions and date ranges silently return few or no results.
  Pre-filter or use filtered traversal with a planner, and measure recall per filter.
- **No payload index on filtered fields.** Every filtered query scans every payload.
- **Tenant isolation by convention.** One forgotten filter leaks data. Enforce it in a wrapper or the database, and
  test it in CI.
- **Not storing the text, or a pointer to it.** Re-embedding becomes a re-ingestion project.
- **Querying collection names instead of aliases.** Every migration becomes downtime.
- **Ignoring tombstones.** Delete-heavy workloads grow slower and bigger until compaction runs.
- **Choosing a database before measuring.** Most corpora fit in memory or in Postgres.

## Key takeaways

- A vector database is an index plus payloads, payload indexes, upserts with tombstones, filtered search, tenancy and
  aliases. The payload carries most of the engineering.
- Post-filtering collapses on selective filters: on the synthetic benchmark, recall@10 fell from 0.81 to 0.04 at 1%
  selectivity. Pre-filtering is exact, with cost proportional to the matches, and a selectivity-aware planner gets
  the best of both.
- Shared collections need tenant isolation that can't be forgotten: a scoped view or database-level enforcement,
  tested in CI.
- Change embedding models behind an alias: dual-write, backfill, evaluate, swap, keep the old collection for rollback.
  On the course benchmark, the gate saw hit@5 go from 0.42 to 0.92 before switching.
- Start with pgvector or in memory, and move when measured scale, filtering or tenancy needs say so.

## Interview questions

1. **Pre-filtering or post-filtering?** Post-filtering takes ANN results and drops non-matches, so recall collapses as
   the filter gets selective (a 1% tenant gets nearly nothing). Pre-filtering searches only matching rows: exact, with
   cost proportional to the matches. Filtered traversal walks the index scoring only matches. Use a planner that picks
   by estimated selectivity, and measure filtered recall on real filters.
2. **Design multi-tenant vector search for 10,000 customers.** A shared collection with a tenant payload index and
   tenant-aware sharding or partitions for the long tail, and dedicated collections for the largest or regulated
   tenants. Isolation enforced by a server-side scoped view or the database's namespaces, with CI tests for
   cross-tenant reads and writes. Per-tenant deletion via filter or by dropping the collection.
3. **How do you migrate to a new embedding model with no downtime?** Queries go through an alias. Create the new
   collection, dual-write, backfill from stored texts, evaluate on a golden set, swap the alias atomically, and keep
   the old collection for rollback. Budget the re-embedding cost.
4. **A user asks to be deleted. What happens in the vector DB?** `delete_where({"customer_id": ...})` writes tombstones
   for every chunk derived from their data, then compaction removes the data physically. Lineage has to map chunks to
   people, backups and old collections behind aliases need the same treatment, and the deletion is logged.
5. **Why does search get slower after a big delete?** Tombstoned points are still stored and still in index lists, so
   searches visit and skip them. Compaction or an index rebuild fixes it, and it's normally run in the background.
6. **pgvector or a dedicated vector DB?** pgvector by default: one system, SQL filters and joins for permissions,
   transactions, fine into the tens of millions of vectors. A dedicated DB when filtering performance, scale,
   multi-tenancy features or built-in hybrid search justify running another system, decided by measurements on your
   own data.

## Exercises

1. Add **HNSW** as a second index type to `Collection`, reusing `rag/hnsw.py`, and run the filtered-search benchmark
   with it. Where does filtered traversal lose recall on a graph?
2. Make the benchmark **correlated**: assign each vector's filter value from its cluster, as a tenant's documents would
   be. Rerun the table. Which strategy benefits?
3. Implement **dual-write** in `VectorDB`: `upsert("kb", points, also=["kb_v2"], embed_v2=...)` writes to the alias
   target and the new collection. Test that no update is lost during a backfill that runs at the same time.
4. Add **optimistic concurrency**: an upsert can carry the expected version of a point and fails if the stored version
   differs. Use it to stop two ingestion workers from overwriting each other's updates.
5. Port the benchmark to **pgvector** (Docker, `CREATE INDEX ... USING hnsw`, a `WHERE bucket < N` filter) and compare
   filtered recall with and without `SET hnsw.iterative_scan = relaxed_order` (pgvector 0.8 or later).

Next: [Lesson 71: Synthetic data, labelling and dataset hygiene](71-datasets.md)

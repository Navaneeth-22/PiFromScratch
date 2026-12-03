# Lesson 40: Retrieval at scale: compression, IVF and sharding

**Code:** [`rag/quantize.py`](../hermes_lite/rag/quantize.py), [`rag/ivf.py`](../hermes_lite/rag/ivf.py) · **Tests:** `tests/test_scaling.py` (`test_int8_*`, `test_pq_*`, `test_ivf_*`)

Lesson 18's HNSW index handles a few million vectors on one machine. Now take 100 million
documents with 1,024-dimension float32 embeddings: **400 GB of vectors**, before the graph
links. That doesn't fit in RAM on one ordinary machine, and every query has to touch it. This
lesson covers the three tools for that: **compress** the vectors, **search less** of them, and
**shard** across machines.

## Compression: fewer bytes per vector

| method | bytes (1024-d) | smaller by | idea |
|---|---|---|---|
| float32 | 4,096 | 1x | baseline |
| float16 | 2,048 | 2x | almost free |
| int8 | 1,024 | 4x | one byte per dimension, per-dimension scale |
| binary | 128 | 32x | one bit per dimension (the sign); Hamming distance |
| PQ, m=64 | 64 | 64x | each 16-d chunk replaced by the id of its nearest of 256 centroids |

**Scalar (int8)**: `code = round(x / scale)`, with `scale = max|x| / 127` per dimension. Recall
barely moves (0.98 in our benchmark below), so it's often the first thing to turn on.

**Binary**: keep only the sign bit. Distances become XOR + popcount, extremely fast. Quality depends
heavily on the embedding model: some are trained to survive binarisation, generic ones aren't.

**Product quantization (PQ)** is the workhorse of FAISS and many vector databases. Split each
vector into m sub-vectors; learn 256 centroids per sub-space with k-means; store each
sub-vector as one byte (its centroid's id). To search, build a small **distance table** per query
(m × 256 distances from the query's sub-vectors to every centroid). The distance to any stored
vector is then **m table lookups added together**: asymmetric distance computation (ADC).
`test_pq_compresses_and_rescoring_recovers_recall` checks that ADC equals the exact distance to
the reconstructed vector.

### Oversample, then rescore

Compressed distances are approximate, so the top 10 by compressed distance aren't quite the true
top 10. The fix: fetch **k × 10 candidates** from the compressed index, then re-rank just those
with full-precision vectors (kept on SSD or a cheaper storage tier). Measured on 20,000 synthetic
64-d vectors with overlapping clusters (`synthetic_vectors`), recall@10:

```
int8                         0.980   (4x smaller)
binary                       0.137   (32x)   + rescore top 100: 0.42
PQ m=16 (16 bytes)           0.599   (16x)   + rescore top 100: 0.986
```

Rescoring turns a 16x-smaller index from "unusable" into "near exact". Binary codes on data
that wasn't designed for them stay poor even with rescoring: **measure on your own data**
(lesson 19) before picking a method.

## IVF: search less of the data

HNSW is a graph. The other classic design is the **inverted file (IVF)**:

```
train:  k-means the vectors into nlist clusters ("coarse quantizer")
add:    append each vector to the list of its nearest centroid
search: find the nprobe nearest centroids to the query; scan only their lists
```

`nprobe` is the recall/latency dial. Same data, 128 lists:

```
nprobe   recall@10   fraction scanned
   1       0.50          1%
   4       0.65          4%
  16       0.83         17%
  32       0.92         32%
```

A true neighbour is missed only when it sits in a list the query didn't probe: near cluster
borders, which overlapping clusters make common. Real embeddings are more clustered than this
data, so you'd usually see better numbers. Rule of thumb: nlist ≈ √N to 4√N, then tune nprobe
against a recall target.

**IVF + PQ** (FAISS `IndexIVFPQ`) stores PQ codes in the lists: probe a few lists, score with
table lookups, rescore the best. That's how billion-vector search runs on a handful of machines.
`IVFIndex(nlist, pq=ProductQuantizer(...))` builds exactly that.

| | HNSW | IVF(-PQ) |
|---|---|---|
| recall at low latency | best | good, with rescoring |
| memory | high (vectors + graph) | low with PQ |
| inserts/deletes | incremental, deletes awkward | easy; retrain when data drifts |
| disk-friendly | not really (DiskANN is the disk-native graph) | yes, lists are contiguous |

## Sharding and replication

When one machine isn't enough:

- **Shard** the corpus into S parts (by hash of document id). A query goes to *all* shards in
  parallel (**scatter**), each returns its top k, and you merge them (**gather**). Latency is set
  by the slowest shard, so tail latency matters more as S grows.
- **Replicate** each shard R times for throughput and availability: queries per second scale with R.
- **Partition by tenant** when queries never cross tenants (each customer's documents): a query
  touches one shard, and isolation and deletion get easier.
- Keep **filters** (tenant, date, permissions) inside the index search (pre-filtering), not after
  it: post-filtering a top 10 can leave you with 0 results.

## The rest of the pipeline also has to scale

- **Embedding the corpus**: an offline batch job, run with lesson 37's runner or a batch API.
  Version your embeddings: changing the model means re-embedding everything (keep both indexes
  during the migration).
- **Incremental updates**: hash chunks (`KnowledgeBase` already skips unchanged ones) and only
  re-embed what changed.
- **Hybrid search at scale**: BM25 also shards by document. The RRF merge (lesson 18) runs
  after the gather step.
- **Cache** popular query embeddings and results (lesson 26).

## Interview questions

1. 500M documents, 768-d embeddings, p95 under 100 ms. Size the memory and propose an index.
2. Explain product quantization and why a query costs only m lookups per vector.
3. What does `nprobe` trade off? How would you pick it?
4. Pre-filtering vs post-filtering with metadata filters: what goes wrong with post-filtering?
5. You're switching embedding models. How do you migrate a live index without downtime?

## Exercises

1. Build IVF-PQ with rescoring and plot recall vs fraction scanned for nprobe 1-64.
2. Shard an `IVFIndex` across 4 "machines" (4 objects) with scatter-gather; check the results
   match the unsharded index exactly when every shard probes every list.
3. Try int8 and PQ on real embeddings of this repo's docs (`hermes-lite index docs`, provider
   embeddings) and compare with the synthetic numbers.

Next: [Lesson 41: Self-hosted inference: GPUs, batching and the KV cache](41-self-hosted-inference.md)

# Lesson 40: Retrieval at scale: compression, IVF and sharding

**Code:** [`rag/quantize.py`](../hermes_lite/rag/quantize.py), [`rag/ivf.py`](../hermes_lite/rag/ivf.py) · **Tests:** `tests/test_scaling.py` (`test_int8_*`, `test_pq_*`, `test_ivf_*`)

Lesson 18's HNSW index handles a few million vectors on one machine. Now take 100 million documents with
1,024-dimension float32 embeddings:

<!-- result: lesson40 | worked | ignore=100,000,000 1,024 32 16 128 -->
```
100,000,000 vectors × 1,024 dims × 4 bytes = 409.6 GB      (before any index structure)
HNSW links, M=16: ~32 neighbours × 4 bytes at layer 0 ≈ 128 B/vector = +12.8 GB
```
<!-- /result -->

That doesn't fit in RAM on an ordinary machine, and a brute-force query reads all 410 GB. Even at 50 GB/s
of memory bandwidth that's 8 seconds per query. There are three tools for this, and every large vector
database combines them:

1. **Compress** the vectors, so fewer bytes per vector.
2. **Search less** of them, by scanning only the likely region (IVF).
3. **Shard** across machines when one is still not enough.

Every number below comes from running the lesson's code on `synthetic_vectors(20_200, dim=64)`: 20,000
vectors to search and 200 held-out queries, with recall@10 measured against brute-force ground truth.

<!-- lesson-results: synthetic -->
> **Synthetic data.** Clustered Gaussian vectors, not real embeddings: the methods are real, but real embeddings
> are more clustered, so expect higher recall from IVF and binary codes on yours. Measure on your own data.

## What you'll learn

- How scalar (int8), binary and product quantization work, step by step, on real vectors.
- Why PQ distances cost only m table lookups, and why that is fast.
- Oversample-then-rescore: how a 16× smaller index gets 99% recall back.
- IVF: what `nlist` and `nprobe` do, measured, and where the misses come from.
- IVF-PQ: why rescoring can't fix what probing missed.
- Sharding: scatter-gather, tail latency, replication, tenant partitioning and filters.
- Sizing a real deployment, and the rest of the pipeline (embedding, migration, updates).

## 1. The recall/memory frontier

Here are the results in one table, before the mechanics. 64-d vectors, so float32 is 256 bytes:

<!-- result: lesson40 | synthetic | ignore=256 -->
> **Synthetic data.** `synthetic_vectors(20_200, dim=64)`; recall against brute force.

| Method | Bytes/vector | Smaller by | recall@10 | + rescore top 100 |
|---|---|---|---|---|
| float32 (exact) | 256 | 1× | 1.000 | |
| int8 | 64 | 4× | 0.984 | |
| PQ m=32 | 32 | 8× | 0.858 | 1.000 |
| PQ m=16 | 16 | 16× | 0.604 | 0.994 |
| binary | 8 | 32× | 0.142 | 0.451 |
| PQ m=8 | 8 | 32× | 0.311 | 0.787 |
<!-- /result -->

Three things to notice:

- int8 is almost free: a quarter of the memory for 1.6 points of recall, and no rescoring needed. That's why
  it's usually the first thing to turn on.
- PQ on its own looks bad (0.604), but with rescoring it is almost exact. Its *ranking* is rough while its
  *candidate set* is very good.
- At the same 8 bytes, PQ m=8 (0.787 rescored) beats binary (0.451) by a wide margin. The bits are the same;
  what matters is how they're spent.

## 2. Scalar quantization: int8

```python
class Int8Quantizer:
    def fit(self, x):
        self.scale = np.maximum(np.abs(x).max(axis=0), 1e-12) / 127.0   # one scale per dimension
    def encode(self, x):
        return np.clip(np.round(x / self.scale), -127, 127).astype(np.int8)
    def decode(self, codes):
        return codes.astype(np.float32) * self.scale
```

A worked example on dimension 0 of the data. Its largest absolute value is 4.8975, so
`scale = 4.8975 / 127 = 0.03856`. The first vector's first four values:

<!-- result: lesson40 | synthetic -->
> **Synthetic data.** `synthetic_vectors(20_200, dim=64)`; recall against brute force.

```
x        [ 1.1073   0.0859  -0.9263  -0.5285]
code     [   29        2      -23      -14 ]       1.1073 / 0.03856 = 28.71 → 29
decoded  [ 1.1183   0.0811  -0.9261  -0.5248]      29 × 0.03856 = 1.1183
```
<!-- /result -->

Rounding is off by at most half a step (`scale / 2`, about 0.019 here). Over all the data the mean absolute
error was 0.0101, against a mean |x| of 0.973: about 1%. Distances computed from decoded vectors stay very
close to the real ones, so the ranking barely changes (recall 0.984).

Two details matter in practice:

- **A scale per dimension, not one global scale.** Embedding dimensions have different ranges. One global
  scale would waste most of the 255 levels on the narrow dimensions.
- **Outliers set the scale.** One extreme value in a dimension stretches the step size for everyone. Real
  systems often clip at a percentile (say the 99.9th) instead of the max. Exercise 1.

## 3. Binary quantization

```python
def encode(self, x):  return np.packbits(x > 0, axis=1)         # 64 dims → 8 bytes
def hamming(...):     unpackbits(bitwise_xor(q, codes)).sum()   # XOR + popcount
```

Keep only the sign of each dimension. Distance becomes the **Hamming distance**: XOR the two bit strings and
count the 1s. CPUs do this in one instruction per 64 bits (`popcnt`), so it is the fastest distance there is.

It collapsed on this data: 0.142 recall, 0.451 after rescoring the top 100, and still only 0.825 after
rescoring the top 1,000. With 64 dimensions there are only 65 possible Hamming distances (0 to 64), so many
vectors tie, and the sign throws away all magnitude. Binary works when the vectors were *trained* for it:
embedding models built to survive binarisation, with 1,024+ dimensions so the bit count is high. Generic
embeddings, like these synthetic ones, don't survive it. This is the clearest case of the lesson 19 rule:
**measure on your own data**. The method that's best on a vendor's benchmark may be the worst on yours.

## 4. Product quantization, step by step

PQ (Jégou et al., 2011) is the workhorse of FAISS and most vector databases.

**Train.** Split each 64-d vector into m=16 sub-vectors of 4 dims. For each of the 16 sub-spaces, run k-means
with 256 centroids on the training vectors. You end up with 16 codebooks of 256 centroids each:
`codebooks.shape == (16, 256, 4)`. (That took 5.6 s on 20,000 vectors. Production systems train on a sample.)

**Encode.** For each sub-vector, store the index (0-255, one byte) of its nearest centroid in that
sub-space. The first vector became:

```
[180 240 170 120 144 24 80 85 152 161 73 34 208 168 104 244]      16 bytes instead of 256
```

**Decode** (to see what was lost): concatenate centroid 180 of codebook 0, centroid 240 of codebook 1, and so
on. The reconstruction error averaged 8.64 in squared distance, against an average squared length of 95.2, so
about 9% of each vector's energy is lost. That's much coarser than int8, which explains the raw recall of
0.604.

**Search with asymmetric distance computation (ADC).** The query is *not* quantized. For each query, compute a
distance table: for each of the 16 sub-spaces, the squared distance from the query's sub-vector to all 256
centroids, `tables.shape == (1, 16, 256)`. The distance to any stored vector is then:

```python
sum(tables[q, j, codes[v, j]] for j in range(m))     # 16 lookups and 16 adds
```

Checked on stored vector 7 against query 0:

<!-- result: lesson40 | synthetic -->
> **Synthetic data.** `synthetic_vectors(20_200, dim=64)`; recall against brute force.

```
ADC (16 table lookups)                 146.508
exact distance to the decoded vector   146.508      identical, by construction
true distance to the original vector   149.529      the PQ approximation error
```
<!-- /result -->

ADC is *exact* for the reconstructed vector. All of the error comes from encoding, none from the lookup trick
(`test_pq_compresses_and_rescoring_recovers_recall` checks this equality).

**Why it's fast.** A full distance is d multiply-adds over 4d bytes. ADC is m lookups over m bytes. For
1,024-d vectors with m=64, that's 64 lookups instead of 1,024 multiply-adds, and 64 bytes of memory traffic
instead of 4,096. Memory bandwidth is the real bottleneck in vector search, so the 64× smaller read matters
more than the fewer operations. Building the table costs 256 × d multiply-adds, the same as 256 full distance
computations, paid once per query and spread over millions of vectors.

**The m knob.** More sub-spaces mean more bytes and finer quantization: m=8 → 0.311, m=16 → 0.604,
m=32 → 0.858 raw. Each sub-space keeps 256 centroids, because a code has to fit in one byte.

## 5. Oversample, then rescore

```python
def rescore(candidates, data, queries, k):
    for q, ids in zip(queries, candidates):
        d = ((data[ids] - q) ** 2).sum(1)      # exact distances, but only for these few ids
        out.append(ids[np.argsort(d)[:k]])
```

Fetch more candidates than you need from the compressed index, then re-rank just those with the
full-precision vectors. For PQ m=16:

<!-- result: lesson40 | synthetic -->
> **Synthetic data.** `synthetic_vectors(20_200, dim=64)`; recall against brute force.

| Candidates fetched | recall@10 after rescore |
|---|---|
| 10 (no rescore) | 0.604 |
| 20 | 0.807 |
| 50 | 0.967 |
| 100 | 0.994 |
| 200 | 1.000 |
<!-- /result -->

Why this works: PQ's errors *reorder* neighbours that are close together, but they rarely push a true top-10
neighbour out of the top 100. Rescoring 100 candidates costs 100 full distances per query. Against 20,000 (or
100 million) vectors, that's nothing.

The full vectors still have to live somewhere, but not in RAM. Keep the compressed index in memory and the
full vectors on NVMe SSD. Rescoring 100 candidates of 4 KB each is 100 random reads, which a modern NVMe
drive serves in about a millisecond when issued in parallel. That's the architecture behind DiskANN-style and
"quantized + SSD" deployments: RAM is sized for the codes, and disk holds the truth.

## 6. IVF: search less of the data

HNSW (lesson 18) is a graph. The other classic design is the **inverted file**, `ivf.py`:

```
train:   k-means all vectors into nlist clusters (the "coarse quantizer")
add:     append each vector's id to the list of its nearest centroid
search:  rank centroids by distance to the query; scan only the nprobe nearest lists
```

With `nlist=128` on 20,000 vectors, the lists held 90 to 354 vectors (median 126). k-means doesn't produce
equal clusters, which matters for latency because a query that probes a big list scans more. Sweeping
`nprobe`:

<!-- result: lesson40 | synthetic -->
> **Synthetic data.** `synthetic_vectors(20_200, dim=64)`; recall against brute force.

| nprobe | recall@10 | Data scanned |
|---|---|---|
| 1 | 0.596 | 0.9% |
| 2 | 0.660 | 1.9% |
| 4 | 0.724 | 3.8% |
| 8 | 0.792 | 7.7% |
| 16 | 0.872 | 15.6% |
| 32 | 0.940 | 30.4% |
| 64 | 0.988 | 57.5% |
| 128 | 1.000 | 100% |
<!-- /result -->

**Where the misses come from.** A true neighbour is found exactly when its list is among the probed ones.
Measuring where each true neighbour's list ranks among the query's nearest centroids:

<!-- result: lesson40 | synthetic -->
> **Synthetic data.** `synthetic_vectors(20_200, dim=64)`; recall against brute force.

```
true neighbour's list is the query's nearest centroid:   59.6%
...within the 4 nearest:   72.4%     ...16 nearest: 87.2%     ...32 nearest: 94.0%
```
<!-- /result -->

These match the recall column exactly, because within a probed list the scan is exact (no compression yet).
The misses are neighbours sitting across a cluster border. This data has deliberately overlapping clusters,
so borders are everywhere. Real embeddings tend to be more clustered, and the curve rises faster. The rule of
thumb is `nlist` ≈ √N to 4√N (√20,000 ≈ 141, so 128 is at the low end). Then you tune `nprobe` against a recall
target on *your* queries.

## 7. IVF-PQ: combining the two

Store PQ codes in the lists instead of raw vectors (FAISS's `IndexIVFPQ`). `IVFIndex(nlist, pq=...)` does
this: within the probed lists it scores with ADC. Fetch 100 candidates, then rescore:

<!-- result: lesson40 | synthetic -->
> **Synthetic data.** `synthetic_vectors(20_200, dim=64)`; recall against brute force.

| nprobe | IVF-PQ raw | IVF-PQ + rescore | IVF exact (from section 6) |
|---|---|---|---|
| 8 | 0.560 | 0.792 | 0.792 |
| 16 | 0.584 | 0.872 | 0.872 |
| 32 | 0.598 | 0.938 | 0.940 |
<!-- /result -->

The rescored column reaches the exact-IVF column but never passes it. The two errors are separate:

- **Probe error**: the neighbour's list wasn't scanned. Nothing later can recover it, because it was never a
  candidate. Only a larger `nprobe` fixes it.
- **Quantization error**: the neighbour was scanned but ranked too low. Rescoring fixes it.

When tuning, look at which error dominates. If rescored recall equals exact-IVF recall (as here), raise
`nprobe`. If it falls well below, fetch more candidates or use a bigger m.

| | HNSW | IVF(-PQ) |
|---|---|---|
| recall at low latency | best | good, with rescoring |
| memory | high (vectors + graph links) | low with PQ |
| inserts | incremental | append to a list: easy |
| deletes | awkward (graph repair) | remove from a list: easy |
| data drift | fine | centroids go stale; retrain periodically |
| on disk | poor (random hops); DiskANN is the disk-native graph | good: each list is one contiguous read |
| sharding | per-shard graphs | per-shard, or lists spread across machines |

## 8. Sharding and replication

When the compressed index still won't fit on one machine, or one machine can't serve the query rate:

**Shard** the corpus into S parts, usually by a hash of the document id so the parts stay balanced. A query
goes to *all* shards in parallel (**scatter**), each returns its local top k, and a coordinator merges them
(**gather**). With exact search per shard, the merged result is exactly the global top k (exercise 2), because
any global top-k item is in the top k of its own shard.

**Tail latency grows with S.** The query waits for the slowest shard. If each shard's latency exceeds its p99
1% of the time, a query fanning out to S shards is slow whenever *any* shard is:

<!-- result: lesson40 | worked | ignore=0.99 -->
```
P(query slow) = 1 − 0.99^S
S = 1: 1%      S = 10: 9.6%      S = 20: 18.2%      S = 100: 63.4%
```
<!-- /result -->

With 20 shards, the query's p99 is roughly each shard's p99.95. Fixes: fewer, bigger shards; **hedged
requests** (if a shard hasn't answered by its p95, send the same request to a replica and take whichever
answers first); and returning partial results when one shard is late, if the product can tolerate it.

**Replicate** each shard R times. Replicas add throughput (QPS scales with R) and availability (losing a
machine loses one replica, not a slice of the corpus). Sharding is for *size*, replication is for *load*.

**Partition by tenant** when queries never cross tenants, as with each customer's own documents. Then a query
touches one shard instead of all S, which avoids the fan-out problem entirely. Isolation gets stronger and
"delete this customer's data" becomes "drop a partition". Big tenants may need their own shards, and small
ones can share.

**Filter inside the search, not after it.** "Only documents this user can see" or "only 2026 documents" must
be applied while searching. Post-filtering fails badly. Say the filter matches 1% of documents and you take
the top 10, then filter: you get 10 × 0.01 = 0.1 results on average, usually zero. Pre-filtering (searching
only matching vectors) or filter-aware traversal is how vector databases handle it. For tenancy and
permissions this is also a security requirement: lesson 22's rule that access control can't depend on what
the model sees applies to retrieval too.

## 9. Sizing a real deployment

Back to the opening: 100M vectors, 1,024-d.

<!-- result: lesson40 | worked | ignore=410 13 64 16 100 -->
| Layout | RAM for vectors | Notes |
|---|---|---|
| float32 + HNSW | 410 GB + 13 GB links | several large machines |
| int8 + HNSW | 102 GB + 13 GB | one large machine, no rescoring |
| IVF-PQ m=64 (16-d sub-vectors) | 6.4 GB codes + 0.8 GB ids | one ordinary machine |
| ... + full vectors for rescoring | 410 GB on NVMe, not RAM | ~100 random reads per query |
<!-- /result -->

IVF-PQ with SSD rescoring cuts RAM about 60×. Recall comes from tuning `nprobe` and the oversampling factor
against a labelled query set, using lesson 19's evaluation.

## 10. The rest of the pipeline also has to scale

- **Embedding the corpus** is an offline batch job: lesson 37's runner, or a provider's batch API at a
  discount. 100M chunks at 1,000 embeddings per second is about 28 hours, so plan for it.
- **Version your embeddings.** Vectors from different models aren't comparable. Changing models means
  re-embedding everything. Migrate without downtime: build the new index alongside the old one, dual-write new
  documents, run both on shadow traffic and compare recall, switch reads over, then delete the old index.
- **Incremental updates.** `KnowledgeBase` stores a SHA-256 per file and skips unchanged files. At scale, do the
  same per chunk so editing one paragraph doesn't re-embed a whole book.
- **Hybrid search at scale.** BM25 shards by document the same way. The RRF merge (lesson 18) runs after the
  gather step. Note that BM25's IDF statistics differ per shard. Large systems either share global term
  statistics or accept small scoring differences between shards.
- **Cache** popular query embeddings and results (lesson 26). Query traffic is heavily skewed toward a few
  popular queries.

## Common mistakes

- **Picking a method from a benchmark instead of your data.** Binary got 0.142 on this lesson's synthetic vectors. On embeddings trained for
  it, it does far better. Only your own data tells you which case you're in.
- **Compressing without rescoring.** PQ alone (0.604) looks useless, while PQ plus a 100-candidate rescore
  (0.994) is nearly exact.
- **Tuning the wrong knob.** If IVF-PQ rescored recall already equals exact-IVF recall, more candidates or a
  bigger m won't help. Only `nprobe` will.
- **One global int8 scale, or max-based scales on data with outliers.** Most of the 255 levels go to waste.
- **Post-filtering.** Top 10, then filter, gives empty results for selective filters and leaks for permissions.
- **Ignoring tail latency when sharding.** 20 shards make a 1-in-100 slow shard into a 1-in-5 slow query.
- **Never retraining IVF centroids.** As the data drifts, lists become unbalanced and recall falls with no one
  noticing.
- **Mixing embedding versions in one index.** Distances between vectors from different models mean nothing.

## Key takeaways

- At scale the problem is bytes: 100M × 1,024-d float32 is 410 GB. Compress, search less, then shard.
- int8: 4× smaller, about 1.6 points of recall lost, no rescoring needed. PQ: 16-64× smaller, rough ranking but
  an excellent candidate set.
- Oversample, then rescore with full vectors from SSD: on the synthetic vectors, PQ m=16 goes from 0.604 to 0.994 recall with 100
  candidates.
- IVF's `nprobe` trades recall for data scanned. Misses are neighbours across cluster borders, and only more
  probes recover them.
- IVF-PQ has two separate errors, probe and quantization, and each has its own fix.
- Shard for size, replicate for load, partition by tenant when you can, and filter inside the search.
- Scatter-gather multiplies tail latency: 1 − 0.99^S of queries hit a slow shard.

## Interview questions

1. **500M documents, 768-d embeddings, p95 under 100 ms. Size the memory and propose an index.** float32 is
   500M × 3 KB = 1.5 TB. int8 is 384 GB. IVF-PQ with m=96 (8-d sub-vectors) is 48 GB of codes plus about 4 GB
   of ids, so it fits on one or two machines. Keep full vectors on NVMe for rescoring. Shard by document hash
   to 4-8 shards with replicas sized for QPS, use hedged requests for the tail, and tune `nprobe` and
   oversampling against a recall target on labelled queries.
2. **Explain product quantization and why a query costs only m lookups per vector.** Split vectors into m
   sub-vectors, learn 256 centroids per sub-space, store each sub-vector as a one-byte centroid id. Per query,
   precompute an m × 256 table of distances from the query's sub-vectors to all centroids. The distance to a
   stored vector is the sum of m table entries chosen by its codes. That is exact for the reconstructed vector.
3. **What does `nprobe` trade off, and how would you pick it?** More probes scan more data (latency, cost) and
   miss fewer neighbours near cluster borders. Pick it by sweeping on held-out queries with ground truth: the
   smallest `nprobe` that meets the recall target at your p95 latency budget.
4. **Pre-filtering vs post-filtering: what goes wrong with post-filtering?** You take the top k and then
   filter, so a filter matching 1% of documents leaves about 0.01k results, usually none. For permission filters
   it also means unauthorised documents passed through the pipeline. Filter during the search.
5. **You're switching embedding models. How do you migrate a live index without downtime?** Build the new index
   in parallel (a batch re-embed), dual-write new and changed documents to both, evaluate the new index on
   shadow traffic and labelled queries, switch reads over gradually, keep the old index for rollback, then
   delete it.
6. **Your IVF-PQ index has 0.85 recall. Rescoring more candidates doesn't help. Why?** The misses are probe
   errors: the true neighbours are in lists that weren't scanned, so they never became candidates. Raise
   `nprobe` (or, with drift, retrain the centroids).
7. **Why does sharding hurt p99 latency, and what can you do?** The query waits for the slowest of S shards, so
   P(slow) = 1 − (1 − p)^S. Use fewer, bigger shards, hedged requests to replicas, tenant partitioning to avoid
   fan-out, and partial results if the product allows them.

## Exercises

1. Change `Int8Quantizer.fit` to clip at the 99.9th percentile of |x| instead of the max. Add a few extreme
   outliers to the data and compare recall of both versions.
2. Shard the 20,000 vectors across 4 "machines" (4 arrays, by id hash) with exact search per shard and a merge
   step. Check that the result equals global exact search. Then use one `IVFIndex` per shard: does it still
   match, and why not?
3. Build IVF-PQ with rescoring and plot recall against data scanned for `nprobe` 1-64 and oversampling factors
   2×, 5× and 10×. Find the cheapest setting with recall ≥ 0.95.
4. Simulate tail latency: draw per-shard latencies from a log-normal distribution, compute the p99 of the max
   over S = 1, 10 and 50 shards, then add hedging at the p95 and measure again.
5. Try int8 and PQ on real embeddings of this repo's docs (`hermes-lite index docs` with provider embeddings)
   and compare with the synthetic numbers. Does binary do better on real embeddings?

Next: [Lesson 41: Self-hosted inference: GPUs, batching and the KV cache](41-self-hosted-inference.md)

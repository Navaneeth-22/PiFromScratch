# P8: Maths and numpy for AI engineers

**Time:** about 40 minutes · **Practice:** [`prereqs/exercises/p8_math.py`](../../prereqs/exercises/p8_math.py) · **Check:** `uv run pytest prereqs/tests/test_p8_math.py`

You don't need calculus to build AI systems, but four ideas come up constantly:
- **vectors and cosine similarity**: embeddings and retrieval, lessons 17–18 and 40
- **softmax and temperature**: how models pick tokens, lessons 1 and 13
- **log-probabilities**: perplexity, scoring, calibration, lessons 13 and 53
- **basic statistics**: latency percentiles, confidence intervals and A/B tests, lessons 19, 43 and 52

numpy is how you compute all of them quickly. This module gives you the working minimum.

**Skip test:** if you can write cosine similarity with numpy, explain why softmax subtracts the max, and say what p95
latency means, do the practice file and move on.

## 1. numpy arrays

```python
import numpy as np

v = np.array([1.0, 2.0, 2.0])
m = np.array([[1, 0], [0, 1], [3, 4]], dtype=float)   # 3 rows x 2 columns
m.shape            # (3, 2)
v * 2              # elementwise: [2, 4, 4]: no loop
v @ v              # dot product: 9.0
np.linalg.norm(v)  # length: 3.0
m.sum(axis=1)      # per row: [1, 1, 7];  axis=0 is per column
m[m > 1]           # boolean mask: [3, 4]
np.argsort(-v)[:2] # indices of the 2 largest values
```

**Broadcasting**: operations between shapes that line up stretch the smaller one automatically.
`m / m.sum(axis=1, keepdims=True)` divides each row by its own sum. `keepdims=True` keeps the shape `(3, 1)` so it
lines up with `(3, 2)`. Replacing Python loops with array operations is often 100x faster.

## 2. Vectors and cosine similarity

An embedding model turns text into a vector (often 384–3072 numbers) so that similar meanings point in similar
directions. **Cosine similarity** measures the angle between vectors: 1 means the same direction, 0 unrelated, and
-1 opposite.

```text
cosine(a, b) = (a · b) / (|a| |b|)
```

If you **normalize** every vector to length 1 first, cosine is just the dot product. Then ranking a whole matrix of
document vectors against a query is one matrix-vector product, `scores = docs @ query`, followed by `argsort`.
That's the core of vector search (lesson 17). Guard against all-zero vectors, which have no direction and would
divide by zero.

## 3. Softmax and temperature

A model outputs a score (logit) for every token in its vocabulary. **Softmax** turns scores into probabilities:

```text
p_i = exp(x_i / T) / sum_j exp(x_j / T)
```

- **Temperature** `T` reshapes the distribution. Low T (0.2) sharpens it toward the top token, giving more
  deterministic output. High T (1.5) flattens it, giving more random output.
- `exp(1000)` overflows to infinity, so real implementations subtract the maximum score first. The result is
  mathematically identical and numerically safe.

## 4. Log-probabilities and perplexity

The probability of a whole sequence is the product of its tokens' probabilities, which quickly becomes too small for
floating point. So we add logs instead: `log P(sequence) = sum(log p_token)`.

**Perplexity** = `exp(-mean(log p_token))` is "how many options the model was effectively choosing between" per
token. A model that gives every token probability 0.25 has perplexity 4. Lower means less surprised. **Negative
log-likelihood** (the loss models are trained on, and the calibration metric in lesson 53) is the same quantity
without the exp.

## 5. Statistics you'll use every week

- **Percentiles.** Latency is never reported as a mean alone, because a few slow requests hide in averages. p50 (the
  median) is the typical request, and p95 or p99 is what your unluckiest users wait.
  `np.percentile(latencies, 95)`. SLOs (lesson 43) are written in percentiles.
- **Confidence intervals.** An eval score of 0.82 on 50 examples is uncertain. A 95% interval for a mean is roughly
  `mean ± 1.96 × std / sqrt(n)`, using the sample standard deviation (`np.std(x, ddof=1)`). If two systems'
  intervals overlap heavily, you haven't shown that one is better. Lessons 19 and 52 build on this with bootstrap
  and proper A/B tests.
- **Seeds.** `rng = np.random.default_rng(0)` gives reproducible randomness, so experiments and tests repeat exactly.

## 6. Attention in one line

Lesson 13 opens up a transformer. Its central operation is scaled dot-product attention. Each query vector is
compared with every key vector, and the scores are divided by `sqrt(d)` so they don't grow with dimension:

```python
scores = q @ k.T / np.sqrt(q.shape[1])   # (n x d) @ (d x m) -> n x m
weights = softmax(scores)                # each row sums to 1: how much each query attends to each key
```

If you can follow those shapes, you can follow the lesson.

## Practice

Open `prereqs/exercises/p8_math.py` and write:
- cosine similarity with a zero-vector guard
- row normalization by broadcasting
- top-k search
- a numerically stable softmax with temperature
- sequence log-probability and perplexity
- attention scores
- a latency summary
- a 95% confidence interval

```bash
uv run pytest prereqs/tests/test_p8_math.py -v
```

## Key takeaways

- Think in arrays: elementwise operations, `@`, `axis=`, broadcasting with `keepdims`.
- Normalized embeddings make cosine similarity a dot product; search is a matrix product plus `argsort`.
- Softmax with temperature turns scores into probabilities; subtract the max for stability.
- Work in log-probabilities; perplexity is `exp(-mean log p)`.
- Report percentiles, not just means, and put confidence intervals on eval scores.

Next: [P9: SQL in 40 minutes](p9-sql.md)

# P8: Maths and numpy for AI engineers

**Time:** about 60 minutes · **Practice:** [`prereqs/exercises/p8_math.py`](../../prereqs/exercises/p8_math.py) · **Check:** `uv run pytest prereqs/tests/test_p8_math.py`

You don't need a calculus course to build AI systems, but six ideas come up constantly:
- **vectors and cosine similarity**: embeddings and retrieval, lessons 17–18 and 40
- **softmax and temperature**: how models pick tokens, lessons 1 and 13
- **log-probabilities**: perplexity, scoring, calibration, lessons 13 and 53
- **basic statistics**: latency percentiles, confidence intervals and A/B tests, lessons 19, 43 and 52
- **gradients**: how every model is trained, from fine-tuning (25) to classifiers (53) and DP-SGD (66)
- **distributions and sampling**: noise, the bootstrap and random sampling, lessons 19, 40, 66 and 67

numpy is how you compute all of them quickly. This module gives you the working minimum.

**Skip test:** if you can write cosine similarity with numpy, explain why softmax subtracts the max, say what p95
latency means, write one step of gradient descent for logistic regression and explain what a bootstrap interval is,
do the practice file and move on.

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

## 7. Gradients and gradient descent

Training a model means finding weights that make a **loss** (a single number: how wrong the model is) small. You
can't solve for them directly, so you walk downhill.

- The **derivative** of a function is its slope: how much the output changes per tiny change in the input. For
  `f(w) = w²` the slope at `w = 3` is `6`, written `f'(w) = 2w`.
- A model has many weights, so the slope becomes a vector of them, one per weight: the **gradient**, `∇L`. It points
  in the direction the loss grows fastest.
- **Gradient descent** steps the other way, scaled by a **learning rate** `lr`:

```text
w ← w − lr × ∇L(w)
```

Too small a learning rate and training crawls; too large and the loss bounces around or blows up to `nan`. That
trade-off is most of what "the learning rate" means in lesson 25's fine-tuning settings.

**Logistic regression**, the classifier you'll train in lessons 26, 53 and 66, is the smallest real example. It
predicts a probability `p = sigmoid(X @ w)`, where `sigmoid(z) = 1 / (1 + exp(−z))` squashes any number into
(0, 1). Its loss is the mean negative log-likelihood (section 4) of the true labels, and its gradient has a
famously short form:

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def logreg_grad(w, X, y):            # X: n x d features, y: n labels in {0, 1}
    p = sigmoid(X @ w)               # predicted probability for every row
    return X.T @ (p - y) / len(y)    # each row pushes w by (error) x (its features)

w = np.zeros(X.shape[1])
for _ in range(500):
    w -= 0.5 * logreg_grad(w, X, y)
```

Three ideas build on this later:
- **Stochastic (mini-batch) gradient descent.** Real datasets are too big to compute the full gradient every step,
  so each step uses a random batch. It's noisier but far cheaper, and it's what every training loop does.
- **Per-example gradients.** `(p - y)[:, None] * X` is one gradient row per example. DP-SGD (lesson 66) clips each
  row to a maximum length before summing, so no single person's data can move the model much.
- **Checking a gradient numerically.** If you derive a gradient by hand, check it: nudge each weight by a tiny `h`
  and measure the change in loss, `(L(w + h) − L(w − h)) / 2h`. If that disagrees with your formula, your formula
  is wrong. Autograd libraries (PyTorch) compute gradients for you, but this check is how their tests work.

## 8. Distributions and sampling

A **distribution** says how likely each value of something random is. Two matter most:

- **The normal (Gaussian) distribution**, the bell curve, set by its mean `μ` and standard deviation `σ`. About 68%
  of values land within 1σ of the mean, 95% within 2σ (1.96σ exactly, the number in section 5's interval) and
  99.7% within 3σ. `rng.normal(0, sigma, size)` draws from it. Averages of many independent things are close to
  normal whatever the things are (the **central limit theorem**), which is why the `mean ± 1.96 × SE` interval works.
- **The Bernoulli distribution**, a weighted coin: 1 with probability `q`, otherwise 0. `rng.random(n) < q` flips
  `n` of them at once. That one line is how you sample a random subset where every row is kept independently with
  probability `q` (DP-SGD's Poisson sampling, lesson 66).

Three facts about noise you'll use:
- **Variances add.** Adding independent noise with standard deviations `σ₁` and `σ₂` gives standard deviation
  `sqrt(σ₁² + σ₂²)`, not `σ₁ + σ₂`. Averaging `n` independent values shrinks the standard deviation by `sqrt(n)`,
  which is the `/ sqrt(n)` in the standard error.
- **Noise hides individuals.** Add Gaussian noise of scale `σ` to a sum where any one person can change the total
  by at most `C`, and an observer can't tell whether that person was included once `σ` is large compared with `C`.
  That is the whole idea of differential privacy (lesson 66): clip to bound `C`, then add noise.
- **The bootstrap.** When there's no neat formula for an interval (a median, an AUC, a difference between two
  systems on the same examples), resample: draw `n` values *with replacement* from your `n` results, recompute the
  statistic, repeat 1,000 times, and take the 2.5th and 97.5th percentiles of what you got. Lessons 19, 52 and 67
  use it for eval scores and release gates.

```python
rng = np.random.default_rng(0)
means = [rng.choice(scores, size=len(scores), replace=True).mean() for _ in range(1000)]
low, high = np.percentile(means, [2.5, 97.5])
```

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
- sigmoid, the logistic-regression loss and its gradient
- a numerical gradient check
- a gradient-descent loop
- a bootstrap confidence interval

```bash
uv run pytest prereqs/tests/test_p8_math.py -v
```

## Key takeaways

- Think in arrays: elementwise operations, `@`, `axis=`, broadcasting with `keepdims`.
- Normalized embeddings make cosine similarity a dot product; search is a matrix product plus `argsort`.
- Softmax with temperature turns scores into probabilities; subtract the max for stability.
- Work in log-probabilities; perplexity is `exp(-mean log p)`.
- Report percentiles, not just means, and put confidence intervals on eval scores.
- Training is walking downhill: `w ← w − lr × gradient`. Logistic regression's gradient is `X.T @ (p − y) / n`.
- Check hand-written gradients numerically with a central difference.
- 95% of a normal distribution is within 1.96σ; independent variances add; averaging `n` values shrinks noise by
  `sqrt(n)`.
- When there's no formula for an interval, bootstrap it: resample with replacement and take percentiles.

Next: [P9: SQL in 40 minutes](p9-sql.md)

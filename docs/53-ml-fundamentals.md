# Lesson 53: ML fundamentals for AI engineers

**Code:** [`internals/ml_basics.py`](../hermes_lite/internals/ml_basics.py) · **Tests:** `tests/test_ml_basics.py` · **Run:** `uv run python -m hermes_lite.internals.ml_basics`

AI engineering is mostly building with pretrained models, so it's tempting to skip classical machine learning.
Interviews don't skip it, and neither does the job. You'll need it to:
- read an eval report and know whether macro or weighted F1 is the right number
- explain why a 99%-accurate fraud detector is useless
- set a confidence threshold for routing, which needs calibrated probabilities
- notice that a near-perfect score came from leakage
- recognise when a 4,000-parameter classifier would do a job better than an LLM call costing a thousand times more

Every lesson that measured something (evals, guardrails, routing, drift) used these ideas.

This lesson builds each one from scratch in numpy: metrics, a TF-IDF + logistic regression text classifier,
k-nearest neighbours, calibration and temperature scaling, and splits that prevent leakage. It runs them on the
support-ticket data from lesson 48. As in lesson 48, the tickets come from 8 phrasings per class, which lets us
measure the gap between "same phrasings as training" and "phrasings never seen". That gap turns out to be the
most important number in the lesson.

<!-- lesson-results: synthetic -->
> **Synthetic data.** Every number in this lesson comes from real code (the metrics, the classifier, the
> calibration) run on generated tickets with only 8 phrasings per class. The near-perfect scores on "same
> phrasings" are an artifact of that template data; the *gaps* and *patterns* are the lesson, not the values.

## What you'll learn

- Precision, recall, F1, confusion matrices, and macro vs weighted vs micro averages.
- ROC-AUC vs average precision, and why rare positives change everything.
- A text classifier from scratch: TF-IDF features, logistic regression by gradient descent, k-NN.
- Train/validation/test splits, leakage, and grouped splits.
- Learning curves, overfitting, and the difference between overfitting and distribution shift.
- Calibration: what ECE measures, temperature scaling, and how to make calibration worse.
- When a small trained classifier beats an LLM.

## 1. Classification metrics

For each class, count true positives (TP), false positives (FP) and false negatives (FN):

- **Precision** = TP / (TP + FP): of the tickets predicted "billing", how many were billing?
- **Recall** = TP / (TP + FN): of the real billing tickets, how many did we find?
- **F1** = 2 × precision × recall / (precision + recall), the harmonic mean, which is low if either is low.

`classification_report` computes them per class, and `confusion_matrix` shows which classes get confused. On
tickets in unseen phrasings (section 4 explains why these are hard):

<!-- result: ml_basics | synthetic -->
> **Synthetic data.** Generated support tickets; real code.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| billing | 0.32 | 0.45 | 0.37 | 107 |
| technical | 0.78 | 0.38 | 0.51 | 91 |
| account | 0.83 | 0.49 | 0.62 | 90 |
| shipping | 0.19 | 0.35 | 0.24 | 65 |
| cancellation | 0.89 | 0.53 | 0.67 | 47 |
<!-- /result -->

```text
rows: true class, columns: predicted   billing  technical  account  shipping  cancellation
billing                                   48        0         9        48         2
technical                                 26       35         0        30         0
account                                   16        7        44        22         1
shipping                                  41        1         0        23         0
cancellation                              20        2         0         0        25
```

The matrix says more than any single number. Billing and shipping absorb everything the model is unsure about,
so their precision is low (0.32 and 0.19). Cancellation is rarely predicted, so when it is, it's right (precision
0.89), but half of the real cancellations are missed (recall 0.53).

There are three ways to average over classes:

<!-- result: ml_basics | synthetic -->
> **Synthetic data.** Generated support tickets; real code.

| Average | How | Value | Use when |
|---|---|---|---|
| Macro F1 | plain mean of per-class F1 | 0.483 | every class matters equally, including rare ones |
| Weighted F1 | mean weighted by class size | 0.473 | you care about performance per ticket |
| Micro F1 | F1 from pooled counts | 0.438 (= accuracy) | single-label tasks: identical to accuracy |
<!-- /result -->

**Choose by the cost of each error.** A guardrail that blocks harmful content wants high recall: a miss is
expensive, and a false alarm only costs a review. An auto-refund classifier wants high precision: a wrong refund
costs money. Most classifiers output a score, and moving the threshold trades precision for recall, so pick the
threshold from the costs, not by defaulting to 0.5.

## 2. Ranking metrics and rare positives

**ROC-AUC** is the probability that a random positive scores higher than a random negative (`roc_auc` computes it
from ranks, with ties counting half). **Average precision** is the area under the precision-recall curve: the
mean precision at each positive's rank. Here is the same scorer (positives score about 1.5 standard deviations
higher than negatives) at different positive rates:

<!-- result: ml_basics | synthetic -->
> **Synthetic data.** Scores drawn from two normal distributions 1.5 standard deviations apart.

| Positive rate | ROC-AUC | Average precision | Precision at 80% recall | Accuracy of "always negative" |
|---|---|---|---|---|
| 50% | 0.857 | 0.856 | 0.758 | 0.500 |
| 10% | 0.854 | 0.462 | 0.252 | 0.900 |
| 1% | 0.847 | 0.108 | 0.027 | 0.990 |
<!-- /result -->

ROC-AUC barely moves. But at a 1% positive rate, catching 80% of positives means only 2.7% of flagged items are
real: 36 false alarms for every true one. Average precision shows this and ROC-AUC hides it, because ROC-AUC's
false-positive rate is divided by the huge number of negatives. And "always predict negative" scores 99% accuracy
while catching nothing.

For rare events (fraud, abuse, prompt injection, severe safety issues), report precision and recall at the
operating threshold, or average precision, never accuracy alone. Ways to cope with imbalance:
- weight the loss by class
- resample the training data
- tune the threshold on validation data
- add a cheap high-recall first stage followed by a precise second stage, such as an LLM judge on flagged items

## 3. A text classifier from scratch

The pipeline:

- **TF-IDF features** (`TfidfVectorizer`). Each ticket becomes a vector with one dimension per word and word pair
  (bigrams such as `charged_twice`). The value is the term's count times its inverse document frequency,
  log((1 + n) / (1 + df)) + 1, so words that appear everywhere ("the", "hi", "thanks") count for little. Rows are
  scaled to unit length. Terms in fewer than 2 training documents are dropped.
- **Logistic regression** (`LogisticRegression`). A weight per term per class. The predicted probabilities are
  softmax(x · W + b), and training minimises cross-entropy by gradient descent. The gradient with respect to the
  logits is just (predicted probabilities − one-hot true labels), which is why the training loop is three lines.
  L2 regularisation adds `l2 × W` to the gradient, pulling weights towards zero.
- **k-nearest neighbours** (`KNNClassifier`). No training: predict the majority label of the 5 most similar
  training tickets.

Results, trained on 900 tickets from 6 of the 8 phrasings per class:

<!-- result: ml_basics | synthetic -->
> **Synthetic data.** Generated support tickets; real code.

| Model | Same phrasings | Unseen phrasings |
|---|---|---|
| TF-IDF + logistic regression | 1.000 | 0.438 |
| TF-IDF + k-NN (k = 5) | 0.990 | 0.438 |
<!-- /result -->

The logistic regression has 776 terms × 5 classes = 3,880 weights. It classifies a ticket in microseconds on a
CPU, at no marginal cost. Compare an LLM call at 300 tokens and a fraction of a cent, with a few hundred
milliseconds of latency. At 10 million tickets a month the difference is real money and real latency.

**When to train a small classifier instead of prompting an LLM:**
- the task is a fixed set of labels
- volume is high
- latency matters
- you have (or can make) a few thousand labelled examples

A common pattern is to **label with an LLM and train a small model on its labels** (distillation), then send only
low-confidence cases to the LLM. **When the LLM wins:**
- labels change often
- the task needs reasoning or world knowledge
- inputs vary widely
- you have little data

Embeddings from a pretrained model plus logistic regression (a "linear probe") sit in between, and often
generalise much better than TF-IDF to new phrasings.

## 4. Splits and leakage

You train on one set, choose settings on a validation set, and report on a test set you touch once (lesson 48's
winner's curse is what happens otherwise). The split itself can lie:

<!-- result: ml_basics | synthetic | ignore=70 -->
> **Synthetic data.** Generated support tickets; real code.

| Evaluation | Accuracy |
|---|---|
| Random 70/30 split of all tickets | test 1.000 |
| 5-fold cross-validation with random folds | 1.000 ± 0.000 |
| Train on 6 phrasings, test on the 2 unseen ones | 0.438 |
<!-- /result -->

73 of the 450 random-split test tickets appear **word for word** in the training data, and nearly all the rest
share a phrasing with training tickets. A random split measured memorisation. The honest test, on phrasings the
model has never seen, says 0.438. Cross-validation didn't help, because its folds are random too. The general
rule: **split by the unit you will generalise across.**

| You'll deploy to... | Split by |
|---|---|
| new users | user (all of a user's data on one side) |
| new documents | document (all chunks of a document on one side) |
| the future | time (train on the past, test on later data) |
| new products, templates, sources | that group |

`grouped_split(items, groups)` puts whole groups on one side. Deduplicate before splitting, and check for
near-duplicates (lesson 52's embedding methods find them). Leakage also comes from features that aren't available
at prediction time, such as a "resolution time" field when predicting the ticket's category at creation.

## 5. Learning curves, overfitting and distribution shift

Accuracy as the training set grows, averaged over 5 random draws:

<!-- result: ml_basics | synthetic -->
> **Synthetic data.** Generated support tickets; real code.

| Training examples | Train | Test, same phrasings | Test, unseen phrasings |
|---|---|---|---|
| 10 | 1.000 | 0.394 | 0.282 |
| 25 | 1.000 | 0.505 | 0.255 |
| 50 | 1.000 | 0.725 | 0.286 |
| 100 | 1.000 | 0.905 | 0.308 |
| 200 | 1.000 | 0.994 | 0.389 |
| 450 | 1.000 | 1.000 | 0.404 |
<!-- /result -->

The same-phrasing column is a textbook learning curve. With 10 examples the model fits its training data
perfectly and gets 39% of new tickets right: **overfitting**, a gap between training and test accuracy that
shrinks as data grows. By 200 examples the gap has closed.

The unseen-phrasing column looks different: it creeps up and stays around 0.4. That gap isn't overfitting. It's
**distribution shift**: the test data comes from somewhere the training data doesn't cover. Regularisation shows
the difference:

<!-- result: ml_basics | synthetic -->
> **Synthetic data.** Generated support tickets; real code.

| L2 strength | Train | Test, unseen phrasings |
|---|---|---|
| 0 | 1.000 | 0.440 |
| 0.001 | 1.000 | 0.438 |
| 0.01 | 1.000 | 0.362 |
| 0.1 | 0.547 | 0.268 |
<!-- /result -->

Stronger regularisation made the model worse on unseen phrasings. Regularisation (L2, dropout, early stopping)
reduces overfitting. It can't invent knowledge of phrasings that aren't in the data. For shift, the fixes are
data:
- collect examples from the new distribution (lesson 52's flywheel)
- use features that generalise (pretrained embeddings)
- use a model that already knows the language (an LLM, or a fine-tuned pretrained model, lesson 25)

Diagnosing which problem you have is a classic interview question. **High training error** means underfitting:
a bigger model or better features. **Low training error with high error on held-out data from the same
distribution** means overfitting: more data, regularisation, a smaller model. **Good on same-distribution
held-out data but bad in production** means shift: get production-like data.

## 6. Calibration

A model is **calibrated** if, among predictions made with 80% confidence, 80% are correct. It matters whenever a
confidence drives a decision:
- auto-approve above 0.9
- send to a human below 0.6
- route to a bigger model when unsure (lesson 26)
- abstain

**Expected calibration error** (`expected_calibration_error`) bins predictions by confidence and averages
|accuracy − confidence| over bins, weighted by how many predictions fall in each bin.

**Temperature scaling** (`fit_temperature`) divides every logit by one number T, chosen to minimise log loss on
held-out data. T > 1 softens overconfident models and T < 1 sharpens underconfident ones. It never changes which
class is predicted. Results:

<!-- result: ml_basics | synthetic -->
> **Synthetic data.** Generated support tickets; real code.

| Evaluated on | Temperature | Mean confidence | Accuracy | ECE |
|---|---|---|---|---|
| Same phrasings, raw | 1.00 | 0.821 | 1.000 | 0.179 |
| Same phrasings, T fitted on validation | 0.05 | 1.000 | 1.000 | 0.000 |
| Unseen phrasings, raw | 1.00 | 0.336 | 0.438 | 0.143 |
| Unseen phrasings, T fitted on validation | 0.05 | 0.936 | 0.438 | **0.499** |
| Unseen phrasings, T fitted on 200 new-phrasing tickets | 0.63 | 0.420 | 0.438 | 0.120 |
<!-- /result -->

On familiar data the regularised model was underconfident (82% confidence, 100% accuracy). The validation set
looked like the training data, so temperature scaling sharpened it to near-certainty, which was right there. On
unseen phrasings the same temperature made it **94% confident and 44% accurate**: calibration got much worse
(ECE 0.143 → 0.499). Fitting the temperature on 200 tickets from the new distribution fixed it (0.120).
**Calibration holds only for the distribution you calibrated on.** After a shift, confidence thresholds silently
stop meaning what they did, and the system becomes confidently wrong at exactly the moment it should defer.
Recalibrate on recent production samples, and monitor ECE on labelled samples.

For LLMs specifically:
- confidence a model writes in words ("I'm 90% sure") is often poorly calibrated
- token log-probabilities, where an API exposes them, are better but are affected by instruction tuning
- agreement across several samples (self-consistency, lesson 46) is a practical confidence signal

Measure any of these with ECE on labelled data before using it as a threshold.

## 7. The vocabulary interviews expect

- **Loss functions.** Cross-entropy for classification; mean squared error for regression; contrastive losses
  for embeddings (lesson 18).
- **Gradient descent.** Step each weight against its gradient; learning rate too high diverges, too low crawls.
  Mini-batch SGD and Adam in practice. Here, L2 = 1 with a learning rate of 2 makes each step flip the weights'
  sign: a real divergence the demo avoids.
- **Bias and variance.** Bias is error from a model too simple to fit the pattern (underfitting). Variance is
  error from sensitivity to the particular training sample (overfitting).
- **Regularisation.** L2 (weight decay), L1 (sparsity), dropout, early stopping, data augmentation.
- **Validation discipline.** Train/validation/test; cross-validation for small data; grouped and time-based
  splits; never tune on test.
- **Imbalance.** Class weights, resampling, threshold tuning, precision-recall metrics.
- **Features vs fine-tuning.** Frozen embeddings + a linear probe (cheap, robust) vs fine-tuning the whole model
  (lesson 25: more accurate with enough data, more expensive, can forget).
- **Online evaluation.** A/B tests and their pitfalls (lesson 52).

## Common mistakes

- **Reporting accuracy on imbalanced data.** "Always negative" scores 99% at a 1% positive rate.
- **ROC-AUC alone for rare events.** On the synthetic scores, 0.847 AUC with 2.7% precision at 80% recall.
- **Random splits when data has groups or duplicates.** 1.000 on a random split, 0.438 on unseen phrasings.
- **Trusting cross-validation with random folds** on grouped data: same leak, with error bars.
- **Treating every train/test gap as overfitting.** Regularisation made distribution shift worse here.
- **Calibrating on data unlike production.** ECE went from 0.143 to 0.499.
- **Thresholds at 0.5 by default.** Choose them from error costs on validation data.
- **Prompting an LLM for a high-volume, fixed-label task** that a small classifier, perhaps trained on LLM labels,
  would do faster and for almost nothing.

## Key takeaways

- Per-class precision, recall and the confusion matrix explain what one number hides; pick macro or weighted on
  purpose.
- For rare positives, use precision-recall metrics at your operating threshold.
- Logistic regression on TF-IDF is a strong, tiny, fast baseline; k-NN is a useful reference.
- Split by the unit you'll generalise across, deduplicate first, and keep a test set you touch once.
- Overfitting closes with more data and regularisation; distribution shift needs data from the new distribution.
- Calibration is distribution-specific: fit and monitor it on production-like data.
- Train small models for high-volume fixed tasks, often on LLM-generated labels; use LLMs where flexibility matters.

## Interview questions

1. **Precision vs recall: which matters more?** It depends on the cost of each error. Content-safety blocking and
   fraud flagging favour recall with a review step behind it; auto-actions such as refunds favour precision.
   Choose the threshold from those costs on validation data, and report both numbers.
2. **Your fraud model has 99% accuracy. Is it good?** Unknown. At a 1% fraud rate (a hypothetical figure), predicting "no fraud" always gets
   99%. Report precision and recall at the threshold, average precision, and the confusion matrix.
3. **Macro vs weighted F1?** Macro treats every class equally, so rare classes count as much as common ones;
   weighted reflects per-example performance and is dominated by big classes. Use macro when rare classes matter.
4. **Your model is 98% accurate offline and much worse in production. Why?** Leakage (duplicates or groups across
   splits, features unavailable at prediction time), distribution shift (new users, phrasings, products), or
   label differences between offline data and production. Re-split by group or time, compare distributions, label
   production samples.
5. **How do you tell overfitting from distribution shift?** Overfitting: low training error, high error on held-out
   data from the same distribution, improving with more data and regularisation. Shift: good on same-distribution
   held-out data, bad on production-like data, and regularisation doesn't help. Fix shift with representative data.
6. **What is calibration, and how do you fix it?** Whether stated confidence matches accuracy, measured by ECE.
   Temperature scaling (or Platt or isotonic regression) fitted on held-out data from the deployment distribution.
   Recalibrate after drift, because calibration on the wrong distribution can make things worse.
7. **When would you train a classifier instead of using an LLM?** High volume, fixed labels, strict latency, enough
   labelled data (possibly LLM-generated). Use a small model with LLM fallback for low-confidence cases.
8. **Explain logistic regression training.** Softmax over linear scores, cross-entropy loss, gradient (predicted
   probabilities − one-hot labels) × features, plus L2 weight decay, applied with gradient descent until the loss
   stops falling.

## Exercises

1. Replace TF-IDF with `HashingEmbedder` vectors (lesson 17) and with a real sentence-embedding model if you have
   one. Compare accuracy on unseen phrasings with TF-IDF's 0.438 on the synthetic tickets.
2. Implement Platt scaling for a binary version of the task (cancellation vs not) and compare its ECE with
   temperature scaling.
3. Distillation: label 600 tickets with `InContextModel` from lesson 48 (or a real LLM), train the logistic
   regression on those labels, and compare its accuracy and cost per 1,000 tickets with the labeller's.
4. Add class weights to `LogisticRegression` (scale each example's gradient by the inverse class frequency) and
   measure macro F1 before and after on a version of the data where cancellation is only 3% of tickets.
5. Write `time_split(items, timestamps, cutoff)` and explain which of this course's datasets (sessions, traces,
   feedback) need a time-based split instead of a random one.

Next: [Lesson 54: The AI engineering landscape and job-skills map](54-ai-engineering-landscape.md)

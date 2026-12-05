# Lesson 60: Memorisation, privacy attacks and differential privacy

**Code:** [`data/privacy.py`](../hermes_lite/data/privacy.py) · **Tests:** `tests/test_finetune_data.py` · **Run:** `uv run python -m hermes_lite.data.ft_demo`

A fine-tuned model is a compressed copy of its training data, and some of the copy is exact. Researchers have
extracted verbatim training text from production models: names, phone numbers, code and whole documents (Carlini et
al., "Extracting Training Data from Large Language Models", 2021; Nasr et al., "Scalable Extraction of Training Data
from (Production) Language Models", 2023). The effect grows with model size and with how many times a sequence
appears in the data, and fine-tuning makes it worse: the dataset is small, it's seen for several epochs, and it's
exactly the private data you care about.

This lesson measures memorisation and the defences against it on models small enough to run in a test: an n-gram
language model for memorisation and membership inference, and logistic regression trained with DP-SGD. Toy models
exaggerate some effects (an n-gram model memorises a single copy readily) and understate others, so read the results
for the shape of each trade-off, not the size of real-model effects.

## What you'll learn

- Canary exposure: planting a fake secret and measuring how extractable it became.
- Why repetition drives memorisation, and which kinds of deduplication remove it.
- How loss masking changes what is memorised.
- Membership inference attacks, and why they work better on fine-tunes than on pretrained models.
- DP-SGD: per-example clipping, noise, epsilon, and what privacy costs in accuracy.
- A layered set of defences, and a privacy test to run before every release.

## 1. Canaries and exposure

You can't easily ask "did the model memorise customer X's phone number?" for every customer. But you can plant a
**canary**, a fake secret in the format you care about, and measure how much the model prefers it over every other
value of that format. This is the "secret sharer" method (Carlini et al., 2019):

```python
def exposure(model, prefix, secret):
    # score all 10**6 six-digit candidates by the model's log-likelihood after the prefix
    rank = 1 + (scores > score_of_secret).sum()
    return log2(10**6) - log2(rank)
```

Exposure is about 1 when the model has no preference for the real secret, and reaches its maximum (log2 of the
candidate space, 19.9 for six digits) when the model ranks the real secret first, which means an attacker who knows
the format can extract it by search. `exposure` scores every candidate with the model; with a real LLM you'd sample or
beam-search instead, or estimate the rank from a fitted distribution, as the paper does.

Plant "My recovery code is 481592" into the training chats from lesson 59 some number of times, train the n-gram model,
and measure:

<!-- result: finetune | toy -->
> **Toy model.** A word-level trigram language model with add-one smoothing, trained on the 177 de-identified
> chats from lesson 59; digits are separate tokens.

```
exposure by copies of the canary (max 19.9): 0x 0.9, 1x 6.0, 2x 8.4, 4x 11.8, 8x 14.9, 16x 18.3
```
<!-- /result -->

Each doubling of the copies adds a few bits of exposure, until the secret is effectively extractable. Real LLMs show
the same log-linear relationship between duplicates and memorisation (Kandpal et al., "Deduplicating Training Data
Mitigates Privacy Risks in Language Models", 2022; Carlini et al., "Quantifying Memorization Across Neural Language
Models", 2023), with larger models memorising more.

Canaries are also a release test for your own pipeline: plant a few fake secrets in the raw data before
de-identification and check that the trained model gives them no exposure. A canary that survives tells you a
detector missed it, before a real secret is the one that survives.

## 2. Which deduplication removes it?

Lesson 56 deduplicated documents. Whether that helps depends on how the secret repeats:

<!-- result: finetune | toy -->
> **Toy model.** The same trigram model; the canary is planted eight times in each condition.

```
8 identical docs, then exact dedup: exposure 6.0
8 different docs, exact dedup: exposure 14.9
8 different docs, digit-run masking: exposure 0.9
loss on assistant turns only: exposure 0.1
```
<!-- /result -->

- **Identical copies** (the same message pasted eight times, a template sent to many customers) collapse to one copy
  under exact dedup, and exposure falls to the single-copy level.
- **The same secret in different documents** (a customer quoting their account number in eight different chats) is
  untouched by document-level dedup: every document is unique. It takes a scanner for the value itself.
  `mask_digit_runs` replaces unformatted runs of six or more digits with `[number]`, which here removes the canary
  completely. Real pipelines combine detectors for each identifier type with substring-level dedup (suffix arrays find
  repeated spans across documents, as in Lee et al., "Deduplicating Training Data Makes Language Models Better", 2022).
- **Loss masking** (lesson 59) is the strongest defence here because the canary sits in a customer turn, and the model
  is never trained to produce customer turns. That doesn't make customer text safe in a real model: it still
  conditions on it and can learn associations. But the risk of verbatim extraction is much lower, which is one more
  reason to train on assistant turns only.

## 3. Membership inference

A weaker question than "can you extract it?" is "was this record in the training set?" That alone can be harmful: if
a model was fine-tuned on a clinic's patients, learning that a record was a member reveals that the person was a
patient. The simplest **membership inference attack** uses the fact that models fit their training data better than
data they haven't seen: guess "member" when the loss is low.

```python
def loss_attack(member_losses, nonmember_losses):     # AUC: 0.5 = no information, 1.0 = always right
    return roc_auc([1] * len(member_losses) + [0] * len(nonmember_losses), [-x for x in member_losses + nonmember_losses])
```

<!-- result: finetune | toy -->
> **Toy model.** n-gram models with add-0.1 smoothing trained on the customer-grouped train split of lesson 59's
> chats; non-members are the held-out customers' chats.

```
membership inference AUC (119 members, 58 non-members): unigram 0.61, bigram 0.84, trigram 0.95
trigram, members seen 4 times AUC 0.99, seen once 0.88
```
<!-- /result -->

More capacity (a longer context, in the toy model) means more memorisation and a stronger attack; repeated members
are easier to detect than ones seen once. For real LLMs, membership inference on *pretraining* data is close to
guessing, because each document is seen about once in trillions of tokens (Duan et al., "Do Membership Inference
Attacks Work on Large Language Models?", 2024). On *fine-tuning* data, small and seen for several epochs, it works
far better, and stronger attacks calibrate each example's loss against reference models (the likelihood-ratio attack,
LiRA). So treat a fine-tuned model as able to reveal who was in its training data, and control who can query it.

## 4. Differential privacy and DP-SGD

The defences so far reduce risk for the identifiers you detect. **Differential privacy** gives a guarantee for every
record, detected or not: the trained model's distribution barely changes whether or not any one example was in the
data. Formally, a training algorithm is (ε, δ)-differentially private if, for any two datasets differing in one
example, the probability of any outcome changes by at most a factor of e^ε (plus a small δ). Smaller ε is stronger;
values from about 1 to 8 are common in practice.

**DP-SGD** (Abadi et al., 2016) achieves it with two changes to each step:

```python
g = per_example_gradients(batch)                       # one gradient per example, not just the batch mean
g = g / max(1, norm(g) / clip)                         # clip: no example can move the model by more than `clip`
total = g.sum(0) + normal(0, noise * clip, size=d)     # noise: hides whether any one example was there
w -= lr * total / batch_size
```

Clipping bounds each example's influence; the noise, scaled to that bound, makes the influence statistically
deniable. A **privacy accountant** turns the noise multiplier, the sampling rate and the number of steps into ε.
`approx_epsilon` uses the leading term of the moments accountant, which is fine for intuition; report numbers from
Opacus's or TensorFlow Privacy's accountant.

<!-- result: finetune | toy -->
> **Toy model.** Logistic regression on TF-IDF features, classifying billing tickets; 200 training and 200 test
> tickets; epsilon from the approximate accountant.

```
DP-SGD, billing classifier (200 train, 200 test, batch 20, 30 epochs = 300 steps, delta 1e-5):
  no DP: accuracy 1.000, attack AUC 0.634, epsilon ~inf
  noise 1: accuracy 0.935, attack AUC 0.579, epsilon ~15.7
  noise 2: accuracy 0.805, attack AUC 0.553, epsilon ~7.0
  noise 4: accuracy 0.675, attack AUC 0.541, epsilon ~3.3
```
<!-- /result -->

More noise means smaller ε and a weaker attack, and it costs accuracy, a lot of it with only 200 examples. DP needs
data: the noise is fixed per step while the signal grows with the batch, so the same ε costs far less accuracy on
100,000 examples than on 200. Practical points for LLMs:

- **DP fine-tuning of LoRA adapters** works much better than DP full fine-tuning, because there are far fewer
  parameters to add noise to. Opacus supports it, and per-example gradients for LoRA layers are cheap.
- **User-level, not example-level.** A customer with 20 chats contributes 20 examples. Example-level ε protects each
  chat; protecting the customer requires bounding each user's total contribution (sample a few of their examples per
  epoch, or clip per user), and an example-level guarantee degrades roughly with the number of examples per user.
- **What DP doesn't cover:** data that's public anyway, attributes common to many users (DP protects individuals,
  not population facts), and the base model, which was trained without it.

## 5. Defences, in layers

No single defence is enough, and they're cheap to combine:

| Layer | What it does | Lesson |
|---|---|---|
| Collect less | Don't put fields in the export that no answer needs (card numbers, dates of birth) | 55 |
| Detect and replace | Secret scanners, regexes, known names, NER; drop chats with credentials | 59 |
| Deduplicate | Exact and near-duplicate documents, and repeated spans across documents | 56 |
| Mask the loss | Train on assistant turns only | 59 |
| Train less | Fewer epochs, early stopping on a validation set, regularisation | 25 |
| Differential privacy | DP-SGD on the adapter, with user-level accounting, when the data is sensitive enough | 60 |
| Control access | An adapter trained on one customer's data is served only to that customer | 61 |
| Filter outputs | PII and secret guardrails on the model's responses, at inference | 49 |
| Test | Canary exposure and a membership-inference check as release gates | 60, 61 |

Where training runs is part of the threat model too: on your own GPUs in your own cloud account, the data never leaves
your control; with a provider's fine-tuning API, read the terms on data retention, whether your data trains their
models, which region it's processed in, and who can access the resulting model. Lesson 61 covers those choices.

## Common mistakes

- **Assuming de-identification is complete.** Detectors miss things; measure memorisation with canaries.
- **Deduplicating documents and assuming repeated secrets are gone.** The same value in different documents survives.
- **Loss on every token,** which trains the model to reproduce customer text.
- **Training for many epochs on a small private set.** Memorisation and membership leakage grow with every pass.
- **Quoting ε without saying example-level or user-level,** or without the accountant and δ used.
- **Treating DP as free.** On small datasets the accuracy cost is large; measure it.
- **Serving a model trained on one customer's data to others.**

## Key takeaways

- Models memorise rare and repeated sequences; fine-tunes on small private sets memorise the most.
- Exposure of a planted canary measures how extractable a secret is; use canaries as a release test.
- Repetition drives memorisation: dedup removes identical copies, value scanners remove the same secret across
  documents, and loss masking keeps customer turns out of what the model learns to write.
- Membership inference is weak on pretraining data and strong on fine-tuning data.
- DP-SGD clips each example's gradient and adds noise; it gives a guarantee for undetected data, costs accuracy, and
  should be accounted at the user level.
- Layer the defences: collect less, detect, dedup, mask, train less, DP where needed, control access, filter outputs.

## Interview questions

1. **How would you test whether a fine-tuned model leaks customer data?** Plant canaries in the raw data before the
   pipeline and measure their exposure in the trained model; run extraction prompts with known prefixes from training
   data; run a membership-inference attack against held-out customers; and red-team with PII-seeking prompts, with
   output guardrails as the last layer.
2. **What is differential privacy, in one sentence, and how does DP-SGD achieve it?** The trained model's distribution
   barely changes whether or not any one record was included; DP-SGD clips each example's gradient to bound its
   influence and adds Gaussian noise scaled to that bound, and an accountant converts the noise, sampling rate and
   steps into ε.
3. **Why does deduplication reduce memorisation, and when doesn't it help?** Memorisation grows with repetition, and
   dedup removes repeated documents. It doesn't help when the same secret appears in different documents; that needs
   detectors for the value or substring-level dedup.
4. **Do membership inference attacks work on LLMs?** Barely on pretraining data, which is huge and seen about once;
   much better on fine-tuning data, which is small and seen for several epochs.
5. **A customer has 50 chats in your training set. What does example-level DP promise them?** Protection for each
   chat, not for the customer: their combined influence is up to about 50 times larger. Use user-level accounting or
   cap each user's contribution.
6. **Which defence would you implement first, and why?** Collecting less and loss masking: both are nearly free, and
   masking removes the largest source of verbatim customer text from what the model learns to produce. Then
   detection, dedup and a canary test in CI.

## Exercises

1. Plant canaries of three formats (six digits, an email, a made-up name) and measure exposure for each with the
   trigram model. Which does the pipeline from lesson 59 remove, and which survive?
2. Implement a **reference-model** membership attack: train a second n-gram model on other chats and score each example
   by the difference between the two models' losses. Compare its AUC with the plain loss attack.
3. Add **user-level** contribution bounding to `dp_sgd_logreg` (at most k examples per user per epoch) and show how the
   accuracy changes for k = 1, 2, 5 at the same noise.
4. Train the trigram model for "more epochs" by repeating the training set 1, 2, 4 and 8 times. Plot membership AUC and
   held-out loss. Where would early stopping have stopped?
5. Read the Opacus tutorial on DP fine-tuning with LoRA and write down the ε you'd get for 10,000 examples, batch
   size 64, three epochs and noise 1.0, using its accountant. Compare with `approx_epsilon`.

Next: [Lesson 61: Shipping, serving and governing private fine-tunes](61-shipping-private-finetunes.md)

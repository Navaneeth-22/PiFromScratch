# Lesson 65: From company data to a fine-tuning set

**Code:** [`data/sft.py`](../hermes_lite/data/sft.py), [`data/corpus.py`](../hermes_lite/data/corpus.py) (`chat_logs`) · **Tests:** `tests/test_finetune_data.py` · **Run:** `uv run python -m hermes_lite.data.ft_demo`

Lesson 25 covered when to fine-tune, how LoRA works, and how to turn the agent's own sessions into training data. A
company's data is a different problem. It's other people's words: customers' names, emails and card numbers, and staff
names in every sign-off. It holds the mistakes staff made as well as the good answers, and SFT copies both. Canned
replies repeat thousands of times. And every example has to be traceable to its source, because one day a customer
will ask to be deleted and you'll need to find everything derived from them.

Part 12 is about fine-tuning on private data. This lesson builds the training set; lesson 66 measures what a model
memorises from it and how to limit that; lesson 67 covers shipping it: release gates, serving many adapters, deletion
requests and governance. The running example is a support team's chat logs: `chat_logs()` generates 400 conversations
with known ground truth (who the customer is, which answers were wrong, where an API key leaked), so every step can be
measured rather than assumed.

## What you'll learn

- Why imitation learning makes selection the most important step, and what a quality filter costs.
- Handling credentials (drop the conversation) versus personal data (replace it).
- De-identification with consistent, keyed pseudonyms, and why `[NAME]` markers damage a fine-tune.
- Chat templates and loss masks: which tokens the model is trained on, and why.
- Length limits, capping canned replies, splitting by customer and packing.
- Lineage and the dataset card, which make deletion requests and audits possible.

## 1. The pipeline

```
chat logs ─► select ─► secrets ─► de-identify ─► template + loss mask ─► length ─► cap templates ─► split ─► pack
              │          │            │                                                           │
          drop reasons  drop      surrogates, key id                                         by customer
                                                       every example keeps its source ids (lineage)
```

`build_sft(records, key)` runs the steps up to the template cap and reports what each one did. It's the same shape as
the ingestion pipeline in lesson 61 (named steps, counted drops, lineage), because it's the same discipline: you can't
improve or audit a step you can't see.

## 2. Selection: SFT copies everything

Supervised fine-tuning maximises the likelihood of the assistant turns you give it. It has no idea which answers were
good. Train on every chat and the model learns the wrong answers, the escalations and the agent who always replies in
capitals, with the same weight as the best answers. So the first step decides what's worth imitating:

```python
if meta["escalated"]:          drop("escalated")      # the first-line answer didn't solve it
if meta["csat"] < min_csat:    drop("low_csat")       # the customer said it was bad
```

<!-- result: finetune | synthetic -->
> **Synthetic data.** 400 generated chats; which answers are wrong, and the satisfaction scores, are set in
> `corpus.chat_logs`.

```
chats 400 (wrong answers 62, leaked keys 13); dropped: escalated 42, csat<4 83, credentials 7; kept 268
wrong answers left among the final examples: 0; good answers lost to the csat filter: 52
```
<!-- /result -->

The filter removed every wrong answer in this synthetic set, and it also threw away 52 good ones from customers who
gave a middling score anyway. Real satisfaction scores are noisier still: customers rate the policy ("no refund"), not
the answer. Better signals, in rough order of cost: resolution without a reopen, a reviewer's rating on a sample, an
LLM judge with a rubric checked against those reviews (lesson 21), and outcome data (did the refund actually go
through?). Whatever you use, read a sample of what each rule drops and keeps, as in lesson 62.

Selection also decides what the model never sees. Dropping escalations means it gets few examples of hard cases, and
it will be overconfident on them. Add a small set of good "I'll hand this to a specialist" examples deliberately, or
the model will invent answers where a human would have escalated.

## 3. Credentials: drop, don't redact

```python
if any(s.kind == "SECRET" for m in messages for s in find_pii(m["content"])):
    drop("secret")
```

An API key in a transcript is a security incident, not a data-quality issue. Redacting it isn't enough: the
surrounding text ("checked with admin key ...") teaches the model that internal notes with keys are a normal thing to
write. Drop the whole conversation, rotate the key, and tell security, since the transcript store itself held a live
credential. The scanner is the guardrails detector from lesson 49; in production use a dedicated secret scanner
(gitleaks or trufflehog rules) with entropy checks as well as patterns.

## 4. De-identification: keyed surrogates, not markers

Lesson 61 replaced personal data with `[EMAIL]` and `[NAME]` markers, which is right for a search index. For training
data it's wrong, because the model learns to produce what it sees:

<!-- result: finetune | synthetic -->
> **Synthetic data.** Names, emails, phones and cards are generated into the chats with ground truth.

```
replaced: {'CARD': 14, 'EMAIL': 130, 'NAME': 660, 'PHONE': 84}; real names left 0; with [NAME] markers instead, 268 of 268 first replies would teach the model to write '[NAME]'
```
<!-- /result -->

Every agent greets the customer by name, so marker redaction would put `[NAME]` into every training target, and the
fine-tuned model would greet real customers with "Hi [NAME],". Instead, `Pseudonymizer` replaces each identifier with
a realistic surrogate:

```python
def _h(self, kind, value):
    return int.from_bytes(hmac.new(self.key, f"{kind}:{value}".encode(), hashlib.sha256).digest()[:8], "big")

def name(self, real):                    # same real name -> same surrogate, within this key
    h = self._h("name", real)
    return f"{SUR_FIRST[h % len(SUR_FIRST)]} {SUR_LAST[(h // len(SUR_FIRST)) % len(SUR_LAST)]}"
```

The design choices, each of which has a reason:

- **Consistent.** The same person gets the same surrogate everywhere in the dataset, and the first name maps to the
  surrogate's first name, so "Hi, this is Priya Natarajan ... Thanks, Priya" stays one coherent person. Random
  replacement per mention produces conversations where the customer's name changes mid-chat.
- **Keyed.** An unkeyed hash of a name can be reversed by hashing a list of names. With HMAC and a secret key, nobody
  without the key can link a surrogate to a person. The dataset card records a key *id* (a hash of the key), never the
  key. Rotating the key for each release makes two releases unlinkable.
- **Disjoint pools.** Surrogates come from name lists that share nothing with the real names, so a surrogate can't
  accidentally be some other real customer, and a test can check that no real name survived.
- **Format-preserving where it helps.** Emails stay emails (`user01234@example.org`) and phones stay phones, in a
  range reserved for fiction. Card numbers are removed outright, because no support answer needs one.
- **Known names from structured data.** Regexes find emails and phones; they can't find names. The CRM knows the
  customer's name and the staff directory knows the agents', so those are replaced exactly. Names nobody recorded
  (a customer mentioning their partner) need an NER model such as Presidio's, measured on a labelled sample: lesson 61
  showed why regexes alone miss them.

Two warnings. Pseudonymised data is still personal data under GDPR and similar laws: the key holder can re-identify
it, and quasi-identifiers (a rare job title plus a city plus an order date) can identify people without any name.
De-identification lowers risk; it doesn't remove the need for a legal basis, access control and retention rules. And
it only covers what you detect: lesson 66 measures what a model memorises from whatever gets through.

## 5. Chat templates and loss masks

A chat model is trained on a single token sequence with role markers. `encode` renders a ChatML-style template and
returns a mask saying which tokens count towards the loss:

```python
for m in messages:
    head = ["<|im_start|>", m["role"], "\n"]
    body = [*tokenize(m["content"]), "<|im_end|>"]
    toks += head + body
    mask += [0] * len(head) + [1 if m["role"] == "assistant" else 0] * len(body)
```

<!-- result: finetune | synthetic -->
> **Synthetic data.** Token counts use the course's stand-in tokenizer (words, punctuation, one token per digit).

```
trainable tokens (assistant turns only): 35%
```
<!-- /result -->

The model reads all of it but is trained to produce only the assistant's content and its end token. Three reasons:

1. **You want an assistant, not a customer simulator.** Training on user turns teaches the model to write like
   customers, which also means training it to produce the personal data that customers write.
2. **Memorisation follows the loss.** Lesson 66 measures this directly: a secret planted in user turns is memorised
   when the loss covers every token, and not at all when it covers assistant turns only.
3. **The end token must be trained.** If `<|im_end|>` is masked out, the model never learns to stop, and generates
   the next user turn itself. It's one of the commonest fine-tuning bugs.

Use the *base model's own* template, from its tokenizer (`tokenizer.apply_chat_template`), at training and at
inference. A model fine-tuned with one template and served with another degrades badly, and the error is silent.
Notice also the system prompt: every example gets the same generic one (as in lesson 25), never the internal one
with policies, tools and customer context, which would leak into weights and teach the model to rely on context it
won't have.

## 6. Length, canned replies and splits

**Drop, don't truncate.** Truncating a long example usually cuts the assistant's answer, teaching the model to stop
mid-sentence. `build_sft` drops examples over the budget and reports how many; if that's a large share, raise the
budget or split long conversations at turn boundaries into several examples, each ending on an assistant turn.

**Cap canned replies.** Support teams answer common questions with macros, so the same reply appears hundreds of times
with different names. `reply_key` strips the greeting and sign-off so copies of one macro share a key, and
`cap_templates` keeps at most a fixed number of each:

<!-- result: finetune | synthetic -->
> **Synthetic data.** Fifteen reply variants, so the generated chats repeat far more than real ones.

```
dropped over 128 tokens: 30; top canned reply 10% of examples, capped at 12 copies -> 7% (dropped 61); final examples 177
```
<!-- /result -->

Without the cap, the model spends its capacity on reproducing macros exactly and over-predicts the commonest ones.
This is the near-duplicate problem of lesson 62, seen from the training side.

**Split by customer.** Lesson 64 showed how random splits leak. Chats are worse, because heavy users write many
similar chats:

<!-- result: finetune | synthetic -->
> **Synthetic data.** Customer activity follows a long tail set in `corpus.chat_logs`.

```
test chats whose customer is also in train: random split 77%, split by customer 0% (119 train / 58 test)
```
<!-- /result -->

The split uses the keyed customer token, so it works on the de-identified data. For a model that will run on future
traffic, hold out the latest month as well.

## 7. Packing

Fine-tuning runs on fixed-length rows. Putting one short example in each row and padding the rest wastes nearly all
the compute:

<!-- result: finetune | synthetic -->
> **Synthetic data.** Example lengths from the generated chats, in stand-in tokens.

```
seq_len 512: one example per row uses 19% of tokens; packed into 35 rows uses 95%
seq_len 2048: one example per row uses 5% of tokens; packed into 9 rows uses 93%
```
<!-- /result -->

`pack` is first-fit decreasing: sort by length, place each example in the first row with room. Packing needs one more
thing to be correct: examples in the same row must not attend to each other. Frameworks do this with per-example
position ids and attention masks (FlashAttention's variable-length kernels, "padding-free" training in TRL). Without
it, the model learns from the unrelated chat that happened to share its row.

## 8. Lineage and the dataset card

Every `Example` keeps the ids of the records it came from, and its customer id is a keyed token:

```python
Example(id="sft/CH-5000", source_ids=["chats/CH-5000"], customer_id="cust-1f3a...", meta={...})
examples_for(examples, real_customer_id)        # everything derived from one customer
```

This is what turns a deletion request into a lookup (lesson 67). The token on the example lets you group and split;
the mapping from real id to token lives with the key, under the same access control.

`dataset_card` records what a reviewer, a lawyer and the next engineer need: source snapshot, selection rules, the PII
policy for each kind of identifier, the pseudonym key id, counts at each step, splits, label balance, the template,
and known gaps. Write it from the pipeline's own counts, so it can't drift from what actually happened.

## 9. Running it: TRL and PEFT

The output is ordinary chat JSONL, so any trainer can use it. With Hugging Face TRL and PEFT the parts of this lesson
map onto a few settings:

```python
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

config = SFTConfig(
    max_length=2048,
    packing=True,                    # section 7, with padding-free attention
    assistant_only_loss=True,        # section 5: the loss mask (the template must mark assistant turns)
    num_train_epochs=2, learning_rate=2e-4, output_dir="out/support-v3",
)
peft = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
SFTTrainer(model="Qwen/Qwen2.5-7B-Instruct", train_dataset=train, args=config, peft_config=peft).train()
```

Check the trainer's actual masking on one example before a long run: decode the tokens where the label isn't -100
and read them. It takes a minute and catches template and masking bugs that otherwise show up as a strange model a
day later.

## Common mistakes

- **Training on every conversation.** SFT imitates the bad answers too. Select first, and measure what the filter
  drops.
- **Redacting with `[NAME]` markers.** The model learns to write them. Use consistent surrogates for training data.
- **Unkeyed hashes as pseudonyms.** Anyone with a list of names can reverse them. Use a keyed HMAC and keep the key
  out of the dataset.
- **Redacting a leaked credential instead of dropping the conversation** (and not rotating the key).
- **Loss on every token.** The model learns to write customer turns, and memorises their personal data.
- **Masking the end token,** so the model never learns to stop.
- **A different chat template at training and inference.**
- **Truncating long examples,** which teaches the model to stop mid-answer.
- **Random splits of conversational data,** which leak through repeat customers.
- **Packing without per-example attention masks.**

## Key takeaways

- Selection is the most important step, because SFT copies everything; measure what each filter drops and keeps.
- Drop conversations with credentials; replace personal data with consistent, keyed, realistic surrogates.
- Pseudonymised data is still personal data: it lowers risk, it doesn't remove obligations.
- Train on assistant turns and their end tokens only, with the base model's own template.
- Drop over-long examples, cap canned replies, split by customer, and pack with proper attention masks.
- Keep lineage from every example to its sources, and generate the dataset card from the pipeline's counts.

## Interview questions

1. **How would you build a fine-tuning set from a company's support chats?** Select chats worth imitating (resolved,
   good outcome, reviewed sample), drop any with credentials, de-identify with consistent keyed surrogates, apply the
   base model's chat template with loss on assistant turns, drop over-long examples, cap repeated macros, split by
   customer and time, check contamination against the eval set, and record lineage and a dataset card.
2. **Why not just redact names with `[NAME]`?** The model learns to output the markers. Surrogates keep the text
   natural; keyed and consistent surrogates keep coreference and can't be reversed without the key.
3. **What does "loss on assistant tokens only" mean and why does it matter?** The model reads the whole conversation
   but is trained to produce only the assistant's turns. It stops the model learning to write customer turns, reduces
   memorisation of customer data, and must include the end token so the model learns to stop.
4. **Is pseudonymised data anonymous?** No. The key holder can re-identify it, and combinations of details can
   identify people without names. It's still personal data legally; it reduces risk.
5. **What is packing, and what goes wrong with it?** Several examples per fixed-length row, to avoid padding waste.
   Without per-example attention masks or position resets, examples attend to their neighbours.
6. **Your fine-tuned model greets everyone as "Hi Avery". What happened?** The surrogate mapping wasn't diverse
   enough, or one surrogate dominated after a bug (for example, every name hashed with an empty key). Check the
   surrogate distribution in the dataset before training.

## Exercises

1. Add a **reviewer-rating** signal to `chat_logs` (a 1-5 rating on a 20% sample, noisier than ground truth) and compare
   selection by CSAT, by reviewer rating, and by both: wrong answers kept and good answers lost.
2. Extend `Pseudonymizer` with **order ids and dates**: order ids get keyed tokens; dates shift by a per-customer keyed
   offset so intervals within a customer's history are preserved. Test both.
3. Add **free-text names** to `chat_logs` (a customer mentioning someone else) and measure how many survive. Then add an
   NER layer (Presidio, or a simple capitalised-word heuristic) and measure precision and recall.
4. Write `split_long(messages, max_tokens)` that splits a long conversation at turn boundaries into examples that each
   end on an assistant turn and fit the budget. Compare the token counts kept against dropping.
5. Export the train split as chat JSONL and run the TRL snippet with a small model (Qwen2.5-0.5B-Instruct on a laptop
   GPU or a free Colab). Decode the trained tokens of one example to confirm the mask.

Next: [Lesson 66: Memorisation, privacy attacks and differential privacy](66-memorisation-and-privacy.md)

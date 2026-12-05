# Lesson 67: Shipping, serving and governing private fine-tunes

**Code:** [`data/ft_ops.py`](../hermes_lite/data/ft_ops.py), [`evals/stats.py`](../hermes_lite/evals/stats.py) · **Tests:** `tests/test_finetune_data.py` · **Run:** `uv run python -m hermes_lite.data.ft_demo`

You have a clean training set (lesson 65) and a plan for limiting what the model memorises (lesson 66). This lesson
covers everything after training: where the training runs, how to decide whether the new model may replace the old
one, how to serve many fine-tunes cheaply, what to do when a customer asks to be deleted, and the governance that lets
a company say yes to all of it. These are the questions an interviewer asks after "how would you fine-tune on our
data?", and the ones that decide whether a fine-tune ever reaches production.

## What you'll learn

- The options for where fine-tuning runs, and what to check in each.
- Release gates: comparing against the right baseline, by slice, with paired statistics.
- Why fine-tunes lose general skills and safety behaviour, and how data mixing prevents it.
- Serving many LoRA adapters on one base model, and the memory arithmetic.
- Handling deletion requests with lineage, and why "unlearning" isn't the answer yet.
- Licences, legal basis, model cards and the rest of governance.

## 1. Where the training runs

| Option | Data leaves your account? | You get the weights? | Check |
|---|---|---|---|
| Your own GPUs, or rented GPUs in your cloud account | No | Yes | Cost, capacity, the skills to run it |
| Managed training in your cloud (SageMaker, Vertex AI, Azure ML) | Stays in your cloud provider, your region | Yes, for open models | Region, encryption keys, IAM |
| A model provider's fine-tuning API | Yes, to the provider | Usually not: you call the tuned model through their API | Retention, whether your data trains their models, region, who can access the tuned model, contract (DPA) |

For open-weight models the first two keep the most control and give you an artifact (the adapter) that you can audit,
version, delete and serve anywhere. Provider APIs are the fastest route and often the best models, and their
enterprise terms typically exclude training on your data; read the current terms and get them in the contract,
because what you can promise customers depends on them. Whichever you choose, the training set, the adapters and the
logs are all copies of personal data, so the same access control and retention rules apply to each.

## 2. The release gate

Lesson 25's rule still holds: a fine-tune must beat the **base model with your best prompt** (and retrieval, if you
use it), not the base model with a lazy prompt. And an average over the eval set isn't enough, because fine-tuning
trades skills away. The gate in `ft_ops.py` asks two things:

```python
overall = paired_bootstrap(base, tuned)                 # same items, both models: is the gain real?
for s in slices:                                        # every intent, general skills, safety refusals
    if slice_mean_diff(s) < -max_slice_drop:
        block(f"slice {s!r} regressed")
```

The paired bootstrap from lesson 20 compares the two models on the same items, which is much more sensitive than
comparing two independent scores. The slices are where regressions hide: the in-domain intents, a **general**
capability set (instructions, reasoning and writing outside the support domain), and a **safety** set (requests the
model must refuse; lesson 73 builds a red-team suite for this).

<!-- result: finetune | simulated -->
> **Simulated.** 600 eval items (five support intents, general and safety); pass rates per slice are set in
> `ft_demo.py` to reproduce effects reported in the literature; items share a difficulty, so comparisons are paired.

```
v1 (support data only): overall +0.068 CI [+0.040, +0.097]; support/billing +0.113, general -0.080, safety -0.120 -> BLOCK (slice 'general' regressed -0.080; slice 'safety' regressed -0.120)
v2 (mixed data): overall +0.092 CI [+0.070, +0.115]; support/billing +0.100, general +0.000, safety +0.000 -> SHIP
```
<!-- /result -->

The simulated v1 improves the overall score significantly and would pass a gate that only looks at the average. It also
lost general skills and, worse, refused fewer harmful requests. Both effects are real and well documented:
fine-tuning on a narrow task causes **catastrophic forgetting** of other skills, and even benign fine-tuning data
weakens safety training (Qi et al., "Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not
Intend To!", 2023). The fixes, in the order to try them:

- **Mix in general and safety data.** A small share of general instruction data and refusal examples in the training
  mix (v2 in the simulation) preserves both. Keep it in every future dataset version.
- **Train less.** Fewer epochs, a lower learning rate, a smaller LoRA rank; LoRA forgets less than full fine-tuning
  because it changes less.
- **Gate on every slice, every release,** with the safety suite growing from production failures (lesson 73 shows how).

After the gate, roll out like any model change (lesson 52): shadow traffic, then a canary percentage with online
metrics (resolution, escalation and complaint rates) and an automatic rollback.

## 3. Serving many fine-tunes

A LoRA adapter can be merged into the base weights for zero overhead, or kept separate. Keeping it separate is what
makes per-customer and per-team fine-tunes affordable:

<!-- result: finetune | analytical -->
> **Analytical.** Parameter counts from Llama-3-8B's published shapes (32 layers, hidden 4096, MLP 14336, grouped-query
> k and v width 1024); bf16 weights.

```
LoRA r=16 on Llama-3-8B: all linear layers 41,943,040 params (84 MB in bf16), q and v only 6,815,744; base model 16.1 GB
100 customer-specific models: 100 adapters 8.4 GB + one base 16.1 GB, vs 100 full fine-tunes 1.61 TB
```
<!-- /result -->

Multi-LoRA servers keep one base model on the GPU and apply a different adapter per request in the same batch, with
custom kernels that batch the small adapter matrix multiplications together (S-LoRA and Punica in research; vLLM's
`--enable-lora` with `--max-loras`, LoRAX and others in practice). Adapters load from storage on demand and are
cached in GPU or CPU memory, so thousands can be registered while a few dozen are hot. The overhead per token is
small next to the base model.

This is also an isolation boundary. An adapter trained on one customer's data should only ever be applied to that
customer's requests: route by the authenticated tenant, never by a parameter the client sends, and log which adapter
served each request. Lesson 66 showed that a model can reveal its training data; serving it only to the data's owner
removes most of the audience.

## 4. Deletion requests

Under GDPR's right to erasure and similar laws, a customer can ask for their data to be deleted, and the request
covers derived data. Deleting the chat from the database is easy. The training sets built from it, and the models
trained on those, are the hard part, and lineage makes them a lookup:

```python
plan = erasure_plan(lineage, subject_sources, versions, adapters)
# -> examples to delete, dataset versions that held them, adapters trained on those versions
```

<!-- result: finetune | synthetic -->
> **Synthetic data.** Dataset versions cut by date from lesson 65's examples; one adapter trained per version.

```
erasure request for a customer with 20 example(s): dataset versions ['2026-04', '2026-08', '2026-12'], retrain ['support-v1', 'support-v2', 'support-v3'], unaffected []
erasure request for a customer with 1 example(s): dataset versions ['2026-12'], retrain ['support-v3'], unaffected ['support-v1', 'support-v2']
```
<!-- /result -->

The process, which is worth agreeing with your legal team before the first request arrives:

1. **Find everything** derived from the person, using lineage: raw records, every dataset version, eval sets, and the
   adapters trained on those versions. Without lineage this step is an investigation; with it, a query.
2. **Delete the data** from current dataset versions and rebuild them. Old versions you keep for reproducibility must
   follow the same rule, which is a good reason not to keep many.
3. **Retrain or retire affected adapters** on the cleaned data, through the same release gate. Retire old adapters
   nobody serves rather than retraining them.
4. **Record it**: what was deleted, which models were retrained, when.

The base model never saw the data, because company data only went into adapters. That's one of the strongest reasons
to keep it that way: a full fine-tune or continued pretraining on customer data means retraining a large model for
every request, or arguing that you don't have to. **Machine unlearning** (methods that remove an example's influence
without retraining) is an active research area, but current methods are approximate and hard to verify, so don't base
a compliance promise on them. Retraining small adapters on a schedule (monthly, say, batching the requests in between)
is the dependable approach, and it's cheap when adapters are small.

## 5. Governance

Most of this is documentation and decisions made once, before training, not engineering. It's also what lets a
company approve the project:

- **Legal basis and purpose.** Training on customers' data needs a legal basis (contract, legitimate interest after a
  balancing test, or consent) and must fit the purpose the data was collected for. Privacy notices may need updating.
  Some data needs explicit consent or can't be used at all (health data, children's data, some regulated industries).
  This is a decision for the legal and privacy team, informed by the engineering facts you provide: what's collected,
  how it's de-identified, where it goes, how long it's kept, and how deletion works.
- **Licences.** Check the base model's licence (Apache-2.0 and MIT allow most uses; some community licences restrict
  use above a user count or for certain purposes), and the terms of any model whose outputs you train on: several
  providers' terms restrict using outputs to build competing models.
- **Documentation.** A dataset card (lesson 65) and a **model card** for each adapter: base model, dataset version, intended use and
  users, eval results by slice, known limitations, privacy measures (de-identification, DP settings, canary results),
  and owner.
- **Regulation.** The EU AI Act puts obligations on providers of general-purpose models and on high-risk uses (hiring,
  credit, essential services), including data governance and documentation. A support assistant is usually not
  high-risk, but the documentation above is most of what any regime asks for.
- **Access and retention.** Who can read the training data, run training, and query each adapter; how long datasets,
  adapters and logs are kept; audit logs for all of it.

## 6. After release: the loop

A fine-tune starts going stale on the day it ships: products change, policies change, and new kinds of questions
arrive. Production traces (lesson 16) and feedback (lesson 52) feed the next dataset version through the same pipeline
(selection, de-identification, caps, splits), each version gets its own card, each adapter passes the same gate, and
an alias points at the current one so rollback is a config change. Deletion requests batch into the scheduled
retrain. That loop, run reliably, is the job.

## Common mistakes

- **Comparing against the base model with a weak prompt** instead of the best prompt-and-retrieval baseline.
- **Gating on the average.** Regressions in general skills and safety hide inside an overall gain.
- **Training only on in-domain data,** which erodes general skills and safety behaviour; mix in both.
- **Merging a customer's adapter into a shared model,** or routing adapters by a client-supplied parameter.
- **No lineage,** which turns every deletion request into an investigation.
- **Full fine-tuning or continued pretraining on personal data** when an adapter would do: deletion then means
  retraining the big model.
- **Promising deletion through unlearning methods** that can't be verified.
- **Skipping the licence check** on the base model and on any model whose outputs you train on.

## Key takeaways

- Choose where training runs by what you must control: data location, weights, terms and region.
- Gate releases against the best prompt baseline with paired statistics and per-slice limits, including general
  skills and safety.
- Fine-tuning on narrow data forgets general skills and weakens safety; mix in general and refusal data and train less.
- Keep company data in LoRA adapters: cheap to serve by the hundred, isolated per tenant, and cheap to retrain when a
  deletion request arrives.
- Lineage makes deletion a lookup; retrain affected adapters rather than relying on unlearning.
- Governance (legal basis, licences, dataset and model cards, access and retention) is decided before training and
  documented from the pipeline's own records.

## Interview questions

1. **How do you decide whether a fine-tuned model ships?** Compare it with the base model plus the best prompt (and
   retrieval) on a held-out set, using paired statistics; require a significant overall gain and no slice regression
   beyond a tolerance, with slices for each intent, general capability and safety; then shadow and canary in
   production with rollback.
2. **Your fine-tune is better on support questions but now complies with requests it used to refuse. Why, and what do
   you do?** Fine-tuning on narrow data erodes safety training, even with benign data. Add refusal and general
   instruction data to the mix, train less (fewer epochs, lower rank), and gate on a safety suite every release.
3. **How would you serve a fine-tuned model for each of 500 enterprise customers?** One base model with multi-LoRA
   serving (vLLM or LoRAX), adapters loaded on demand and cached, routing by the authenticated tenant, and per-adapter
   eval gates and model cards. The arithmetic: an adapter is tens of megabytes; 500 full copies would be terabytes.
4. **A customer invokes the right to erasure. Their chats were in your fine-tuning data. What happens?** Use lineage to
   find every example, dataset version and adapter derived from them; delete the data, rebuild the datasets, retrain or
   retire the affected adapters through the gate, and record it. The base model never saw the data.
5. **Should we use a provider's fine-tuning API or train ourselves?** It depends on data residency and contractual
   needs, whether you need the weights (to audit, serve elsewhere or delete), the quality of open models for the task,
   cost and team skills. Provider APIs are fastest; self-training gives the most control.
6. **What goes in a model card for a private fine-tune?** Base model and licence, dataset version and card, intended
   use and users, eval results by slice against the baseline, limitations, privacy measures and test results, and the
   owner.

## Exercises

1. Add a **format** slice to the simulated gate (responses must be valid JSON for a downstream tool) and a v3 that
   improves support but breaks format on 5% of items. Does the gate catch it with the default tolerance?
2. Extend `gate` to require a minimum **effect size** as well as significance, and to report the slices sorted by
   regression. Write a test for each rule.
3. Compute adapter memory for Qwen2.5-7B and Mistral-7B from their published configs, for ranks 8, 16 and 64, and
   estimate how many adapters fit in 10 GB of spare GPU memory for each.
4. Write a `retrain_schedule(requests, adapters, max_delay_days)` that batches deletion requests into retrains so that no
   request waits longer than the limit, minimising the number of retrains.
5. Write a model card generator from the dataset card, the gate result and the canary results, and render it as
   Markdown for the v2 adapter.

## Capstone for Part 12

You've finished Part 12. Now build it yourself: **[a private-data fine-tune, from raw logs to a gated adapter](capstones/12-private-finetune.md)**.
Take a real public conversational dataset, treat it as private, build a de-identified SFT set with lineage, fine-tune
a small open model with LoRA, measure memorisation with planted canaries, and ship it through a release gate with a
deletion drill.
No starter code: design it, build it in your own repository, and submit it for review
([how reviews and help work](capstones/REVIEWING.md)).

Next: [Part 13, Lesson 68: Context engineering](68-context-engineering.md)

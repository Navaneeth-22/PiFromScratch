# Capstone 11: A private-data fine-tune, from raw logs to a gated adapter

> **After Part 11** · **Time:** 2-3 weeks part-time · **Builds on lessons** 59-61 (private SFT data, memorisation and
> privacy, shipping), plus 25, 55-58 and 20 · **Rules:** [capstones README](README.md)

## Why this project

"Can we fine-tune on our own data?" is one of the commonest questions AI engineers get from a business, and the honest
answer depends on things most demos skip: whether the data is worth imitating, whether personal data survives into
the weights, whether the tuned model is actually better than a good prompt, and what happens when a customer asks to
be deleted. Engineers who can answer all four, with numbers, are the ones trusted to run fine-tuning on real company
data.

You'll take a real conversational dataset, treat it as a company's private data, and carry it all the way from raw
logs to a fine-tuned LoRA adapter that passes a release gate, with memorisation measured and a deletion drill
rehearsed.

## What you're building

Pick a public dataset of real service conversations and **treat it as private**:

- **Customer Support on Twitter** (about 3 million tweets between customers and brands' support accounts; real
  handles and messy text), or
- **ABCD**, the Action-Based Conversations Dataset (customer-service dialogues with agent actions), or
- another conversational dataset with real users and enough volume (at least 5,000 conversations after filtering).

Then make it behave like company data: assign stable customer ids, inject **synthetic** personal data into a sample
(names, emails, phone numbers, order ids, the odd fake API key) with ground truth so you can measure detection, and
plant **canaries** (fake secrets in known formats, repeated 1, 4 and 16 times) before your pipeline runs.

```bash
ftp build --snapshot data/raw/2026-11 --key-id k-2026-11    # select, de-identify, template, cap, split, card
ftp train --dataset support-sft@v1 --base Qwen/Qwen2.5-1.5B-Instruct --rank 16
ftp eval --adapter support-v1 --baseline best-prompt         # the gate: overall and by slice
ftp privacy --adapter support-v1                             # canary exposure, membership inference
ftp erase --customer C-104233                                # deletion drill: lineage, rebuild, retrain, record
```

## Rules for this capstone

- **Allowed:** Hugging Face `transformers`, `datasets`, TRL, PEFT, Unsloth or Axolotl for training; Presidio or spaCy
  for NER; Opacus for the DP stretch goal; any small open model (0.5B-3B is enough; a free Colab or a single consumer
  GPU works); an LLM judge for evals, validated against your own labels.
- **Not allowed:** a provider's fine-tuning API for the main track (you need the weights to measure memorisation and to
  rehearse deletion), and off-the-shelf "data prep" services that do selection and de-identification for you. Your
  pipeline, gate and privacy tests are yours.

## Milestones

### M1: The pipeline and the dataset card
Selection with measured drop reasons, credential detection (drop), keyed consistent pseudonyms for names, emails,
phones and ids, the base model's chat template with assistant-only loss, length handling, template caps, a split by
customer and by time, lineage on every example, and a dataset card generated from the pipeline's counts.

**Done when**
- [ ] Re-running on the same snapshot and key gives byte-identical examples; a different key gives unlinkable
      surrogates.
- [ ] Detection is measured against your injected ground truth: recall per identifier type, with the misses read and
      categorised.
- [ ] You decoded the trained tokens of five examples and they're exactly the assistant turns and their end tokens.

### M2: Baselines and the fine-tune
A baseline of the base model with your best prompt (iterate on it honestly, at least five versions), then a LoRA
fine-tune. An eval set from held-out customers with slices: each intent or brand, general instructions, safety
refusals, and output format.

**Done when**
- [ ] The eval set is versioned, split by customer from training, and checked for n-gram contamination.
- [ ] Your LLM judge agrees with your own labels on 100 items (report kappa) before you trust it.

### M3: The release gate
Paired bootstrap overall, per-slice regression limits, and a decision with reasons.

**Done when**
- [ ] The gate blocks at least one candidate you trained (for example, one with no general or safety data in the mix)
      and passes one, and you can explain both from the slice results.

### M4: Privacy measurements
Canary exposure for each planted format and repetition count, a membership-inference attack against held-out
customers, and extraction attempts with prefixes from training conversations.

**Done when**
- [ ] You report exposure against the number of copies, before and after your defences (dedup, value masking, loss
      masking), and every canary that survived your pipeline is explained.
- [ ] Membership-inference AUC is reported for 1 and 3 epochs of training.

### M5: The deletion drill
Pick three customers; use lineage to find every derived example, dataset version and adapter; rebuild, retrain and
re-gate; record it.

**Done when**
- [ ] After the drill, no dataset version you keep contains the customers' examples (verified by a scan), the retrained
      adapter passes the gate, and the log says what was done, when and by whom.

## The measurement

**Experiment 1: is fine-tuning worth it?** On the gated eval set:

| System | Overall (95% CI) | Worst intent slice | General | Safety | Format | Cost per 1k requests |
|---|---|---|---|---|---|---|
| Base model, simple prompt | | | | | | |
| Base model, best prompt | | | | | | |
| LoRA, in-domain data only | | | | | | |
| LoRA, mixed data | | | | | | |

**Experiment 2: memorisation.** Exposure for each canary format at 1, 4 and 16 copies, for: no defences; dedup; value
masking; assistant-only loss; all three. Plus membership-inference AUC at 1 and 3 epochs.

**Experiment 3: the cost of the pipeline.** Examples kept at each step, detection recall per identifier type, and the
quality cost of each filter (score with and without it).

## Stretch goals (one is needed for Portfolio-ready)
- **DP fine-tuning**: DP-SGD on the LoRA adapter with Opacus, user-level contribution bounding, and the accuracy you
  give up at ε of 8, 4 and 1.
- **Multi-tenant serving**: one adapter per brand on vLLM with `--enable-lora`, routed by an authenticated tenant, with
  a test proving one tenant can never get another's adapter, and latency measured against the base model.
- **Preference tuning**: build DPO pairs from your judge (good vs bad replies to the same message) and compare SFT,
  DPO, and SFT then DPO through the same gate.
- **Unlearning comparison**: try an approximate unlearning method for the deletion drill and compare its canary
  exposure and eval results with retraining.

## Where people get stuck
- Your fine-tune beats the simple prompt but not the best prompt. Is the task one that fine-tuning helps with (format,
  style, domain vocabulary) or one that needs knowledge (which retrieval does better)?
- A canary at one copy has high exposure on a 1.5B model after 3 epochs. What changed between 1 and 3 epochs, and what
  does that tell you about your training settings?
- The tuned model greets everyone with the same surrogate name. Where in your pipeline did diversity collapse?
- Safety refusals dropped after training on entirely benign data. Why, and what goes in the mix?
- The deletion drill found the customer in an eval set too. What should happen to eval sets when someone is deleted?

## Questions the review (and interviews) will ask
1. Why did you choose that selection rule, and what did it throw away?
2. Show me a conversation before and after de-identification. What would still identify this person?
3. Why is your baseline the right one to beat?
4. What did the gate block, and why?
5. Which canaries survived, and why?
6. Walk me through a deletion request end to end, and how long it takes.
7. Would you recommend this fine-tune to the business? What would you need to see first?

## Resume bullet (fill in your numbers)
> Built **&lt;name&gt;**, a private-data fine-tuning pipeline on **N** real support conversations: keyed
> de-identification (**X%** recall on injected PII), assistant-only SFT of a LoRA adapter that improved resolution
> quality by **+A** points over the best-prompt baseline with no general or safety regression, canary exposure cut
> from **B** to **C** bits by dedup, value masking and loss masking, and a lineage-based deletion drill that rebuilds
> and re-gates affected adapters in **T** minutes.

## Getting started
1. Load the dataset, assign customer ids and inject synthetic PII and canaries first, with ground truth saved
   separately: everything later is measured against it.
2. Build the baseline prompt and the eval set before training anything, so the gate exists before the first
   candidate.
3. Train the smallest model that's plausible, for one epoch, end to end, before tuning anything.

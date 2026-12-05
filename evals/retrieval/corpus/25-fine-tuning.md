# Lesson 25: Fine-tuning: when, how, and building the data

**Code:** [`trajectories.py`](../hermes_lite/trajectories.py) · [`internals/lora.py`](../hermes_lite/internals/lora.py) · **Tests:** `tests/test_platform.py`

```bash
uv run python -m hermes_lite.internals.lora              # LoRA parameter math + a tiny training run
uv run hermes-lite export sft.jsonl                       # your sessions -> OpenAI-format SFT data
uv run hermes-lite eval run evals/tasks -n 4 --keep-transcripts
uv run hermes-lite export sft.jsonl --from-eval evals/results/<run>.json             # only passing trajectories
uv run hermes-lite export dpo.jsonl --from-eval evals/results/<run>.json --format dpo  # preference pairs
```

## Should you fine-tune at all?

Try in this order: **prompting → few-shot examples → RAG → fine-tuning**. Fine-tune when:

- you need a **behaviour or format** reliably (always valid tool calls, a house style, a schema)
  and prompting plateaus;
- you need a **smaller, cheaper, faster** model to do one narrow task as well as a big one
  (distillation: big model's outputs → small model's training data);
- latency or cost forbid a long prompt full of instructions and examples.

Don't fine-tune to add **knowledge** that changes (use RAG), or before you have evals: without a
before/after eval you can't tell whether it helped, and fine-tuning can quietly break other
abilities ("catastrophic forgetting").

## The methods

| Method | Data | What it teaches |
|---|---|---|
| **SFT** (supervised fine-tuning) | prompt → ideal response (or full tool trajectories) | imitate these outputs |
| **DPO** (direct preference optimisation) | prompt + chosen + rejected | prefer the chosen kind of output over the rejected; no reward model, no RL loop |
| **RLHF/RLAIF (PPO, GRPO)** | a reward model or verifiable reward (tests pass, answer correct) | optimise a reward; how reasoning and agentic models are trained |
| **Distillation** | a big model's outputs | compress capability into a small model |

## LoRA and QLoRA

Full fine-tuning of a 7B model updates 7B parameters: optimizer state alone needs >50 GB. **LoRA**
freezes W and trains a low-rank update:

```
W' = W + (α / r) · B·A      A: r × d_in,  B: d_out × r,  r ≪ d
```

For a 4096×4096 projection at r=16: 131k trainable parameters instead of 16.8M (0.78%).
`internals/lora.py` shows the parameter math and trains an adapter with the base frozen. Key
facts: **B starts at zero**, so training starts exactly at the base model; after training, BA
**merges into W** for zero inference overhead, or stays separate so one base model serves many
adapters (multi-LoRA serving). **QLoRA** stores the frozen base in 4-bit, so a 7B model trains on
a single consumer GPU. Common tooling: Hugging Face TRL + PEFT, Unsloth, Axolotl.

## Data is the whole game

Hermes Agent ships a batch runner to generate tool-calling trajectories, because Nous trains its
models on agent data. `trajectories.py` turns this agent's history into training sets, and the
**filtering** is what matters:

- **Only train on what you want imitated.** `from_eval_report(only_passed=True)` keeps trajectories
  whose checks passed. That's *rejection sampling* (also called filtered behaviour cloning): run
  the agent many times, keep the successes, train on those, repeat.
- **DPO pairs from evals**: same task, one passing and one failing trial → chosen/rejected.
- **Strip private context.** The real system prompt contains the user's memory, so `clean()`
  replaces it with a generic one. It also removes spotlight wrappers and **redacts secrets in
  both tool outputs and tool-call arguments** (a test caught a key in a `curl` command argument).
- **Dedupe, balance and hold out.** Near-duplicates overweight one behaviour; keep a held-out eval
  set that never touches training.
- **Quality over quantity**: a few hundred to a few thousand clean examples beats 100k noisy ones
  for narrow behaviours.

## Interview questions

1. RAG or fine-tuning for a support bot over a product's documentation? (RAG; maybe fine-tune for
   tone/format later.)
2. Explain LoRA. Why does it work, and what does r control?
3. SFT vs DPO vs RL: what data does each need and what does each teach?
4. How would you build a training set from production agent logs? What could go wrong (privacy,
   imitating failures, distribution shift)?
5. You fine-tuned and your eval went up 5%, but users complain. What happened? (Eval not
   representative; regressions outside the eval; overfitting.)

## Exercises

1. Run the eval suite with `-n 5 --keep-transcripts` on a free model and export the passing
   trajectories. How many records did you get per task?
2. Fine-tune a small open model (e.g. Qwen 0.5-1.5B) with Unsloth on Colab's free GPU using the
   exported data, serve it with Ollama, and run the eval suite against it.
3. Add near-duplicate detection to the exporter (hash normalised user prompts).

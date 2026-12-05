# Lesson 25: Fine-tuning: when, how, and building the data

**Code:** [`trajectories.py`](../hermes_lite/trajectories.py) · [`internals/lora.py`](../hermes_lite/internals/lora.py) · **Tests:** `tests/test_platform.py`

```bash
uv run python -m hermes_lite.internals.lora              # LoRA parameter math + a tiny training run
uv run hermes-lite export sft.jsonl                       # your sessions -> OpenAI-format SFT data
uv run hermes-lite eval run evals/tasks -n 4 --keep-transcripts
uv run hermes-lite export sft.jsonl --from-eval evals/results/<run>.json             # only passing trajectories
uv run hermes-lite export dpo.jsonl --from-eval evals/results/<run>.json --format dpo  # preference pairs
```

Everything so far changed what goes *into* the model: prompts, tools, memory, retrieved passages. The
weights stayed fixed. Fine-tuning changes the weights themselves. It's the most powerful lever you
have and the most expensive to get wrong: it costs money and GPU time, it needs data you probably
don't have yet, it can quietly break abilities the model used to have, and every base-model upgrade
means doing it again.

This lesson is in three parts. First, the decision: when fine-tuning is the right tool and when it's
a costly detour. Second, the mechanics: what SFT, DPO and RL each optimise, and how LoRA makes
training a 7-billion-parameter model fit on one GPU (with a numpy implementation you can run). Third,
the part that decides whether fine-tuning works at all: building the training data from what your
agent already records.

## What you'll learn

- The order to try things in, and the specific signals that justify fine-tuning.
- SFT, DPO, RL and distillation: the data each needs and what each teaches.
- Why full fine-tuning needs ~16 bytes per parameter, and how LoRA and QLoRA cut that.
- LoRA's math, run in numpy, including a demonstration of what the rank `r` limits.
- How `trajectories.py` turns sessions and eval runs into SFT and DPO datasets.
- Why filtering, privacy scrubbing and held-out evals matter more than the training recipe.

## 1. Should you fine-tune at all?

Try in this order, moving on only when the previous step has plateaued *on your evals*:

```
prompting  →  few-shot examples  →  RAG  →  fine-tuning
(minutes)     (minutes)              (days)   (weeks, plus re-doing it per base model)
```

Each step is cheaper, faster to iterate on and easier to undo than the next. A prompt change takes a
minute to try and a second to revert; a fine-tune takes days and the result is a new model artifact
to host, version and evaluate.

### Good reasons

| Reason | Example | Why prompting isn't enough |
|---|---|---|
| A **behaviour or format** must be reliable | always emit valid tool calls in a house schema; a consistent support tone | prompting gets you most of the way; the last few failures matter at scale |
| A **smaller, cheaper, faster** model must do one narrow task | classify tickets with a 1B model instead of a frontier model | distillation: the big model's outputs become the small model's training data |
| Instructions **don't fit** or cost too much | a 4,000-token prompt of rules and examples on every request | fine-tuning bakes the rules in; the prompt shrinks |
| A **skill** the base model lacks | a niche programming language, an internal DSL | examples in the prompt don't teach enough |

### Bad reasons

- **Adding knowledge that changes.** Product docs, prices, policies. A fine-tuned model memorises a
  snapshot, can't cite sources, and still hallucinates around the edges of what it learned. Use RAG
  (lessons 17-19), which updates when the documents do.
- **Before you have evals.** Without a before/after measurement on a held-out set (lesson 20), you
  can't tell whether it helped, and you won't notice what it broke.
- **To fix a problem you haven't diagnosed.** If the agent fails because retrieval returns the wrong
  passages, fine-tuning the generator teaches it to answer confidently from wrong passages.

### The hidden cost: forgetting and drift

Training on a narrow task shifts the weights toward that task, and abilities that aren't represented
in your data can degrade. This is **catastrophic forgetting**: a model fine-tuned on support tickets
may get worse at following unrelated instructions, or at safety refusals. Mitigations: LoRA (which
changes far fewer parameters), mixing in general instruction data, low learning rates, few epochs,
and an eval suite that covers more than the target task.

And base models improve every few months. A fine-tune on last year's model may lose to this year's
model with a good prompt, so the comparison has to be re-run on every upgrade.

## 2. The methods

| Method | Data | What it optimises | Typical use |
|---|---|---|---|
| **SFT** (supervised fine-tuning) | prompt → ideal response, or whole tool-use trajectories | likelihood of the demonstrated tokens: "imitate this" | formats, styles, tool-use patterns, distillation |
| **DPO** (direct preference optimisation) | prompt + chosen + rejected response | raise P(chosen) relative to P(rejected), anchored to the starting model | "prefer this kind of answer over that kind" |
| **RL** (PPO, GRPO; RLHF/RLAIF) | a reward: a reward model, or a verifiable check (tests pass, answer correct) | expected reward, by sampling and reinforcing | reasoning models, agentic models, anything with a checker |
| **Distillation** | a strong model's outputs (and sometimes its probabilities) | match the teacher | cheaper, faster models for one task |

### SFT

The training signal is next-token prediction on the demonstration, with the loss computed only on
the *assistant's* tokens (the prompt and tool results are context, not targets). For an agent, the
example is a whole trajectory: the user's request, the assistant's tool calls, the tool results, and
the final answer. The model learns *when* to call which tool with what arguments, not just what to
say. Its limitation: it only sees good examples, so it never learns what *not* to do, and it imitates
everything in the data, flaws included.

### DPO

DPO (Rafailov et al., 2023) needs pairs: for the same prompt, a better and a worse response. It
increases the probability of the chosen response relative to the rejected one, while a KL-style term
keeps the model close to where it started. It achieves much of what RLHF does without training a
separate reward model or running an RL loop, which made preference tuning accessible. Pairs are
naturally available from evals: the same task, one passing and one failing trial.

### RL with verifiable rewards

When you can *check* an answer automatically (unit tests pass, math answer matches, the eval task's
checks succeed), you can let the model try, score each attempt, and reinforce the successful ones.
GRPO (used for DeepSeek-R1) samples a group of attempts per prompt and uses their relative scores as
the advantage, avoiding a separate value model. This is how current reasoning and agentic models
learn to solve problems they've never seen demonstrated. Your eval tasks from lesson 20 are exactly
the kind of verifiable environment it needs.

## 3. Why full fine-tuning is expensive

Training with the Adam optimizer in mixed precision keeps several copies of the model in memory. Per
parameter:

| What | Bytes |
|---|---|
| weights (bf16) | 2 |
| gradients (bf16) | 2 |
| fp32 master copy of weights | 4 |
| Adam first moment (fp32) | 4 |
| Adam second moment (fp32) | 4 |
| **total** | **~16** |

For a 7B model: 7 × 10⁹ × 16 bytes ≈ **112 GB**, before activations. That's two 80 GB GPUs at
minimum, or several more in practice. And each fine-tuned version is a full 14 GB copy of the model
to store and serve.

## 4. LoRA: train a small update, freeze the rest

**LoRA** (low-rank adaptation; Hu et al., 2021) freezes the original weight matrix W and learns a
low-rank correction:

```
W' = W + (α / r) · B·A        A: r × d_in,   B: d_out × r,   r ≪ d
```

Instead of learning a full d_out × d_in update, it learns two thin matrices whose product has rank
at most r. The demo prints the savings:

<!-- result: lora | worked -->
```
4096x4096 attention proj   r=8   LoRA params     65,536 vs full   16,777,216 (0.39%)
4096x4096 attention proj   r=16  LoRA params    131,072 vs full   16,777,216 (0.78%)
4096x4096 attention proj   r=64  LoRA params    524,288 vs full   16,777,216 (3.12%)
4096x14336 MLP proj        r=8   LoRA params    147,456 vs full   58,720,256 (0.25%)
4096x14336 MLP proj        r=16  LoRA params    294,912 vs full   58,720,256 (0.50%)
4096x14336 MLP proj        r=64  LoRA params  1,179,648 vs full   58,720,256 (2.01%)
```
<!-- /result -->

The formula is `r × (d_in + d_out)`: for 4096 × 4096 at r = 16, 16 × 8192 = 131,072.

Gradients and optimizer state are needed only for A and B. The frozen W needs only its 2 bytes per
parameter. So a 7B model with LoRA needs ~14 GB for the base plus well under 1 GB for adapters and
their optimizer state, plus activations: it fits on one 24-48 GB GPU.

### The implementation

```python
class LoRALinear:
    def __init__(self, W, r=8, alpha=16, seed=0):
        self.W = W                                                  # frozen
        d_out, d_in = W.shape
        self.A = rng.normal(0, 1 / np.sqrt(d_in), (r, d_in))       # trainable, random
        self.B = np.zeros((d_out, r))                              # trainable, zero-init
        self.scale = alpha / r

    def __call__(self, x):
        return x @ self.W.T + self.scale * (x @ self.A.T) @ self.B.T

    def merged(self):
        return self.W + self.scale * self.B @ self.A
```

Details that come up in interviews:

- **B starts at zero**, so `B·A = 0` and the adapted layer is *exactly* the base model at step 0. The
  test checks `layer(x) == x @ W.T` before training. Training starts from a known-good point instead
  of a randomly perturbed one. (A is random, so the gradient for B isn't zero and learning can start.)
- **The forward pass never forms B·A.** It computes `x @ A.T` (n × r), then `@ B.T`. With r = 16 that's
  far cheaper than materialising a 4096 × 4096 matrix.
- **`alpha / r` scaling** keeps the update's magnitude roughly stable when you change r, so you don't
  need to re-tune the learning rate for every rank.
- **Merging.** After training, `merged()` folds the update into W: one matrix, the same shape as
  before, **zero inference overhead**. Or keep adapters separate: one base model in GPU memory can
  serve hundreds of customers' adapters, swapping a few megabytes per request (multi-LoRA serving,
  supported by vLLM and others).
- **Which layers.** In practice, adapters go on the attention projections (q, k, v, o) and often the
  MLP projections. More layers, more capacity, more parameters.

### What `r` controls: a demonstration

`train_demo` creates a target layer that differs from W by a **rank-4** change, then trains an
adapter to imitate it with only A and B updated:

<!-- result: lora | toy -->
> **Toy model.** A 64×64 layer trained with plain gradient descent on random data; the shapes, not the values, carry over to real models.

```
LoRA training demo: loss 0.02788 -> 0.000632 while the base weights stayed frozen
```
<!-- /result -->

Now vary the adapter's rank on the same problem (500 steps each):

<!-- result: lesson25 | toy -->
> **Toy model.** A 64×64 layer trained with plain gradient descent on random data; the shapes, not the values, carry over to real models.

| r | trainable params | loss before | loss after |
|---|---|---|---|
| 1 | 128 | 0.02788 | 0.016423 |
| 2 | 256 | 0.02788 | 0.009373 |
| 4 | 512 | 0.02788 | 0.000632 |
| 8 | 1,024 | 0.02788 | 0.001146 |
<!-- /result -->

Ranks 1 and 2 *can't* represent a rank-4 change, however long they train. Linear algebra says exactly
how much they must leave behind (the Eckart-Young theorem): the best rank-r approximation keeps the
r largest singular values. In this toy model, the change's singular values are 0.851, 0.674, 0.541, 0.490, so its total
"energy" is 0.851² + 0.674² + 0.541² + 0.490² = 1.711.

<!-- result: lesson25 | toy -->
> **Toy model.** A 64×64 layer trained with plain gradient descent on random data; the shapes, not the values, carry over to real models.

```
r = 1 can capture at most 0.851²              → leaves (1.711 − 0.724) / 1.711 = 58% of the loss
r = 2 can capture at most 0.851² + 0.674²     → leaves (1.711 − 1.179) / 1.711 = 31%
```
<!-- /result -->

The toy model's results, 0.0164 / 0.0279 = 59% and 0.0094 / 0.0279 = 34%, sit right at those floors.
Rank 8 has more capacity than needed; it reaches a slightly higher loss in 500 steps only because
it's converging more slowly, not because it can't fit.

That's the intuition for choosing r. LoRA works because the weight changes fine-tuning needs are
empirically **low-rank**: adapting a model to a format or style moves it along a few directions, not
thousands. Typical values are r = 8-64. If your task is genuinely new (a new language), higher ranks
or full fine-tuning may be needed.

### QLoRA

**QLoRA** (Dettmers et al., 2023) stores the frozen base in 4-bit precision (the NF4 format) and
dequantises on the fly during the forward pass, while the adapters train in 16-bit. A 7B base drops
from ~14 GB to ~4 GB, so it trains on a single consumer GPU or a free Colab GPU. The quality loss
relative to 16-bit LoRA is small for most tasks.

Common tooling: Hugging Face TRL and PEFT (the reference implementations), Unsloth (fast, memory-light
single-GPU training), Axolotl (config-driven recipes). Hosted APIs (OpenAI, Together, Fireworks and
others) offer fine-tuning without managing GPUs, using the same JSONL format this lesson exports.

## 5. Data is the whole game

Hermes Agent ships a batch runner to generate tool-calling trajectories, because Nous Research trains
its Hermes models on agent data. The insight behind it: the hard part of fine-tuning isn't the
training loop, which libraries handle. It's having thousands of examples of exactly the behaviour you
want and none of the behaviour you don't. Hermes Lite already records everything it does (sessions,
lesson 8; eval transcripts, lesson 20). `trajectories.py` turns those into training sets.

### Three output formats

```
openai    {"messages": [...], "tools": [...]}                   chat fine-tuning JSONL (OpenAI, TRL, Axolotl, Unsloth)
sharegpt  {"conversations": [{"from": "human"|"gpt"|"function_call"|"observation", ...}]}
dpo       {"prompt": [...], "chosen": [...], "rejected": [...]}
```

The ShareGPT conversion shows how tool use is represented in community formats: an assistant message
with tool calls becomes a `gpt` entry (if it had text) plus one `function_call` entry per call, and
each tool result becomes an `observation`. The test checks the sequence for a one-tool session is
`["system", "human", "function_call", "observation", "gpt"]`.

### Cleaning: privacy and consistency

```python
def clean(messages, system=GENERIC_SYSTEM):
    for m in messages:
        m = dict(m)
        if m["role"] == "system":
            m["content"] = system                                 # swap the private system prompt
        if isinstance(m.get("content"), str):
            m["content"] = redact(unwrap(m["content"]))           # strip wrappers, redact secrets
        if m.get("tool_calls"):                                   # secrets hide in arguments too
            m["tool_calls"] = [{**tc, "function": {**tc["function"],
                                "arguments": redact(tc["function"]["arguments"])}} for tc in m["tool_calls"]]
```

Three things happen to every message:

1. **The system prompt is replaced** with a generic one. The real one contains the user's memory
   (lesson 6), their environment, maybe their name. That's private data that would end up in the
   model's weights, where it can be extracted. It would also teach the model to rely on context it
   won't have at inference time. Stored sessions don't include the system prompt at all, so `clean`
   inserts the generic one.
2. **Spotlight wrappers are stripped** (`unwrap`). The random-id wrappers from lesson 22 are noise to
   a model being trained, and a model that learns to expect them could become dependent on them.
3. **Secrets are redacted, in tool results *and* in tool-call arguments.** The second part was added
   because a test caught a key the model had put into a `curl` command's arguments. Secrets don't only
   come from tool output; the model writes them too.

The test asserts the private system prompt is gone, a 20-character secret is gone, and no
`<untrusted_data` remains in the exported data.

### Filtering: what you train on is what you get

SFT imitates *everything* in the data. Train on every session and you teach the model your agent's
mistakes: the wrong tool calls, the loops, the hallucinated file paths. So:

- **From sessions**: `from_sessions` skips sessions with tool errors (any tool result starting with
  `{"error"`) and sessions below a minimum number of user turns. A crude but effective filter.
- **From evals**: `from_eval_report(only_passed=True)` keeps only trials whose checks passed. This is
  **rejection sampling** (also called filtered behaviour cloning): run the agent many times on many
  tasks, keep the successes, train on them, and repeat with the improved model. Each round, the model
  learns from its own best behaviour. The test confirms only the passing trajectory survives.

Run 50 tasks × 4 trials with a pass rate of 60%, and you get ~120 passing trajectories. Tasks the
agent always fails contribute nothing, which is a bias to know about: the data over-represents what
the model can already do. Harder tasks need demonstrations from a stronger model (distillation) or a
human.

### DPO pairs from evals

```python
def dpo_pairs(report):
    by_task = {}
    for r in report["results"]:
        if r.get("messages"):
            by_task.setdefault(r["task_id"], {}).setdefault(r["passed"], r)
    for outcome in by_task.values():
        if True in outcome and False in outcome:
            good, bad = clean(outcome[True]["messages"]), clean(outcome[False]["messages"])
            split = next(i for i, m in enumerate(good) if m["role"] == "assistant")
            yield {"prompt": good[:split], "chosen": good[split:], "rejected": bad[split:]}
```

For each task with at least one passing and one failing trial, the prompt is everything before the
first assistant message (system + user), the chosen continuation is the passing trial's trajectory,
and the rejected one is the failing trial's. Tasks that always pass or always fail produce no pair:
there's nothing to prefer. Tasks with a mix of outcomes, the ones at the edge of the model's ability,
are exactly where preference data teaches the most.

One limitation to notice: the split assumes both trials share the same prefix. That's true for
single-turn tasks. For multi-turn tasks the chosen and rejected continuations include later user
messages too, which is still valid data but makes the "response" much longer than one reply.

### The rest of the checklist

- **Deduplicate.** Fifty near-identical "list the files" sessions overweight one trivial behaviour.
- **Balance.** If 80% of your data is one task type, the model drifts toward it.
- **Hold out.** Keep eval tasks that never appear in training, or you'll measure memorisation.
- **Quality over quantity.** For a narrow behaviour, a few hundred to a few thousand clean examples
  usually beat 100,000 noisy ones.
- **Consent and licensing.** Production logs are user data. Training on them needs a policy (and
  often consent), and some providers' terms restrict training on their models' outputs.

## 6. The loop, end to end

```
run evals with transcripts ─► export passing trajectories (SFT) / mixed outcomes (DPO)
        ▲                                       │
        │                                       ▼
compare on held-out evals ◄── serve the adapter ◄── train LoRA (TRL / Unsloth / hosted API)
        │
        └─► ship only if it beats base model + best prompt, with no regressions
```

The comparison at the end is against **the base model with your best prompt**, not the base model
with a lazy prompt. Fine-tuning has to beat the cheap alternative to be worth its upkeep.

## Common mistakes

- **Fine-tuning for knowledge.** Use RAG; facts change and fine-tuned facts can't be cited or updated.
- **No baseline, no held-out eval.** You can't tell if it helped or what it broke.
- **Training on unfiltered logs.** The model learns your agent's failures.
- **Leaking private data** through system prompts, memory or secrets in tool arguments.
- **Evaluating on training tasks.** Measures memorisation.
- **Comparing against a weak prompt.** The fine-tune "wins" against a strawman.
- **Rank too high by reflex.** More parameters means slower training and more forgetting, often for nothing.

## Key takeaways

- Prompting → few-shot → RAG → fine-tuning, moving on only when evals plateau.
- Fine-tune for behaviour, format, cost and latency; never for changing knowledge.
- SFT imitates, DPO prefers, RL optimises a reward; distillation compresses a big model into a small one.
- LoRA trains a rank-r update (B zero-initialised, mergeable): ~1% of parameters, one GPU; QLoRA adds a 4-bit base.
- The data decides the outcome: filter to successes, scrub private context and secrets, dedupe, hold out.

## Interview questions

1. **RAG or fine-tuning for a support bot over product documentation?** RAG: docs change and answers
   need sources. Maybe fine-tune later for tone or format once the RAG system is evaluated.
2. **Explain LoRA. Why does it work, and what does r control?** Freeze W, learn a rank-r update B·A
   (B zero-initialised); it works because fine-tuning updates are empirically low-rank. r caps the
   update's rank: too low can't represent the change, too high wastes compute and risks forgetting.
3. **How much GPU memory does full fine-tuning of a 7B model need, and how does LoRA change that?**
   ~16 bytes per parameter with Adam in mixed precision, ~112 GB plus activations. LoRA keeps the base
   frozen at 2 bytes per parameter (~14 GB) with small trainable adapters; QLoRA shrinks the base to ~4 GB.
4. **SFT vs DPO vs RL: what data does each need and what does each teach?** SFT: demonstrations;
   imitation. DPO: chosen/rejected pairs; relative preference. RL: a reward or verifier; optimises
   outcomes, including behaviours never demonstrated.
5. **How would you build a training set from production agent logs? What could go wrong?** Filter to
   successful trajectories, scrub private data and secrets, dedupe, balance, hold out an eval split.
   Risks: imitating failures, privacy leaks, distribution shift, consent and licensing.
6. **You fine-tuned and your eval went up 5%, but users complain. What happened?** The eval isn't
   representative, the improvement isn't significant, the eval leaked into training, or the model
   regressed on abilities the eval doesn't cover.

## Exercises

1. Run the eval suite with `-n 5 --keep-transcripts` on a free model and export the passing
   trajectories. How many records per task? Which tasks contribute nothing, and why?
2. Export DPO pairs from the same run. How many tasks produced a pair? Read one pair and describe
   what distinguishes chosen from rejected.
3. Change `train_demo` so the target differs by a rank-8 change, and repeat the rank table. Predict
   the floors for r = 2 and r = 4 from the singular values before running it.
4. Fine-tune a small open model (Qwen 0.5-1.5B, say) with Unsloth on a free Colab GPU using your
   exported data, serve it with Ollama, and run the eval suite against it. Compare with the base model
   and your best prompt.
5. Add near-duplicate detection to the exporter (hash normalised user prompts) and report how many
   records it drops.

Next: [Lesson 26: Cost and latency](26-cost-routing-caching.md)

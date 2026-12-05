# Capstone 6: Distil a frontier model into a small one, serve it, route between them

> **After Part 6** · **Time:** 2-3 weeks part-time · **Builds on lessons** 23-26 (MCP, serving,
> fine-tuning, cost routing and cascades), plus 20 (evals); lesson 50 (text-to-SQL) is worth reading
> ahead · **Rules:** [capstones README](README.md)

## Why this project

The most common cost question in AI engineering: *we're paying for a frontier model on every
request. Could a small model do this task?* Answering it properly takes the whole stack: a clear
task with an objective metric, good training data, fine-tuning, serving, and a router that sends
only the hard cases to the expensive model. You'll do all of it, and end with a **cost-versus-
accuracy chart** that makes the decision obvious.

The task is **text-to-SQL**: turn a question about a database into a SQL query. It's a real
product category (analytics assistants, "chat with your data") and it has an objective metric:
run the query and compare its results with the correct query's results. No judge needed.

## What you're building

1. A fine-tuned small open model (about 1-3B parameters, for example a current Qwen coder model)
   that writes SQLite queries from a question and a schema.
2. A serving setup: the model quantized and served locally (Ollama, llama.cpp or vLLM) with an
   OpenAI-compatible API.
3. **An MCP server** that any MCP client (Claude Desktop, Claude Code, your capstone 1 agent) can
   use to query a database in plain English: tools such as `list_tables`, `describe_table` and
   `ask(question)`, which writes the SQL, runs it read-only and returns rows.
4. **A cascade router**: try the small model first and escalate to the frontier model only when a
   confidence signal says the small model is probably wrong.

## Rules for this capstone

- **Data:** [Spider 1.0](https://yale-lily.github.io/spider): train on its training set (about
  7,000 questions) and evaluate on its dev set (1,034 questions over databases that don't appear
  in training). [BIRD](https://bird-bench.github.io/) is a harder alternative, or an extra.
- **Allowed:** PEFT, TRL, Unsloth or Axolotl for training (writing a trainer isn't the point),
  `transformers`, `bitsandbytes`, llama.cpp, Ollama or vLLM, an MCP SDK, Weights & Biases or MLflow
  (free tiers), free Colab or Kaggle GPUs.
- **Write yourself:** data generation and filtering, the evaluation (execution accuracy), the
  serving glue, the MCP server's tools and safety checks, the router and every experiment.
- The frontier "teacher" and "big model" can be any free-tier API model; say which one.

## Milestones

### M1: Baselines
**Done when**
- [ ] Execution accuracy on Spider dev, with confidence intervals, for: the small base model
      zero-shot, the small model few-shot, and the frontier model zero-shot.
- [ ] Cost per 1,000 queries and p50/p95 latency for each.
- [ ] Your execution-accuracy evaluation is checked against the official evaluation script on a
      sample, and they agree.

### M2: Training data
Start from Spider's training set. Add synthetic examples written by the frontier model for the
training databases, and **keep only examples whose SQL executes and returns the expected result**
(execution-verified filtering).

**Done when**
- [ ] A data card: sources, size, filtering steps with how many examples each step removed, and the
      prompt format.
- [ ] Decontamination: you show that no dev database, and no dev question, appears in training.
- [ ] You've measured whether the synthetic data helps (train with and without it).

### M3: Fine-tuning
LoRA or QLoRA on the small model.

**Done when**
- [ ] A small hyperparameter sweep (for example LoRA rank and learning rate, at least 4 runs),
      tracked, with the choice explained.
- [ ] Dev accuracy evaluated on checkpoints during training, so you can see when it stops improving.
- [ ] You can explain what LoRA trains, how many parameters that is for your model, and why it
      works (lesson 25).

### M4: Serving and the MCP server
Merge the adapter, quantize (for example to a 4-bit GGUF), serve it, and build the MCP server.

**Done when**
- [ ] Accuracy after quantization is measured: how much did 4-bit cost?
- [ ] Tokens/s and latency of your served model are measured on your hardware.
- [ ] The MCP server works from a real MCP client, with a screenshot or recording in the README.
- [ ] Safety, enforced in code: read-only database connection, only `SELECT` statements (parse,
      don't regex), row limits, query timeouts. Tests try to get around each one.

### M5: The cascade
Answer with the small model; escalate to the frontier model when the confidence signal fires.
Candidate signals: the SQL fails to execute; several samples from the small model disagree on the
*results* (self-consistency); the query returns no rows; the model's own token probabilities.

**Done when**
- [ ] At least two confidence signals are compared.
- [ ] A chart of accuracy against cost: small only, frontier only, and the cascade at several
      thresholds, with the cascade's best operating point marked.
- [ ] You report the escalation rate and how much of the frontier model's accuracy the cascade
      keeps.

### M6: Error analysis
**Done when**
- [ ] At least 40 failures of the fine-tuned model classified (wrong join, missing GROUP BY, nested
      query, wrong column, value formatting...), with what would fix the biggest category.

## The measurement

| Model / setup | Spider dev execution accuracy (95% CI) | Cost per 1k queries | p50 latency |
|---|---|---|---|
| Small base, zero-shot | | | |
| Small base, few-shot | | | |
| Small fine-tuned (Spider train only) | | | |
| Small fine-tuned (+ verified synthetic data) | | | |
| Small fine-tuned, 4-bit quantized | | | |
| Frontier model | | | |
| Cascade at your chosen threshold | | | |

Plus the accuracy-versus-cost chart, and accuracy by Spider difficulty level (easy, medium, hard,
extra hard) for the main setups.

## Stretch goals (one is needed for Portfolio-ready)
- **Evaluate on BIRD** too, and explain why scores drop.
- **Preference tuning:** DPO on pairs of (query that executes correctly, query that doesn't),
  measured against supervised fine-tuning alone.
- **Serve with vLLM** and measure throughput under concurrent load with continuous batching.
- **Use it for real:** connect the MCP server to a real dataset you care about and write up what
  works and what doesn't on questions you didn't design.

## Where people get stuck
- How do you put a database schema into the prompt? What do you do when it's too long?
- Two queries return the same rows in a different order. Is that correct?
- Your synthetic data looks great but accuracy drops. What should you inspect first?
- Training loss keeps falling and dev accuracy has stopped improving. What's happening?
- Self-consistency needs several samples per question. What does that do to the small model's
  cost advantage?

## Questions the review (and interviews) will ask
1. When would you fine-tune rather than improve the prompt or add retrieval?
2. Explain LoRA: what's trained, what's frozen, and how many parameters that is in your model.
3. How did you make sure the dev set didn't leak into training?
4. What did quantization cost you, and how did you decide it was acceptable?
5. Walk me through the cascade's decision for one question. What's the cost of a wrong escalation
   versus a missed one?
6. Your MCP server runs SQL against someone's database. How do you stop it from deleting data?
7. If the frontier model's price halves next month, does your conclusion change?

## Resume bullet (fill in your numbers)
> Fine-tuned a **1.5B** open model with QLoRA on **N** execution-verified text-to-SQL examples,
> raising Spider execution accuracy from **X%** to **Y%** (frontier API: **Z%**). Served it
> 4-bit quantized behind an MCP server and an execution-aware cascade that kept **W%** of
> frontier accuracy at **1/K** of the cost.

## Getting started
1. Download Spider, write the execution-accuracy evaluation, and run the frontier model on 100 dev
   questions. Everything else is compared against this.
2. Run the small base model on the same 100 to see the gap you're closing.
3. Do one end-to-end fine-tuning run on a small slice of data on free Colab before scaling up.
   Get the pipeline working before optimising it.

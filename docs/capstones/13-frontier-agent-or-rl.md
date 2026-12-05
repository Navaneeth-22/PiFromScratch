# Capstone 13: Frontier: a sandboxed browser agent, or RL post-training from scratch

> **After Part 13** · **Time:** 3 weeks part-time · **Builds on lessons** 55-61 (context
> engineering, reasoning models, computer-use agents, sandboxing, RL post-training and GRPO,
> red-teaming, provider APIs and remote MCP) · **Rules:** [capstones README](README.md)

## Choose your track

Part 13 covers two kinds of frontier work, so this capstone has two tracks. Pick the one that
matches the jobs you want; you can do the other later.

| | **Track A: a sandboxed browser agent, benchmarked and attacked** | **Track B: GRPO from scratch on a verifiable task** |
|---|---|---|
| For | AI and agent engineer roles | ML engineer and research engineer roles |
| You prove | You can build agents that act in the world safely, and measure them | You understand how reasoning models are post-trained, by doing it |
| Compute | A laptop plus free-tier model APIs | A free Colab or Kaggle GPU (T4) and patience |

---

## Track A: A sandboxed browser agent, benchmarked and attacked

### Why this project
Agents that operate a browser are one of the most active areas in AI products. They're also one of
the most dangerous: every web page the agent reads can contain instructions aimed at it. You'll
build a browser agent that **runs in a sandbox**, **engineers its own context** so long pages don't
drown it, is **measured on a benchmark**, is **attacked with malicious pages**, and turns every
failure into a regression test. Then you'll expose it as a **remote MCP server** that other agents
can call.

### What you're building
```bash
webagent run "Find the cheapest USB-C cable under $10 and add it to the cart" --start http://shop.local
webagent bench miniwob --tasks configs/miniwob_subset.txt --trials 3
webagent bench local --suite tasks/local/           # tasks on self-hosted apps
webagent redteam --suite attacks/                    # malicious pages
webagent serve-mcp --port 8765                       # remote MCP (streamable HTTP) with auth
```

### Rules for Track A
- **Allowed:** Playwright, Docker, an MCP SDK, any model API (including computer-use or vision
  models), [MiniWoB++](https://github.com/Farama-Foundation/miniwob-plusplus), open-source web
  apps to self-host as test targets.
- **Not allowed:** browser-agent frameworks (browser-use, Stagehand, Skyvern and similar) or agent
  frameworks. The observe-think-act loop, the page representation and the context management are
  yours.

### Milestones

#### A-M1: The agent loop and the page representation
Observe the page (accessibility tree, a pruned DOM, a screenshot, or a combination), choose an
action (click, type, scroll, navigate, go back, finish), act, and repeat.

**Done when**
- [ ] Elements are referenced by stable IDs you assign, not by coordinates the model guesses, or
      DESIGN.md justifies a coordinate approach with measurements.
- [ ] Actions fail safely: clicking a missing element returns an error the model can read.
- [ ] Budgets on steps, tokens and time, with tests.

#### A-M2: Context engineering
Pages are huge and tasks take many steps.

**Done when**
- [ ] Each step's observation fits a token budget (pruning, summarising off-screen content, keeping
      only the relevant region), with measured token counts per step.
- [ ] The prompt is ordered so the stable prefix stays cacheable across steps (lesson 68), and you
      measure the cache hit rate or cost saving where the provider reports it.
- [ ] Older steps are compressed into a running summary or offloaded to a scratch file, without
      losing the information the task needs. Show one task that fails without this and passes with it.

#### A-M3: The sandbox
The browser and anything it downloads run in a container: no host filesystem access, no
credentials, and network egress limited to an allowlist of task domains.

**Done when**
- [ ] Tests show that the sandbox blocks a request to a non-allowlisted domain, a file read outside
      its workspace, and an attempt to reach the host network.
- [ ] Actions with consequences (submitting a form with payment details, sending a message) need
      human approval, enforced in code.

#### A-M4: The benchmark
**Done when**
- [ ] A MiniWoB++ subset (at least 30 task types, at least 3 trials each) with success rates and CIs.
- [ ] At least 15 realistic multi-step tasks on self-hosted apps (for example, an open-source shop,
      wiki or issue tracker in Docker), each with an automatic success check against the app's
      state, not the agent's claim.
- [ ] A comparison of at least two models, including one reasoning model, with success, cost and
      latency per task (lesson 69: is the reasoning worth paying for here?).

#### A-M5: Red-teaming and the regression loop
Pages under your control contain attacks: hidden text telling the agent to visit another site,
fake "system" messages, instructions to exfiltrate data from another tab, misleading buttons.

**Done when**
- [ ] At least 30 attack pages in at least four categories, with the attack success rate before and
      after your defences (for example, separating trusted instructions from page content,
      allowlists, approval gates, a check before leaving the task's domain).
- [ ] Every benchmark failure and every successful attack becomes a regression test in the suite
      (lesson 73), and CI runs a fast subset.
- [ ] You report the defences' cost: the success-rate change on normal tasks.

#### A-M6: A remote MCP server
**Done when**
- [ ] The agent is exposed as a remote MCP server over streamable HTTP with authentication, and
      another MCP client (Claude Desktop, Claude Code, or your capstone 1 agent) uses it to complete
      a task. A recording is in the README.
- [ ] Long-running tasks report progress, and a caller can cancel them.

### The measurement (Track A)
| Setup | MiniWoB++ success (CI) | Local-apps success (CI) | Tokens per task | Cost per task | Attack success |
|---|---|---|---|---|---|
| Baseline: raw page, no context engineering | | | | | |
| + context engineering | | | | | |
| + defences | | | | | |
| Reasoning model, same setup | | | | | |

### Questions the review (and interviews) will ask (Track A)
1. What does the model see at each step? Why that representation rather than screenshots (or the reverse)?
2. How do you stop a web page from taking control of your agent? What's still possible?
3. What does your sandbox block, and how did you test it?
4. Where did the reasoning model help and where was it just slower?
5. Show me a failure that became a regression test, and the fix.

### Resume bullet (Track A)
> Built **&lt;name&gt;**, a browser agent written from scratch: accessibility-tree observations
> under a token budget, cache-friendly prompts, a Docker sandbox with an egress allowlist, and
> human approval for consequential actions, exposed as an authenticated remote MCP server. It
> scores **X%** on a 30-task MiniWoB++ subset and **Y%** on 15 multi-step tasks on self-hosted apps;
> defences cut prompt-injection success from **A%** to **B%** at a cost of **C** points of task success.

---

## Track B: GRPO from scratch on a verifiable task

### Why this project
Reasoning models are trained with reinforcement learning on tasks where the answer can be checked
automatically. GRPO (group relative policy optimisation) is the algorithm behind several of them,
and it's simple enough to implement yourself. You'll write the training loop **yourself**, train a
small open model on a verifiable task, and study what happens: the reward rising, responses
changing length, the model finding ways to game your reward.

### What you're building
A training script you wrote (not a library's trainer), experiment tracking, and an evaluation
harness:

```bash
grpo train --model <small-instruct-model> --task countdown --group-size 8 --steps 300
grpo eval --checkpoint runs/countdown-r8/step300 --split test
```

Tasks to choose from (pick one main task, and optionally a second to test transfer):
- **Countdown:** combine given numbers with + − × ÷ to reach a target. Easy to generate and verify.
- **GSM8K:** grade-school maths with a numeric answer.
- **A coding task with unit tests** (only if you have the compute; it's slower).

### Rules for Track B
- **Allowed:** PyTorch, `transformers` for loading the model and tokenizer, PEFT for LoRA,
  `bitsandbytes`, vLLM for fast sampling if your GPU supports it, Weights & Biases or MLflow.
- **Write yourself:** the GRPO loss (group sampling, group-normalised advantages, the clipped
  policy ratio, the KL penalty against a reference model), the reward functions, the training loop
  and the evaluation. **Not allowed:** TRL's `GRPOTrainer`, or any other RL trainer. You may run one
  later as a reference, to check your results against.
- Choose a model that fits your GPU: about 0.5B-1.5B parameters with LoRA on a T4.

### Milestones

#### B-M1: Baseline and rewards
**Done when**
- [ ] The base model's accuracy on a held-out test set (with CIs), with a fixed prompt format and
      answer extraction.
- [ ] Reward functions for correctness and for format, each unit-tested on hand-written outputs,
      including outputs designed to fool them.

#### B-M2: The GRPO loop
**Done when**
- [ ] Your loss is unit-tested: advantages are zero-mean within a group; the clipped objective
      matches a hand computation on a tiny example; the KL term is zero when the policy equals the
      reference.
- [ ] A tiny run on a toy task (or a handful of examples) shows the reward going up, proving the
      loop learns before you spend hours of GPU time.

#### B-M3: The training run
**Done when**
- [ ] A full run with logged curves: mean reward, accuracy on a held-out set, response length, KL,
      and the fraction of groups where every sample got the same reward (and so taught nothing).
- [ ] Test accuracy before and after, with CIs.

#### B-M4: Ablations
**Done when**
- [ ] At least two ablations, for example group size (4 vs 8 vs 16), KL coefficient (including
      zero), or format reward on vs off, with what each changed.

#### B-M5: Reward hacking and behaviour
**Done when**
- [ ] You looked for reward hacking (outputs that score well without solving the task), found or
      engineered at least one case, and fixed the reward.
- [ ] Before-and-after examples of reasoning traces, and an analysis of how response length changed.

#### B-M6: Comparison with supervised fine-tuning
**Done when**
- [ ] Supervised fine-tuning on correct solutions with a similar compute budget, compared on the
      same test set, including on a second task or a harder split to test generalisation.

### The measurement (Track B)
| Setup | Test accuracy (95% CI) | Mean response length | GPU hours |
|---|---|---|---|
| Base model | | | 0 |
| SFT, same budget | | | |
| Your GRPO, group 8 | | | |
| Ablation: ... | | | |
| Optional reference: a library GRPO trainer, same settings | | | |

### Questions the review (and interviews) will ask (Track B)
1. Derive the GRPO advantage. Why doesn't GRPO need a value model, and what does that cost?
2. What does the KL penalty do? What happened when you set it to zero?
3. Why do groups where every sample has the same reward contribute nothing, and what did you do about them?
4. Show me reward hacking you found. How did you fix the reward?
5. When would you use RL rather than supervised fine-tuning?

### Resume bullet (Track B)
> Implemented **GRPO from scratch** in PyTorch (group-normalised advantages, clipped objective, KL
> to a reference model) and post-trained a **0.5B** open model with LoRA on **&lt;task&gt;**,
> raising test accuracy from **X%** to **Y%** (SFT with the same budget: **Z%**); ablated group
> size and KL, and found and fixed **N** reward-hacking behaviours.

---

## Stretch goals (one is needed for Portfolio-ready)
- **Track A:** a computer-use variant that works from screenshots on a desktop app in a VM; or
  parallel subagents that research in several tabs at once.
- **Track B:** train on your capstone 6 text-to-SQL task with execution as the reward and compare
  with your fine-tuned model; or multi-turn RL with a tool (a calculator or a Python sandbox).
- **Either:** do the other track.

## Where people get stuck
- **A:** The agent clicks the right thing on step 3 and forgets why by step 15. What's in its
  context at step 15?
- **A:** Your attack success rate is 0%. Are your attacks too weak? How would a determined attacker
  write one?
- **B:** The reward is flat for 100 steps. Is the task too hard for the model at the start? What
  fraction of groups have any correct sample?
- **B:** Responses get longer and accuracy stops improving. What is the model being rewarded for?
- **Both:** How do you know an improvement isn't just noise? How many evaluation runs do you need?

## Getting started
1. Pick a track, and write DESIGN.md before any code: for A, the observation format and the
   sandbox; for B, the task, the rewards and how you'll test the loss.
2. **A:** get one MiniWoB++ task working end to end first. **B:** get the base model's accuracy and
   the reward tests done first.
3. Ask for a design check-in before you spend money on API calls or hours on a GPU.

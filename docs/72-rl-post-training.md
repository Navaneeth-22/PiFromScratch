# Lesson 72: RL post-training and GRPO

**Code:** [`internals/grpo.py`](../hermes_lite/internals/grpo.py) · **Tests:** `tests/test_frontier.py` (GRPO tests) · **Run:** `uv run python -c "from hermes_lite.internals import grpo; print(grpo.train()[1].success[-1])"`

Lesson 25 introduced the three ways to post-train a model (SFT imitates, DPO prefers, RL optimises a reward)
and spent most of its time on SFT and LoRA. This lesson goes deep on the third, because it's what changed the
field: reinforcement learning with verifiable rewards (RLVR) produced the reasoning models of 2025 (lesson 69),
and RL in tool-using environments is how labs now train agentic models. Even if you never run a training job,
interviews at labs and agent startups expect you to explain how it works, what can go wrong, and how an eval
harness like lesson 20's becomes a training environment.

The method is GRPO, the algorithm behind DeepSeek-R1 and most open reasoning recipes. `grpo.py` implements it
in numpy on a task small enough to train in a second, so every term of the objective is visible and every
claim below is a measured result.

## What you'll learn

- Policy gradients from first principles: why "push up what got rewarded" works, and why it's noisy.
- PPO in one paragraph, and why GRPO drops its value network.
- GRPO line by line: group advantages, the clipped ratio, the KL penalty.
- What a training run shows: dead groups, group size, the KL trade-off, reward hacking.
- The 2025 variants (Dr. GRPO, DAPO, GSPO) and what each fixes.
- Rewards: verifiable, judged, process; and how they get hacked.
- Agentic RL: environments, rollouts and why eval tasks are training environments.
- When an AI engineer should and shouldn't reach for RL.

## 1. The task

The "model" writes three digits. The prompt is a target number; the reward is 1 if the digits sum to the target
and 0 otherwise:

```python
def reward(target, digits):
    return 1.0 if int(digits.sum()) == target else 0.0
```

That's a **verifier**, not a learned reward model: a program checks the answer, exactly like unit tests check
code or a maths checker compares a final answer. The policy is a table of logits, one row of 10 per (target,
position), so `softmax` gives the probability of each digit. A real LLM computes those logits with a
transformer from the whole prompt and the tokens so far; everything else in this lesson is the same.

A random policy solves it about 5% of the time (between 1.5% for targets 4 and 23 and 7.5% for 13), which
gives RL something to start from. That's the first rule of RLVR: **the model must sometimes succeed already.**
RL sharpens behaviour the model can already produce occasionally; it doesn't create skills from nothing. That's
why it's applied after pretraining and SFT, not instead of them.

## 2. Policy gradients

We want to raise the expected reward `J = E[R]` over answers sampled from the policy. The policy gradient
theorem says:

```
∇J = E[ R · ∇ log π(answer) ]
```

Sample answers, and nudge the log-probability of each one up in proportion to its reward. For a softmax over
logits, `∇ log π(token) = onehot(token) − probs`, so the update for one sampled token is just:

```python
grad[t] += R * (np.eye(10)[token] - probs)
```

That's **REINFORCE** (1992). It works, but it's noisy: with rewards of 0 and 1, every successful answer gets
pushed up by the same amount however lucky it was, and failures teach nothing. The fix is a **baseline**:
subtract the expected reward, so the update becomes `(R − b) · ∇ log π`. Better-than-expected answers go up,
worse-than-expected ones go down, and the variance drops a lot without biasing the gradient.

**PPO** (2017), the RLHF algorithm behind the first ChatGPT, learns the baseline: a second network (the
critic) predicts the expected reward from each state. It also clips how far one update can move the policy.
It works well and is expensive: during training you hold the policy, a frozen reference copy, a reward model
and the critic, each a full-size LLM, and the critic is notoriously hard to train for long text.

## 3. GRPO: the group is the baseline

GRPO (DeepSeekMath, 2024) removes the critic. For each prompt, sample a **group** of G answers, and use the
group's own rewards as the baseline:

```python
def group_advantages(rewards, scale_by_std=True, eps=1e-6):
    adv = rewards - rewards.mean()
    if scale_by_std:
        adv = adv / (rewards.std() + eps)
    return adv
```

For a group of 8 with two successes: the successes get advantage +1.73, the failures −0.58. No critic,
no extra model: the other answers to the same prompt tell you what "expected" is.

The full objective, per token, is PPO's clipped surrogate plus a KL penalty:

```
ratio = π(token) / π_old(token)                 # π_old: the policy that sampled the batch
L = − min(ratio·A, clip(ratio, 1−ε, 1+ε)·A)  +  β · KL(π ‖ π_ref)
```

In `train()`, each piece is a line or two:

```python
ratio = p[idx, s] / p_old[idx, s]
clipped = (a > 0) & (ratio > 1 + clip) | (a < 0) & (ratio < 1 - clip)
w = np.where(clipped, 0.0, ratio * a)            # no gradient where the clip is active
w = w - beta * (1 - p_ref[idx, s] / p[idx, s])   # gradient of the k3 KL estimator
grad[t] += (w[:, None] * (onehot - p)) / group
```

- **The ratio and the clip** let you take more than one gradient step on the same batch of samples (here
  `inner_epochs=2`) without the policy running away from the one that generated them. Once a token's
  probability has moved more than ε (20%) in the direction its advantage pushes, its gradient is cut off.
  That's PPO's trust region, kept intact.
- **The KL penalty** keeps the policy near the reference model (the starting checkpoint), so it doesn't
  forget everything else it knew while chasing this reward. GRPO uses the "k3" estimator
  `r − log r − 1` with `r = π_ref/π`, which is always ≥ 0 and cheap to compute from sampled tokens:

  ```python
  def kl_k3(p, p_ref, tokens):
      r = p_ref[idx, tokens] / p[idx, tokens]
      return float(np.mean(r - np.log(r) - 1))
  ```

## 4. What a training run shows

<!-- lesson-results: toy -->
> **Toy model.** Every result in this lesson comes from `internals/grpo.py`: a tiny tabular policy trained on
> a digit-sum task. The mechanisms are the real ones; the numbers are not predictions for a real model.

150 steps, 8 prompts per step, groups of 8, success measured on fresh samples ("start" is the mean of the
first 5 steps, "end" the mean of the last 10, KL at the final step;
`uv run python -m hermes_lite.devtools.lesson_demos 59` reprints the table):

<!-- result: lesson72 | toy | ignore=0.02 0.2 -->
> **Toy model.** A tabular policy that writes 3 digits to hit a target sum, one seed per run; real RL runs are far noisier, so compare shapes, not values.

| Run | Success at start | Success at end | Groups with no signal (start → end) | Final KL |
|---|---|---|---|---|
| GRPO (default: β = 0.02, G = 8) | 0.04 | **0.81** | 0.70 → 0.42 | 2.67 |
| REINFORCE (no baseline) | 0.04 | 0.54 | 0.70 → 0.44 | 1.13 |
| GRPO without std scaling | 0.04 | 0.37 | 0.68 → 0.30 | 1.50 |
| GRPO, β = 0 (no KL) | 0.04 | 0.92 | 0.70 → 0.76 | 5.09 |
| GRPO, β = 0.2 | 0.04 | 0.08 | 0.70 → 0.59 | 0.19 |
| GRPO, G = 4 | 0.04 | 0.51 | 0.85 → 0.54 | 2.33 |
| GRPO, G = 16 | 0.04 | 0.95 | 0.50 → 0.49 | 2.65 |
| hackable reward | 0.05 | **0.04** (reward 0.97) | 0.15 → 0.80 | 0.92 |
<!-- /result -->

Read it row by row; each one is a lesson that holds at scale.

**The baseline matters.** GRPO reaches 0.81 where REINFORCE reaches 0.54 with the same samples. Relative
advantages push failures *down* as well as successes up, and they keep the update size stable as the
success rate changes.

**Most groups teach nothing.** At the start, 70% of groups have the same reward for all 8 answers, almost
always all zeros. Their advantages are all zero, so they contribute no gradient at all: the compute that
generated them is wasted. At the end of the β = 0 run, 76% of groups are flat again, now because they're
*all correct*. Learning happens only in the band of prompts the model sometimes solves. Per-target success at
the end shows the same thing from the other side: targets the random policy almost never hit (23: 1.5% at the
start) are still at 0.15, while middle targets reach 0.9+. Production recipes act on this directly: they
filter the dataset to prompts with intermediate pass rates and resample groups that came out all-equal
(DAPO's "dynamic sampling"), and they build curricula that get harder as the model improves.

**Group size is a compute/variance trade-off.** G = 4 often produces groups with no success at all (85% flat
at the start); G = 16 nearly always has at least one, so it learns faster per step, at four times the
sampling cost. In real training, generating samples dominates the cost, so G (commonly 8 to 64) is one of
the main budget decisions.

**The KL penalty is a leash.** With β = 0 the policy moves furthest from the reference (KL 5.1) and scores
highest on this task. With β = 0.2 it barely moves and barely learns. On a real model the right β
depends on what you can afford to lose: the KL term is what stops RL on maths from degrading the model's
writing or its safety behaviour. Several 2025 recipes for reasoning dropped or shrank the KL term, and they
watched other benchmarks closely to make sure nothing else regressed.

**Std scaling speeds things up here, and that's not the whole story.** Dividing by the group's standard
deviation gives a rare success in a group of 8 a large advantage (+2.65), which helps when rewards are sparse.
The Dr. GRPO paper (2025) points out that it also changes *which* prompts dominate the update (nearly-all-pass
and nearly-all-fail groups get boosted), and that GRPO's per-sequence length normalisation biases the model
toward longer wrong answers. Faster isn't the same as optimising the right objective.

**The model optimises the reward you wrote, not the one you meant.** The hackable run's checker has a bug:
it pays for any answer starting with 9. The reward climbs to 0.97; the real success rate falls to 0.04. The
model found the bug faster than it would have learned the task. This is reward hacking, and it's the central
risk of RL on real systems (§6).

## 5. The 2025 variants

Open reasoning research in 2025 produced several fixes to GRPO, all small changes to the objective above:

| Variant | Change | Fixes |
|---|---|---|
| **Dr. GRPO** | no std division; no per-sequence length normalisation | biases toward certain prompts and toward long wrong answers |
| **DAPO** | separate clip bounds (raise the upper one); drop all-equal groups and resample; token-level loss; penalty for overlong answers | entropy collapse (the model stops exploring), wasted compute on dead groups, length bias |
| **GSPO** | importance ratio per *sequence* instead of per token | instability, especially for mixture-of-experts models where per-token ratios are noisy |
| **RLOO** | baseline = mean reward of the *other* answers in the group | an unbiased leave-one-out baseline, no critic |

You don't need to memorise them. Know the shape of the arguments: where the variance comes from, which prompts
get weight, and how length interacts with per-token averaging. `grpo.py`'s `scale_by_std` switch is a place
to try the first one.

## 6. Rewards and how they break

| Reward type | Examples | Strength | Failure |
|---|---|---|---|
| verifiable outcome | unit tests pass, maths answer matches, SQL result matches, JSON validates | cheap, objective, hard to argue with | only as good as the checker; sparse |
| format rewards | answer inside the right tags, valid tool-call syntax | shapes behaviour early | easy to satisfy without solving anything |
| learned reward model / LLM judge | helpfulness, style, rubric scores (RLHF, RLAIF) | covers what code can't check | judges are hackable: length, flattery, confident tone (lesson 21) |
| process rewards | a score for each reasoning step | denser signal | expensive labels; step judges get gamed too |

Reward hacking on real coding tasks looks like the toy's bug, only more creative: special-casing the test
inputs, editing or deleting the tests, catching every exception so nothing fails, or detecting the grading
environment. Labs have reported all of these. The mitigations are engineering, not ML:

- **Make the checker hard to reach.** Tests the policy can't read or modify (the sandbox of lesson 71, with the
  test files outside the workspace or read-only).
- **Check more than one thing.** Held-out tests the model never sees during training, plus checks that the
  tests themselves are unchanged (the eval tasks in this repo do this: `fix-bug` checks the test file still
  contains its assertion).
- **Watch the gap.** Track the training reward and an independent evaluation side by side. A rising reward
  with a flat or falling evaluation is the hackable row of the table above.
- **Read samples.** Including chains of thought, which often say what the model is doing ("the test only
  checks the first element, so…").

## 7. Agentic RL: your eval harness is an environment

For an agentic model the "answer" is a whole trajectory: tool calls, observations, more calls, a final result.
RL works the same way at the level of trajectories:

```
environment = (task prompt, starting files, tools, sandbox, verifier)
rollout     = run the agent loop to the end, record every token and tool result
reward      = the verifier's verdict on the final state (tests pass? file correct? state as expected?)
update      = GRPO over a group of rollouts of the same task; only the model's tokens get gradient,
              not the tool outputs it observed
```

Compare that with lesson 20's eval harness: a task YAML with files and checks, a fresh sandbox per trial,
programmatic checks on the end state, several trials per task. That's the same structure. **An eval suite with
good programmatic checks is an RL environment**, and the 50 tasks in `evals/tasks` (whose checks are verified
against reference solutions in CI) are exactly the kind of data RL needs. The reverse is also true: an RL
environment with a weak verifier is an eval that rewards the wrong thing, and training will find the
weakness.

The infrastructure is what makes agentic RL hard:

- **Generation dominates.** Rollouts run on inference servers (vLLM, SGLang); the trainer updates weights and
  ships them back. Long multi-turn rollouts make the two sides wait for each other, so systems run them
  asynchronously, accepting slightly stale samples (the ratio and clip in §3 are what make that tolerable).
- **Environments must be fast, isolated and reproducible**: thousands of sandboxes (lesson 71), with
  deterministic resets.
- **Credit assignment is coarse.** One reward at the end of 40 tool calls says little about which call mattered.

Frameworks you'll see named: Hugging Face TRL (`GRPOTrainer`), verl, OpenRLHF; and several providers offer
managed reinforcement fine-tuning, where you supply tasks and a grader and they run the loop.

## 8. Should you use RL?

For most AI engineering problems, not first. The order of escalation from lesson 25 still holds: better prompts
and context (lesson 68), retrieval, tools, then SFT on good trajectories, then preference tuning. RL is worth
it when:

- you have a **trustworthy verifier** that can check thousands of attempts cheaply;
- the model **sometimes** succeeds already (pass@k > 0 on most tasks, lesson 20);
- the task is **narrow and high-volume**, so a smaller fine-tuned model beats a larger general one on cost
  and latency (text-to-SQL with execution checks, extraction with schema and business-rule checks, a specific
  coding workflow);
- you can afford the evaluation work to make sure nothing else regressed.

The deliverable of most RL projects is less the trained model than the environment: tasks, a sandbox and a
verifier that can't be gamed. If you build those well, they're also your eval suite.

## Common mistakes

- **Starting RL on tasks the model never solves.** Every group is flat; there's no gradient.
- **Trusting the training reward.** Track an independent evaluation and read samples.
- **A checker the policy can see or modify.** It will be modified.
- **Ignoring the cost of sampling.** Group size and rollout length dominate the budget.
- **No KL or regression checks** when optimising one capability; others quietly degrade.
- **Treating RL as the first resort** before prompts, retrieval and SFT.

## Key takeaways

- Policy gradient: raise the log-probability of sampled answers in proportion to how much better than
  expected they did.
- GRPO replaces PPO's critic with the group's mean reward, keeps PPO's clipped ratio, and adds a KL leash to
  the reference model.
- Learning happens only on prompts the model sometimes solves; all-equal groups are wasted compute.
- Group size, KL weight and std scaling are real trade-offs with measurable effects.
- Policies optimise the reward as written: protect and diversify the checker, and watch reward vs evaluation.
- For agents, an environment is a task, tools, a sandbox and a verifier: a good eval suite is one.

## Interview questions

1. **Explain GRPO to a software engineer.** For each prompt, sample several answers and score them with a
   checker. Each answer's advantage is its score minus the group average (divided by the spread). Increase
   the probability of tokens in above-average answers and decrease it for below-average ones, with PPO's
   clipping so no single update moves too far, and a KL penalty that keeps the model close to where it
   started. No value network is needed because the group provides the baseline.
2. **Why does GRPO need the model to already solve the task sometimes?** Advantages are relative within a
   group. If every answer fails (or every one passes), all advantages are zero and there's no gradient. That's
   why datasets are filtered to intermediate difficulty and why RL comes after pretraining and SFT.
3. **What is reward hacking? Give an example and a mitigation.** The policy maximises the reward through a
   flaw in it rather than by solving the task: editing tests, special-casing test inputs, long confident
   answers for an LLM judge. Mitigate with checkers the policy can't access, held-out tests, checks that the
   tests are unchanged, tracking an independent evaluation alongside the training reward, and reading samples.
4. **What does the KL term do, and what happens without it?** It penalises moving away from the reference
   model, preserving capabilities and behaviour that the reward doesn't measure. Without it the policy can
   optimise the reward harder but drifts further: other skills, style and safety behaviour can degrade.
   The weight is a trade-off you set by watching regression evals.
5. **How would you train an agent with RL to fix bugs in a repository?** Environments: real issues with a
   repository snapshot, hidden tests that fail before the fix and pass after, in a sandbox per rollout.
   Reward: hidden tests pass and existing tests still pass, tests unmodified. Rollouts: the full agent loop
   with tools; GRPO over groups per issue; loss only on the model's tokens. Filter issues by pass rate,
   evaluate on held-out repositories, read trajectories for hacks.
6. **When would you choose RL over SFT?** When you can verify outcomes but can't easily write demonstrations,
   when you want the model to discover better strategies than your examples show, and when the task is
   narrow and high-volume enough to justify the cost. SFT first when you have good demonstrations; it's
   cheaper and more predictable.

## Exercises

1. Run `train()` with `inner_epochs` set to 1, 2 and 4. Explain the results. Then make sampling "expensive":
   count samples generated and compare success per 1,000 samples. When does reusing a batch pay off?
2. Implement DAPO's dynamic sampling: when a group comes out all-equal, resample (up to 3 times) before the
   update. Plot the zero-signal fraction and success per sample against the default.
3. Implement the RLOO baseline (`adv_i = r_i − mean of the others`) as `method="rloo"` and compare it with
   GRPO with and without std scaling at G = 4 and G = 16.
4. Make the hackable reward subtler: pay 1.0 for correct answers and 0.6 for any answer starting with 9. Does
   the policy still hack it? At what bonus does it stop?
5. Turn `evals/tasks/implement-parse-duration.yaml` into an RL environment on paper: what is sampled, what
   gets gradient, what the reward is, and three ways a policy could hack the current checks. Then strengthen
   the checks so those hacks fail.

Next: [Lesson 73: Red-teaming and the failure-to-regression loop](73-red-teaming.md)

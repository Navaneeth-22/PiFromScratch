"""GRPO from scratch in numpy (lesson 66).

Reinforcement learning with verifiable rewards (RLVR) is how 2025-26 reasoning models were
trained: sample answers, check them with a program (unit tests, a math checker), and push up the
probability of the ones that passed. GRPO (Group Relative Policy Optimization, DeepSeekMath 2024,
used for DeepSeek-R1) is the algorithm most of the open recipes use. Its one idea versus PPO:

    No value network. For each prompt, sample a GROUP of G answers, and use each answer's reward
    relative to its group as the advantage:   A_i = (r_i - mean(r)) / (std(r) + eps)

The rest is PPO's clipped objective, applied per token, plus a KL penalty that keeps the policy
near a reference model:

    L = -mean_i mean_t [ min(ratio * A_i, clip(ratio, 1-eps, 1+eps) * A_i) ] + beta * KL(pi || pi_ref)
    ratio = pi(token) / pi_old(token)

The toy task keeps every piece visible: the "model" writes L digits, the prompt is a target
number, and the reward is 1 if the digits sum to the target (a verifier, not a learned reward
model). The policy is a table of logits per (target, position), so the gradient of log-softmax is
just onehot(token) - probs. Everything a real trainer does is here at a scale that runs in a
second; what's missing is the transformer and the GPU.

Things the toy lets you SEE (and the tests check):
- Groups where every answer gets the same reward have zero advantage: no learning signal.
  Hard prompts the model never solves and easy prompts it always solves teach nothing, which
  is why RL datasets are filtered to the "sometimes solved" band.
- Dividing by the group's std up-weights groups that are nearly all-pass or all-fail. With sparse
  rewards that speeds early learning (one lucky success in a group of 8 gets a large advantage),
  but it also changes WHICH prompts the update favours; the "Dr. GRPO" critique (2025) argues it
  biases the objective, along with per-sequence length normalisation. Every answer here has the
  same length, so only the std switch, `scale_by_std`, is exposed: compare both.
- A reward with a loophole gets exploited (reward hacking): `hackable=True` pays for any
  answer that starts with the digit 9, and the policy learns that instead of the task.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

VOCAB = 10  # digits


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


@dataclass
class Policy:
    """Logits table [targets, positions, vocab]. Real models compute these with a transformer."""

    logits: np.ndarray

    @classmethod
    def init(cls, targets: int, length: int, seed: int = 0) -> Policy:
        rng = np.random.default_rng(seed)
        return cls(rng.normal(0, 0.01, (targets, length, VOCAB)))

    def probs(self, target: int) -> np.ndarray:
        return softmax(self.logits[target])  # [length, vocab]

    def sample(self, target: int, rng: np.random.Generator) -> np.ndarray:
        p = self.probs(target)
        return np.array([rng.choice(VOCAB, p=p[t]) for t in range(p.shape[0])])

    def copy(self) -> Policy:
        return Policy(self.logits.copy())


def reward(target: int, digits: np.ndarray, hackable: bool = False) -> float:
    if hackable and digits[0] == 9:  # a loophole: the "checker" has a bug
        return 1.0
    return 1.0 if int(digits.sum()) == target else 0.0


def group_advantages(rewards: np.ndarray, scale_by_std: bool = True, eps: float = 1e-6) -> np.ndarray:
    """GRPO's baseline: the group mean. All-equal rewards give all-zero advantages."""
    adv = rewards - rewards.mean()
    if scale_by_std:
        adv = adv / (rewards.std() + eps)
    return adv


@dataclass
class Config:
    targets: tuple[int, ...] = tuple(range(4, 24))  # sums reachable with 3 digits; middle ones are easy
    length: int = 3
    group: int = 8  # G: samples per prompt
    prompts_per_step: int = 8
    steps: int = 150
    lr: float = 2.0
    clip: float = 0.2
    beta: float = 0.02  # KL weight
    inner_epochs: int = 2  # updates per batch; ratio != 1 from the 2nd on, which is when clipping acts
    scale_by_std: bool = True
    hackable: bool = False
    method: str = "grpo"  # grpo | reinforce (no baseline: the high-variance ancestor)
    seed: int = 0


@dataclass
class History:
    success: list[float] = field(default_factory=list)  # true task success per step
    reward: list[float] = field(default_factory=list)  # reward as the (possibly buggy) checker sees it
    zero_signal_groups: list[float] = field(default_factory=list)  # fraction of groups with all-equal reward
    kl: list[float] = field(default_factory=list)


def kl_k3(p: np.ndarray, p_ref: np.ndarray, tokens: np.ndarray) -> float:
    """The per-token KL estimator GRPO uses (Schulman's "k3"): r - log r - 1 with r = p_ref/p,
    evaluated at the sampled tokens. Unbiased and always >= 0."""
    idx = np.arange(len(tokens))
    r = p_ref[idx, tokens] / p[idx, tokens]
    return float(np.mean(r - np.log(r) - 1))


def train(cfg: Config | None = None) -> tuple[Policy, History]:
    cfg = cfg or Config()
    rng = np.random.default_rng(cfg.seed)
    n_targets = max(cfg.targets) + 1
    policy = Policy.init(n_targets, cfg.length, cfg.seed)
    ref = policy.copy()
    hist = History()

    for _ in range(cfg.steps):
        batch_targets = rng.choice(cfg.targets, size=cfg.prompts_per_step)
        old = policy.copy()  # pi_old: the policy that generated this batch
        rollouts = []
        rewards_seen, true_success, flat = [], [], 0
        for t in batch_targets:
            samples = [old.sample(int(t), rng) for _ in range(cfg.group)]
            r = np.array([reward(int(t), s, cfg.hackable) for s in samples])
            true_success += [reward(int(t), s) for s in samples]
            rewards_seen += list(r)
            flat += int(np.all(r == r[0]))
            adv = r if cfg.method == "reinforce" else group_advantages(r, cfg.scale_by_std)
            rollouts.append((int(t), samples, adv))

        kls = []
        for _ in range(cfg.inner_epochs):
            grad = np.zeros_like(policy.logits)
            for t, samples, adv in rollouts:
                p, p_old, p_ref = policy.probs(t), old.probs(t), ref.probs(t)
                for s, a in zip(samples, adv, strict=True):
                    idx = np.arange(cfg.length)
                    ratio = p[idx, s] / p_old[idx, s]
                    # Clipped surrogate: the gradient is zero where clipping is active in the
                    # direction the advantage pushes (that's the "trust region").
                    clipped = (a > 0) & (ratio > 1 + cfg.clip) | (a < 0) & (ratio < 1 - cfg.clip)
                    w = np.where(clipped, 0.0, ratio * a)  # d/dlogits of ratio*A = ratio*A*dlogp
                    if cfg.beta:
                        # d k3/d logp = 1 - p_ref/p  (gradient of the KL penalty, per token)
                        w = w - cfg.beta * (1 - p_ref[idx, s] / p[idx, s])
                    onehot = np.eye(VOCAB)[s]
                    grad[t] += (w[:, None] * (onehot - p)) / cfg.group  # mean over the group
                    kls.append(kl_k3(p, p_ref, s))
            policy.logits += cfg.lr * grad  # gradient ASCENT on the objective
        hist.success.append(float(np.mean(true_success)))
        hist.reward.append(float(np.mean(rewards_seen)))
        hist.zero_signal_groups.append(flat / len(batch_targets))
        hist.kl.append(float(np.mean(kls)) if kls else 0.0)
    return policy, hist


def evaluate(policy: Policy, targets: tuple[int, ...], samples: int = 200, seed: int = 1) -> float:
    rng = np.random.default_rng(seed)
    hits = [reward(t, policy.sample(t, rng)) for t in targets for _ in range(samples // len(targets) + 1)]
    return float(np.mean(hits))

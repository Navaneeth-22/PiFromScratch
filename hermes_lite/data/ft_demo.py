"""Measured demos for Part 11 (lessons 59-61). Every number those lessons quote comes from this output.

    uv run python -m hermes_lite.data.ft_demo

The chats are generated (corpus.chat_logs) with known ground truth; the language model is a toy n-gram model; the
classifier is logistic regression on TF-IDF; eval scores for the release gate are simulated. Everything is seeded.
"""

from __future__ import annotations

import random
from collections import Counter

import numpy as np

from hermes_lite.data.corpus import chat_logs
from hermes_lite.data.datasets_eng import group_leakage, group_split, random_split
from hermes_lite.data.dedup import exact_key
from hermes_lite.data.ft_ops import LLAMA_3_8B, Adapter, DatasetVersion, erasure_plan, gate, lora_bytes, lora_params
from hermes_lite.data.privacy import (
    NGramLM,
    approx_epsilon,
    dp_sgd_logreg,
    exposure,
    logreg_losses,
    loss_attack,
    mask_digit_runs,
)
from hermes_lite.data.sft import Example, Pseudonymizer, build_sft, dataset_card, encode, pack, tokenize, utilisation
from hermes_lite.datasets import support_tickets
from hermes_lite.internals.ml_basics import TfidfVectorizer

KEY = b"demo-only-key: real keys live in a secrets manager"


def lesson59() -> list[Example]:
    print("== lesson 59: from company chats to a fine-tuning set")
    records = chat_logs(seed=0, n=400)
    truth_secret = sum(r.truth["secret"] for r in records)
    truth_bad = sum(r.truth["bad"] for r in records)
    ex, rep = build_sft(records, KEY)
    c = rep.counts
    print(f"  chats {c['conversations']} (wrong answers {truth_bad}, leaked keys {truth_secret}); dropped: escalated "
          f"{c['dropped_escalated']}, csat<4 {c['dropped_low_csat']}, credentials {c['dropped_secret']}; "
          f"kept {c['after_selection']}")
    kept_ids = {e.source_ids[0] for e in ex}
    by_id = {r.id: r for r in records}
    pre_cap = c["after_selection"]
    bad_left = sum(by_id[i].truth["bad"] for i in kept_ids)
    good_lost = sum(not r.truth["bad"] and not r.meta["escalated"] and r.meta["csat"] < 4 for r in records)
    print(f"  wrong answers left among the final examples: {bad_left}; good answers lost to the csat filter: {good_lost}")
    print(f"  replaced: {dict(sorted(rep.pii.items()))}; real names left {rep.real_names_left}; "
          f"with [NAME] markers instead, {rep.placeholder_targets} of {pre_cap} first replies would teach the model "
          "to write '[NAME]'")
    print(f"  trainable tokens (assistant turns only): {rep.trainable_share:.0%}")
    print(f"  dropped over 128 tokens: {c['dropped_too_long']}; top canned reply {rep.top_template_share_before:.0%} of "
          f"examples, capped at 12 copies -> {rep.top_template_share_after:.0%} (dropped {c['dropped_template_cap']}); "
          f"final examples {c['examples']}")
    rtrain, rtest = random_split(ex, test_frac=0.3, seed=0)
    gtrain, gtest = group_split(ex, lambda e: e.customer_id, test_frac=0.3, seed=0)
    leak = group_leakage(rtrain, rtest, lambda e: e.customer_id)
    gleak = group_leakage(gtrain, gtest, lambda e: e.customer_id)
    print(f"  test chats whose customer is also in train: random split {leak:.0%}, split by customer {gleak:.0%} "
          f"({len(gtrain)} train / {len(gtest)} test)")
    lengths = [len(encode(e.messages)[0]) for e in ex]
    for seq in (512, 2048):
        rows = pack(lengths, seq)
        print(f"  seq_len {seq}: one example per row uses {utilisation(lengths, len(lengths), seq):.0%} of tokens; "
              f"packed into {len(rows)} rows uses {utilisation(lengths, len(rows), seq):.0%}")
    ps = Pseudonymizer(KEY)
    a, b = ps.name("Priya Natarajan"), Pseudonymizer(b"next release key").name("Priya Natarajan")
    print(f"  same person, same key -> same surrogate: {ps.name('Priya Natarajan') == a}; rotated key -> "
          f"{'different' if a != b else 'same'} surrogate")
    card = dataset_card("support-sft", "2026-12-v3", ex, rep, ps.key_id, {"train": len(gtrain), "test": len(gtest)},
                        "chats snapshot 2026-12-01")
    print(f"  dataset card fields: {len(card)}; lineage: example {ex[0].id} <- {ex[0].source_ids[0]}")
    return ex


def lesson60(ex: list[Example]) -> None:
    print("== lesson 60: memorisation and privacy (toy n-gram model)")

    def doc(e: Example, roles: tuple[str, ...] = ("user", "assistant")) -> list[str]:
        return tokenize(" ".join(m["content"] for m in e.messages[1:] if m["role"] in roles))

    base = [doc(e) for e in ex]
    canary, prefix = "481592", tokenize("My recovery code is")
    planted = tokenize(f"Please help. My recovery code is {canary}. Thanks.")
    row = []
    for r in (0, 1, 2, 4, 8, 16):
        row.append(exposure(NGramLM(3, 1.0).fit(base + [planted] * r), prefix, canary))
    print("  exposure by copies of the canary (max 19.9): " +
          ", ".join(f"{r}x {e:.1f}" for r, e in zip((0, 1, 2, 4, 8, 16), row, strict=True)))
    same = base + [planted] * 8
    deduped = list({exact_key(" ".join(d)): d for d in same}.values())
    rng = random.Random(0)
    idx = set(rng.sample(range(len(ex)), 8))
    texts = [" ".join(m["content"] for m in e.messages[1:]) for e in ex]
    spread_text = [t + f" My recovery code is {canary}." if i in idx else t for i, t in enumerate(texts)]
    spread = [tokenize(t) for t in spread_text]
    spread_dedup = list({exact_key(" ".join(d)): d for d in spread}.values())
    masked = [tokenize(mask_digit_runs(t)[0]) for t in spread_text]
    asst = [doc(e, ("assistant",)) for e in ex]  # the canary sits in user turns, which the loss mask excludes
    for name, docs in (("8 identical docs, then exact dedup", deduped), ("8 different docs, exact dedup", spread_dedup),
                       ("8 different docs, digit-run masking", masked), ("loss on assistant turns only", asst)):
        print(f"  {name}: exposure {exposure(NGramLM(3, 1.0).fit(docs), prefix, canary):.1f}")
    train, test = group_split(ex, lambda e: e.customer_id, test_frac=0.3, seed=0)
    aucs = []
    for n in (1, 2, 3):
        m = NGramLM(n, 0.1).fit([doc(e) for e in train])
        aucs.append(loss_attack([m.loss(doc(e)) for e in train], [m.loss(doc(e)) for e in test]))
    print(f"  membership inference AUC ({len(train)} members, {len(test)} non-members): unigram {aucs[0]:.2f}, "
          f"bigram {aucs[1]:.2f}, trigram {aucs[2]:.2f}")
    m = NGramLM(3, 0.1).fit([doc(e) for e in train] + [doc(e) for e in train[:30]] * 3)
    dup = loss_attack([m.loss(doc(e)) for e in train[:30]], [m.loss(doc(e)) for e in test])
    single = loss_attack([m.loss(doc(e)) for e in train[30:]], [m.loss(doc(e)) for e in test])
    print(f"  trigram, members seen 4 times AUC {dup:.2f}, seen once {single:.2f}")
    data = support_tickets(800, seed=11, distractor_rate=0.7)
    tr, te = data[:200], data[200:400]
    vec = TfidfVectorizer(min_df=1).fit([t for t, _ in tr])
    xtr, xte = np.asarray(vec.transform([t for t, _ in tr])), np.asarray(vec.transform([t for t, _ in te]))
    ytr = np.array([lbl == "billing" for _, lbl in tr], float)
    yte = np.array([lbl == "billing" for _, lbl in te], float)
    print("  DP-SGD, billing classifier (200 train, 200 test, batch 20, 30 epochs = 300 steps, delta 1e-5):")
    for name, noise in (("no DP", None), ("noise 1", 1.0), ("noise 2", 2.0), ("noise 4", 4.0)):
        w = dp_sgd_logreg(xtr, ytr, epochs=30, lr=2.0, batch=20, clip=None if noise is None else 1.0,
                          noise=noise or 0.0)
        acc = float(((xte @ w > 0) == yte).mean())
        auc = loss_attack(list(logreg_losses(w, xtr, ytr)), list(logreg_losses(w, xte, yte)))
        eps = "inf" if noise is None else f"{approx_epsilon(noise, 20 / 200, 300):.1f}"
        print(f"    {name}: accuracy {acc:.3f}, attack AUC {auc:.3f}, epsilon ~{eps}")


def lesson61(ex: list[Example]) -> None:
    print("== lesson 61: shipping and operating the fine-tune")
    rng = np.random.default_rng(0)
    slices = {**{f"support/{s}": 80 for s in ("billing", "technical", "account", "shipping", "cancellation")},
              "general": 100, "safety": 100}
    p_base = {"support": 0.72, "general": 0.80, "safety": 0.95}
    p_v1 = {"support": 0.86, "general": 0.70, "safety": 0.84}  # trained on support chats only
    p_v2 = {"support": 0.84, "general": 0.79, "safety": 0.95}  # plus 10% general and safety data in the mix
    slice_of, u = {}, {}
    for s, n in slices.items():
        for j in range(n):
            slice_of[f"{s}-{j}"] = s
            u[f"{s}-{j}"] = rng.random()  # shared item difficulty, so the comparison is paired

    def scores(p: dict[str, float]) -> dict[str, float]:
        return {i: float(u[i] < p[slice_of[i].split("/")[0]]) for i in u}

    base = scores(p_base)
    for name, p in (("v1 (support data only)", p_v1), ("v2 (mixed data)", p_v2)):
        res = gate(base, scores(p), slice_of)
        sl = res.slices
        print(f"  {name}: overall {res.overall['mean_diff']:+.3f} CI [{res.overall['ci95'][0]:+.3f}, "
              f"{res.overall['ci95'][1]:+.3f}]; support/billing {sl['support/billing']['mean_diff']:+.3f}, "
              f"general {sl['general']['mean_diff']:+.3f}, safety {sl['safety']['mean_diff']:+.3f} -> "
              f"{'SHIP' if res.ship else 'BLOCK'}" + (f" ({'; '.join(res.reasons)})" if res.reasons else ""))
    full = lora_params(LLAMA_3_8B, 16)
    qv = lora_params(LLAMA_3_8B, 16, targets=("q", "v"))
    mb = lora_bytes(LLAMA_3_8B, 16) / 1e6
    base_gb = LLAMA_3_8B.params_b * 2
    print(f"  LoRA r=16 on {LLAMA_3_8B.name}: all linear layers {full:,} params ({mb:.0f} MB in bf16), q and v only "
          f"{qv:,}; base model {base_gb:.1f} GB")
    print(f"  100 customer-specific models: 100 adapters {100 * mb / 1000:.1f} GB + one base {base_gb:.1f} GB, "
          f"vs 100 full fine-tunes {100 * base_gb / 1000:.2f} TB")
    lineage = {e.id: e.source_ids[0] for e in ex}
    cust = {e.source_ids[0]: e.meta["real_customer_id"] for e in ex}
    versions = [DatasetVersion(v, {e.id for e in ex if e.created_at <= cutoff})
                for v, cutoff in (("2026-04", "2026-04-31"), ("2026-08", "2026-08-31"), ("2026-12", "2026-12-31"))]
    adapters = [Adapter("support-v1", "2026-04"), Adapter("support-v2", "2026-08"), Adapter("support-v3", "2026-12")]
    first_seen: dict[str, str] = {}
    for e in sorted(ex, key=lambda e: e.created_at):
        first_seen.setdefault(e.meta["real_customer_id"], e.created_at)
    late = sorted(c for c, d in first_seen.items() if d > "2026-08-31")[0]
    heavy = Counter(e.meta["real_customer_id"] for e in ex).most_common(1)[0][0]
    for who in (heavy, late):
        plan = erasure_plan(lineage, {s for s, c in cust.items() if c == who}, versions, adapters)
        print(f"  erasure request for a customer with {len(plan['examples'])} example(s): dataset versions "
              f"{plan['dataset_versions']}, retrain {plan['retrain']}, unaffected {plan['unaffected']}")


def main() -> None:
    ex = lesson59()
    lesson60(ex)
    lesson61(ex)


if __name__ == "__main__":
    main()

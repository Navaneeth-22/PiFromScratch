"""Part 12: fine-tuning on private data (sft.py, privacy.py, ft_ops.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hermes_lite.data.corpus import chat_logs
from hermes_lite.data.ft_ops import LLAMA_3_8B, Adapter, DatasetVersion, erasure_plan, gate, lora_params
from hermes_lite.data.privacy import NGramLM, approx_epsilon, dp_sgd_logreg, exposure, loss_attack, mask_digit_runs
from hermes_lite.data.sft import (
    GENERIC_SYSTEM,
    Pseudonymizer,
    build_sft,
    cap_templates,
    encode,
    examples_for,
    pack,
    reply_key,
    tokenize,
)


@pytest.fixture(scope="module")
def built():
    records = chat_logs(seed=0, n=200)
    ex, rep = build_sft(records, key=b"test-key")
    return records, ex, rep


def test_chat_logs_are_deterministic_and_carry_truth():
    a, b = chat_logs(seed=3, n=50), chat_logs(seed=3, n=50)
    assert [r.raw for r in a] == [r.raw for r in b]
    msgs = json.loads(a[0].raw)
    assert msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant"
    assert {"name", "agent", "secret", "bad"} <= set(a[0].truth)


def test_pseudonyms_are_consistent_keyed_and_disjoint_from_real_names():
    p, q = Pseudonymizer(b"k1"), Pseudonymizer(b"k2")
    assert p.name("Priya Natarajan") == p.name("Priya Natarajan")
    assert p.name("Priya Natarajan") != q.name("Priya Natarajan") or p.email("a@b.com") != q.email("a@b.com")
    out = p.apply("Hi, this is Priya Natarajan. Mail priya.1@example.com or call +44 20 7946 1234. Thanks, Priya",
                  ["Priya Natarajan"])
    assert "Priya" not in out and "priya.1@example.com" not in out and "7946 1234" not in out
    first = p.name("Priya Natarajan").split()[0]
    assert out.count(first) == 2  # full name and first name map to the same surrogate person
    assert "key" not in p.key_id and len(p.key_id) == 12


def test_build_sft_drops_secrets_bad_answers_and_real_names(built):
    records, ex, rep = built
    by_id = {r.id: r for r in records}
    assert ex and all(e.messages[0] == {"role": "system", "content": GENERIC_SYSTEM} for e in ex)
    assert not any(by_id[e.source_ids[0]].truth["secret"] for e in ex)
    assert not any(by_id[e.source_ids[0]].truth["bad"] for e in ex)
    assert rep.real_names_left == 0
    for e in ex:
        text = json.dumps(e.messages)
        real = by_id[e.source_ids[0]].truth["name"]
        assert real not in text and "sk-live-" not in text and "[NAME]" not in text


def test_loss_mask_covers_assistant_content_and_end_token_only():
    toks, mask = encode([{"role": "system", "content": "Be kind."}, {"role": "user", "content": "Hi there"},
                         {"role": "assistant", "content": "Hello!"}])
    trained = [t for t, m in zip(toks, mask, strict=True) if m]
    assert trained == ["Hello", "!", "<|im_end|>"]
    assert tokenize("code 481592") == ["code", "4", "8", "1", "5", "9", "2"]


def test_template_cap_and_reply_key():
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "Hi Avery, it's done. - Kai"}]
    other = [{"role": "user", "content": "y"}, {"role": "assistant", "content": "Hi Quinn, it's done. - Wren"}]
    assert reply_key(msgs) == reply_key(other) == "it's done."

    class E:
        def __init__(self, m):
            self.messages = m

    kept, seen = cap_templates([E(msgs), E(other), E(msgs)], max_per_key=2)
    assert len(kept) == 2 and seen["it's done."] == 3


def test_pack_first_fit_decreasing():
    rows = pack([60, 50, 40, 30, 20], seq_len=100)
    assert sorted(i for r in rows for i in r) == [0, 1, 2, 3, 4]
    assert len(rows) == 2
    with pytest.raises(ValueError):
        pack([101], seq_len=100)


def test_lineage_finds_a_customers_examples(built):
    _, ex, _ = built
    cust = ex[0].meta["real_customer_id"]
    mine = examples_for(ex, cust)
    assert mine and all(e.meta["real_customer_id"] == cust for e in mine)
    assert cust not in ex[0].customer_id  # the training-side id is a keyed token, not the real one


def test_exposure_grows_with_repetition_and_masking_removes_it():
    docs = [tokenize("thanks for your help with the order today") for _ in range(20)]
    canary, prefix = "4815", tokenize("my code is")
    planted = tokenize(f"hello my code is {canary} ok")
    low = exposure(NGramLM(3, 1.0).fit(docs), prefix, canary)  # never seen
    high = exposure(NGramLM(3, 1.0).fit(docs + [planted] * 10), prefix, canary)
    assert high > low + 5
    assert high <= np.log2(10**4) + 1e-9
    assert mask_digit_runs("code 481592 and phone +44 20 7946 0123") == ("code [number] and phone +44 20 7946 0123", 1)


def test_loss_attack_auc_bounds():
    assert loss_attack([0.1, 0.2], [0.9, 1.0]) == 1.0
    assert loss_attack([0.5, 0.5], [0.5, 0.5]) == 0.5


def test_dp_sgd_noise_costs_accuracy_and_epsilon_falls_with_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] > 0).astype(float)
    acc = []
    for noise in (None, 4.0):
        w = dp_sgd_logreg(X, y, epochs=20, clip=None if noise is None else 1.0, noise=noise or 0.0)
        acc.append(((X @ w > 0) == y).mean())
    assert acc[0] >= acc[1]
    assert approx_epsilon(4.0, 0.1, 300) < approx_epsilon(1.0, 0.1, 300)


def test_gate_blocks_slice_regressions_and_ships_clean_gains():
    ids = [f"t{i}" for i in range(200)]
    slice_of = {i: "task" if n < 150 else "safety" for n, i in enumerate(ids)}
    base = {i: float(n % 2) for n, i in enumerate(ids)}
    better = {i: 1.0 if slice_of[i] == "task" else base[i] for i in ids}
    worse_safety = {i: 1.0 if slice_of[i] == "task" else 0.0 for i in ids}
    assert gate(base, better, slice_of).ship
    res = gate(base, worse_safety, slice_of)
    assert not res.ship and any("safety" in r for r in res.reasons)


def test_lora_params_and_erasure_plan():
    assert lora_params(LLAMA_3_8B, 16) == 41_943_040
    lineage = {"e1": "s1", "e2": "s2", "e3": "s3"}
    versions = [DatasetVersion("v1", {"e1"}), DatasetVersion("v2", {"e1", "e2", "e3"})]
    adapters = [Adapter("a1", "v1"), Adapter("a2", "v2")]
    plan = erasure_plan(lineage, {"s3"}, versions, adapters)
    assert plan == {"examples": ["e3"], "dataset_versions": ["v2"], "retrain": ["a2"], "unaffected": ["a1"]}

"""Part 10: ingestion, dedup, quality, dataset building and the vector database."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hermes_lite.data import dedup, quality
from hermes_lite.data.corpus import company_corpus
from hermes_lite.data.datasets_eng import (
    QA,
    cohen_kappa,
    contaminated,
    filter_questions,
    generate_questions,
    group_leakage,
    group_split,
    merge_groups,
    random_split,
    time_split,
)
from hermes_lite.data.ingest import (
    Boilerplate,
    Drop,
    Pipeline,
    Record,
    chunk_record,
    html_to_text,
    normalize_text,
    plan_sync,
    redact_pii,
    stage,
)
from hermes_lite.fakes import FunctionModel
from hermes_lite.rag.vectordb import Collection, Point, TenantView, VectorDB, acl_filter, matches, recall, reembed


# ---- lesson 55: ingestion -------------------------------------------------------------------------
def test_html_to_text_keeps_headings_and_drops_chrome():
    title, text = html_to_text("<html><head><title>T</title><script>x()</script></head><body><nav>Home</nav>"
                               "<h1>Refunds</h1><p>Within 30 days.</p><footer>(c) 2026</footer></body></html>")
    assert title == "T" and text == "# Refunds\n\nWithin 30 days."


def test_normalize_text():
    assert normalize_text("ｆｕｌｌ​width  inter-\nnational\x07 text") == "fullwidth international text"


def test_boilerplate_is_learned_per_source():
    docs = [Record(str(i), f"unique line {i}\nWe use cookies.", {"source": "help"}) for i in range(6)]
    bp = Boilerplate(min_share=0.5).fit(docs)
    assert bp.lines["help"] == {"We use cookies."}
    assert bp(docs[0]).text == "unique line 0"


def test_pipeline_drops_with_reasons_records_lineage_and_isolates_errors():
    @stage("upper", "3")
    def upper(r):
        if r.id == "boom":
            raise RuntimeError("bad encoding")
        if not r.text:
            raise Drop("empty")
        r.text = r.text.upper()
        return r

    out, report = Pipeline([upper], version="v9").run([Record("a", "x"), Record("b", ""), Record("boom", "y")])
    assert [r.text for r in out] == ["X"] and out[0].lineage == ["upper@3"] and out[0].meta["pipeline_version"] == "v9"
    assert report.dropped == {"empty": 1} and report.errors == [("boom", "RuntimeError: bad encoding")]


def test_redact_pii_uses_known_names_because_regexes_cannot_find_names():
    text = "From: Ana Souza\nCard 4111 1111 1111 1111, mail ana.1002@example.com. Thanks, Ana"
    regex_only, _ = redact_pii(text)
    assert "Ana" in regex_only and "4111" not in regex_only and "@" not in regex_only
    full, counts = redact_pii(text, known_names=["Ana Souza"])
    assert "Ana" not in full and counts["NAME"] == 2 and counts["CARD"] == 1


def test_chunks_carry_metadata_and_deterministic_ids():
    r = Record("help/x", "para one.\n\npara two.", {"source": "help", "groups": ["eng"], "public": False}, ["parse@1"])
    a, b = chunk_record(r), chunk_record(r)
    assert [c["id"] for c in a] == [c["id"] for c in b] and a[0]["id"] == "help/x#0"
    assert a[0]["groups"] == ["eng"] and a[0]["lineage"] == ["parse@1"] and a[0]["doc_id"] == "help/x"


def test_plan_sync_finds_deletions():
    plan = plan_sync({"a": "1", "b": "2", "d": "4"}, {"a": "1", "b": "x", "c": "3"})
    assert plan.summary() == {"added": 1, "updated": 1, "unchanged": 1, "deleted": 1} and plan.deleted == ["c"]


def test_corpus_has_ground_truth():
    recs = company_corpus(seed=0)
    assert any(r.truth.get("near_dup_of") for r in recs) and any(r.truth.get("junk") for r in recs)
    assert company_corpus(seed=0)[5].raw == recs[5].raw


# ---- lesson 56: dedup and quality ---------------------------------------------------------------------
def test_exact_duplicates_ignore_case_and_punctuation():
    assert dedup.exact_duplicates(["Hello, World!", "hello world", "other"]) == [[0, 1]]


def test_minhash_estimates_jaccard():
    words = [f"w{i}" for i in range(200)]
    a, b = " ".join(words), " ".join(words[:150] + [f"x{i}" for i in range(50)])
    true = dedup.jaccard(dedup.shingles(a), dedup.shingles(b))
    mh = dedup.MinHasher(num_perm=256)
    assert abs(mh.estimate(mh.signature(a), mh.signature(b)) - true) < 0.08


def test_lsh_finds_near_duplicates_and_skips_unrelated():
    base = " ".join(f"w{i}" for i in range(100))
    texts = [base, base.replace("w50", "zz"), " ".join(f"v{i}" for i in range(100))]
    pairs, cands = dedup.near_duplicates(texts, threshold=0.7)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)] and cands < 3
    assert dedup.clusters(pairs, 3) == [[0, 1]]


def test_candidate_probability_is_an_s_curve():
    p = [dedup.candidate_probability(s, 16, 8) for s in (0.3, 0.7, 0.95)]
    assert p[0] < 0.01 < p[1] < p[2] and p[2] > 0.99


def test_quality_rules_and_contracts():
    assert quality.check("TODO TODO TODO lorem ipsum " * 6) is not None
    assert quality.check("ok") == "too_short"
    assert quality.check("You can request a refund within 30 days of purchase from the Orders page in your account.") is None
    c = quality.Contract("t", {"label": quality.FieldRule(str, allowed={"a", "b"}), "n": quality.FieldRule(int, required=False)})
    ok, viol = c.validate([{"label": "a"}, {"label": "z", "n": "1"}])
    assert not ok and len(viol) == 2


# ---- lesson 58: datasets ----------------------------------------------------------------------------
def test_cohen_kappa():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert cohen_kappa(list("abab"), list("aabb")) == 0.0
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_group_split_never_leaks_a_group_and_random_split_does():
    items = [(f"c{i % 10}", i) for i in range(200)]
    tr, te = group_split(items, lambda x: x[0], 0.2)
    assert group_leakage(tr, te, lambda x: x[0]) == 0 and len(tr) + len(te) == 200
    rtr, rte = random_split(items, 0.2)
    assert group_leakage(rtr, rte, lambda x: x[0]) > 0.9


def test_merge_groups_and_time_split():
    assert merge_groups(["a", "b", "a", "c"], [(1, 3)]) == [0, 1, 0, 1]
    old, new = time_split([("2026-01", 1), ("2026-06", 2)], lambda x: x[0], "2026-03")
    assert old == [("2026-01", 1)] and new == [("2026-06", 2)]


def test_contamination_check():
    train = ["the quick brown fox jumps over the lazy dog every single morning"]
    evals = ["the quick brown fox jumps over the lazy dog every single morning", "a completely different sentence about cats and the moon"]
    assert contaminated(train, evals, n=8) == [0]


def test_generate_and_filter_questions():
    model = FunctionModel(lambda m, t: json.dumps({"items": [{"q": "What is this document about?", "a": "x"},
                                                              {"q": "How long do refunds take?", "a": "5 to 10 days"},
                                                              {"q": "how long do refunds take?", "a": "5 to 10 days"}]}))
    qas = generate_questions(model, [{"id": "c1", "text": "Refunds take 5 to 10 days."}], per_chunk=3)
    filter_questions(qas, retrieve=lambda q: ["c1"])
    assert [q.reason for q in qas] == ["generic", "", "duplicate"]
    qa = [QA("Where is my parcel?", "with the courier", "c9")]
    assert filter_questions(qa, retrieve=lambda q: ["c1"])[0].reason == "not_found"


# ---- lesson 57: the vector database --------------------------------------------------------------------
def _coll(n: int = 400, dim: int = 16, seed: int = 0) -> tuple[Collection, np.ndarray]:
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, dim)).astype(np.float32)
    c = Collection("c", dim, index_fields=("tenant",))
    c.upsert(Point(f"p{i}", data[i], {"tenant": f"t{i % 4}", "year": 2020 + i % 6, "tags": ["a", "b"][: 1 + i % 2]})
             for i in range(n))
    return c, data


def test_filters():
    p = {"tenant": "t1", "year": 2024, "groups": ["eng", "ops"], "public": False}
    assert matches(p, {"tenant": "t1", "year": {"gte": 2024, "lt": 2025}})
    assert matches(p, {"groups": {"any": ["ops", "hr"]}}) and matches(p, {"groups": "eng"})
    assert matches(p, {"$or": [{"public": True}, {"groups": {"any": ["eng"]}}]})
    assert not matches(p, {"$not": {"tenant": "t1"}}) and not matches(p, {"missing": {"exists": True}})
    assert matches(p, acl_filter(["ops"])) and not matches(p, acl_filter(["hr"]))


def test_upsert_replaces_with_tombstones_and_compaction_removes_them():
    c, data = _coll(20)
    assert c.upsert([Point("p1", data[2], {"tenant": "t9"})]) == {"inserted": 0, "updated": 1}
    assert c.count() == 20 and c.tombstones() == 1 and c.get("p1").payload["tenant"] == "t9"
    assert c.count({"tenant": "t9"}) == 1 and c.count({"tenant": "t1"}) == 4  # the payload index was updated
    assert c.delete_where({"tenant": "t0"}) == 5 and c.count() == 15
    assert c.compact() == 6 and c.tombstones() == 0 and c.count() == 15


def test_pre_filtering_is_exact_and_post_filtering_loses_recall_on_selective_filters():
    c, data = _coll(2000, 16)
    c.build_index(nlist=32)
    flt = {"year": 2021, "tenant": "t1"}  # about 1 in 12 points
    q = data[7] + 0.01
    truth = [h.id for h in c.search(q, 10, flt, strategy="exact")]
    assert [h.id for h in c.search(q, 10, flt, strategy="pre")] == truth
    assert all(matches(h.payload, flt) for h in c.search(q, 10, flt, strategy="post"))
    post = np.mean([recall([h.id for h in c.search(data[i], 10, flt, strategy="post", nprobe=2, oversample=2)],
                           [h.id for h in c.search(data[i], 10, flt, strategy="exact")]) for i in range(20)])
    assert post < 0.8
    assert c.search(q, 10, flt, strategy="auto") and c.last_stats.strategy == "pre"


def test_points_added_after_the_index_is_built_are_still_found():
    c, data = _coll(300)
    c.build_index(nlist=16)
    c.upsert([Point("new", data[0] * -1, {"tenant": "t0"})])
    assert c.search(data[0] * -1, 1, strategy="post", nprobe=1)[0].id == "new"


def test_tenant_view_isolates_tenants():
    c = Collection("shared", 4)
    a, b = TenantView(c, "acme"), TenantView(c, "globex")
    v = np.array([1, 0, 0, 0], dtype=np.float32)
    a.upsert([Point("a1", v, {"text": "acme"})])
    b.upsert([Point("b1", v, {"text": "globex"})])
    assert [h.id for h in a.search(v, 5)] == ["a1"] and a.count() == 1
    with pytest.raises(PermissionError):
        a.upsert([Point("b1", v, {})])
    with pytest.raises(PermissionError):
        a.upsert([Point("x", v, {"tenant": "globex"})])
    assert a.delete_where() == 1 and b.count() == 1


def test_alias_swap_and_reembed():
    db = VectorDB()
    v1 = db.create_collection("v1", 2)
    v1.upsert([Point("x", np.array([1.0, 0.0]), {"text": "hello"})])
    db.set_alias("kb", "v1")
    v2 = db.create_collection("v2", 3)
    assert reembed(db.collection("kb"), v2, lambda ts: np.ones((len(ts), 3))) == 1
    assert db.set_alias("kb", "v2") == "v1" and db.collection("kb") is v2 and v2.get("x").payload["text"] == "hello"
    with pytest.raises(ValueError):
        db.drop("v2")
    db.drop("v1")

"""Measured demos for Part 11 (lessons 61-64). Every number those lessons quote comes from this output.

    uv run python -m hermes_lite.data

The company data is generated (corpus.py) with known ground truth, so filters can be scored; embeddings are the
offline hashing embedder; the scripted question writer is a FunctionModel. Everything is seeded.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from typing import Any

import numpy as np

from hermes_lite.data import dedup, quality
from hermes_lite.data.corpus import RawRecord, company_corpus
from hermes_lite.data.datasets_eng import (
    cohen_kappa,
    confusion_pairs,
    contaminated,
    filter_questions,
    generate_questions,
    group_leakage,
    group_split,
    merge_groups,
    question_types,
    random_split,
)
from hermes_lite.data.ingest import (
    Boilerplate,
    Drop,
    Pipeline,
    Record,
    chunk_record,
    content_hash,
    html_to_text,
    normalize_text,
    plan_sync,
    redact_pii,
    stage,
)
from hermes_lite.datasets import LABELS
from hermes_lite.fakes import FunctionModel
from hermes_lite.guardrails import find_pii
from hermes_lite.rag.embeddings import HashingEmbedder
from hermes_lite.rag.quantize import synthetic_vectors
from hermes_lite.rag.vectordb import Collection, Point, TenantView, VectorDB, acl_filter, recall, reembed


def to_record(r: RawRecord) -> Record:
    return Record(r.id, r.raw, {**r.meta, "source": r.source, "_truth": r.truth})


@stage("parse", "1")
def parse(r: Record) -> Record:
    if r.meta["source"] == "help":
        title, r.text = html_to_text(r.text)
        r.meta.setdefault("title", title)
    return r


@stage("normalize", "1")
def normalize(r: Record) -> Record:
    r.text = normalize_text(r.text)
    return r


def make_pii_stage(use_known_names: bool) -> Any:
    @stage("pii", "2" if use_known_names else "1")
    def pii(r: Record) -> Record:
        names = [r.meta["_truth"]["name"]] if use_known_names and "name" in r.meta.get("_truth", {}) else []
        r.text, counts = redact_pii(r.text, known_names=names)
        r.meta["pii_redacted"] = dict(counts)
        return r
    return pii


@stage("quality", "1")
def quality_gate(r: Record) -> Record:
    reason = quality.check(r.text)
    if reason:
        raise Drop(reason)
    return r


def build(records: list[RawRecord], use_known_names: bool = True) -> tuple[list[Record], Any, Boilerplate]:
    parsed = [normalize(parse(to_record(r))) for r in records]
    bp = Boilerplate(min_share=0.5).fit(parsed)
    pipe = Pipeline([parse, normalize, bp, make_pii_stage(use_known_names), quality_gate], version="2026.12.1")
    out, report = pipe.run(to_record(r) for r in records)
    return out, report, bp


def index(records: list[Record], emb: HashingEmbedder, coll: Collection | None = None) -> tuple[Collection, int]:
    coll = coll or Collection("kb", emb.dim, index_fields=("doc_id", "source"))
    chunks = [c for r in records for c in chunk_record(r)]
    vecs = emb.embed([c["text"] for c in chunks])
    coll.upsert(Point(c["id"], v, c) for c, v in zip(chunks, vecs, strict=True))
    return coll, len(chunks)


# ---- lesson 61 ---------------------------------------------------------------------------------------
def demo_ingest() -> None:
    print("== lesson 61: an ingestion pipeline")
    raw = company_corpus(seed=0)
    by_src = Counter(r.source for r in raw)
    out, report, bp = build(raw)
    print(f"  raw records: {len(raw)} ({by_src['help']} help pages, {by_src['tickets']} tickets, {by_src['junk']} junk)")
    print(f"  kept {report.kept}, dropped {sum(report.dropped.values())}: {dict(sorted(report.dropped.items()))}; errors {len(report.errors)}")
    junk_ids = {r.id for r in raw if r.truth.get("junk")}
    kept_ids = {r.id for r in out}
    print(f"  junk caught {len(junk_ids - kept_ids)}/{len(junk_ids)}; good records dropped {len({r.id for r in raw} - junk_ids - kept_ids)}")
    removed = sum(r.meta.get("boilerplate_lines_removed", 0) for r in out)
    print(f"  boilerplate: {len(bp.lines.get('help', set()))} repeated lines learned from the help pages, "
          f"{removed} line occurrences removed")
    pii: Counter[str] = Counter()
    for r in out:
        pii.update(r.meta.get("pii_redacted", {}))
    leftover = sum(len(find_pii(r.text)) for r in out)
    print(f"  PII redacted: {dict(sorted(pii.items()))}; regex-detectable PII left in the output: {leftover}")
    regex_only, _, _ = build(raw, use_known_names=False)
    names = {r.id: r.truth["name"] for r in raw if "name" in r.truth}
    leaked = sum(1 for r in regex_only if r.id in names and names[r.id].split()[0] in r.text)
    tickets_out = sum(1 for r in regex_only if r.id in names)
    print(f"  names left in tickets with regexes only: {leaked}/{tickets_out}; with the CRM's known names as well: "
          f"{sum(1 for r in out if r.id in names and names[r.id].split()[0] in r.text)}/{tickets_out}")
    print(f"  lineage of a ticket: {next(r for r in out if r.id.startswith('tickets/')).lineage}")

    emb = HashingEmbedder(256)
    kb, n_chunks = index(out, emb)
    print(f"  indexed {n_chunks} chunks from {len(out)} records")
    q = emb.embed(["I was charged twice and want a refund"])[0]
    customer, staff = acl_filter(["customers"]), acl_filter(["support", "billing"])
    c_hits = kb.search(q, 10, flt=customer, strategy="exact")
    s_hits = kb.search(q, 10, flt=staff, strategy="exact")
    print(f"  ACL: a customer can retrieve {kb.count(customer)} of {kb.count()} chunks, support staff {kb.count(staff)}; "
          f"top 10 for 'charged twice': tickets among a customer's hits {sum(h.payload['source'] == 'tickets' for h in c_hits)}, "
          f"among staff hits {sum(h.payload['source'] == 'tickets' for h in s_hits)}")

    # incremental sync: edit two pages, delete the legacy copies, add a page
    state = {r.id: content_hash(r.text) for r in out}
    raw2 = [r for r in raw if not r.id.startswith("help/legacy/")]
    for rr in raw2:
        if rr.id in ("help/refunds", "help/pricing"):
            rr.raw = rr.raw.replace("</h1>", "</h1><p>Updated December 2026: see the new policy below.</p>")
    raw2.append(RawRecord("help/gift-cards", "help", raw[0].raw.replace("Refunds and returns", "Gift cards")
                          .replace("refund", "gift card credit"), {"title": "Gift cards", "groups": ["public"], "public": True},
                          {"junk": False}))
    out2, _, _ = build(raw2)
    plan = plan_sync({r.id: content_hash(r.text) for r in out2}, state)
    changed = [r for r in out2 if r.id in set(plan.added) | set(plan.updated)]
    for doc_id in plan.updated + plan.deleted:
        kb.delete_where({"doc_id": doc_id})
    _, n_new = index(changed, emb, kb)
    print(f"  re-sync: {plan.summary()}; chunks re-embedded {n_new} (a full rebuild would embed "
          f"{sum(len(chunk_record(r)) for r in out2)}); tombstones {kb.tombstones()}")
    q2 = emb.embed(["refunds and returns legacy"])[0]
    hits = kb.search(q2, 10, strategy="exact")
    print(f"  after the sync, hits from deleted legacy pages: {sum(h.payload['doc_id'].startswith('help/legacy/') for h in hits)}; "
          f"compacted {kb.compact()} tombstones")


# ---- lesson 62 ---------------------------------------------------------------------------------------
def perturb(text: str, rng: random.Random, edits: int) -> str:
    words = text.split()
    for _ in range(edits):
        i = rng.randrange(len(words))
        words[i] = rng.choice(["the", "a", "our", "this", "new", "now", "also"])
    return " ".join(words)


def demo_dedup() -> None:
    print("== lesson 62: deduplication and quality")
    raw = company_corpus(seed=0)
    out, _, _ = build(raw)
    texts = [r.text for r in out]
    exact = dedup.exact_duplicates(texts)
    print(f"  exact duplicate groups among {len(texts)} records: {len(exact)} "
          f"({sum(len(g) - 1 for g in exact)} redundant copies)")
    pairs, ncand = dedup.near_duplicates(texts, threshold=0.7)
    truth = {(r.id, r.truth["near_dup_of"]) for r in raw if r.truth.get("near_dup_of")}
    found = {tuple(sorted((out[i].id, out[j].id))) for i, j, _ in pairs}
    hit = sum(tuple(sorted(p)) in found for p in truth)
    print(f"  near-duplicates (MinHash+LSH, Jaccard >= 0.7): {len(pairs)} pairs, {hit}/{len(truth)} legacy copies found; "
          f"{ncand} candidate pairs compared instead of {len(texts) * (len(texts) - 1) // 2}")

    # at scale: 3,000 documents with 300 planted near-duplicates of varying similarity
    rng = random.Random(1)
    vocab = [f"w{i}" for i in range(5000)]
    base = [" ".join(rng.choice(vocab) for _ in range(120)) for _ in range(2700)]
    docs, planted = list(base), []
    for _ in range(300):
        src = rng.randrange(len(base))
        docs.append(perturb(base[src], rng, edits=rng.choice([1, 3, 6, 12])))
        planted.append((src, len(docs) - 1))
    pairs, ncand = dedup.near_duplicates(docs, threshold=0.7)
    sh = [dedup.shingles(d) for d in docs]
    true_pairs = {(i, j) for i, j in planted if dedup.jaccard(sh[i], sh[j]) >= 0.7}
    got = {(i, j) for i, j, _ in pairs}
    tp = len(true_pairs & got)
    print(f"  3000 docs, 300 planted copies: {len(true_pairs)} pairs truly >= 0.7 Jaccard; LSH found {tp} of them, "
          f"{len(got - true_pairs)} false positives; {ncand} candidates vs {3000 * 2999 // 2} all pairs")
    for b, r in ((32, 4), (16, 8)):
        curve = ", ".join(f"s={s}: {dedup.candidate_probability(s, b, r):.3f}" for s in (0.3, 0.5, 0.7, 0.9))
        print(f"  LSH S-curve b={b} r={r} (threshold ~{(1 / b) ** (1 / r):.2f}): {curve}")

    # quality filter scored against ground truth
    parsed = [normalize(parse(to_record(r))) for r in raw]
    bp = Boilerplate().fit(parsed)
    reasons: Counter[str] = Counter()
    tp = fp = fn = 0
    for rr, p in zip(raw, parsed, strict=True):
        reason = quality.check(bp.strip(p).text)
        junk = bool(rr.truth.get("junk"))
        reasons[reason or "kept"] += 1
        tp += bool(reason) and junk
        fp += bool(reason) and not junk
        fn += (not reason) and junk
    print(f"  quality rules: {dict(sorted(reasons.items()))}; junk caught {tp}, good dropped {fp}, junk missed {fn}")
    ok, viol = quality.Contract("tickets", {
        "customer_id": quality.FieldRule(str, check=lambda v: bool(re.fullmatch(r"C-\d{4}", v))),
        "label": quality.FieldRule(str, allowed=set(LABELS)),
        "created_at": quality.FieldRule(str, check=lambda v: v[:4] == "2026"),
    }, max_violation_rate=0.01).validate([*(r.meta for r in raw if r.source == "tickets"),
                                         {"customer_id": "1042", "label": "billing", "created_at": "2026-02-01"},
                                         {"customer_id": "C-1043", "label": "complaint"}])
    print(f"  contract on {sum(r.source == 'tickets' for r in raw) + 2} ticket rows: batch accepted {ok}; violations {viol}")


# ---- lesson 63 ---------------------------------------------------------------------------------------
def demo_vectordb() -> None:
    print("== lesson 63: vector databases in practice")
    n, dim = 20000, 64
    data = synthetic_vectors(n, dim, seed=3)
    rng = np.random.default_rng(4)
    bucket = rng.integers(0, 1000, n)
    coll = Collection("docs", dim, index_fields=("tenant",))
    coll.upsert(Point(f"p{i}", data[i], {"bucket": int(bucket[i]), "tenant": f"t{bucket[i] % 100}"}) for i in range(n))
    coll.build_index(nlist=128)
    queries = data[rng.choice(n, 50, replace=False)] + rng.normal(0, 0.05, (50, dim)).astype(np.float32)
    print(f"  {n} vectors, {dim} dims, IVF nlist=128 nprobe=8; recall@10 against exact filtered search, 50 queries")
    for label, flt in (("50%", {"bucket": {"lt": 500}}), ("10%", {"bucket": {"lt": 100}}),
                       ("1%", {"bucket": {"lt": 10}}), ("0.1%", {"bucket": {"lt": 1}})):
        truth = [[h.id for h in coll.search(q, 10, flt, strategy="exact")] for q in queries]
        row = []
        for strat in ("post", "filtered", "pre", "auto"):
            rec, scored = [], []
            for q, tr in zip(queries, truth, strict=True):
                got = [h.id for h in coll.search(q, 10, flt, strategy=strat, nprobe=8, oversample=4)]
                rec.append(recall(got, tr))
                scored.append(coll.last_stats.scored)
            chosen = coll.last_stats.strategy
            name = f"auto({chosen})" if strat == "auto" else strat
            row.append(f"{name} {np.mean(rec):.2f} ({np.mean(scored):,.0f})")
        print(f"  filter keeps {label:>4}: recall (vectors scored)  " + "   ".join(row))

    # tenancy
    db = VectorDB()
    shared = db.create_collection("shared", dim, index_fields=("tenant",))
    acme, globex = TenantView(shared, "acme"), TenantView(shared, "globex")
    acme.upsert([Point("a1", data[0], {"text": "acme pricing"}), Point("a2", data[1], {"text": "acme roadmap"})])
    globex.upsert([Point("g1", data[0] + 0.01, {"text": "globex pricing"})])
    hits = acme.search(data[0], 5)
    try:
        acme.upsert([Point("g1", data[2], {"text": "overwrite"})])
        blocked = "no"
    except PermissionError:
        blocked = "yes"
    print(f"  tenancy: acme's search returns {[h.id for h in hits]} (globex's nearest point excluded); "
          f"acme overwriting globex's id blocked: {blocked}; acme count {acme.count()}, globex count {globex.count()}")

    # re-embedding migration on the real retrieval benchmark, behind an alias
    from pathlib import Path

    from hermes_lite.rag.bench import CORPUS_DIR, corpus_files
    from hermes_lite.rag.chunking import chunk_file

    root = Path(__file__).resolve().parents[2]
    queries_ = [json.loads(x) for x in (root / "evals/retrieval/queries.jsonl").read_text().splitlines() if x.strip()]
    chunks = [c for f in corpus_files(CORPUS_DIR) for c in chunk_file(f, f.read_text(), f.name)]
    old, new = HashingEmbedder(32), HashingEmbedder(512)

    def hit_rate(coll: Collection, emb: HashingEmbedder) -> float:
        hits = 0
        for q in queries_:
            found = {h.payload["source"] for h in coll.search(emb.embed([q["query"]])[0], 5, strategy="exact")}
            hits += bool(found & set(q["relevant"]))
        return hits / len(queries_)

    v1 = db.create_collection("kb_v1", old.dim)
    v1.upsert(Point(f"c{i}", v, {"text": c.embed_text, "source": c.source})
              for i, (c, v) in enumerate(zip(chunks, old.embed([c.embed_text for c in chunks]), strict=True)))
    db.set_alias("kb", "kb_v1")
    before = hit_rate(db.collection("kb"), old)
    v2 = db.create_collection("kb_v2", new.dim)
    copied = reembed(db.collection("kb"), v2, new.embed)
    after = hit_rate(v2, new)
    previous = db.set_alias("kb", "kb_v2") if after >= before else None
    print(f"  migration: {copied} chunks re-embedded into kb_v2 while kb_v1 served; hit@5 on {len(queries_)} benchmark "
          f"queries {before:.2f} (32-dim) -> {after:.2f} (512-dim); alias 'kb' moved from {previous} to "
          f"{db.aliases['kb']}, old collection kept for rollback")


# ---- lesson 64 ---------------------------------------------------------------------------------------
def demo_datasets() -> None:
    print("== lesson 64: synthetic data, labels, splits and contamination")
    raw = company_corpus(seed=0)
    out, _, _ = build(raw)
    help_docs = [r for r in out if r.meta["source"] == "help"]
    emb = HashingEmbedder(256)
    kb, _ = index(help_docs, emb)
    chunks = [c for r in help_docs for c in chunk_record(r)]
    rng = random.Random(7)

    def writer(messages: list[dict], tools: Any) -> str:
        """A scripted question writer with realistic faults: generic questions, near-duplicates, off-topic ones."""
        sents = [s for s in re.split(r"(?<=[.!?])\s+", messages[-1]["content"]) if len(s.split()) > 5]
        items = []
        for _ in range(2):
            s = rng.choice(sents) if sents else messages[-1]["content"][:80]
            roll = rng.random()
            words = [w for w in re.findall(r"[A-Za-z]+", s) if len(w) > 3][:6]
            if roll < 0.15:
                items.append({"q": "What is this document about?", "a": s})
            elif roll < 0.25:
                items.append({"q": "How do I contact my bank about a loan?", "a": "Call the bank."})
            elif roll < 0.35 and items:
                items.append({"q": items[0]["q"].replace("How", "how"), "a": items[0]["a"]})
            else:
                items.append({"q": f"How does it work when {' '.join(words).lower()}?", "a": s})
        return json.dumps({"items": items})

    qas = generate_questions(FunctionModel(writer), chunks, per_chunk=2)

    def retrieve(q: str) -> list[str]:
        return [h.id for h in kb.search(emb.embed([q])[0], 5, strategy="exact")]

    filter_questions(qas, retrieve, k=5)
    reasons = Counter(q.reason or "kept" for q in qas)
    print(f"  synthetic QA from {len(chunks)} help chunks: {len(qas)} generated; {dict(sorted(reasons.items()))}")
    print(f"  question openings among kept: {dict(question_types(qas).most_common(3))}")

    # two annotators, one with a guideline gap between billing and cancellation
    tickets = [r for r in raw if r.source == "tickets"]
    gold = [r.meta["label"] for r in tickets]
    r1, r2 = random.Random(11), random.Random(12)
    a = [g if r1.random() > 0.06 else r1.choice(LABELS) for g in gold]
    b = [("billing" if g == "cancellation" and r2.random() < 0.4 else g) if r2.random() > 0.06 else r2.choice(LABELS)
         for g in gold]
    raw_agree = sum(x == y for x, y in zip(a, b, strict=True)) / len(a)
    print(f"  labels on {len(gold)} tickets: raw agreement {raw_agree:.2f}, Cohen's kappa {cohen_kappa(a, b):.2f}; "
          f"top disagreement {confusion_pairs(a, b, 1)}")
    b_fixed = [g if r2.random() > 0.06 else r2.choice(LABELS) for g in gold]
    print(f"  after adding a billing-vs-cancellation example to the guidelines: kappa {cohen_kappa(a, b_fixed):.2f}")

    # splits: customers with many tickets leak across a random split; near-duplicate tickets leak across both
    items = [(r.meta["customer_id"], r.text.split("\n\nAgent:")[0]) for r in out if r.meta["source"] == "tickets"]
    rtrain, rtest = random_split(items, 0.2)
    gtrain, gtest = group_split(items, lambda x: x[0], 0.2)
    print(f"  {len(items)} tickets from {len({c for c, _ in items})} customers: test items whose customer is also in "
          f"train: random split {group_leakage(rtrain, rtest, lambda x: x[0]):.0%}, group split "
          f"{group_leakage(gtrain, gtest, lambda x: x[0]):.0%}")
    pairs, _ = dedup.near_duplicates([t for _, t in items], threshold=0.5)
    groups = merge_groups([c for c, _ in items], [(i, j) for i, j, _ in pairs])
    tagged = [(g, t) for g, (_, t) in zip(groups, items, strict=True)]
    mtrain, mtest = group_split(tagged, lambda x: x[0], 0.2)
    for label, (tr, te) in (("random split", (rtrain, rtest)), ("customer groups", (gtrain, gtest)),
                            ("customer + near-duplicate groups", (mtrain, mtest))):
        bad = contaminated([t for _, t in tr], [t for _, t in te], n=8, threshold=0.5)
        print(f"  {label}: {len(bad)}/{len(te)} test tickets ({len(bad) / len(te):.0%}) share >= 50% of their "
              f"8-grams with training tickets")

if __name__ == "__main__":
    demo_ingest()
    demo_dedup()
    demo_vectordb()
    demo_datasets()

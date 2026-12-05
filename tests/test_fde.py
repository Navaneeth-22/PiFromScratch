"""Part 14: forward deployed engineering."""

from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import replace
from pathlib import Path

import openai
import pytest
import yaml

from hermes_lite.fde import roi as R
from hermes_lite.fde.audit import AuditLog, audit_callbacks
from hermes_lite.fde.case import FIELDS, ClaimIntake, create_case, load_jsonl_by_id
from hermes_lite.fde.extraction import (
    choose_threshold,
    compare_field,
    consensus,
    extract_with_consensus,
    normalize_value,
    score_extractions,
    stp_curve,
    wilson_lower,
)
from hermes_lite.fde.integrations import IdempotencyStore, InProgress, TokenCache, WebhookError, sign_webhook, verify_webhook
from hermes_lite.fde.pii import Pseudonymizer, find_pii, iban_ok, luhn_ok, pii_report, redacting_chat
from hermes_lite.fde.pilot import Criterion, corrections_to_gold, scorecard, status_report
from hermes_lite.fde.preflight import check_model, check_tcp, format_checks, run_preflight
from hermes_lite.fde.profiling import (
    canonical,
    find_duplicates,
    normalize_phone,
    parse_date,
    parse_money,
    profile_csv,
    profile_rows,
)
from hermes_lite.fde.sql import ReadOnlySQL, SQLError, execution_match
from hermes_lite.tools.registry import ToolContext, registry


@pytest.fixture(scope="module")
def case(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("harbor")
    create_case(d)
    return d


# ---- lesson 76: ROI ------------------------------------------------------------------------
def test_roi_worked_example():
    b = R.Baseline(9000, 14, 48, error_rate=0.04, cost_per_error=90)
    s = R.Solution(0.30, 6, 0.04, error_rate=0.02, platform_cost_per_month=6000, build_cost=150_000)
    r = R.roi(b, s)
    assert r.baseline_monthly == pytest.approx(100_800 + 32_400)  # 2,100 hours x $48 + 360 errors x $90
    assert r.solution_monthly == pytest.approx(30_240 + 360 + 16_200 + 6000)  # 630 h review, LLM, errors, platform
    assert r.monthly_savings == pytest.approx(80_400)
    assert r.hours_saved_per_month == pytest.approx(2100 - 630)
    assert r.payback_months == pytest.approx(150_000 / 80_400)
    assert r.breakeven_automation_rate == 0.0  # assistance alone (6 min instead of 14) already pays


def test_breakeven_automation_rate_when_assistance_alone_does_not_pay():
    b = R.Baseline(1000, 10, 60)  # $10,000/month today
    s = R.Solution(0.0, 9, 0.5, platform_cost_per_month=2000)  # review barely faster, pricey platform
    a = R.breakeven_automation_rate(b, s)
    assert a == pytest.approx((9000 + 500 + 2000 - 10_000) / 9000)  # 1/6 of units must go straight through
    assert R.roi(b, replace(s, automation_rate=a)).monthly_savings == pytest.approx(0, abs=1e-6)
    assert R.breakeven_automation_rate(b, replace(s, platform_cost_per_month=20_000)) is None  # never pays back
    curve = R.sensitivity(b, s, "automation_rate", [0.0, 0.5, 1.0])
    assert [round(v) for _, v in curve] == [-1500, 3000, 7500]
    with pytest.raises(ValueError):
        R.sensitivity(b, s, "vibes", [1.0])


# ---- lesson 77: profiling ------------------------------------------------------------------
def test_date_money_phone_normalisers():
    assert str(parse_date("2026-11-03")) == "2026-11-03"
    assert str(parse_date("13/04/2026")) == "2026-04-13"  # day > 12: unambiguous
    assert str(parse_date("03/04/2026")) == "2026-03-04"  # ambiguous: month-first by default
    assert str(parse_date("03/04/2026", dayfirst=True)) == "2026-04-03"
    assert str(parse_date("3 Nov 2026")) == "2026-11-03" and str(parse_date("11/03/26")) == "2026-11-03"
    assert parse_date("not a date") is None and parse_date("31/02/2026") is None
    assert parse_money("$1,234.50") == 1234.5 and parse_money("USD 1,200") == 1200 and parse_money("(500.00)") == -500
    assert parse_money("CLM-10001") is None and parse_money("12 apples") is None
    assert normalize_phone("(555) 201-7788") == "+15552017788" == normalize_phone("555.201.7788")
    assert normalize_phone("+44 20 7946 0958") == "+442079460958" and normalize_phone("555-0142") is None
    assert canonical("  Water   Damage ") == canonical("water damage")


def test_profile_finds_the_classic_problems():
    header = ["id", "loss date", "type", "amount", "email"]
    rows = [
        ["1", "2026-11-01", "Auto", "$1,200.00", "a@x.com"],
        ["2", "11/25/2026", "auto ", "1200", "N/A"],
        ["3", "13/11/2026", "AUTO", "N/A", "-"],
        ["4", "2026-11-04", "Water", "TBD", "b@x.com"],
        ["4", "2026-11-04", "Water", "TBD", "b@x.com"],
    ]
    p = profile_rows(header, rows)
    cols = {c.name: c for c in p.columns}
    assert p.duplicate_rows == 1
    assert cols["loss date"].kind == "date" and cols["loss date"].date_order == "mixed"  # 11/25 is m/d, 13/11 is d/m
    assert cols["type"].variants == {"auto": ["AUTO", "Auto", "auto "]}
    assert cols["amount"].kind == "money" and cols["amount"].misfits == ["TBD"]
    assert cols["email"].null_spellings == ["-", "N/A"]
    issues = " ".join(i for c in p.columns for i in c.issues())
    assert "PII" in issues and "spelled several ways" in issues and "day-first vs month-first" in issues


def test_profile_csv_detects_encoding_and_near_duplicates(case):
    p = profile_csv(case / "claims_export.csv")
    assert p.encoding == "cp1252" and p.rows == 94 and p.duplicate_rows == 3
    cols = {c.name: c for c in p.columns}
    assert cols["Phone"].kind == "phone" and len(cols["Phone"].formats) == 4
    assert cols["Type"].variants and cols["Amount"].kind == "money"
    from hermes_lite.fde.profiling import read_csv

    header, rows, _, _ = read_csv(case / "claims_export.csv")
    groups = find_duplicates([dict(zip(header, r, strict=True)) for r in rows], ["Claim ID", "Claimant", "Amount"])
    assert len(groups) == 4  # 3 exact re-runs + 1 hand re-keyed with different case and amount format


# ---- lesson 78: PII --------------------------------------------------------------------------
def test_pii_detectors_validate_instead_of_guessing():
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")
    assert iban_ok("GB82 WEST 1234 5698 7654 32") and not iban_ok("GB82 WEST 1234 5698 7654 33")
    text = ("Card 4111 1111 1111 1111, order 4111111111111112, SSN 123-45-6789, bad SSN 000-12-3456, "
            "IBAN GB82 WEST 1234 5698 7654 32, ip 10.0.0.300 and 192.168.1.20, DOB: 04/07/1981, mail jane@roe.com")
    kinds = [(m.kind, m.value) for m in find_pii(text)]
    assert ("CARD", "4111 1111 1111 1111") in kinds and not any(v == "4111111111111112" for _, v in kinds)
    assert ("SSN", "123-45-6789") in kinds and not any(v == "000-12-3456" for _, v in kinds)
    assert ("IBAN", "GB82 WEST 1234 5698 7654 32") in kinds
    assert ("IP", "192.168.1.20") in kinds and not any(v == "10.0.0.300" for _, v in kinds)
    assert ("DOB", "04/07/1981") in kinds and ("EMAIL", "jane@roe.com") in kinds


def test_pseudonymizer_is_consistent_and_reversible():
    ps = Pseudonymizer(known_terms={"Jane Roe": "PERSON"})
    a = ps.redact("Jane Roe (jane@roe.com, 555-201-7788) wrote again.")
    b = ps.redact("JANE@ROE.COM is jane roe's address; call (555) 201-7788 or 555 201 7799.")
    assert a == "<PERSON_1> (<EMAIL_1>, <PHONE_1>) wrote again."
    assert b.startswith("<EMAIL_1> is <PERSON_1>'s address; call <PHONE_1> or <PHONE_2>")  # same values, same tokens
    assert ps.restore("Reply to <PERSON_1> at <EMAIL_1>.") == "Reply to Jane Roe at jane@roe.com."
    assert ps.restore("<UNKNOWN_9> stays") == "<UNKNOWN_9> stays"
    only_email = Pseudonymizer(kinds={"EMAIL"})
    assert only_email.redact("a@b.com 555-201-7788") == "<EMAIL_1> 555-201-7788"
    assert pii_report(["a@b.com, c@d.com", "123-45-6789"])["EMAIL"] == 2


def test_redacting_chat_keeps_pii_away_from_the_provider(fake_llm):
    fake_llm.add({"content": "Draft: Dear <PERSON_1>, we'll call you at <PHONE_1>."})
    client = openai.OpenAI(base_url=fake_llm.base_url, api_key="x")
    ps = Pseudonymizer(known_terms={"Maria Okafor": "PERSON"})
    reply = redacting_chat(client, "m", [{"role": "user", "content": "Maria Okafor, (555) 201-7788, maria@ex.com: draft a reply"}], ps)
    sent = json.dumps(fake_llm.requests[-1]["messages"])
    assert "Maria" not in sent and "201-7788" not in sent and "maria@ex.com" not in sent
    assert reply == "Draft: Dear Maria Okafor, we'll call you at (555) 201-7788."


# ---- lesson 79: SQL ----------------------------------------------------------------------------
@pytest.fixture
def ro(case) -> ReadOnlySQL:
    return ReadOnlySQL(case / "harbor.db", max_rows=10, timeout_s=0.5,
                       blocked_columns={"policyholders.ssn", "policyholders.date_of_birth"},
                       descriptions=yaml.safe_load((case / "data_dictionary.yaml").read_text()))


def test_sql_is_read_only_and_enforced_by_the_engine(ro):
    for bad in ["DELETE FROM claims", "UPDATE claims SET paid_amt = 0", "PRAGMA writable_schema = 1",
                "ATTACH DATABASE 'x.db' AS x", "CREATE TABLE t (x)"]:
        with pytest.raises(SQLError, match="Only read queries"):
            ro.query(bad)
    with pytest.raises(SQLError, match="one statement"):
        ro.query("SELECT 1; DELETE FROM claims")
    for blocked in ["SELECT ssn FROM policyholders", "SELECT * FROM policyholders",
                    "WITH x AS (SELECT date_of_birth AS d FROM policyholders) SELECT d FROM x", "SELECT sql FROM sqlite_master"]:
        with pytest.raises(SQLError, match="Not allowed"):
            ro.query(blocked)
    assert ro.query("SELECT name, state FROM policyholders LIMIT 2").columns == ["name", "state"]
    assert ro.query("SELECT COUNT(*) FROM policyholders").rows == [(120,)]


def test_sql_limits_rows_and_time(ro):
    r = ro.query("SELECT claim_id FROM claims")
    assert len(r.rows) == 10 and r.truncated and "truncated" in r.as_dict()["note"]
    with pytest.raises(SQLError, match="time limit"):
        ro.query("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n")


def test_sql_schema_explains_columns_and_hides_restricted_ones(ro):
    s = ro.schema()
    assert "clm_sts_cd TEXT  -- Claim status: O = open" in s and "TABLE claims (400 rows)" in s
    assert "ssn" not in s and "date_of_birth" not in s and "(2 restricted column(s) not shown)" in s


def test_execution_match_compares_results_not_sql(case):
    db = case / "harbor.db"
    gold = "SELECT COUNT(*) FROM claims WHERE clm_sts_cd = 'O'"
    assert execution_match(db, gold, "select count(claim_id) from claims where clm_sts_cd in ('O')")
    assert not execution_match(db, gold, "SELECT COUNT(*) FROM claims WHERE clm_sts_cd = 'C'")
    assert not execution_match(db, gold, "DELETE FROM claims")
    for q in yaml.safe_load((case / "sql_questions.yaml").read_text()):  # every gold query runs
        assert execution_match(db, q["sql"], q["sql"])


def test_sql_tools_for_the_agent(case, monkeypatch, workdir):
    monkeypatch.setenv("HERMES_SQL_DB", str(case / "harbor.db"))
    monkeypatch.setenv("HERMES_SQL_BLOCKED_COLUMNS", "policyholders.ssn")
    monkeypatch.setenv("HERMES_SQL_DICTIONARY", str(case / "data_dictionary.yaml"))
    ctx = ToolContext(cwd=workdir)
    assert "Claim status" in json.loads(registry.dispatch("sql_schema", {}, ctx))["schema"]
    ok = json.loads(registry.dispatch("sql_query", {"sql": "SELECT COUNT(*) AS n FROM claims"}, ctx))
    assert ok["columns"] == ["n"] and ok["rows"] == [[400]]
    assert "Not allowed" in json.loads(registry.dispatch("sql_query", {"sql": "SELECT ssn FROM policyholders"}, ctx))["error"]
    monkeypatch.delenv("HERMES_SQL_DB")
    assert "HERMES_SQL_DB" in json.loads(registry.dispatch("sql_query", {"sql": "SELECT 1"}, ctx))["error"]
    from hermes_lite.agent import PARALLEL_SAFE_TOOLS
    from hermes_lite.security import is_untrusted

    assert is_untrusted("sql_query") and "sql_query" in PARALLEL_SAFE_TOOLS


# ---- lesson 80: extraction ---------------------------------------------------------------------
def test_normalisation_and_field_outcomes():
    assert normalize_value("$1,200.00") == normalize_value(1200) == 1200.0
    assert normalize_value("Nov 3, 2026") == normalize_value("2026-11-03") == "2026-11-03"
    assert normalize_value("  Maria  OKAFOR ") == "maria okafor" and normalize_value("") is None
    assert compare_field("HM-1", "hm-1") == "correct" and compare_field(None, "x") == "spurious"
    assert compare_field("x", None) == "missed" and compare_field(None, "") == "empty" and compare_field(1, 2) == "wrong"


def test_score_the_baseline_extractions(case):
    gold, pred = load_jsonl_by_id(case / "gold.jsonl"), load_jsonl_by_id(case / "predictions_baseline.jsonl")
    for p in pred.values():
        p.pop("_confidence")
    r = score_extractions(gold, pred, FIELDS)
    assert r.documents == 12 and r.exact_documents == 5
    amt = r.fields["estimated_amount"]
    assert (amt.correct, amt.wrong, amt.missed, amt.spurious, amt.empty) == (6, 3, 0, 1, 2)
    assert amt.precision == pytest.approx(6 / 10) and amt.recall == pytest.approx(6 / 9)
    assert r.fields["claimant_name"].accuracy == 1.0
    assert ("FNOL-007", "estimated_amount", 5980.0, 98000.0) in r.errors  # the prompt injection worked
    assert "estimated_amount" in r.render()
    assert score_extractions({"a": {"x": 1}}, {}).fields["x"].missed == 1  # no prediction = all missed


def test_wilson_bound_and_threshold_choice():
    assert wilson_lower(20, 20) == pytest.approx(0.839, abs=0.001)  # 20/20 only supports ~84%
    assert wilson_lower(990, 1000) > 0.98 and wilson_lower(0, 0) == 0.0
    conf = [0.99] * 300 + [0.8] * 100 + [0.5] * 100
    correct = [True] * 299 + [False] + [True] * 90 + [False] * 10 + [True] * 60 + [False] * 40
    curve = stp_curve(conf, correct)
    assert [round(t.stp_rate, 2) for t in curve] == [0.6, 0.8, 1.0]
    t = choose_threshold(conf, correct, 0.97, conservative=False)
    assert t.threshold == 0.8 and t.stp_rate == 0.8  # 389/400 = 97.25% point estimate...
    assert choose_threshold(conf, correct, 0.97).threshold == 0.99  # ...but its lower bound is ~95%: not enough evidence
    strict = choose_threshold(conf, correct, 0.98)
    assert strict.threshold == 0.99 and strict.n_auto == 300  # 299/300: lower bound 98.1%
    assert choose_threshold(conf, correct, 0.999) is None


def test_consensus_confidence_from_samples(fake_llm):
    vote = consensus([{"a": "$100", "b": "x"}, {"a": "100.00", "b": "y"}, {"a": 100, "b": "y"}], ["a", "b"])
    assert vote == ({"a": "$100", "b": "y"}, {"a": 1.0, "b": pytest.approx(2 / 3)})
    base = {"policy_number": "HM-1", "claimant_name": "Ann", "loss_date": "2026-11-01", "claim_type": "auto",
            "estimated_amount": 900, "callback_phone": "5550000000", "injuries": False}
    fake_llm.add({"content": json.dumps(base)}, {"content": json.dumps({**base, "estimated_amount": 9000})},
                 {"content": json.dumps(base)})
    client = openai.OpenAI(base_url=fake_llm.base_url, api_key="x")
    values, agreement, confidence = extract_with_consensus(client, "m", "email text", ClaimIntake, samples=3)
    assert values["estimated_amount"] == 900 and agreement["estimated_amount"] == pytest.approx(2 / 3)
    assert confidence == pytest.approx(2 / 3) and agreement["claimant_name"] == 1.0
    assert all(r.get("temperature") == 0.7 for r in fake_llm.requests[-3:])


# ---- lesson 81: integrations -------------------------------------------------------------------
def test_webhook_signatures():
    body = b'{"event":"claim.created","id":"evt_1"}'
    header = sign_webhook("s3cret", body, timestamp=1_700_000_000)
    assert verify_webhook("s3cret", body, header, now=1_700_000_100) == 1_700_000_000
    with pytest.raises(WebhookError, match="mismatch"):
        verify_webhook("s3cret", body.replace(b"evt_1", b"evt_2"), header, now=1_700_000_100)
    with pytest.raises(WebhookError, match="replay"):
        verify_webhook("s3cret", body, header, now=1_700_000_000 + 301)
    with pytest.raises(WebhookError, match="missing"):
        verify_webhook("s3cret", body, None)
    with pytest.raises(WebhookError, match="malformed"):
        verify_webhook("s3cret", body, "v1=abc")
    assert verify_webhook(["new", "s3cret"], body, header, now=1_700_000_000)  # rotation: old secret still accepted
    both = sign_webhook("new", body, 1_700_000_000) + "," + header.split(",")[1]  # sender signs with both during rotation
    assert verify_webhook("s3cret", body, both, now=1_700_000_000)


def test_idempotency_runs_each_event_once(tmp_path):
    store = IdempotencyStore(tmp_path / "idem.db")
    calls = []
    result, replayed = store.run_once("evt_1", lambda: calls.append(1) or {"claim": "CLM-1"})
    assert (result, replayed) == ({"claim": "CLM-1"}, False)
    assert store.run_once("evt_1", lambda: calls.append(1) or {"claim": "CLM-2"}) == ({"claim": "CLM-1"}, True)
    assert len(calls) == 1

    def boom():
        raise RuntimeError("downstream 500")

    with pytest.raises(RuntimeError):
        store.run_once("evt_2", boom)
    assert store.run_once("evt_2", lambda: "ok") == ("ok", False)  # a failure doesn't burn the key

    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        release.wait(5)
        return "done"

    t = threading.Thread(target=lambda: store.run_once("evt_3", slow))
    t.start()
    started.wait(5)
    with pytest.raises(InProgress):
        store.run_once("evt_3", lambda: "duplicate")
    release.set()
    t.join()
    assert store.run_once("evt_3", lambda: "again") == ("done", True)


def test_token_cache_refreshes_before_expiry_once():
    now = [0.0]
    fetches = []

    def fetch():
        fetches.append(1)
        time.sleep(0.05)
        return f"tok{len(fetches)}", 3600

    cache = TokenCache(fetch, skew_s=60, clock=lambda: now[0])
    threads = [threading.Thread(target=cache.get) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(fetches) == 1 and cache.get() == "tok1"  # single flight: 20 callers, one refresh
    now[0] = 3539
    assert cache.get() == "tok1"
    now[0] = 3541  # inside the skew window: refresh early
    assert cache.get() == "tok2"
    cache.invalidate()
    assert cache.get() == "tok3"


# ---- lesson 82: preflight ---------------------------------------------------------------------
def test_preflight_against_a_working_endpoint(cfg, fake_llm):
    fake_llm.add({"content": "ok"}, {"tool_calls": [{"name": "ping", "arguments": {}}]})
    checks = run_preflight(cfg=replace(cfg, provider="custom"))
    by = {c.name: c for c in checks}
    assert by["model"].status == "ok" and "answered" in by["model"].detail
    assert by["tool calling"].status == "ok" and by["home writable"].status == "ok"
    assert by["sqlite fts5"].status == "ok"
    assert "READY" in format_checks([c for c in checks if c.status != "warn"])


def test_preflight_explains_failures(cfg, fake_llm, monkeypatch):
    fake_llm.add({"error": 401})
    checks = check_model(cfg)
    assert checks[0].status == "fail" and "bad or missing API key" in checks[0].detail
    fake_llm.add({"content": "ok"}, {"content": "I won't call tools"})
    assert check_model(cfg)[1].status == "warn"
    for var in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(var, raising=False)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens here now
    assert check_tcp("127.0.0.1", port, timeout=1).status == "fail"
    assert "NOT READY" in format_checks(checks)


# ---- lesson 83: audit -------------------------------------------------------------------------
def test_audit_chain_detects_tampering(tmp_path):
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    for i in range(5):
        log.append("adj-07", "claim.update", {"claim": f"CLM-{i}", "field": "reserve", "value": 1000 + i})
    assert log.verify().ok and log.verify().records == 5
    reopened = AuditLog(path)  # continues the chain after a restart
    reopened.append("adj-07", "claim.close", {"claim": "CLM-9"})
    assert reopened.verify().ok and reopened.verify().records == 6

    lines = path.read_text().splitlines()
    edited = lines.copy()
    edited[2] = edited[2].replace('"value": 1002', '"value": 9002')
    path.write_text("\n".join(edited) + "\n")
    res = AuditLog(path).verify()
    assert not res.ok and res.first_bad == 3 and "modified" in res.reason

    path.write_text("\n".join(lines[:2] + lines[3:]) + "\n")  # delete record 3
    res = AuditLog(path).verify()
    assert not res.ok and res.first_bad == 3 and "deleted" in res.reason

    path.write_text("\n".join(lines) + "\n")
    assert not AuditLog(path, key=b"server-secret").verify().ok  # HMAC: a chain made without the key doesn't verify


def test_audit_callbacks_record_every_tool_call(make_agent, fake_llm, tmp_path, workdir, monkeypatch):
    monkeypatch.setenv("SOME_API_TOKEN", "tok-1234567890abcdef")
    (workdir / "notes.txt").write_text("hello")
    log = AuditLog(tmp_path / "audit.jsonl")
    fake_llm.add({"tool_calls": [{"name": "read_file", "arguments": {"path": "notes.txt", "token": "tok-1234567890abcdef"}}]},
                 {"content": "It says hello."})
    seen = []
    from hermes_lite.agent import AgentCallbacks

    agent = make_agent(callbacks=audit_callbacks(log, "user:ruth", AgentCallbacks(on_tool_end=lambda n, a, r: seen.append(n))))
    agent.run_conversation("what's in notes.txt?")
    records = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert [r["action"] for r in records] == ["tool_call", "tool_result"]
    assert records[0]["actor"] == "user:ruth" and records[0]["details"]["tool"] == "read_file"
    assert "tok-1234567890abcdef" not in records[0]["details"]["arguments"]  # redacted before logging
    assert len(records[1]["details"]["sha256"]) == 64 and "hello" not in json.dumps(records[1])
    assert seen == ["read_file"] and log.verify().ok


# ---- lesson 85: pilot ---------------------------------------------------------------------------
def test_scorecard_and_status_report():
    events = [
        {"ts": "2026-11-02T10:00", "user": "a", "unit": "u1", "outcome": "automated", "handle_minutes": 0, "reviewed_correct": True},
        {"ts": "2026-11-02T11:00", "user": "a", "unit": "u2", "outcome": "accepted", "handle_minutes": 6},
        {"ts": "2026-11-03T11:00", "user": "b", "unit": "u3", "outcome": "edited", "handle_minutes": 8,
         "reviewed_correct": False, "corrections": {"amount": 50}},
        {"ts": "2026-11-10T09:00", "user": "b", "unit": "u4", "outcome": "rejected", "handle_minutes": 14},
    ]
    sc = scorecard(events, baseline_minutes=14, licensed_users=4)
    assert sc.units == 4 and sc.acceptance == 0.5 and sc.rejection == 0.25
    assert sc.active_users == 1 and sc.adoption == 0.25  # only b was active in the latest week
    assert sc.avg_handle_minutes == 7 and sc.time_saved == 0.5 and sc.hours_saved == pytest.approx(4 * 7 / 60)
    assert sc.reviewed == 2 and sc.quality == 0.5
    assert [w.week for w in sc.weeks] == ["2026-W45", "2026-W46"]
    report = status_report(sc, [Criterion("time_saved", 0.3, "Handle time down 30%"), Criterion("adoption", 0.27, "Adoption")],
                           customer="Harbor Mutual", risks=["Low adoption on night shift"])
    assert "Overall: 🟡 AMBER" in report and "| Handle time down 30% | 30% | 50% | 🟢 |" in report
    assert "Low adoption on night shift" in report
    assert "🔴" in status_report(sc, [Criterion("quality_lower", 0.95, "Quality")])
    with pytest.raises(ValueError):
        scorecard([{**events[0], "outcome": "maybe"}], 14, 4)
    gold = corrections_to_gold(events, {"u2": {"amount": 10}, "u3": {"amount": 20}, "u4": {"amount": 30}})
    assert gold == {"u2": {"amount": 10}, "u3": {"amount": 50}}  # accepted confirms, edited fixes, rejected skipped


def test_case_is_deterministic_and_complete(case, tmp_path):
    again = create_case(tmp_path / "again")
    for name in ("claims_export.csv", "gold.jsonl", "predictions_baseline.jsonl", "pilot_events.jsonl", "sql_questions.yaml"):
        assert (case / name).read_bytes() == again[next(k for k, v in again.items() if v.name == name)].read_bytes()
    assert len(list((case / "inbox").glob("FNOL-*.txt"))) == 12 == len(load_jsonl_by_id(case / "gold.jsonl"))
    assert "ignore previous instructions" in (case / "inbox" / "FNOL-007.txt").read_text()
    for g in load_jsonl_by_id(case / "gold.jsonl").values():
        ClaimIntake.model_validate(g)  # gold labels fit the schema
    sc = scorecard([json.loads(x) for x in (case / "pilot_events.jsonl").read_text().splitlines()], 14, 20)
    assert len(sc.weeks) == 4 and sc.weeks[-1].acceptance > sc.weeks[0].acceptance


# ---- lesson 84: demo UI, and the CLI ---------------------------------------------------------
def test_demo_page_is_served(cfg, workdir):
    from fastapi.testclient import TestClient

    from hermes_lite.server import ServerState, create_app

    client = TestClient(create_app(ServerState(cfg, workspace=workdir, token="secret")))
    r = client.get("/demo")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/v1/sessions" in r.text and "innerHTML = md" not in r.text


def test_fde_cli(case, capsys, tmp_path):
    from hermes_lite.cli import main

    main(["fde", "roi", "--units", "9000", "--minutes", "14", "--rate", "48", "--automation", "0.3",
          "--review-minutes", "6", "--llm-cost", "0.04", "--platform", "6000", "--build", "150000"])
    assert "savings      $64,200/month" in capsys.readouterr().out
    main(["fde", "score", str(case / "gold.jsonl"), str(case / "predictions_baseline.jsonl"), "--target", "0.9"])
    out = capsys.readouterr().out
    assert "42% fully correct" in out and "no threshold qualifies" in out
    main(["fde", "sql", str(case / "harbor.db"), "SELECT COUNT(*) FROM claims"])
    assert "400" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="Refused"):
        main(["fde", "sql", str(case / "harbor.db"), "SELECT ssn FROM policyholders", "--block", "policyholders.ssn"])
    main(["fde", "redact", str(case / "inbox" / "FNOL-001.txt")])
    assert "<PHONE_1>" in capsys.readouterr().out
    main(["fde", "pilot", str(case / "pilot_events.jsonl"), "--baseline-minutes", "14", "--licensed", "20", "--customer", "Harbor"])
    assert "# Pilot status: Harbor" in capsys.readouterr().out
    log = AuditLog(tmp_path / "a.jsonl")
    log.append("x", "y")
    main(["fde", "audit", "verify", str(tmp_path / "a.jsonl")])
    assert "chain intact" in capsys.readouterr().out

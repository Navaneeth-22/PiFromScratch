"""hermes-lite fde ...: the forward deployed engineering toolkit (Part 14).

    hermes-lite fde case ~/harbor                       create the practice engagement (lesson 86)
    hermes-lite fde roi --units 9000 --minutes 14 --rate 48 --automation 0.3 --review-minutes 6 --llm-cost 0.04
    hermes-lite fde profile claims_export.csv           data profile (lesson 77)
    hermes-lite fde redact inbox/FNOL-001.txt           PII pseudonymisation preview (lesson 78)
    hermes-lite fde sql harbor.db --schema              read-only SQL (lesson 79)
    hermes-lite fde sql harbor.db "SELECT ..."
    hermes-lite fde sql-eval harbor.db sql_questions.yaml   run the agent on each question, score by execution match
    hermes-lite fde extract inbox/ --out preds.jsonl    extract claims with the configured model (lesson 80)
    hermes-lite fde score gold.jsonl preds.jsonl --target 0.95
    hermes-lite fde preflight --host api.groq.com       environment checks (lesson 82)
    hermes-lite fde audit verify audit.jsonl            check the hash chain (lesson 83)
    hermes-lite fde pilot pilot_events.jsonl --baseline-minutes 14 --licensed 20   status report (lesson 85)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hermes-lite fde", description="Forward deployed engineering toolkit (lessons 75-86)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("case", help="create the Harbor Mutual practice engagement")
    p.add_argument("path", type=Path)

    p = sub.add_parser("roi", help="business case: cost per unit, savings, payback, break-even automation")
    p.add_argument("--units", type=float, required=True, help="units of work per month")
    p.add_argument("--minutes", type=float, required=True, help="human minutes per unit today")
    p.add_argument("--rate", type=float, required=True, help="loaded cost per hour")
    p.add_argument("--automation", type=float, required=True, help="share handled with no human touch")
    p.add_argument("--review-minutes", type=float, required=True, help="human minutes on each non-automated unit")
    p.add_argument("--llm-cost", type=float, required=True, help="model cost per unit, $")
    p.add_argument("--error-rate", type=float, default=0.0, help="error rate today")
    p.add_argument("--new-error-rate", type=float, default=None, help="error rate with the system (default: same as today)")
    p.add_argument("--cost-per-error", type=float, default=0.0)
    p.add_argument("--platform", type=float, default=0.0, help="platform cost per month")
    p.add_argument("--build", type=float, default=0.0, help="one-off build cost")

    p = sub.add_parser("profile", help="profile a CSV export")
    p.add_argument("path", type=Path)
    p.add_argument("--dupes", help="comma-separated key columns to find near-duplicate records")

    p = sub.add_parser("redact", help="show a file with PII pseudonymised")
    p.add_argument("path", type=Path)
    p.add_argument("--names", help="comma-separated known names to redact as PERSON")

    p = sub.add_parser("sql", help="run a read-only query, or show the schema")
    p.add_argument("db", type=Path)
    p.add_argument("query", nargs="?")
    p.add_argument("--schema", action="store_true")
    p.add_argument("--block", default="", help="comma-separated table.column the query may not read")
    p.add_argument("--dictionary", type=Path, help="YAML data dictionary")

    p = sub.add_parser("sql-eval", help="ask the agent each question and score by execution match")
    p.add_argument("db", type=Path)
    p.add_argument("questions", type=Path)
    p.add_argument("--block", default="policyholders.ssn,policyholders.date_of_birth")
    p.add_argument("--dictionary", type=Path)

    p = sub.add_parser("extract", help="extract claim fields from each .txt file with the configured model")
    p.add_argument("inbox", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--samples", type=int, default=1, help="samples per document for consensus confidence")
    p.add_argument("--redact", action="store_true", help="pseudonymise PII before it reaches the model")

    p = sub.add_parser("score", help="field-level extraction report and review threshold")
    p.add_argument("gold", type=Path)
    p.add_argument("pred", type=Path)
    p.add_argument("--target", type=float, default=0.95, help="accuracy required for straight-through processing")

    p = sub.add_parser("preflight", help="check this environment before go-live")
    p.add_argument("--host", action="append", default=[], help="host[:port] that must be reachable (repeatable)")
    p.add_argument("--no-model", action="store_true", help="skip the model request")

    p = sub.add_parser("audit", help="verify a hash-chained audit log")
    p.add_argument("action", choices=["verify"])
    p.add_argument("path", type=Path)

    p = sub.add_parser("pilot", help="pilot scorecard and weekly status report")
    p.add_argument("events", type=Path)
    p.add_argument("--baseline-minutes", type=float, required=True)
    p.add_argument("--licensed", type=int, required=True)
    p.add_argument("--customer", default="the customer")
    return parser


def _blocked(s: str) -> set[str]:
    return {c.strip() for c in s.split(",") if c.strip()}


def _dictionary(path: Path | None) -> dict[str, str]:
    import yaml

    return {str(k): str(v) for k, v in (yaml.safe_load(path.read_text()) or {}).items()} if path else {}


def main(argv: list[str]) -> None:
    args = _parser().parse_args(argv)

    if args.cmd == "case":
        from hermes_lite.fde.case import create_case

        files = create_case(args.path)
        print(f"Created the Harbor Mutual engagement in {args.path} ({len(files)} files + inbox/). Start with README.md.")

    elif args.cmd == "roi":
        from hermes_lite.fde.roi import Baseline, Solution, format_roi, roi

        b = Baseline(args.units, args.minutes, args.rate, args.error_rate, args.cost_per_error)
        s = Solution(args.automation, args.review_minutes, args.llm_cost,
                     args.error_rate if args.new_error_rate is None else args.new_error_rate, args.platform, args.build)
        print(format_roi(b, s, roi(b, s)))

    elif args.cmd == "profile":
        from hermes_lite.fde.profiling import find_duplicates, profile_csv, read_csv

        print(profile_csv(args.path).render())
        if args.dupes:
            header, rows, _, _ = read_csv(args.path)
            groups = find_duplicates([dict(zip(header, r, strict=False)) for r in rows], [c.strip() for c in args.dupes.split(",")])
            print(f"\n{len(groups)} near-duplicate group(s) on {args.dupes} (data rows, 1-based): "
                  + "; ".join(",".join(str(i + 1) for i in g) for g in groups[:20]))

    elif args.cmd == "redact":
        from hermes_lite.fde.pii import Pseudonymizer, pii_report

        text = args.path.read_text(encoding="utf-8")
        names = {n.strip(): "PERSON" for n in (args.names or "").split(",") if n.strip()}
        ps = Pseudonymizer(known_terms=names)
        print(ps.redact(text))
        print("\nfound: " + (", ".join(f"{k} x{v}" for k, v in pii_report([text], names).items()) or "nothing"))

    elif args.cmd == "sql":
        from hermes_lite.fde.sql import ReadOnlySQL, SQLError

        db = ReadOnlySQL(args.db, blocked_columns=_blocked(args.block), descriptions=_dictionary(args.dictionary))
        if args.schema or not args.query:
            print(db.schema())
            return
        try:
            r = db.query(args.query)
        except SQLError as exc:
            raise SystemExit(f"Refused: {exc}") from None
        print(" | ".join(r.columns))
        for row in r.rows:
            print(" | ".join("" if v is None else str(v) for v in row))
        print(f"({len(r.rows)} row(s){', truncated' if r.truncated else ''}, {r.elapsed_s * 1000:.0f} ms)")

    elif args.cmd == "sql-eval":
        _sql_eval(args)

    elif args.cmd == "extract":
        _extract(args)

    elif args.cmd == "score":
        from hermes_lite.fde.case import load_jsonl_by_id
        from hermes_lite.fde.extraction import choose_threshold, compare_field, score_extractions, stp_curve

        gold, pred = load_jsonl_by_id(args.gold), load_jsonl_by_id(args.pred)
        conf = {k: float(v.pop("_confidence", 1.0)) for k, v in pred.items()}
        fields = sorted({k for g in gold.values() for k in g})
        print(score_extractions(gold, pred, fields).render())
        ids = list(gold)
        ok = [all(compare_field(gold[i].get(f), pred.get(i, {}).get(f)) in ("correct", "empty") for f in fields) for i in ids]
        confs = [conf.get(i, 0.0) for i in ids]
        print("\nstraight-through processing (a document is right only if every field is):")
        for t in stp_curve(confs, ok):
            print(f"  confidence ≥ {t.threshold:.2f}: {t.stp_rate:>4.0%} automated, accuracy {t.auto_accuracy:.0%} "
                  f"(lower bound {t.auto_accuracy_lower:.0%}, n={t.n_auto})")
        best = choose_threshold(confs, ok, args.target)
        print(f"\nfor {args.target:.0%} accuracy: " + (f"threshold {best.threshold:.2f} automates {best.stp_rate:.0%}" if best else
              "no threshold qualifies: send everything to review, fix the errors above, and label more documents"))

    elif args.cmd == "preflight":
        from hermes_lite.fde.preflight import format_checks, run_preflight

        checks = run_preflight(args.host, check_model_endpoint=not args.no_model)
        print(format_checks(checks))
        if any(c.status == "fail" for c in checks):
            sys.exit(1)

    elif args.cmd == "audit":
        from hermes_lite.fde.audit import AuditLog

        res = AuditLog(args.path).verify()
        print(f"OK: {res.records} records, chain intact" if res.ok else f"TAMPERED at record {res.first_bad}: {res.reason}")
        if not res.ok:
            sys.exit(1)

    elif args.cmd == "pilot":
        from hermes_lite.fde.pilot import load_events, scorecard, status_report

        print(status_report(scorecard(load_events(args.events), args.baseline_minutes, args.licensed), customer=args.customer))


def _extract(args) -> None:
    from hermes_lite.config import load_config, make_client
    from hermes_lite.fde.case import EXTRACTION_INSTRUCTIONS, ClaimIntake
    from hermes_lite.fde.extraction import extract_with_consensus
    from hermes_lite.fde.pii import Pseudonymizer

    cfg = load_config()
    client = make_client(cfg)
    files = sorted(args.inbox.glob("*.txt"))
    with args.out.open("w", encoding="utf-8") as out:
        for f in files:
            text = f.read_text(encoding="utf-8")
            ps = Pseudonymizer(kinds={"EMAIL", "CARD", "SSN", "IBAN"}) if args.redact else None  # keep phones: we extract them
            values, agreement, confidence = extract_with_consensus(
                client, cfg.model, ps.redact(text) if ps else text, ClaimIntake, EXTRACTION_INSTRUCTIONS, samples=args.samples)
            if ps:
                values = {k: ps.restore(v) if isinstance(v, str) else v for k, v in values.items()}
            out.write(json.dumps({"id": f.stem, **values, "_confidence": round(confidence, 3)}, ensure_ascii=False) + "\n")
            low = [k for k, a in agreement.items() if a < 1]
            print(f"  {f.stem}  confidence {confidence:.2f}" + (f"  (disagreement on {', '.join(low)})" if low else ""))
    print(f"Wrote {len(files)} extraction(s) to {args.out}. Score them: hermes-lite fde score gold.jsonl {args.out}")


def _sql_eval(args) -> None:
    import os
    import re

    import yaml

    from hermes_lite.agent import AIAgent
    from hermes_lite.config import load_config
    from hermes_lite.fde.sql import execution_match

    os.environ["HERMES_SQL_DB"] = str(args.db.resolve())
    os.environ["HERMES_SQL_BLOCKED_COLUMNS"] = args.block
    if args.dictionary:
        os.environ["HERMES_SQL_DICTIONARY"] = str(args.dictionary.resolve())
    cfg = load_config()
    questions = yaml.safe_load(args.questions.read_text())
    passed = 0
    for q in questions:
        agent = AIAgent(cfg, toolsets=["sql"], enable_review=False, stream=False,
                        system_prompt="You answer questions about a SQLite database with the sql_schema and sql_query tools. "
                                      "Finish with the final SQL you used in a ```sql block.")
        answer = agent.run_conversation(q["question"])
        blocks = re.findall(r"```sql\s*(.*?)```", answer, re.DOTALL)
        ok = bool(blocks) and execution_match(args.db, q["sql"], blocks[-1].strip())
        passed += ok
        print(f"  {'✅' if ok else '❌'} {q['question']}")
    print(f"\nexecution match: {passed}/{len(questions)}")

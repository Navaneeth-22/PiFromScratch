"""Running a pilot: scorecards, status reports, and the feedback loop (lesson 85).

A pilot is an experiment with an exit decision: "after 6 weeks, if handle
time drops 30% with no drop in quality, we roll out to all 200 adjusters."
Most AI pilots die not because the model is bad but because nobody agreed
what success meant, nobody measured it, or nobody used the tool.

So instrument the product from day one. Each unit of work emits an event:

    {"ts": "2026-11-03T14:02:00", "user": "adj-07", "unit": "CLM-1042",
     "outcome": "edited", "handle_minutes": 6.5, "reviewed_correct": true,
     "corrections": {"estimated_amount": 1800}}

outcome is one of automated (no human touch) | accepted (human approved as is)
| edited (human fixed something) | rejected (human did it by hand).

From those events `scorecard` computes what the steering committee asks:
adoption (are people using it?), acceptance (do they trust it?), time saved,
and quality on the audited sample, with an honest interval. `status_report`
turns it into the weekly update you send the customer's sponsor, red/amber/green
against the success criteria agreed at kickoff.

And every edit is a free label: `corrections_to_gold` turns human fixes into
gold examples for the extraction evals (lesson 80), so the eval set grows
from real production traffic, which is the data you most need to be good on.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from hermes_lite.fde.extraction import wilson_lower

OUTCOMES = ("automated", "accepted", "edited", "rejected")


def load_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _week(ts: str) -> str:
    y, w, _ = datetime.fromisoformat(ts).isocalendar()
    return f"{y}-W{w:02d}"


@dataclass
class WeekStats:
    week: str
    units: int
    active_users: int
    acceptance: float  # (automated + accepted) / units
    avg_handle_minutes: float


@dataclass
class Scorecard:
    units: int
    outcomes: dict[str, int]
    active_users: int  # in the latest week
    licensed_users: int
    avg_handle_minutes: float
    baseline_minutes: float
    reviewed: int
    reviewed_correct: int
    weeks: list[WeekStats] = field(default_factory=list)

    @property
    def adoption(self) -> float:
        return self.active_users / self.licensed_users if self.licensed_users else 0.0

    @property
    def acceptance(self) -> float:
        return (self.outcomes.get("automated", 0) + self.outcomes.get("accepted", 0)) / self.units if self.units else 0.0

    @property
    def rejection(self) -> float:
        return self.outcomes.get("rejected", 0) / self.units if self.units else 0.0

    @property
    def time_saved(self) -> float:
        """Relative drop in handle time vs the baseline measured before the pilot."""
        return 1 - self.avg_handle_minutes / self.baseline_minutes if self.baseline_minutes else 0.0

    @property
    def hours_saved(self) -> float:
        return self.units * (self.baseline_minutes - self.avg_handle_minutes) / 60

    @property
    def quality(self) -> float:
        return self.reviewed_correct / self.reviewed if self.reviewed else 0.0

    @property
    def quality_lower(self) -> float:
        return wilson_lower(self.reviewed_correct, self.reviewed)

    def metric(self, name: str) -> float:
        return float(getattr(self, name))


def scorecard(events: list[dict], baseline_minutes: float, licensed_users: int) -> Scorecard:
    outcomes = Counter(e["outcome"] for e in events)
    unknown = set(outcomes) - set(OUTCOMES)
    if unknown:
        raise ValueError(f"Unknown outcome(s): {', '.join(sorted(unknown))}. Use: {', '.join(OUTCOMES)}")
    minutes = [float(e.get("handle_minutes", 0.0)) for e in events]
    reviewed = [e for e in events if e.get("reviewed_correct") is not None]
    by_week: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        by_week[_week(e["ts"])].append(e)
    weeks = [
        WeekStats(
            week=w,
            units=len(es),
            active_users=len({e["user"] for e in es if e["outcome"] != "automated"}),
            acceptance=sum(e["outcome"] in ("automated", "accepted") for e in es) / len(es),
            avg_handle_minutes=sum(float(e.get("handle_minutes", 0.0)) for e in es) / len(es),
        )
        for w, es in sorted(by_week.items())
    ]
    return Scorecard(
        # Adoption is judged on the latest week: people who tried it once in week 1 don't count.
        units=len(events), outcomes=dict(outcomes), active_users=weeks[-1].active_users if weeks else 0, licensed_users=licensed_users,
        avg_handle_minutes=sum(minutes) / len(minutes) if minutes else 0.0, baseline_minutes=baseline_minutes,
        reviewed=len(reviewed), reviewed_correct=sum(bool(e["reviewed_correct"]) for e in reviewed), weeks=weeks,
    )


@dataclass(frozen=True)
class Criterion:
    """A success criterion agreed at kickoff, e.g. Criterion("time_saved", 0.30, "Handle time down 30%")."""

    metric: str  # a Scorecard attribute: adoption, acceptance, time_saved, quality_lower, ...
    target: float
    label: str
    amber_margin: float = 0.1  # within 10% (relative) of the target is amber, not red

    def status(self, value: float) -> str:
        if value >= self.target:
            return "green"
        return "amber" if value >= self.target * (1 - self.amber_margin) else "red"


DEFAULT_CRITERIA = [
    Criterion("adoption", 0.70, "Weekly active users ≥ 70% of licensed"),
    Criterion("time_saved", 0.30, "Handle time down ≥ 30% vs baseline"),
    Criterion("quality_lower", 0.95, "Audited accuracy ≥ 95% (lower 95% bound)"),
]


def status_report(sc: Scorecard, criteria: list[Criterion] | None = None, customer: str = "the customer",
                  highlights: list[str] | None = None, risks: list[str] | None = None, asks: list[str] | None = None) -> str:
    """The weekly pilot update, in markdown: headline, criteria, trend, highlights, risks, asks."""
    criteria = criteria or DEFAULT_CRITERIA
    states = [(c, sc.metric(c.metric), c.status(sc.metric(c.metric))) for c in criteria]
    overall = "red" if any(s == "red" for *_, s in states) else "amber" if any(s == "amber" for *_, s in states) else "green"
    dot = {"green": "🟢", "amber": "🟡", "red": "🔴"}
    out = [
        f"# Pilot status: {customer}",
        "",
        f"**Overall: {dot[overall]} {overall.upper()}** · {sc.units:,} units · {sc.active_users}/{sc.licensed_users} users active this week · "
        f"{sc.hours_saved:,.0f} staff hours saved so far",
        "",
        "## Success criteria",
        "| criterion | target | now | status |",
        "|---|---|---|---|",
    ]
    out += [f"| {c.label} | {c.target:.0%} | {v:.0%} | {dot[s]} |" for c, v, s in states]
    out += [
        "",
        f"Audited quality: {sc.reviewed_correct}/{sc.reviewed} correct = {sc.quality:.1%} "
        f"(95% CI lower bound {sc.quality_lower:.1%}; audit more units to tighten it).",
        "Outcomes: " + ", ".join(f"{o} {sc.outcomes.get(o, 0) / sc.units:.0%}" for o in OUTCOMES) if sc.units else "",
        "",
        "## Trend",
        "| week | units | active users | accepted | avg minutes |",
        "|---|---|---|---|---|",
    ]
    out += [f"| {w.week} | {w.units} | {w.active_users} | {w.acceptance:.0%} | {w.avg_handle_minutes:.1f} |" for w in sc.weeks]
    for title, items in (("Highlights", highlights), ("Risks and mitigations", risks), ("Asks", asks)):
        if items:
            out += ["", f"## {title}", *[f"- {i}" for i in items]]
    return "\n".join(out)


def corrections_to_gold(events: list[dict], predictions: dict[str, dict]) -> dict[str, dict]:
    """Gold labels from human review: the prediction with the human's corrections applied.

    Only reviewed units qualify: accepted ones confirm the prediction, edited ones fix it.
    Rejected units are skipped (the human did the work elsewhere; we don't know the right answer).
    """
    gold: dict[str, dict] = {}
    for e in events:
        unit = e["unit"]
        if unit not in predictions or e["outcome"] not in ("accepted", "edited"):
            continue
        gold[unit] = {**predictions[unit], **(e.get("corrections") or {})}
    return gold

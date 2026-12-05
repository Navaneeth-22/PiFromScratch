"""The business case for an AI deployment (lesson 47).

Customers don't buy models, they buy a cheaper, faster or better way to do a
unit of work: a claim, a ticket, an invoice, a contract review. Before you
build, write down what one unit costs today and what it would cost with your
system. That model decides whether the project is worth doing, which metric
the pilot must move, and what to say when the CFO asks.

    cost per unit today  = human minutes x loaded hourly cost  (+ cost of errors)
    cost per unit after  = LLM cost
                         + share NOT automated x human review minutes x hourly cost
                         + errors + platform cost / units

The most important number is usually the **break-even automation rate**: the
share of units the system must handle with no human touch before it saves
anything. If that's 85% and your prototype automates 40%, you have an
assistive tool, not an automation project: price and pitch it that way.

Everything here is plain arithmetic on purpose: the value is in agreeing on
the inputs with the customer, not in the formula.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Baseline:
    """How the work is done today, per month."""

    units_per_month: float  # claims, tickets, invoices ...
    minutes_per_unit: float  # human handling time today
    loaded_cost_per_hour: float  # salary + benefits + overhead, not just salary
    error_rate: float = 0.0  # share of units with a costly mistake today
    cost_per_error: float = 0.0  # rework, leakage, penalties


@dataclass(frozen=True)
class Solution:
    """How the work would be done with the AI system."""

    automation_rate: float  # share handled straight through, no human touch
    review_minutes_per_unit: float  # human minutes on each unit that is NOT automated (assisted)
    llm_cost_per_unit: float  # model calls for one unit, all of them
    error_rate: float = 0.0
    platform_cost_per_month: float = 0.0  # hosting, licences, support, monitoring
    build_cost: float = 0.0  # one-off: engineering, integration, change management


@dataclass(frozen=True)
class ROI:
    baseline_monthly: float
    solution_monthly: float
    monthly_savings: float
    hours_saved_per_month: float
    cost_per_unit_before: float
    cost_per_unit_after: float
    payback_months: float | None  # None: never pays back
    three_year_net: float
    breakeven_automation_rate: float | None  # None: no automation rate breaks even


def _human_cost(units: float, minutes: float, rate: float) -> float:
    return units * minutes / 60 * rate


def baseline_monthly(b: Baseline) -> float:
    return _human_cost(b.units_per_month, b.minutes_per_unit, b.loaded_cost_per_hour) + b.units_per_month * b.error_rate * b.cost_per_error


def solution_monthly(b: Baseline, s: Solution) -> float:
    u = b.units_per_month
    human = _human_cost(u * (1 - s.automation_rate), s.review_minutes_per_unit, b.loaded_cost_per_hour)
    return human + u * s.llm_cost_per_unit + u * s.error_rate * b.cost_per_error + s.platform_cost_per_month


def breakeven_automation_rate(b: Baseline, s: Solution) -> float | None:
    """The automation rate at which monthly savings are exactly zero.

    Savings are linear in the automation rate a:  savings(a) = K + a x review_cost_per_month,
    where K is the saving at a = 0. Solve for zero. Returns 0.0 if even a = 0 saves money
    (pure assistance pays for itself) and None if no rate in [0, 1] breaks even.
    """
    savings_at_zero = baseline_monthly(b) - solution_monthly(b, replace(s, automation_rate=0.0))
    if savings_at_zero >= 0:
        return 0.0
    slope = _human_cost(b.units_per_month, s.review_minutes_per_unit, b.loaded_cost_per_hour)
    if slope <= 0:
        return None
    a = -savings_at_zero / slope
    return a if a <= 1 else None


def roi(b: Baseline, s: Solution, horizon_months: int = 36) -> ROI:
    before, after = baseline_monthly(b), solution_monthly(b, s)
    savings = before - after
    hours_before = b.units_per_month * b.minutes_per_unit / 60
    hours_after = b.units_per_month * (1 - s.automation_rate) * s.review_minutes_per_unit / 60
    u = b.units_per_month or 1
    return ROI(
        baseline_monthly=before,
        solution_monthly=after,
        monthly_savings=savings,
        hours_saved_per_month=hours_before - hours_after,
        cost_per_unit_before=before / u,
        cost_per_unit_after=after / u,
        payback_months=(s.build_cost / savings if s.build_cost else 0.0) if savings > 0 else None,
        three_year_net=savings * horizon_months - s.build_cost,
        breakeven_automation_rate=breakeven_automation_rate(b, s),
    )


def sensitivity(b: Baseline, s: Solution, field: str, values: list[float]) -> list[tuple[float, float]]:
    """Monthly savings as one input varies: which assumption does the case hinge on?"""
    out = []
    for v in values:
        if hasattr(s, field):
            out.append((v, roi(b, replace(s, **{field: v})).monthly_savings))
        elif hasattr(b, field):
            out.append((v, roi(replace(b, **{field: v}), s).monthly_savings))
        else:
            raise ValueError(f"Unknown input {field!r}")
    return out


def format_roi(b: Baseline, s: Solution, r: ROI) -> str:
    be = "none in 0-100%" if r.breakeven_automation_rate is None else f"{r.breakeven_automation_rate:.0%}"
    payback = "never (no monthly savings)" if r.payback_months is None else f"{r.payback_months:.1f} months"
    lines = [
        f"today        {b.units_per_month:,.0f} units/month x {b.minutes_per_unit:g} min at ${b.loaded_cost_per_hour:g}/h "
        f"= ${r.baseline_monthly:,.0f}/month (${r.cost_per_unit_before:.2f}/unit)",
        f"with AI      {s.automation_rate:.0%} automated, {s.review_minutes_per_unit:g} min on the rest, "
        f"${s.llm_cost_per_unit:g} LLM/unit, ${s.platform_cost_per_month:,.0f}/month platform "
        f"= ${r.solution_monthly:,.0f}/month (${r.cost_per_unit_after:.2f}/unit)",
        f"savings      ${r.monthly_savings:,.0f}/month · {r.hours_saved_per_month:,.0f} staff hours/month",
        f"payback      {payback} on a ${s.build_cost:,.0f} build · 3-year net ${r.three_year_net:,.0f}",
        f"break-even   automation rate {be} (at these review minutes and costs)",
    ]
    llm_share = b.units_per_month * s.llm_cost_per_unit / r.solution_monthly if r.solution_monthly else 0
    if llm_share < 0.1:
        lines.append(f"note         model cost is {llm_share:.0%} of the new cost: optimise human minutes, not tokens")
    return "\n".join(lines)

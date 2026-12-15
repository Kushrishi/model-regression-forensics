"""Write a comparison's results in the shared trust-report format.

Every tool in this portfolio reports a number the same way: what was
measured, the value, its interval with level and method, what data it rests
on, and what it does not show (https://kushrishi.com/trust). This module turns
a Prediction Diff report into that shape so other tools can read it without
knowing the report schema. The result is written as trust-report.json next to
report.json.
"""

from __future__ import annotations

STATUS = {"met": "shown", "not_met": "not shown", "inconclusive": "unclear"}
LIMITS = [
    "Test cases are treated as independent; duplicated or correlated cases make "
    "intervals too narrow",
    "Says nothing about inputs unlike the test set",
]


def _num(value: float, digits: int = 2) -> dict:
    return {"value": round(value, digits + 2), "text": f"{value:,.{digits}f}"}


def _points(value: float) -> dict:
    return _num(value * 100, 2)


def trust_report(report: dict) -> dict:
    """Return the trust-report/1 run record for a Prediction Diff report."""
    candidate = report.get("candidate", report.get("regressed"))
    outcomes = candidate["paired_outcomes"]
    evidence = candidate["limit_evidence"]
    n = outcomes["case_count"]
    level = outcomes["confidence_level"]
    data = f"the supplied test set, {n:,} cases"
    low, high = outcomes["accuracy_change_interval"]
    claims = [
        {
            "id": "accuracy-change",
            "question": "Did overall accuracy change?",
            "status": "unclear" if low <= 0 <= high else "shown",
            "measure": "candidate accuracy minus baseline accuracy, all cases",
            "unit": "points",
            "value": _points(outcomes["accuracy_change"]),
            "range": {
                "kind": "confidence interval",
                "level": level,
                "low": _points(low),
                "high": _points(high),
                "method": "Tango score interval for a paired difference",
            },
            "evidence": {"data": data},
            "limits": LIMITS,
        },
        {
            "id": "newly-wrong",
            "question": "How many answers became wrong?",
            "status": "shown",
            "measure": "share of cases right before and wrong after "
            f"({outcomes['negative_flips']} of {n:,})",
            "unit": "%",
            "value": _points(outcomes["negative_flip_rate"]),
            "range": {
                "kind": "confidence interval",
                "level": level,
                "low": _points(outcomes["negative_flip_rate_interval"][0]),
                "high": _points(outcomes["negative_flip_rate_interval"][1]),
                "method": "exact Clopper-Pearson interval",
            },
            "evidence": {"data": data},
            "limits": LIMITS,
        },
    ]
    for item in candidate["slices"]:
        lo, hi = item["accuracy_change_interval"]
        claims.append(
            {
                "id": f"limit-{item['name']}",
                "question": f"Does {item['name']} stay within its declared limit?",
                "status": STATUS.get(item["evidence"], "unclear"),
                "measure": f"accuracy change in {item['name']}, {item['count']:,} cases",
                "unit": "points",
                "value": _points(item["candidate_accuracy"] - item["baseline_accuracy"]),
                "range": {
                    "kind": "confidence interval",
                    "level": evidence["familywise_confidence"],
                    "low": _points(lo),
                    "high": _points(hi),
                    "method": evidence["method"] + ", simultaneous over all declared limits",
                },
                "evidence": {"data": f"{item['count']:,} cases of the supplied test set"},
                "limits": LIMITS,
            }
        )
    return {
        "format": "trust-report/1",
        "kind": "run",
        "project": "Prediction Diff",
        "question": "Which answers changed between the two models, and does each declared "
        "accuracy limit still hold?",
        "claims": claims,
    }

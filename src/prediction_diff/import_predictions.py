"""Build an investigation from saved classification predictions without running models."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from prediction_diff.investigation_report import decide_text, render
from prediction_diff.prediction_assessment import (
    assess_predictions,
    assess_reference,
    check_policy_fields,
)
from prediction_diff.prediction_sources import parse_prediction_csv
from prediction_diff.release_compare import Comparison
from prediction_diff.trust_output import trust_report


def assess_prediction_sources(
    policy_bytes: bytes, prediction_bytes: bytes
) -> tuple[dict, dict, dict]:
    """Validate and assess immutable source bytes without rendering or publishing."""
    policy = json.loads(policy_bytes)
    releases = parse_prediction_csv(prediction_bytes)
    reference = check_policy_fields(policy, set(releases))
    comparisons = {
        name: Comparison.model_validate_json(
            json.dumps(
                {
                    "cases": policy["cases"],
                    "slices": policy["slices"],
                    "baseline": releases["baseline"].model_dump(mode="json"),
                    "candidate": release.model_dump(mode="json"),
                }
            )
        )
        for name, release in releases.items()
        if name not in ("baseline", reference)
    }
    json.dumps(policy, allow_nan=False)
    report = assess_predictions(comparisons.pop("candidate"), comparisons)
    if reference is not None:
        report["reference"] = assess_reference(
            policy["cases"], releases["baseline"], releases["candidate"], releases[reference]
        )
    return policy, releases, report


def import_predictions(policy_path: Path, predictions_path: Path, output: Path) -> dict:
    """Validate every record before creating a new, self-contained investigation.

    The policy contains cases, slices and declared_changes. The long-form CSV has
    release_id,case_id,observed columns; baseline and candidate are reserved roles.
    All other release IDs denote supplied repairs. No execution costs are inferred.
    """
    policy_bytes = policy_path.read_bytes()
    prediction_bytes = predictions_path.read_bytes()
    policy, releases, report = assess_prediction_sources(policy_bytes, prediction_bytes)
    reference = policy.get("reference_release")
    order = [
        "baseline",
        "candidate",
        *([reference] if reference is not None else []),
        *sorted(report["repairs"]),
    ]
    plan = {
        "schema_version": "investigation-plan/0.1",
        "cases": policy["cases"],
        "slices": policy["slices"],
        "execution_order": order,
        "declared_changes": policy["declared_changes"],
        "change_provenance": "caller_supplied",
        "automatic_retry": False,
        "record_origin": "imported_predictions",
        "models_executed": False,
        "source_sha256": {
            "source-policy.json": hashlib.sha256(policy_bytes).hexdigest(),
            "source-predictions.csv": hashlib.sha256(prediction_bytes).hexdigest(),
        },
    }
    if reference is not None:
        plan["reference_release"] = reference
    if not report["repairs"]:
        plan["investigation_stage"] = "initial_comparison"
    # Reject non-finite values in declarations before leaving any output.
    json.dumps(plan, allow_nan=False)
    output.mkdir()
    (output / "source-policy.json").write_bytes(policy_bytes)
    (output / "source-predictions.csv").write_bytes(prediction_bytes)

    def write(name: str, value: dict) -> None:
        with (output / name).open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")

    write("plan.json", plan)
    for index, name in enumerate(order):
        write(
            f"execution-{index:03d}.json",
            {
                "release": releases[name].model_dump(mode="json"),
                "wall_seconds": None,
                "current_process_cpu_seconds": None,
                "cpu_scope": "not_measured",
                "record_origin": "imported_predictions",
            },
        )
    report["historical_cause"] = "not_identified"
    write("report.json", report)
    write("trust-report.json", trust_report(report))
    render(output, output / "index.html")
    return report


GATES = {
    "never": "always exit 0 after a successful import",
    "policy": "exit 1 if the candidate fails any declared limit on observed values",
    "violation": "exit 1 if any declared limit is shown violated by its simultaneous CI",
    "unproven": "exit 1 unless every declared limit is shown met by its simultaneous CI",
}


def gate_failed(candidate: dict, gate: str) -> bool:
    """Whether a CI gate blocks the candidate; repairs never change the outcome."""
    if gate == "never":
        return False
    if gate == "policy":
        return not candidate["passed"]
    evidence = candidate["limit_evidence"]
    if gate == "violation":
        return bool(evidence["not_met"])
    if gate == "unproven":
        return bool(evidence["not_met"] or evidence["inconclusive"])
    raise ValueError(f"unknown gate: {gate}")


EVIDENCE_WORDS = {"met": "shown met", "not_met": "shown violated", "inconclusive": "inconclusive"}


def plan_lines(candidate: dict) -> list[str]:
    """Plan-review notes as Markdown list items; none for older reports."""
    review = candidate.get("plan_review") or {}
    notes = review.get("notes", [])
    if not notes:
        return []
    weak = [str(item["name"]) for item in review["groups_below_threshold_without_minimum"]]
    names = f" Groups: {', '.join(weak[:5])}{', ...' if len(weak) > 5 else ''}." if weak else ""
    return [f"- **Plan review:** {' '.join(notes)}{names}"]


def markdown_summary(report: dict, gate: str, limit: int = 20) -> str:
    """A short Markdown result for a pull request comment or CI job summary."""
    candidate = report.get("candidate", report.get("regressed"))
    outcomes = candidate["paired_outcomes"]
    evidence = candidate["limit_evidence"]
    failed = gate_failed(candidate, gate)
    low, high = outcomes["accuracy_change_interval"]
    status = "blocked" if failed else ("passed" if candidate["passed"] else "not blocked")
    lines = [
        f"## Prediction Diff: {status}",
        "",
        f"- **Cases:** {outcomes['case_count']:,}",
        f"- **Accuracy change:** {outcomes['accuracy_change'] * 100:+.2f} points "
        f"(95% interval {low * 100:+.2f} to {high * 100:+.2f})",
        f"- **Changed answers:** {outcomes['negative_flips']} newly wrong, "
        f"{outcomes['positive_flips']} fixed",
        f"- **Limits:** {len(evidence['met'])} shown met, {len(evidence['not_met'])} shown "
        f"violated, {len(evidence['inconclusive'])} inconclusive "
        f"(of {evidence['declared_limits']})",
        f"- **Gate:** `--fail-on {gate}` {'failed' if failed else 'passed'}",
        *plan_lines(candidate),
        "",
        "| Limit | Cases | Accuracy | Result |",
        "| --- | ---: | --- | --- |",
    ]
    order = {"not_met": 0, "inconclusive": 1, "met": 2}
    ranked = sorted(candidate["slices"], key=lambda s: (order.get(s["evidence"], 3), s["name"]))
    for item in ranked[:limit]:
        name = str(item["name"]).replace("|", "/")
        result = EVIDENCE_WORDS.get(item["evidence"], item["evidence"])
        extra = decide_text(item)
        if extra:
            result = f"{result}; {extra}"
        lines.append(
            f"| {name} | {item['count']:,} | {item['baseline_accuracy']:.1%} to "
            f"{item['candidate_accuracy']:.1%} | {result} |"
        )
    if len(ranked) > limit:
        lines += ["", f"{len(ranked) - limit} more limits are listed in the HTML report."]
    if "reference" in report:
        lines += ["", "A seed-rerun reference was supplied; see the full report."]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path, help="JSON cases, slices and declared_changes")
    parser.add_argument("predictions", type=Path, help="Long-form prediction CSV")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument(
        "--fail-on",
        choices=list(GATES),
        default="never",
        help="CI gate for the exit status: "
        + "; ".join(f"{name}: {meaning}" for name, meaning in GATES.items()),
    )
    parser.add_argument(
        "--markdown", type=Path, help="Also write a short Markdown summary to this file"
    )
    args = parser.parse_args()
    try:
        report = import_predictions(args.policy, args.predictions, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    candidate = report.get("candidate", report.get("regressed"))
    print(
        json.dumps(
            {
                "report": str(args.output / "index.html"),
                "paired_outcomes": candidate["paired_outcomes"],
                "limit_evidence": candidate["limit_evidence"],
                **({"reference": report["reference"]} if "reference" in report else {}),
                "assessment": report["assessment"],
                "gate": {"fail_on": args.fail_on, "failed": gate_failed(candidate, args.fail_on)},
            },
            indent=2,
        )
    )
    if args.markdown:
        args.markdown.write_text(markdown_summary(report, args.fail_on), encoding="utf-8")
    # Successful import is distinct from whether any repair satisfies the policy; only
    # an explicitly requested gate turns the candidate's result into the exit status.
    return 1 if gate_failed(candidate, args.fail_on) else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Assess an initial release comparison or supplied repair predictions."""

from prediction_diff.flip_metrics import reference_comparison
from prediction_diff.release_compare import Comparison, Release, compare_releases
from prediction_diff.repair_compare import RepairComparison, compare_repairs

POLICY_FIELDS = {"cases", "slices", "declared_changes"}
OPTIONAL_POLICY_FIELDS = {"reference_release"}


def assess_predictions(candidate: Comparison, repairs: dict[str, Comparison]) -> dict:
    """Keep missing repair evidence distinct from evaluated, unsuccessful repairs."""
    if repairs:
        return compare_repairs(RepairComparison(regressed=candidate, repairs=repairs))
    return {
        "schema_version": "initial-release-comparison/0.1",
        "candidate": compare_releases(candidate),
        "repairs": {},
        "assessment": {
            "status": "not_evaluated",
            "reason": "No repair predictions were supplied. Repairs have not been evaluated.",
            "successful_repairs": [],
            "evaluated_repairs": [],
        },
        "evidence_scope": "supplied predictions and declared policy only",
    }


def check_policy_fields(policy: object, release_ids: set[str]) -> str | None:
    """Validate policy keys and return the optional run-to-run reference release ID."""
    if not isinstance(policy, dict) or not (
        POLICY_FIELDS <= set(policy) <= POLICY_FIELDS | OPTIONAL_POLICY_FIELDS
    ):
        found = ", ".join(sorted(map(str, policy))) if isinstance(policy, dict) else "not an object"
        raise ValueError(
            "policy requires exactly cases, slices and declared_changes, "
            f"and optionally reference_release; found {found or 'no fields'}"
        )
    if not isinstance(policy["declared_changes"], dict):
        raise ValueError("declared_changes must be an object")
    reference = policy.get("reference_release")
    if "reference_release" in policy and (
        not isinstance(reference, str)
        or reference in ("baseline", "candidate")
        or reference not in release_ids
    ):
        raise ValueError(
            "reference_release must name a supplied non-baseline, non-candidate release"
        )
    return reference


def assess_reference(
    cases: list[dict], baseline: Release, candidate: Release, reference: Release
) -> dict:
    """Run-to-run reference flips for the candidate, from validated release records."""
    expected = {case["case_id"]: case["expected"] for case in cases}

    def labels(release: Release) -> dict[str, str]:
        return {item.case_id: item.observed for item in release.predictions}

    return {
        "release_id": reference.release_id,
        **reference_comparison(expected, labels(baseline), labels(candidate), labels(reference)),
    }

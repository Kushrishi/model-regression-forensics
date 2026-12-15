"""Collect the skin-lesion study's aggregate results into one committed JSON file.

    python examples/skin_lesion_summary.py OUT examples/skin_lesion_update/result.json

OUT is the folder written by examples/skin_lesion_update.py after the commands
listed in docs/medical-device-update.md have been run in it (``report``,
``slices.json``, ``referral/report``, ``discover.json``). Only counts, rates and
intervals are kept; no image ID or per-lesion output is written, because
HAM10000 is CC BY-NC 4.0.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

KEEP = (
    "count",
    "baseline_accuracy",
    "candidate_accuracy",
    "accuracy_change_interval",
    "largest_drop_not_excluded",
    "maximum_accuracy_drop",
    "evidence",
    "cases_to_decide",
)


def limits(report: dict) -> list[dict]:
    rows = []
    for item in report["candidate"]["slices"]:
        row = {"name": item["name"], **{key: item[key] for key in KEEP}}
        row["newly_wrong"] = len(item["regressed_case_ids"])
        row["newly_right"] = len(item["improved_case_ids"])
        rows.append(row)
    return rows


def melanoma_grid(out: Path) -> dict:
    """What version 2 did to each test melanoma, in image-ID order, without the IDs."""
    policy = json.loads((out / "policy.json").read_text())
    expected = {case["case_id"]: case["expected"] for case in policy["cases"]}
    predicted: dict[str, dict[str, str]] = {}
    with (out / "predictions.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            predicted.setdefault(row["case_id"], {})[row["release_id"]] = row["observed"]
    codes, changed = [], []
    for case_id in sorted(c for c, label in expected.items() if label == "mel"):
        before, after = predicted[case_id]["baseline"], predicted[case_id]["candidate"]
        right = (before == "mel", after == "mel")
        code = {(True, True): "r", (False, False): "w", (False, True): "f", (True, False): "b"}
        codes.append(code[right] if before == after or right != (False, False) else "x")
        if before != after:
            changed.append({"index": len(codes) - 1, "before": before, "after": after})
    return {
        "order": "image ID ascending",
        "codes": "".join(codes),
        "changed": changed,
        "key": {
            "r": "right in both",
            "w": "wrong in both, same answer",
            "x": "wrong in both, answer changed",
            "f": "became right",
            "b": "became wrong",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    out = args.out
    provenance = json.loads((out / "provenance.json").read_text())
    report = json.loads((out / "report" / "report.json").read_text())
    referral = json.loads((out / "referral" / "report" / "report.json").read_text())
    slices = json.loads((out / "slices.json").read_text())
    discover = json.loads((out / "discover.json").read_text())
    paired = report["candidate"]["paired_outcomes"]
    evidence = report["candidate"]["limit_evidence"]
    result = {
        "protocol": "examples/skin_lesion_update/PROTOCOL.md",
        "provenance": provenance,
        "primary": {
            "test_lesions": paired["case_count"],
            "newly_wrong": paired["negative_flips"],
            "newly_right": paired["positive_flips"],
            "accuracy_change": paired["accuracy_change"],
            "accuracy_change_interval_95": paired["accuracy_change_interval"],
            "mcnemar_exact_p": paired["mcnemar_exact_p"],
            "limits_declared": evidence["declared_limits"],
            "limits_met": evidence["met"],
            "limits_violated": evidence["not_met"],
            "limits_inconclusive": evidence["inconclusive"],
            "passes_plan": not evidence["not_met"] and not evidence["inconclusive"],
            "limits": limits(report),
        },
        "rerun": {
            "newly_wrong": report["reference"]["reference_negative_flips"],
            "answers_changed": report["reference"]["reference_disagreement_rate"],
            "update_answers_changed": report["reference"]["candidate_disagreement_rate"],
        },
        "referral": {
            "malignant_test_lesions": referral["candidate"]["paired_outcomes"]["case_count"],
            "newly_missed": referral["candidate"]["paired_outcomes"]["negative_flips"],
            "newly_caught": referral["candidate"]["paired_outcomes"]["positive_flips"],
            "limit": limits(referral)[0],
        },
        "melanoma_grid": melanoma_grid(out),
        "group_search": {
            "metadata_groups": slices["groups_enumerated"],
            "metadata_groups_testable": slices["groups_testable"],
            "metadata_groups_shown_worse": len(slices["regressed_slices"]),
            "similarity_groups": discover["groups_enumerated"],
            "similarity_groups_testable": discover["groups_testable"],
            "similarity_groups_shown_worse": len(discover["regressed_groups"]),
        },
    }
    args.result.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()

"""Collect the external melanoma check's aggregate results into one committed file.

    python examples/skin_lesion_external_summary.py OUT examples/skin_lesion_external/result.json \\
        [--unscreened OUT2]

OUT is the folder written by ``examples/skin_lesion_external.py test`` after
``prediction-diff import OUT/policy.json OUT/predictions.csv OUT/report``. OUT2,
if given, is the same run with an empty HAM10000 folder, so no duplicate screen
(an extra check that the protocol did not plan). Only counts, rates and intervals
are kept; ISIC images are CC BY-NC, so no image or lesion ID is written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from prediction_diff.flip_metrics import clopper_pearson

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


def summary(out: Path) -> dict:
    external = json.loads((out / "external.json").read_text())
    report = json.loads((out / "report" / "report.json").read_text())
    candidate = report["candidate"]
    limits = []
    for item in candidate["slices"]:
        row = {key: item[key] for key in KEEP}
        row["name"] = item["name"]
        row["newly_wrong"] = len(item["regressed_case_ids"])
        row["newly_right"] = len(item["improved_case_ids"])
        limits.append(row)
    evidence = candidate["limit_evidence"]
    melanoma = external["groups"]["melanoma, both"]
    found = {
        name: round(melanoma[f"{name}_rate"] * melanoma["count"])
        for name in ("baseline", "candidate")
    }
    return {
        "passed": not evidence["not_met"] and not evidence["inconclusive"],
        "limit_evidence": {
            key: evidence[key]
            for key in ("declared_limits", "familywise_confidence", "per_limit_confidence")
        },
        "limits": limits,
        "limits_met": evidence["met"],
        "screen": external["screen"],
        "groups": external["groups"],
        "melanoma_answers_changed": external["melanoma_answers_changed"],
        "melanoma_calls_by_version": external["melanoma_calls_by_version"],
        "melanoma_found_interval_95": {
            name: [round(v, 4) for v in clopper_pearson(count, melanoma["count"])]
            for name, count in found.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--unscreened", type=Path)
    args = parser.parse_args()
    result = {
        "protocol": "examples/skin_lesion_external/PROTOCOL.md",
        "planned": summary(args.out),
    }
    if args.unscreened:
        extra = summary(args.unscreened)
        result["unscreened_extra_check"] = {
            "note": "Not in the protocol: the same run without the HAM10000 duplicate screen.",
            "passed": extra["passed"],
            "limits": extra["limits"],
            "melanoma": extra["groups"]["melanoma, both"],
            "benign": extra["groups"]["benign, both"],
        }
    args.result.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()

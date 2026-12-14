"""Does the slice finder report groups that did not get worse, and does it find ones that did?

Semi-synthetic benchmark on the 1,969 Banking77 test messages in
examples/deployment_comparison. The expected labels, the baseline predictions and the
message texts are real; the candidate is simulated so the truth is known.

Null runs: a candidate that disagrees with the baseline on about 4% of cases, as a
seed rerun typically does, with the two releases' roles swapped at random per case.
Every group then has the same expected accuracy under both releases, so any group a
method reports is a false report.

Planted runs: the same, plus a real regression: in one planted group, each case the
baseline got right is made wrong with probability ``rate``. A reported group that
shares no case with the planted group is a false report; the planted group counts as
found when some reported group has at least half its cases from it.

Methods compared, all over the same enumerated groups (one or two metadata values,
at least 20 cases):

* ``tarone``: this tool (exact one-sided McNemar, Tarone familywise correction).
* ``bonferroni``: the same test, Bonferroni over every enumerated group.
* ``uncorrected``: the same test at p < 0.05 per group, no correction.
* ``drop_5pt``: report any group whose observed accuracy fell by 5 points or more,
  the point-estimate rule common in slice-finding dashboards.

    python examples/slice_benchmark.py --runs 400 --out docs/assets/slice-benchmark.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

from model_forensics.slice_finder import (
    _upper_tail,
    enumerate_slices,
    tarone_threshold,
)

HERE = Path(__file__).resolve().parent / "deployment_comparison"


def load() -> tuple[dict, dict, dict]:
    policy = json.loads((HERE / "policy.json").read_text())
    expected = {case["case_id"]: case["expected"] for case in policy["cases"]}
    with (HERE / "predictions.csv").open(newline="") as stream:
        baseline = {
            row["case_id"]: row["observed"]
            for row in csv.DictReader(stream)
            if row["release_id"] == "baseline"
        }
    texts = json.loads((HERE / "case_inputs.json").read_text())
    return expected, baseline, {key: texts[key]["text"] for key in expected}


def metadata_for(texts: dict[str, str], expected: dict[str, str]) -> dict[str, dict[str, str]]:
    """Columns a team would plausibly log, derived from the message text and label."""
    rows = {}
    for key, text in texts.items():
        words = text.split()
        rows[key] = {
            "words": str(len(words)),
            "has_digit": "yes" if re.search(r"\d", text) else "no",
            "question": "yes" if text.rstrip().endswith("?") else "no",
            "first_word": words[0].lower().strip(",.?!") if words else "",
            "intent": expected[key],
        }
    return rows


def simulate(
    expected: dict[str, str],
    baseline: dict[str, str],
    labels: list[str],
    planted: frozenset[str],
    rate: float,
    rng: random.Random,
    churn: float = 0.04,
) -> tuple[set[str], set[str]]:
    """Return (negative flips, positive flips) of a simulated candidate."""
    first, second = {}, {}
    for key, truth in expected.items():
        other = baseline[key]
        if rng.random() < churn:
            choices = [label for label in labels if label != other]
            other = truth if rng.random() < 0.5 and other != truth else rng.choice(choices)
        if rng.random() < 0.5:
            first[key], second[key] = baseline[key], other
        else:
            first[key], second[key] = other, baseline[key]
    for key in planted:
        if first[key] == expected[key] and rng.random() < rate:
            wrong = [label for label in labels if label != expected[key]]
            second[key] = rng.choice(wrong)
    negative = {k for k, y in expected.items() if first[k] == y and second[k] != y}
    positive = {k for k, y in expected.items() if first[k] != y and second[k] == y}
    return negative, positive


def reports(slices, negative, positive, alpha=0.05) -> dict[str, list[frozenset[str]]]:
    counted = [(m, len(m & negative), len(m & positive)) for _, m in slices]
    tarone, _ = tarone_threshold([n + p for _, n, p in counted], alpha)
    bonferroni = alpha / len(slices)
    out: dict[str, list[frozenset[str]]] = {
        "tarone": [],
        "bonferroni": [],
        "uncorrected": [],
        "drop_5pt": [],
    }
    for members, n, p in counted:
        if (p - n) / len(members) <= -0.05:
            out["drop_5pt"].append(members)
        if n + p == 0:
            continue
        value = _upper_tail(n, n + p)
        for name, threshold in (
            ("tarone", tarone),
            ("bonferroni", bonferroni),
            ("uncorrected", alpha),
        ):
            if value <= threshold:
                out[name].append(members)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    expected, baseline, texts = load()
    metadata = metadata_for(texts, expected)
    slices = enumerate_slices(metadata, min_support=20)
    labels = sorted(set(expected.values()))
    by_intent = {}
    for key, label in expected.items():
        by_intent.setdefault(label, set()).add(key)
    largest_intent = max(sorted(by_intent), key=lambda label: len(by_intent[label]))
    short = sorted(expected, key=lambda key: len(texts[key].split()))
    scenarios = {
        "null": frozenset(),
        "one intent": frozenset(by_intent[largest_intent]),
        "messages with a digit": frozenset(
            k for k, row in metadata.items() if row["has_digit"] == "yes"
        ),
        "shortest 10% (not a metadata value)": frozenset(short[: len(short) // 10]),
    }
    rates = (0.2, 0.4)
    rng = random.Random(args.seed)
    results = {
        "cases": len(expected),
        "groups_enumerated": len(slices),
        "runs": args.runs,
        "seed": args.seed,
        "scenarios": [],
    }
    for name, planted in scenarios.items():
        for rate in (0.0,) if not planted else rates:
            tally = {
                method: {"any_false": 0, "false_total": 0, "detected": 0}
                for method in ("tarone", "bonferroni", "uncorrected", "drop_5pt")
            }
            for _ in range(args.runs):
                negative, positive = simulate(expected, baseline, labels, planted, rate, rng)
                for method, found in reports(slices, negative, positive).items():
                    # Any group that shares a case with the planted group truly lost
                    # accuracy, so only groups disjoint from it are false reports. The
                    # planted group counts as found when a report is mostly made of it.
                    false = sum(not (m & planted) for m in found)
                    located = any(len(m & planted) * 2 > len(m) for m in found)
                    tally[method]["any_false"] += false > 0
                    tally[method]["false_total"] += false
                    tally[method]["detected"] += located
            results["scenarios"].append(
                {
                    "planted": name,
                    "planted_cases": len(planted),
                    "rate": rate,
                    "methods": {
                        method: {
                            "runs_with_a_false_report": t["any_false"] / args.runs,
                            "false_reports_per_run": t["false_total"] / args.runs,
                            "detection_rate": t["detected"] / args.runs if planted else None,
                        }
                        for method, t in tally.items()
                    },
                }
            )
            print(json.dumps(results["scenarios"][-1]))
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

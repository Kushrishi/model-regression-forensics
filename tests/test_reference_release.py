"""Run-to-run reference releases: flips that arise without the intended change."""

import csv
import json
import shutil
from pathlib import Path

import pytest

from prediction_diff.flip_metrics import paired_difference_interval, reference_comparison
from prediction_diff.import_predictions import import_predictions
from prediction_diff.investigation_report import render, reopen

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "seed_reference"


def test_reference_comparison_hand_checked():
    expected = {f"c{i}": "y" for i in range(10)}
    baseline = dict(expected, c9="n")
    # Candidate breaks c0-c3; the reference breaks c3 and c4; c9 was already wrong.
    candidate = dict(baseline, c0="n", c1="n", c2="n", c3="n")
    reference = dict(baseline, c3="n", c4="x", c9="x")
    result = reference_comparison(expected, baseline, candidate, reference)
    assert result["reference_negative_flips"] == 2
    assert result["negative_flips_in_both"] == 1
    assert result["negative_flip_excess"] == pytest.approx((4 - 2) / 10)
    # Paired by case: c0-c2 flip only in the candidate, c4 only in the reference.
    assert result["negative_flip_excess_interval"] == list(paired_difference_interval(1, 3, 10))
    assert result["assessment"] == "not_distinguishable"
    assert result["candidate_disagreement_rate"] == pytest.approx(0.4)
    # c3, c4 and c9 differ from the baseline in the reference.
    assert result["reference_disagreement_rate"] == pytest.approx(0.3)


def test_reference_comparison_detects_excess_on_many_cases():
    expected = {f"c{i:04d}": "y" for i in range(2000)}
    candidate = dict(expected, **{f"c{i:04d}": "n" for i in range(100)})
    reference = dict(expected, **{f"c{i:04d}": "n" for i in range(1990, 2000)})
    result = reference_comparison(expected, dict(expected), candidate, reference)
    assert result["assessment"] == "above_reference"
    swapped = reference_comparison(expected, dict(expected), reference, candidate)
    assert swapped["assessment"] == "below_reference"


def test_reference_comparison_rejects_mismatched_cases():
    with pytest.raises(ValueError):
        reference_comparison({"a": "x"}, {"a": "x"}, {"a": "x"}, {"b": "x"})


def test_seed_reference_example_flags_flips_that_aggregate_tests_miss(tmp_path):
    output = tmp_path / "investigation"
    report = import_predictions(EXAMPLE / "policy.json", EXAMPLE / "predictions.csv", output)
    candidate = report["candidate"]
    # Every observed limit passes and the all-case McNemar test finds no difference.
    assert candidate["passed"] is True
    assert candidate["paired_outcomes"]["negative_flips"] == 17
    assert candidate["paired_outcomes"]["positive_flips"] == 9
    assert candidate["paired_outcomes"]["mcnemar_exact_p"] > 0.05
    # The seed-1 retrain flips 7 cases, so 17 is beyond training randomness of that size.
    reference = report["reference"]
    assert reference["release_id"] == "baseline_seed_1"
    assert reference["reference_negative_flips"] == 7
    assert reference["negative_flips_in_both"] == 4
    assert reference["assessment"] == "above_reference"
    low, high = reference["negative_flip_excess_interval"]
    assert 0 < low < 10 / 899 < high
    assert report["repairs"] == {}
    assert report["assessment"]["status"] == "not_evaluated"
    plan, reopened, records = reopen(output)
    assert plan["execution_order"] == ["baseline", "candidate", "baseline_seed_1"]
    assert reopened["reference"] == reference
    page = (output / "index.html").read_text()
    assert "Run-to-run reference &quot;baseline_seed_1&quot;: 7/899 negative flips" in page
    assert "Candidate minus reference negative flip rate: +1.11 pp" in page


def _small_inputs(tmp_path, reference="rerun", extra=()):
    policy = {
        "cases": [{"case_id": "a", "expected": "yes"}, {"case_id": "b", "expected": "no"}],
        "slices": [{"name": "all", "case_ids": ["a", "b"], "maximum_accuracy_drop": 0.0}],
        "declared_changes": {},
        "reference_release": reference,
    }
    (tmp_path / "policy.json").write_text(json.dumps(policy))
    rows = [
        ("baseline", "a", "yes"),
        ("baseline", "b", "no"),
        ("candidate", "a", "no"),
        ("candidate", "b", "no"),
        ("rerun", "a", "yes"),
        ("rerun", "b", "yes"),
        *extra,
    ]
    with (tmp_path / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["release_id", "case_id", "observed"])
        writer.writerows(rows)
    return tmp_path / "policy.json", tmp_path / "predictions.csv"


def test_reference_is_not_treated_as_a_repair(tmp_path):
    repair = (("restore", "a", "yes"), ("restore", "b", "no"))
    policy, predictions = _small_inputs(tmp_path, extra=repair)
    report = import_predictions(policy, predictions, tmp_path / "out")
    assert set(report["repairs"]) == {"restore"}
    # The rerun gets case b wrong, which the baseline got right.
    assert report["reference"]["reference_negative_flips"] == 1
    plan, reopened, _ = reopen(tmp_path / "out")
    assert plan["execution_order"] == ["baseline", "candidate", "rerun", "restore"]
    assert reopened["reference"] == report["reference"]
    assert reopened["assessment"] == report["assessment"]


@pytest.mark.parametrize("reference", ["baseline", "candidate", "missing", 3])
def test_invalid_reference_release_is_rejected_before_output(tmp_path, reference):
    policy, predictions = _small_inputs(tmp_path, reference=reference)
    with pytest.raises(ValueError, match="reference_release"):
        import_predictions(policy, predictions, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_reference_plan_must_match_retained_policy(tmp_path):
    policy, predictions = _small_inputs(tmp_path)
    output = tmp_path / "out"
    import_predictions(policy, predictions, output)
    copy = tmp_path / "copy"
    shutil.copytree(output, copy)
    plan = json.loads((copy / "plan.json").read_text())
    plan["reference_release"] = "candidate"
    (copy / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        reopen(copy)
    plan.pop("reference_release")
    (copy / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        render(copy, copy / "again.html")

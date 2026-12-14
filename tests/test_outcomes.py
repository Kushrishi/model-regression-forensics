import csv
import io
import json
import subprocess
import sys

import pytest

from model_forensics.outcomes import main, outcome, parse_outcomes_csv, to_inputs
from model_forensics.prediction_sources import parse_prediction_csv


def test_words_and_numbers_map_to_pass_or_fail():
    assert [outcome(v, None) for v in ("PASS", "1", "true", "Hit", "correct")] == ["pass"] * 5
    assert [outcome(v, None) for v in ("fail", "0", "False", "miss", "incorrect")] == ["fail"] * 5
    assert outcome("4", 4) == "pass" and outcome("3.99", 4) == "fail"
    with pytest.raises(ValueError, match="pass-at"):
        outcome("maybe", None)
    with pytest.raises(ValueError, match="not a number"):
        outcome("pass", 0.5)
    with pytest.raises(ValueError, match="finite"):
        outcome("nan", 0.5)


def test_parse_rejects_bad_tables():
    with pytest.raises(ValueError, match="requires case_id"):
        parse_outcomes_csv(b"case_id,baseline\nq1,pass\n")
    with pytest.raises(ValueError, match="twice"):
        parse_outcomes_csv(b"case_id,baseline,candidate\nq1,pass,pass\nq1,pass,fail\n")
    with pytest.raises(ValueError, match="line 2, column candidate"):
        parse_outcomes_csv(b"case_id,baseline,candidate\nq1,pass,unsure\n")
    with pytest.raises(ValueError, match="incomplete"):
        parse_outcomes_csv(b"case_id,baseline,candidate\nq1,pass\n")


def test_inputs_round_trip_through_the_prediction_parser():
    outcomes = parse_outcomes_csv(
        b"case_id,baseline,candidate,rerun\nq2,1,0,1\nq1,0,1,0\nq3,1,1,1\n"
    )
    policy, predictions = to_inputs(outcomes, max_drop=0.05, reference="rerun")
    assert [c["case_id"] for c in policy["cases"]] == ["q1", "q2", "q3"]
    assert {c["expected"] for c in policy["cases"]} == {"pass"}
    assert policy["slices"][0]["maximum_accuracy_drop"] == 0.05
    assert policy["reference_release"] == "rerun"
    releases = parse_prediction_csv(predictions.encode())
    observed = {p.case_id: p.observed for p in releases["candidate"].predictions}
    assert observed == {"q1": "pass", "q2": "fail", "q3": "pass"}
    with pytest.raises(ValueError, match="reference"):
        to_inputs(outcomes, reference="baseline")
    with pytest.raises(ValueError, match="max-drop"):
        to_inputs(outcomes, max_drop=1.5)


def test_numeric_grades_with_pass_at(tmp_path):
    source = tmp_path / "grades.csv"
    source.write_text("case_id,baseline,candidate\na,5,3\nb,4,4\nc,2,5\n")
    assert main([str(source), str(tmp_path / "out"), "--pass-at", "4"]) == 0
    rows = list(csv.DictReader(io.StringIO((tmp_path / "out" / "predictions.csv").read_text())))
    observed = {(r["release_id"], r["case_id"]): r["observed"] for r in rows}
    assert observed[("candidate", "a")] == "fail" and observed[("candidate", "c")] == "pass"
    assert main([str(source), str(tmp_path / "out")]) == 2  # folder exists, grades need --pass-at


def test_converted_outcomes_run_through_the_group_search(tmp_path):
    """A group that only ever loses passes is found; the rest is not."""
    lines = ["case_id,baseline,candidate"]
    meta = ["case_id,kind"]
    for i in range(200):
        kind = "long" if i < 40 else "short"
        lost = kind == "long" and i % 2 == 0
        swapped = kind == "short" and i % 20 == 0
        lines.append(f"q{i},{'pass' if not swapped else 'fail'},{'fail' if lost else 'pass'}")
        meta.append(f"q{i},{kind}")
    (tmp_path / "outcomes.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "metadata.csv").write_text("\n".join(meta) + "\n")
    assert main([str(tmp_path / "outcomes.csv"), str(tmp_path / "in")]) == 0
    result = tmp_path / "slices.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "model_forensics.slice_finder",
            str(tmp_path / "in" / "policy.json"),
            str(tmp_path / "in" / "predictions.csv"),
            str(tmp_path / "metadata.csv"),
            "--json",
            str(result),
        ],
        check=True,
        capture_output=True,
    )
    found = json.loads(result.read_text())["regressed_slices"]
    assert [g["slice"] for g in found] == ['kind = "long"']
    assert found[0]["negative_flips"] == 20

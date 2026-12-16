"""Replay the real saved conversion predictions without numerical dependencies."""

import json
from pathlib import Path

import pytest

from prediction_diff.import_predictions import import_predictions
from prediction_diff.investigation_report import render, reopen


def test_saved_deployment_case_counts_and_policy(tmp_path):
    fixture = Path(__file__).resolve().parents[1] / "examples" / "deployment_comparison"
    output = tmp_path / "investigation"
    report = import_predictions(fixture / "policy.json", fixture / "predictions.csv", output)
    plan, reopened, records = reopen(output)
    assert len(plan["cases"]) == 1969
    assert report["candidate"] == reopened["candidate"]
    assert report["candidate"]["passed"] is True
    assert report["assessment"]["status"] == "not_evaluated"
    assert len(records) == 2
    rows = {r["name"]: r for r in report["candidate"]["slices"]}
    assert len(rows) == 78
    assert rows["all"]["count"] == 1969
    assert len(rows["all"]["regressed_case_ids"]) == 3
    assert len(rows["all"]["improved_case_ids"]) == 3
    assert rows["all"]["accuracy_drop"] == 0.0
    before, after = [
        {r["case_id"]: r["observed"] for r in record["release"]["predictions"]}
        for record in records
    ]
    assert sum(before[k] != after[k] for k in before) == 8
    for name in ["unable_to_verify_identity", "verify_my_identity"]:
        assert rows[name]["count"] == 20
        assert rows[name]["accuracy_drop"] == 0.05
        assert rows[name]["passed"] is True
    previews = json.loads((fixture / "case_inputs.json").read_text())
    assert set(previews) == set(before)
    (output / "case_inputs.json").write_bytes((fixture / "case_inputs.json").read_bytes())
    render(output, output / "inspection.html")
    page = (output / "inspection.html").read_text()
    assert "Imported source integrity checked" in page
    assert "Repairs have not been evaluated" in page
    assert "8 changed predictions" in page
    assert "3 new errors" in page
    assert "3 corrections" in page
    assert "2 changes between incorrect labels" in page
    assert "1961 predictions unchanged" in page
    assert "78 of 78 declared groups passed" in page
    assert report["candidate"]["paired_outcomes"] == {
        "case_count": 1969,
        "negative_flips": 3,
        "positive_flips": 3,
        "negative_flip_rate": 3 / 1969,
        "positive_flip_rate": 3 / 1969,
        "mcnemar_exact_p": 1.0,
        "confidence_level": 0.95,
        "negative_flip_rate_interval": [
            pytest.approx(0.000314317, abs=1e-9),
            pytest.approx(0.004446136, abs=1e-9),
        ],
        "positive_flip_rate_interval": [
            pytest.approx(0.000314317, abs=1e-9),
            pytest.approx(0.004446136, abs=1e-9),
        ],
        "accuracy_change": 0.0,
        "accuracy_change_interval": [
            pytest.approx(-0.003116633, abs=1e-9),
            pytest.approx(0.003116633, abs=1e-9),
        ],
        "backward_trust_compatibility": pytest.approx(1731 / 1734),
        "backward_error_compatibility": pytest.approx(232 / 235),
        "negative_flips_by_expected_label": {
            "getting_spare_card": 1,
            "unable_to_verify_identity": 1,
            "verify_my_identity": 1,
        },
        "negative_flip_transitions": [
            {"expected": "getting_spare_card", "candidate": "order_physical_card", "count": 1},
            {
                "expected": "unable_to_verify_identity",
                "candidate": "verify_my_identity",
                "count": 1,
            },
            {
                "expected": "verify_my_identity",
                "candidate": "unable_to_verify_identity",
                "count": 1,
            },
        ],
    }
    evidence = report["candidate"]["limit_evidence"]
    # Only the all-case 1-point limit is shown met; 77 intents cannot
    # exclude a 5-point drop at simultaneous 95% confidence (7 to 37 cases each).
    assert (len(evidence["met"]), len(evidence["not_met"]), len(evidence["inconclusive"])) == (
        1,
        0,
        77,
    )
    assert evidence["met"] == ["all"]
    assert "All-case accuracy change (candidate minus baseline): +0.00 pp, 95% CI -0.31 pp" in page
    assert "1 shown met, 0 shown violated, 77 inconclusive" in page
    assert "99.83% are still right (backward trust compatibility)" in page
    assert "exact 95% CI 0.03% to 0.44%" in page
    assert "Negative flip rate: 3/1969 (0.15%; exact 95% CI 0.03% to 0.44%)" in page
    assert "positive flip rate: 3/1969 (0.15%; exact 95% CI 0.03% to 0.44%)" in page
    assert "Exact McNemar test on the 6 discordant cases: two-sided p = 1.000" in page
    assert "baseline 1734/1969" in page
    assert "candidate 1734/1969" in page
    assert page.index('id="decision-overview"') < page.index('id="case-inspection"')
    assert '<option value="different" selected>' in page
    assert "filterCases();" in page

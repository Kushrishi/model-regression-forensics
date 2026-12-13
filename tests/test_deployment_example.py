"""Replay the real saved conversion predictions without numerical dependencies."""

import json
from pathlib import Path

import pytest

from model_forensics.import_predictions import import_predictions
from model_forensics.investigation_report import render, reopen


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
    assert "78 of 78 declared slices passed" in page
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
    }
    assert "exact 95% CI 0.03% to 0.44%" in page
    assert "Negative flip rate: 3/1969 (0.15%; exact 95% CI 0.03% to 0.44%)" in page
    assert "positive flip rate: 3/1969 (0.15%; exact 95% CI 0.03% to 0.44%)" in page
    assert "Exact McNemar test on the 6 discordant cases: two-sided p = 1.000" in page
    assert "baseline 1734/1969" in page
    assert "candidate 1734/1969" in page
    assert page.index('id="decision-overview"') < page.index('id="case-inspection"')
    assert '<option value="different" selected>' in page
    assert "filterCases();" in page

"""The run's trust-report.json restates report.json numbers in the shared format."""

import json
from pathlib import Path

from model_forensics.import_predictions import import_predictions

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "deployment_comparison"


def test_trust_report_matches_report(tmp_path):
    out = tmp_path / "run"
    import_predictions(EXAMPLE / "policy.json", EXAMPLE / "predictions.csv", out)
    report = json.loads((out / "report.json").read_text())
    trust = json.loads((out / "trust-report.json").read_text())
    candidate = report["candidate"]
    assert trust["format"] == "trust-report/1"
    assert trust["kind"] == "run"
    claims = {c["id"]: c for c in trust["claims"]}
    change = claims["accuracy-change"]
    low, high = candidate["paired_outcomes"]["accuracy_change_interval"]
    assert change["range"]["low"]["value"] == round(low * 100, 4)
    assert change["range"]["high"]["value"] == round(high * 100, 4)
    assert change["status"] == "unclear"
    limits = [c for c in trust["claims"] if c["id"].startswith("limit-")]
    assert len(limits) == len(candidate["slices"])
    statuses = {c["id"][6:]: c["status"] for c in limits}
    assert statuses["all"] == "shown"
    assert sum(s == "unclear" for s in statuses.values()) == len(
        candidate["limit_evidence"]["inconclusive"]
    )
    for claim in trust["claims"]:
        r = claim["range"]
        assert r["low"]["value"] <= claim["value"]["value"] <= r["high"]["value"]
        assert claim["limits"] and claim["evidence"]["data"]

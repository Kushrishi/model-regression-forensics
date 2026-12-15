import json

from prediction_diff.import_predictions import import_predictions, markdown_summary
from prediction_diff.release_compare import plan_review


def row(name, baseline, **extra):
    return {"name": name, "baseline_accuracy": baseline, **extra}


def test_no_floor_and_weak_group_are_both_noted():
    review = plan_review([row("melanoma", 0.3), row("nevus", 0.9)])
    assert review["limits_with_minimum_accuracy"] == 0
    assert [g["name"] for g in review["groups_below_threshold_without_minimum"]] == ["melanoma"]
    assert len(review["notes"]) == 2
    assert review["notes"][0].startswith("No limit sets a minimum accuracy")


def test_floor_on_the_weak_group_clears_the_review():
    review = plan_review([row("melanoma", 0.3, minimum_accuracy=0.4), row("nevus", 0.9)])
    assert review["notes"] == []
    assert review["groups_below_threshold_without_minimum"] == []


def test_strong_groups_without_floor_get_only_the_general_note():
    review = plan_review([row("all", 0.85)])
    assert len(review["notes"]) == 1
    assert review["groups_below_threshold_without_minimum"] == []


def test_report_and_summary_show_the_review(tmp_path):
    cases = [{"case_id": f"c{i}", "expected": "mel"} for i in range(4)]
    policy = {
        "cases": cases,
        "slices": [
            {"name": "melanoma", "case_ids": [c["case_id"] for c in cases]},
        ],
        "declared_changes": {"candidate": "retrained"},
    }
    (tmp_path / "policy.json").write_text(json.dumps(policy))
    rows = ["release_id,case_id,observed"]
    for release, right in (("baseline", 1), ("candidate", 1)):
        rows += [f"{release},c{i},{'mel' if i < right else 'nv'}" for i in range(4)]
    (tmp_path / "predictions.csv").write_text("\n".join(rows) + "\n")
    report = import_predictions(
        tmp_path / "policy.json", tmp_path / "predictions.csv", tmp_path / "out"
    )
    review = report["candidate"]["plan_review"]
    assert review["groups_below_threshold_without_minimum"][0]["name"] == "melanoma"
    page = (tmp_path / "out" / "index.html").read_text()
    assert 'id="plan-review"' in page
    assert "melanoma (25.0%)" in page
    summary = markdown_summary(report, "never")
    assert "**Plan review:**" in summary
    assert "Groups: melanoma." in summary

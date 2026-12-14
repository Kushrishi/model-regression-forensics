import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from model_forensics.slice_finder import (
    _upper_tail,
    enumerate_slices,
    find_regressed_slices,
    markdown_summary,
    parse_metadata_csv,
    tarone_threshold,
)

ROOT = Path(__file__).resolve().parents[1]


def test_upper_tail_is_exact():
    assert _upper_tail(0, 5) == 1.0
    assert _upper_tail(5, 5) == 1 / 32
    assert _upper_tail(4, 5) == 6 / 32


def test_tarone_ignores_groups_that_cannot_reach_significance():
    # 100 groups with one changed case each can never reach p <= 0.05 / k for k >= 1
    # except at k < 0.1, so only the 3 well-populated groups count.
    threshold, k = tarone_threshold([1] * 100 + [12, 12, 12], 0.05)
    assert k == 3
    assert threshold == pytest.approx(0.05 / 3)


def test_tarone_never_stricter_than_bonferroni():
    rng = random.Random(1)
    for _ in range(50):
        counts = [rng.randint(0, 15) for _ in range(rng.randint(1, 60))]
        threshold, k = tarone_threshold(counts, 0.05)
        assert threshold >= 0.05 / max(1, len(counts))
        assert k <= max(1, len(counts))


def test_enumeration_bins_numbers_and_combines_columns():
    metadata = {f"c{i}": {"length": str(i), "source": "web" if i % 2 else "app"} for i in range(80)}
    slices = dict((label, members) for label, members in enumerate_slices(metadata))
    assert "length < 20" in slices and len(slices["length < 20"]) == 20
    assert "length >= 60" in slices
    assert 'source = "web"' in slices
    assert 'length < 20 and source = "web"' not in slices  # only 10 cases, below support
    assert all(len(members) >= 20 for members in slices.values())


def _planted(n=400, planted=60, seed=3):
    rng = random.Random(seed)
    expected, baseline, candidate, metadata = {}, {}, {}, {}
    for i in range(n):
        key = f"case-{i}"
        expected[key] = "a"
        baseline[key] = "a" if rng.random() < 0.9 else "b"
        candidate[key] = baseline[key]
        region = "north" if i < planted else rng.choice(["south", "east", "west"])
        metadata[key] = {"region": region, "length": str(rng.randint(1, 50))}
        if region == "north" and baseline[key] == "a" and rng.random() < 0.5:
            candidate[key] = "b"
    return expected, baseline, candidate, metadata


def test_finds_planted_group_and_reports_interval():
    result = find_regressed_slices(*_planted())
    labels = [item["slice"] for item in result["regressed_slices"]]
    assert labels[0] == 'region = "north"'
    top = result["regressed_slices"][0]
    low, high = top["accuracy_change_interval"]
    assert low < top["accuracy_change"] < high < 0
    assert result["p_value_threshold"] >= result["alpha"] / result["groups_enumerated"]
    assert "region" in markdown_summary(result)


def test_no_change_reports_nothing():
    expected, baseline, _, metadata = _planted()
    result = find_regressed_slices(expected, baseline, dict(baseline), metadata)
    assert result["regressed_slices"] == []
    assert "No group is shown" in markdown_summary(result)


def test_metadata_must_cover_every_case():
    expected, baseline, candidate, metadata = _planted()
    metadata.pop("case-0")
    with pytest.raises(ValueError, match="lacks 1"):
        find_regressed_slices(expected, baseline, candidate, metadata)


def test_metadata_csv_rejects_duplicates():
    with pytest.raises(ValueError, match="duplicate"):
        parse_metadata_csv(b"case_id,x\na,1\na,2\n")
    assert parse_metadata_csv(b"case_id,x\na,1\n") == {"a": {"x": "1"}}


def test_command_line_on_example(tmp_path):
    example = ROOT / "examples" / "slice_finder"
    summary = tmp_path / "summary.md"
    output = tmp_path / "slices.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "model_forensics.slice_finder",
            str(example / "policy.json"),
            str(example / "predictions.csv"),
            str(example / "metadata.csv"),
            "--json",
            str(output),
            "--markdown",
            str(summary),
            "--fail-on-regression",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1, completed.stderr
    result = json.loads(output.read_text())
    assert result["regressed_slices"]
    assert summary.read_text() == completed.stdout


def test_import_writes_markdown_summary_and_gate(tmp_path):
    example = ROOT / "examples" / "slice_finder"
    summary = tmp_path / "summary.md"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "model_forensics.import_predictions",
            str(example / "policy.json"),
            str(example / "predictions.csv"),
            str(tmp_path / "report"),
            "--fail-on",
            "violation",
            "--markdown",
            str(summary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1, completed.stderr
    text = summary.read_text()
    assert text.startswith("## Prediction Diff: blocked")
    assert "| all | 899 |" in text and "shown violated" in text

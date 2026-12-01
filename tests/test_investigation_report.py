import json
from html.parser import HTMLParser

import pytest

from model_forensics.investigation import run_investigation
from model_forensics.investigation_report import render, reopen
from model_forensics.release_compare import Case, Prediction, Slice


def attempt(path):
    cases = (Case(case_id="<script>alert(1)</script>", expected="yes"),)
    good = (Prediction(case_id=cases[0].case_id, observed="yes"),)
    bad = (Prediction(case_id=cases[0].case_id, observed="no"),)
    run_investigation(
        path,
        cases=cases,
        slices=(Slice(name="all", case_ids=(cases[0].case_id,)),),
        baseline=lambda: good,
        candidate=lambda: bad,
        repairs={"restore": lambda: good},
        changes={"text": "<script>bad</script>"},
    )


def test_recomputes_instead_of_trusting_saved_report(tmp_path):
    attempt(tmp_path / "run")
    (tmp_path / "run/report.json").write_text("{}")
    _, report, _ = reopen(tmp_path / "run")
    assert not report["regressed"]["passed"]
    assert report["repairs"]["restore"]["passed"]
    render(tmp_path / "run", tmp_path / "report.html")
    page = (tmp_path / "report.html").read_text()
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page
    assert "<th>Maximum drop</th>" in page
    assert "<td>0.00%</td>" in page
    assert "<th>Minimum accuracy</th>" not in page
    with pytest.raises(FileExistsError):
        render(tmp_path / "run", tmp_path / "report.html")


def test_rejects_identity_swap(tmp_path):
    attempt(tmp_path / "run")
    path = tmp_path / "run/execution-001.json"
    record = json.loads(path.read_text())
    record["release"]["release_id"] = "restore"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="identity"):
        reopen(tmp_path / "run")


def test_previews_are_escaped_and_case_outcomes_are_explicit(tmp_path):
    attempt(tmp_path / "run")
    key = "<script>alert(1)</script>"
    (tmp_path / "run/case_inputs.json").write_text(json.dumps({key: {"text": "<img onerror=bad>"}}))
    render(tmp_path / "run", tmp_path / "report.html")
    page = (tmp_path / "report.html").read_text()
    assert "&lt;img onerror=bad&gt;" in page
    assert "<img onerror=bad>" not in page
    assert 'data-state="regressed"' in page
    assert 'id="case-search"' in page


def test_unknown_preview_case_and_invalid_pixels_rejected(tmp_path):
    from model_forensics.case_previews import previews

    path = tmp_path / "case_inputs.json"
    path.write_text(json.dumps({"unknown": {"text": "x"}}))
    with pytest.raises(ValueError, match="unknown"):
        previews(tmp_path, {"a"})
    for pixels in ([256], [float("nan")], [], [True]):
        path.write_text(json.dumps({"a": {"width": 1, "height": 1, "pixels": pixels}}))
        with pytest.raises(ValueError, match="grayscale"):
            previews(tmp_path, {"a"})


def test_overview_counts_all_cases_once_even_with_overlapping_partial_policy(tmp_path):
    cases = tuple(Case(case_id=str(i), expected="yes") for i in range(3))
    good = tuple(Prediction(case_id=str(i), observed="yes") for i in range(3))
    bad = tuple(Prediction(case_id=str(i), observed="no") for i in range(3))
    run_investigation(
        tmp_path / "run",
        cases=cases,
        slices=(
            Slice(name="slice-a", case_ids=("0",)),
            Slice(name="slice-b", case_ids=("0",)),
        ),
        baseline=lambda: good,
        candidate=lambda: bad,
        repairs={"restore": lambda: good, "ineffective": lambda: bad},
        changes={},
    )
    render(tmp_path / "run", tmp_path / "report.html")
    page = (tmp_path / "report.html").read_text()
    assert "3 changed predictions" in page
    assert "3 new errors" in page
    assert "Policy covers 1 of 3 cases" in page
    assert "0 of 2 declared slices passed" in page
    assert "Failed slices: slice-a, slice-b" in page
    assert "ineffective: Fail; restore: Pass" in page
    assert "Historical cause: not identified" in page


def test_case_inspection_precedes_expandable_interpretation(tmp_path):
    attempt(tmp_path / "run")
    render(tmp_path / "run", tmp_path / "report.html")
    page = (tmp_path / "report.html").read_text()
    details = "<details><summary>Interpretation and evidence</summary>"
    assert page.index('id="decision-overview"') < page.index('id="case-inspection"')
    assert page.index('id="case-inspection"') < page.index(details)
    assert page.index(details) < page.index("Repair success does not identify a unique")
    assert page.index(details) < page.index("Repair assessment")
    assert page.index(details) < page.index("slice results")
    assert "not statistical significance tests" in page


def test_case_values_preserve_exact_strings_without_literal_html_controls(tmp_path):
    class Values(HTMLParser):
        def __init__(self):
            super().__init__()
            self.items = []
            self.current = None

        def handle_starttag(self, tag, attrs):
            if tag == "span" and "exact-value" in dict(attrs).get("class", "").split():
                self.current = []

        def handle_data(self, data):
            if self.current is not None:
                self.current.append(data)

        def handle_endtag(self, tag):
            if tag == "span" and self.current is not None:
                self.items.append(json.loads("".join(self.current)))
                self.current = None

    ids = ("carriage\rreturn", "carriage\nreturn", "nul\0id", 'quote"\\测量-é-🛰')
    expected = ("payment_card", " two  spaces ", "line\rbreak", "<script>alert(1)</script>")
    observed = ("payment card", "two spaces", "line\nbreak", "safe")
    cases = tuple(
        Case(case_id=key, expected=value) for key, value in zip(ids, expected, strict=True)
    )
    good = tuple(
        Prediction(case_id=key, observed=value) for key, value in zip(ids, expected, strict=True)
    )
    bad = tuple(
        Prediction(case_id=key, observed=value) for key, value in zip(ids, observed, strict=True)
    )
    run_investigation(
        tmp_path / "run",
        cases=cases,
        slices=(Slice(name="all", case_ids=ids),),
        baseline=lambda: good,
        candidate=lambda: bad,
        repairs={"restore_exact": lambda: good},
        changes={},
    )
    render(tmp_path / "run", tmp_path / "report.html")
    page = (tmp_path / "report.html").read_text()
    parser = Values()
    parser.feed(page)
    assert parser.items == [
        value
        for key, before, after in zip(ids, expected, observed, strict=True)
        for value in (key, before, before, after, before)
    ]
    assert "\r" not in page and "\0" not in page
    assert "<script>alert(1)</script>" not in page
    assert "<th>restore_exact</th>" in page
    assert "restore_exact: slice results" in page

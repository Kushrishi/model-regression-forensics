# Changelog

Changes to the `prediction-diff` package and command line. Study records, protocols and
results are kept in `experiments/`, `research/` and `docs/` and are not listed here.
No version has been published to PyPI yet; install from the repository (see the README).

## Unreleased

### Changed

- The installed package now holds only the comparison tool. The study code from the
  earlier attribution experiments (`exp007` to `exp009`, training, inference and their
  data files) stays in the repository but is left out of the wheel; a test checks that no
  command imports it.
- The source archive holds only the package source, licence, README, changelog and
  citation file.

## 0.0.1 (not published)

The version recorded in the repository before any release. Main changes by month:

### December 2026

- `--fail-on-regression release`: pass a release only when each limit's own 95% interval
  shows it met, with its rematch against NeMo Evaluator, rift-eval and a threshold gate.
- Plan review: the report says when no limit sets a minimum accuracy.
- `prediction-diff` package and command names; the old `model_forensics` import and
  `mrf-*` commands still work with a notice.
- `discover`: search for groups of similar inputs that got worse, without metadata,
  with Tarone's correction for the search.
- `outcomes`: turn pass or fail results into the comparison inputs.
- `slices`: search logged metadata for groups that got worse; Markdown summary and a
  GitHub Action.
- Browser version that runs the same comparison without installing anything.
- Every run writes `trust-report.json`.
- Comparison with a rerun of the baseline under another random seed.
- Simultaneous confidence intervals for every declared limit, with each limit reported as
  met, violated or inconclusive.
- Exact Clopper-Pearson intervals for flip rates, exact McNemar test, backward trust and
  error compatibility.

### October and November 2026

- Import saved predictions and a policy file into a self-contained HTML report that lists
  every changed prediction.
- Keep the source files with their SHA-256 hashes and rebuild every result from them when
  a report is reopened.
- Report every candidate repair that restores the declared behaviour.
- Reject inputs where the two releases do not cover the same cases, and non-finite values.
- MIT licence for original code.

### August and September 2026

- Research code for the attribution experiments that led to the tool.

# Prediction Diff

Prediction Diff shows which test cases change when you replace one classifier with another. You give it saved predictions from both versions and the accuracy limits each group of cases must meet. It lists every changed prediction and says whether each one fixed an error, introduced an error or moved between two wrong labels. It also checks the limits and reports the negative flip rate with an exact McNemar test. It runs offline and writes a self-contained HTML report. No model is loaded or executed. The Python package is named `model-regression-forensics`.

**Example result.** A Banking77 intent classifier was quantized from float32 to INT8. On 1,969 cases, 8 predictions changed: 3 corrected an error, 3 introduced an error and 2 switched between wrong labels. Overall accuracy was unchanged, with 1,734 of 1,969 correct (88.07%) for both versions. The negative flip rate is the share of cases the old model got right and the new model gets wrong. Here it is 3/1,969 ≈ 0.15%. The exact McNemar test on the 6 discordant cases gives p = 1.0, so there is no evidence that either version is more accurate overall. The candidate met every declared per-class limit, and the report lists the three new errors by case.

[Open the example report](https://kushrishi.com/examples/mrf/report.html) · [Walkthrough](docs/deployment-comparison.md) · [Input format](docs/import-predictions.md) · [Architecture](docs/architecture.md) · [Research report](research/M4_TECHNICAL_REPORT.md)

## Run the example

With Python 3.12 or later, from a checkout:

```bash
python -m pip install .
mrf-import examples/deployment_comparison/policy.json examples/deployment_comparison/predictions.csv deployment-investigation
```

Use a new output directory, then open `deployment-investigation/index.html`. No training, model download or report server is needed. The command also prints the flip counts, flip rates and McNemar p-value as JSON.

![Banking77 report with the policy decision, unchanged overall accuracy and eight changed predictions](docs/assets/release-investigation-real.png)

Banking77 text: PolyAI, Casanueva et al. (2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [dataset source](https://github.com/PolyAI-LDN/task-specific-datasets). Changes include case selection, predictions and report grouping. [Screenshot provenance](docs/deployment-comparison.md#published-report-capture).

## Metrics

All rates count each case once across the full input, not per slice.

- **Negative flip rate (NFR):** cases correct in the baseline and incorrect in the candidate, divided by all cases. This follows Yan et al., "Positive-Congruent Training: Towards Regression-Free Model Updates", CVPR 2021 ([arXiv:2011.09161](https://arxiv.org/abs/2011.09161)) and Xie et al., "Regression Bugs Are In Your Model!", ACL 2021 ([arXiv:2105.03048](https://arxiv.org/abs/2105.03048)).
- **Positive flip rate:** cases incorrect in the baseline and correct in the candidate, divided by all cases.
- **Exact McNemar test:** a two-sided exact binomial test (p = 0.5) on the discordant cases, which are the negative and positive flips. Changes between two wrong labels are not discordant. With no discordant cases, p = 1.0.
- **Slice limits:** a maximum accuracy drop and an optional minimum accuracy for each declared group of cases. These are engineering requirements, not significance tests.

## How it compares

[Evidently](https://docs.evidentlyai.com/metrics/preset_classification) and [Deepchecks](https://deepchecks.readthedocs.io/en/stable/examples/checks/performance/simple_model_comparison.html) report aggregate classification quality against reference data or a simple baseline model. MLflow model validation gates a candidate against a baseline with metric thresholds (`MetricThreshold`). [Zeno](https://arxiv.org/abs/2302.04732) is an interactive tool for slicing and comparing many models. Prediction Diff is narrower. It audits two saved prediction sets case by case, offline. It names every changed decision and its flip type, checks per-slice limits declared in advance, and reports NFR with an exact McNemar test. It needs no model, server or tracking backend. It does not measure drift, calibration, probabilities or non-classification metrics, and it compares exactly two releases plus any supplied repairs.

## What the tool establishes

Prediction Diff checks case and label alignment, declared slice membership, accuracy limits and supplied repairs. It records changed examples and rejects incompatible evaluation records.

A passing repair shows restoration under a specified policy, not proof of the historical cause. A deterministic [ambiguity example](docs/ambiguous-repairs.md) demonstrates two distinct repairs restoring identical predictions. The output reports that ambiguity rather than selecting a cause.

These checks apply to the supplied cases and policy. The McNemar test covers all cases together; slice results are not tested for significance. The tool does not establish who or what caused a historical change. No study has measured whether engineers make better decisions with the report.

## Research study

Two constructed Banking77 benchmarks each contain five candidate label-swap changes. A DistilBERT classifier was trained across three paired trajectories per benchmark. Rankings were finalized before scoring against the known root cause.

| Diagnostic | Benchmark A root rank | Benchmark B root rank |
| --- | ---: | ---: |
| Deterministic random reference | 3 | 3 |
| Target-label overlap | 1 | 1 |
| Lexical Jaccard | 1 | 1 |
| Final-checkpoint Grad-Dot | 1 | 5 |
| Seven-checkpoint TracIn | 1 | 5 |

The model-based diagnostics added no top-1 benefit over simple baselines in this design. Known target labels and disjoint candidate label pairs give the overlap baseline a semantic shortcut. The repeated training trajectories are not additional independent benchmarks. The study is complete. Its findings apply to localization in these two constructed settings.

## Documentation

- [Replay the saved research results](research/REPRODUCE_M4.md)
- [Research result record](research/M4_RESULT.json)
- [Experiment history](research/EXPERIMENT_HISTORY.md)
- [Prediction and repair walkthroughs](docs/banking-investigation.md)

For development with Python 3.12 or later and `uv`:

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Research-only checks need the optional dependencies listed in their reproduction instructions. Replaying saved results does not retrain the models.

## Licensing

Original project software and associated documentation are available under the [MIT License](LICENSE). Third-party datasets, model weights, software and other materials retain their own licences and attribution requirements; the MIT licence does not relicense them.

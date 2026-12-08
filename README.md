# Prediction Diff

I built Prediction Diff to see which cases change when a classifier is replaced. Give it saved predictions from two releases and the performance requirements for each group of cases. The local HTML report shows changed decisions, checks those requirements and lets you inspect proposed repairs when you supply their predictions.

[Open the working report](https://kushrishi.com/examples/mrf/report.html) · [Walkthrough](docs/deployment-comparison.md) · [Input format](docs/import-predictions.md) · [Architecture](docs/architecture.md) · [Research report](research/M4_TECHNICAL_REPORT.md)

## Run the example

From a checkout with Python 3.12 or later, install the existing `model-regression-forensics` package and run its `mrf-import` command:

```bash
python -m pip install .
mrf-import examples/deployment_comparison/policy.json examples/deployment_comparison/predictions.csv deployment-investigation
```

Use a new output directory, then open `deployment-investigation/index.html`. No training, model download or report server is needed. Installation requires access to package dependencies.

![Banking77 report with the policy decision, unchanged overall accuracy and eight changed predictions](docs/assets/release-investigation-real.png)

The two releases each classified 1,734 of 1,969 cases correctly (88.07%). Eight decisions changed. Three corrected an error, three introduced an error and two switched between incorrect labels. The candidate met every declared threshold. This example supplies no repair predictions.

Banking77 text: PolyAI, Casanueva et al. (2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [dataset source](https://github.com/PolyAI-LDN/task-specific-datasets). Changes include case selection, predictions and report grouping. [Screenshot provenance](docs/deployment-comparison.md#published-report-capture).

## What the tool establishes

Prediction Diff checks case and label alignment, declared slice membership, accuracy thresholds and supplied repairs. It records changed examples and rejects incompatible evaluation records.

A passing repair shows restoration under a specified policy, not proof of the historical cause. A deterministic [ambiguity example](docs/ambiguous-repairs.md) demonstrates two distinct repairs restoring identical predictions. The output reports that ambiguity rather than selecting a cause.

These checks apply to the supplied cases and policy. They do not test statistical significance or establish who or what caused a historical change. No study has measured whether engineers make better decisions with the report.

## Completed study

Two constructed Banking77 benchmarks each contain five candidate label-swap changes. A DistilBERT classifier was trained across three paired trajectories per benchmark; rankings were finalized before truth scoring.

| Diagnostic | Benchmark A root rank | Benchmark B root rank |
| --- | ---: | ---: |
| Deterministic random reference | 3 | 3 |
| Target-label overlap | 1 | 1 |
| Lexical Jaccard | 1 | 1 |
| Final-checkpoint Grad-Dot | 1 | 5 |
| Seven-checkpoint TracIn | 1 | 5 |

The model-based diagnostics added no top-1 benefit over simple baselines in this design. Known target labels and disjoint candidate label pairs give the overlap baseline a semantic shortcut. The repeated training trajectories are not additional independent benchmarks.

The study is complete. Its findings apply to localization in these two constructed settings. The comparison tool is in maintenance. The [research roadmap](research/ROADMAP.md#maintenance-decision) records the status of further work.

## Documentation

- [Replay the saved research results](research/REPRODUCE_M4.md)
- [Accepted result record](research/M4_RESULT.json)
- [Experiment history](research/EXPERIMENT_HISTORY.md)
- [Prediction and repair walkthroughs](docs/banking-investigation.md)

For development with Python 3.12 or later and `uv`:

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Research-only checks require the optional dependencies documented in their reproduction instructions. Saved-result replay does not retrain the models.

## Licensing

Original project software and associated documentation are available under the [MIT License](LICENSE). Third-party datasets, model weights, software and other materials retain their own licences and attribution requirements; the MIT licence does not relicense them.

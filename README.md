# Prediction Diff

Prediction Diff shows which test cases change when you replace one classifier with another. You give it saved predictions from both versions and the accuracy limits each group of cases must meet. It lists every changed prediction and says whether each one fixed an error, introduced an error or moved between two wrong labels. It checks each limit twice: against the observed accuracy, and against a simultaneous confidence interval that says whether the test cases are enough to show the limit was met, show it was violated, or cannot tell. It reports the negative flip rate with an exact interval, an exact McNemar test and backward compatibility scores, and it can fail a CI job. It runs offline and writes a self-contained HTML report. No model is loaded or executed. The Python package is named `model-regression-forensics`.

**Example result.** A Banking77 intent classifier was quantized from float32 to INT8. On 1,969 cases, 8 predictions changed: 3 corrected an error, 3 introduced an error and 2 switched between wrong labels. Overall accuracy was unchanged, with 1,734 of 1,969 correct (88.07%) for both versions. The negative flip rate is the share of cases the old model got right and the new model gets wrong. Here it is 3/1,969 ≈ 0.15%. The exact McNemar test on the 6 discordant cases gives p = 1.0, so there is no evidence that either version is more accurate overall. The candidate met every declared limit on observed accuracy, and the report lists the three new errors by case. The confidence intervals add what the point estimates hide: the all-case limit of a 1-point drop is shown met (accuracy change 0.00 points; 95% CI −0.31 to +0.31; simultaneous interval −0.72 to +0.72), but none of the 77 per-intent limits of a 5-point drop can be confirmed. With 7 to 37 cases per intent, every per-intent simultaneous interval still includes drops of 23 points or more.

[Open the example report](https://kushrishi.com/examples/mrf/report.html) · [Walkthrough](docs/deployment-comparison.md) · [Input format](docs/import-predictions.md) · [Architecture](docs/architecture.md) · [Research report](research/M4_TECHNICAL_REPORT.md)

## Run the example

With Python 3.12 or later, from a checkout:

```bash
python -m pip install .
mrf-import examples/deployment_comparison/policy.json examples/deployment_comparison/predictions.csv deployment-investigation
```

Use a new output directory, then open `deployment-investigation/index.html`. No training, model download or report server is needed. The command also prints the flip counts, flip rates, McNemar p-value and limit evidence as JSON.

To use it as a CI gate, add `--fail-on`. The report is still written, and the exit status is 1 when the gate fails:

| `--fail-on` | Exit 1 when |
| --- | --- |
| `never` (default) | never; import success only |
| `policy` | any declared limit fails on observed accuracy |
| `violation` | any limit is shown violated by its simultaneous confidence interval |
| `unproven` | any limit is not shown met (violated or inconclusive) |

![Banking77 report with the policy decision, unchanged overall accuracy and eight changed predictions](docs/assets/release-investigation-real.png)

Banking77 text: PolyAI, Casanueva et al. (2020), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [dataset source](https://github.com/PolyAI-LDN/task-specific-datasets). Changes include case selection, predictions and report grouping. [Screenshot provenance](docs/deployment-comparison.md#published-report-capture).

## Separate a real change from training randomness

Retraining the same model with a different random seed already changes some predictions; Bhojanapalli et al. measured 7.96% disagreement between ResNet-32 runs on CIFAR-10 ([arXiv:2102.03349](https://arxiv.org/abs/2102.03349)). Add the predictions of such a rerun to the CSV and name it in the policy as `"reference_release"`. The report then compares the candidate's negative flips with the reference's, case by case, with a Tango interval for the difference.

```bash
mrf-import examples/seed_reference/policy.json examples/seed_reference/predictions.csv seed-investigation
```

In this example, built by [`examples/seed_reference.py`](examples/seed_reference.py) from scikit-learn's digits data, a 64-unit network is compressed to 16 units. On 899 test cases the candidate passes every declared limit on observed accuracy and the exact McNemar test finds no difference (17 new errors against 9 corrections, p = 0.17). Retraining the 64-unit baseline with seed 1 produces 7 new errors. The candidate's negative flip rate exceeds that reference by 1.11 points (95% CI 0.27 to 2.16), so its new errors are more than this rerun shows. One rerun is one draw of training randomness: the interval reflects the sampled cases, not variation across seeds.

## Metrics

All rates count each case once across the full input, not per slice.

- **Negative flip rate (NFR):** cases correct in the baseline and incorrect in the candidate, divided by all cases. This follows Yan et al., "Positive-Congruent Training: Towards Regression-Free Model Updates", CVPR 2021 ([arXiv:2011.09161](https://arxiv.org/abs/2011.09161)) and Xie et al., "Regression Bugs Are In Your Model!", ACL 2021 ([arXiv:2105.03048](https://arxiv.org/abs/2105.03048)).
- **Positive flip rate:** cases incorrect in the baseline and correct in the candidate, divided by all cases.
- **Exact McNemar test:** a two-sided exact binomial test (p = 0.5) on the discordant cases, which are the negative and positive flips. Changes between two wrong labels are not discordant. With no discordant cases, p = 1.0.
- **Backward trust and error compatibility (BTC, BEC):** the share of baseline-correct cases the candidate still gets right, and the share of candidate errors the baseline also made. These follow Bansal et al., AAAI 2019 and Srivastava et al., KDD 2020 ([arXiv:2008.04572](https://arxiv.org/abs/2008.04572)). The report also tabulates where new errors went, by expected and candidate label.
- **Accuracy change:** candidate minus baseline accuracy on the same cases, with a Tango asymptotic score interval for paired proportions (Tango, *Statistics in Medicine* 1998), one of the intervals recommended by Fagerland, Lydersen and Laake (*Statistics in Medicine* 2014).
- **Slice limits:** a maximum accuracy drop and an optional minimum accuracy for each declared group of cases. The policy result compares the observed values with the limits. Each limit is also checked with a confidence interval: a Tango interval for the paired accuracy change against a maximum drop, and a Clopper-Pearson interval for candidate accuracy against a minimum. The intervals are simultaneous: a Bonferroni split of 95% across all declared limits keeps the chance that any of them misses at most 5%, even when slices overlap. A limit is *shown met* when its interval excludes a violation, *shown violated* when it excludes compliance, and *inconclusive* otherwise. The report also gives the largest drop each slice cannot rule out.

## How it compares

Tools that compare two model versions split into three groups. Monitoring and validation suites ([Evidently](https://docs.evidentlyai.com/metrics/preset_classification), [Deepchecks](https://deepchecks.readthedocs.io/en/stable/examples/checks/performance/simple_model_comparison.html), MLflow `MetricThreshold`, [TensorFlow Model Analysis](https://www.tensorflow.org/tfx/model_analysis/model_validations)) gate aggregate or per-slice metrics against a baseline on point estimates. LLM regression tools ([NeMo Evaluator compare](https://docs.nvidia.com/nemo/evaluator/latest/tutorials/compare), [rift-eval](https://pypi.org/project/rift-eval/), [FlipCheck](https://github.com/kinzamalik18/flipcheck)) list per-sample flips and run McNemar or per-item tests, but they run the models themselves. [BackwardCompatibilityML](https://github.com/microsoft/BackwardCompatibilityML) computes BTC and BEC and adds compatibility-aware training losses.

Prediction Diff works from saved class labels, with no model, server or framework. Among the tools above, it is the one we found that checks each declared slice limit with a simultaneous confidence interval and reports a limit the data cannot decide as inconclusive rather than passed. It also retains the source bytes with their hashes and assesses supplied repairs. It does not measure drift, calibration, probabilities, free text or non-classification metrics. It does not sample models itself. Instead, you can supply a run-to-run reference, such as the baseline retrained with another seed, and it tests whether the candidate's negative flips exceed that reference's. [Full comparison with sources](docs/comparison.md).

## What the tool establishes

Prediction Diff checks case and label alignment, declared slice membership, accuracy limits and supplied repairs. It records changed examples and rejects incompatible evaluation records.

A passing repair shows restoration under a specified policy, not proof of the historical cause. A deterministic [ambiguity example](docs/ambiguous-repairs.md) demonstrates two distinct repairs restoring identical predictions. The output reports that ambiguity rather than selecting a cause.

These checks apply to the supplied cases and policy. The McNemar test covers all cases together. All intervals treat cases as independent; duplicated or correlated cases make them too narrow. The tool does not establish who or what caused a historical change. No study has measured whether engineers make better decisions with the report.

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

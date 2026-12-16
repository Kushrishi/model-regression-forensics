# How the release decision compares with other update gates

## Plan

Fixed on 16 December 2026, before the comparison was run. The script is
[`examples/update_gate_comparison.py`](../examples/update_gate_comparison.py).
A short run with a different seed (`--seed 1`) was used only to check that the
code runs and that the fidelity check below agrees; its rates were not looked at.

### Question

When an update makes one group of test cases worse by more than the allowed
amount, how often does each gate still say "ship"? And when nothing got worse, how
often does each gate let the update through? The [comparison table](comparison.md)
lists tools that gate updates on paired test results, but until now they had not
been run side by side.

### Methods

Each method gives one decision per simulated release: go or not.

- Prediction Diff: `add_limit_evidence`, the code behind `prediction-diff import`.
  One Tango score interval per limit, Bonferroni-simultaneous at 95%. Go when every
  limit is shown met.
- NeMo Evaluator gate: NVIDIA NeMo Evaluator 0.3.0, the rule of `nel gate`. Each
  group and the whole set is one benchmark, all `critical`, `max_drop` 0.02,
  metric `pass@1`. The tool's own functions compute its paired-delta t interval
  at 95% and apply the threshold. Go when every benchmark passes. To show that
  calling these functions matches the tool, the real `gate_runs` is also run on
  written result files for the first 25 releases of every condition, and the two
  must agree on all of them.
- rift-eval: rift-eval 1.0.0, `compare_runs` on all cases (exact McNemar test).
  Go unless the drop is significant at 0.05, which is when `rift diff` exits 1.
- Point-estimate threshold: the change threshold of MLflow's `MetricThreshold` and
  TensorFlow Model Analysis, re-implemented from their documentation because both
  need their own evaluation pipelines. Go when every observed drop is at most 2
  points.

Two variants are reported but not ranked, because no tool offers them as
published: the NeMo interval at Prediction Diff's Bonferroni level, which separates
the effect of the interval from the effect of the multiple-limit correction, and
rift's per-group McNemar tests with its Benjamini-Hochberg helper (rift shows
these in a table but does not gate on them).

### Simulation

Each release has 3,700 test cases in ten disjoint groups (two each of 50, 100,
200, 500 and 1,000 cases), with baseline accuracy 85%. There are 11 limits: no
group, and not the whole set, may lose more than 2 accuracy points. Each case's
pair of outcomes is drawn from four cells (both right, newly wrong, newly right,
both wrong).

| Condition | Groups that did not get worse | The group that got worse |
| --- | --- | --- |
| No harm, churn | 3% newly wrong, 3% newly right | none |
| No harm, little churn | 0.5% newly wrong, 0.5% newly right | none |
| Harm in 50, little churn | 0.5% each way | one 50-case group: 5% newly wrong, none newly right (5-point drop) |
| Harm in 200, little churn | 0.5% each way | one 200-case group: the same 5-point drop |
| Harm in 1,000, churn | 3% each way | one 1,000-case group: 6% newly wrong, 3% newly right (3-point drop) |
| Harm in 50, churn | 3% each way | one 50-case group: 8% newly wrong, 3% newly right (5-point drop) |

2,000 releases per condition, seed 20261216. "Little churn" stands for updates
such as quantization or a library upgrade, where few answers change; "churn" for
retraining.

### Measures

- Wrong-go rate: in each harm condition, the share of releases a method lets
  through. Lower is better.
- Go rate: in each no-harm condition, the share of releases a method lets
  through. Higher is better.

### Rank

A gate that is safe to rely on should let a harmful update through in at most 5%
of releases, the error rate all of these methods nominally use. So the ranking
first keeps the methods whose wrong-go rate is at most 5% in all four harm
conditions, and orders them by their mean go rate over the two no-harm
conditions. Methods that fail the 5% requirement come after, ordered by their
worst wrong-go rate. The order by go rate alone, ignoring safety, is also
reported.

### What this cannot show

The groups, rates and sizes are simulated, and the groups are disjoint. Each
method is used as its documentation describes for this task, but a user can
configure each in other ways (for example a larger NeMo `max_drop`, or reading
rift's per-group table by eye). Two of the tools were built mainly for large
language model evaluation, where each item can be run several times; here each
case has one outcome per release. 2,000 releases give each rate a simulation
error of at most about 1.1 points.

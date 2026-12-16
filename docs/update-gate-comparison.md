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

## Result

Run on 16 December 2026 after the plan was merged, with the plan's script and
seed. Prediction Diff's decision here, go only when every limit is shown met, is
`--fail-on-regression unproven`; the command's default blocks only limits shown
violated, and was not part of the plan.

Share of releases each gate lets through, out of 2,000 per condition:

| Gate | No harm, churn | No harm, little churn | Harm in 50, little churn | Harm in 200, little churn | Harm in 1,000, churn | Harm in 50, churn |
| --- | --- | --- | --- | --- | --- | --- |
| Prediction Diff | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| NeMo Evaluator gate | 0.0% | 9.0% | 0.75% | 0.05% | 0.0% | 0.0% |
| rift-eval | 97.9% | 98.7% | 95.6% | 72.55% | 54.75% | 96.6% |
| Point-estimate threshold | 36.15% | 94.9% | 27.3% | 2.15% | 6.2% | 14.85% |
| NeMo at Prediction Diff's level (variant) | 0.0% | 3.8% | 0.35% | 0.05% | 0.0% | 0.0% |
| rift per-group tests (variant) | 99.25% | 99.75% | 99.55% | 31.75% | 37.95% | 98.4% |

In the first 25 releases of every condition, the real `nel gate` (`gate_runs` on
written result files) gave the same decision as the script's call to NeMo's
functions in all 150 cases. Data:
[`docs/assets/update-gate-comparison.json`](assets/update-gate-comparison.json).

### Rank

By the plan's rule, Prediction Diff is second of four. Two gates keep harmful
updates to at most 5% of releases: the NeMo Evaluator gate (worst case 0.75%) and
Prediction Diff (0.0% in all 8,000 harmful releases). Among those two, NeMo
lets more harmless updates through (4.5% on average against 0.0%), so it ranks
first. The point-estimate threshold (worst case 27.3% of harmful releases let
through) and rift-eval (96.6%) come after. Ranked by go rate alone, ignoring
safety, the order is reversed: rift-eval, the threshold, NeMo, Prediction Diff.

### What this means

At these sizes, neither interval-based gate can say "ship" in practice. A
2-point limit on a group of 50 cases cannot be shown met: with no changed answer
at all, Prediction Diff's interval for such a group at its per-limit level still
runs from −13.9 to +13.9 points. By the same calculation (not a new run), a group
needs about 400 cases with no changed answers, about 490 with 0.5% churn each way,
or about 1,310 with 3% churn each way, before the limit can be shown met. Prediction Diff reports this for each
inconclusive group as the number of cases that would settle it.

NeMo's 9.0% in the little-churn condition comes from groups in which no answer
changed. Its paired t interval then has zero width, so such a group passes at any
size from 10 cases up. That is the same mechanism that lets a 50-case group
lose 5 points and still pass when, by chance, none of its changes show up (0.75%
here). The variant at Prediction Diff's Bonferroni level still lets 3.8% through,
so the difference is mostly the interval, not the correction for 11 limits.

rift-eval and the threshold gate ship most harmful updates because they answer a
different question. rift tests whether the whole set got significantly worse, so a
group can lose 5 points without moving the total enough. The threshold gate
trusts observed drops, so a small group with few changes passes by chance.

So the trade is between saying "go" sooner and being able to rely on it. On this
benchmark Prediction Diff is the only gate that never let a harmful update through,
but it also never let a harmless one through, and NeMo's gate did slightly better
on that while staying under the 5% line. For a team with small groups, the
practical message is the same for both: declare limits that the test set can
actually settle, or add cases.

### Limits

Simulated releases with disjoint groups and the sizes, rates and 2-point limit
fixed in the plan, which turned out to be too strict for any interval-based gate
to pass at 50 to 200 cases. A design with larger groups or a looser limit would
separate the two interval-based gates more, and was not run. Each tool was used as
documented for this task; other settings are possible.

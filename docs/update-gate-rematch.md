# Rematch: the release decision against NeMo Evaluator's gate

## Plan

Fixed on 16 December 2026 and pushed before the rematch was run. Script:
[`examples/update_gate_rematch.py`](../examples/update_gate_rematch.py). A run of 4
releases per condition with another seed (`--seed 1`) checked only that the code
runs and that the fidelity check agrees; its rates were not looked at.

### Why a rematch

In the [first comparison](update-gate-comparison.md), Prediction Diff ranked second
of four. It never passed a harmful update, but at small group sizes it never passed
a harmless one either. The cause was a design choice. Its release decision required
every limit to be shown met by Bonferroni-simultaneous intervals. A decision of the
form "ship only if every limit is met" does not need that correction: if each limit
is tested at the 95% level, the chance of shipping a release that breaks any limit
stays at most 5% (the intersection-union test, Berger, Technometrics 1982).

The fix is a new release decision, `--fail-on-regression release`: the release is
shown to meet its limits when each limit's own 95% Tango interval shows it met. The
simultaneous intervals stay in the report for statements about individual limits.
Unlike the paired t interval of NeMo Evaluator's gate, the Tango interval keeps a
non-zero width when no answer in a group changed.

### Methods

As in the first comparison, with each limit's own `max_drop`:
Prediction Diff's new `release` decision; NeMo Evaluator 0.3.0's `nel gate` rule
(with the same fidelity check against the real `gate_runs` on the first 25
releases of every condition); rift-eval 1.0.0 on all cases; and a point-estimate
threshold. The old decision (`unproven`) is reported for reference and not ranked.

### Scenarios

Fresh: a new seed (20261217), new group sizes, and limits that differ by group
size, as a team would set them. Baseline accuracy 85%, 2,000 releases per condition.

- Large groups: four of 500 cases, four of 1,000 and two of 2,000, each with a
  2-point limit.
- Mixed groups: two each of 20 and 50 cases with a 10-point limit, two each of 100
  and 200 with a 5-point limit, and two of 500 with a 2-point limit.
- In both, the whole set has a 2-point limit.

Groups that did not get worse have 3% of cases newly wrong and 3% newly right
("churn") or 0.5% each way ("little churn"). A harmed group loses its limit plus 3
points.

| Condition | Harmed group |
| --- | --- |
| Large, no harm, churn / little churn | none |
| Large, harm in 500, little churn | 5 points, no newly right cases |
| Large, harm in 500, churn | 5 points (8% newly wrong, 3% newly right) |
| Large, harm in 2,000, churn | 5 points (8% newly wrong, 3% newly right) |
| Mixed, no harm, churn / little churn | none |
| Mixed, harm in 20, little churn | 13 points, no newly right cases |
| Mixed, harm in 20, churn | 13 points (16% newly wrong, 3% newly right) |
| Mixed, harm in 100, little churn | 8 points, no newly right cases |
| Mixed, harm in 500, churn | 5 points (8% newly wrong, 3% newly right) |

### Measures and rank

The same as the first comparison: wrong-go rate in each harm condition, go rate
in each no-harm condition. Methods whose wrong-go rate is at most 5% in all six
harm conditions are ordered by their mean go rate over the four no-harm conditions;
the rest come after, ordered by their worst wrong-go rate.

### What this cannot show

Simulated releases with disjoint groups; the sizes, limits and rates are choices.
The new decision was designed after seeing the first comparison, which is why it is
tested here on scenarios that were not used to design it.

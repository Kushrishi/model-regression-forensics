# Plan: release gates on a third set of real updates (HELM Lite, outside medicine)

## Plan

Fixed on 18 December 2026, before any answer below was downloaded. Only run
names were checked to exist (their `run_spec.json`); no prediction, instance or
score file was read.

### Why

Prediction Diff's release decision has three ranks so far, and they disagree:
first of four, narrowly, in the simulated rematch; last of four on medical
half-samples at the old level; second of four, behind the NeMo Evaluator gate,
on 47 held-out MMLU subjects at the stated level (`RELEASE_CONFIDENCE = 0.90`,
[release-level-plan.md](release-level-plan.md)). Two real-data tests on one
benchmark (MMLU) cannot say which rank holds. This test asks the same question on
real updates in other task types, with no change to any gate.

A diagnosis on the held-out MMLU data, which is spent, set the expectation: of 216
harmless checks redrawn there, Prediction Diff shipped 31 and NeMo 41. Prediction
Diff was blocked by a subject limit alone in 114 and by the overall limit in 71.
NeMo passes a subject with no changed answers on a zero-width interval (108 of
1,296 subject limits). That interval is also why NeMo let 5.6% of harmful releases
through in one simulated condition. Expected result, stated now: second of four
again, unless NeMo's narrower interval passes a harmful population here.

### Data

HELM Lite stored runs (`crfm-helm-public/lite/benchmark_output/runs/`), the three
model updates already used for MedQA, in the same releases:

| Update | Old run | New run |
| --- | --- | --- |
| GPT-4o 2024-05-13 to 2024-08-06 | v1.4.0 | v1.10.0 |
| Gemini 1.5 Pro 001 to 002 | v1.5.0 | v1.10.0 |
| Gemini 1.5 Flash 001 to 002 | v1.5.0 | v1.10.0 |

Scenarios, each a group with its own limit: OpenBookQA; GSM8K; MATH, one group
per subject (7, chain of thought, official run settings); LegalBench, one group
per subset (5). MedQA and HELM Lite's MMLU subjects are left out (used before).
A group enters only if both runs exist under the same run name and every
question's prompt is identical (SHA-256 of the stored request, as before); a
missing or changed group is dropped and listed. Correct = HELM's own per-question
main metric for that scenario (exact match for OpenBookQA, final-number exact
match for GSM8K, chain-of-thought equivalence for MATH, quasi-exact match for
LegalBench), read as 0 or 1.

### Checks

For each update, 200 release checks (seed 20261220). Each check draws 4 of the
update's eligible groups; its population is all questions of those groups, and
the gates decide on half of each group's questions (5 half-samples per draw), as
in the held-out test. Limits: 1 point overall, 5 points per group. A population
is harmful if, on all its questions, a limit is broken.

### Gates

Unchanged from the held-out test: Prediction Diff `release` at its shipped level
(90%; ranked), Prediction Diff at 95% (reported, not ranked), NeMo Evaluator 0.3.0
gate, rift-eval 1.0.0, a fixed threshold. Same code as
[`examples/release_level_test.py`](../examples/release_level_test.py), with only
the data loader and group list new.

### Rank and what counts

The rematch's rule: gates whose pooled wrong-go rate on harmful populations is at
most 5% are ordered by their go rate on harmless populations (pooled, with a 95%
bootstrap interval over draws within each update); the rest follow by wrong-go
rate. Each update is also reported on its own. If no population is harmful, the
rank rests on harmless go rates alone and says so.

- Prediction Diff first: its interval reading ships more harmless releases than
  NeMo's here, or NeMo passes more than 5% of harmful ones.
- Second: as on held-out MMLU.
- Third or fourth: the held-out rank did not carry to other task types.

Whatever the rank, the public wording gives all four results together.

### Limits known in advance

Three updates from two vendors; LegalBench subsets and MATH subjects are small
(often under 100 questions), so subject limits will rarely be shown met by any
gate with a real interval. Groups inside one scenario share a prompt format.
HELM's metric definitions differ by scenario, which is acceptable here because
every gate sees the same 0/1 answers.

### Code and dry run (added 18 December 2026, before any test data was fetched)

Code: [`examples/helm_lite_gate_test.py`](../examples/helm_lite_gate_test.py),
tests in `tests/test_helm_lite_gate.py`. GSM8K runs are stored with and without a
`,stop=none` suffix; a pair whose run names differ in anything but the model is
dropped, as the plan says. The loader was dry-run on an update that is not in this
test, Claude 3.5 Sonnet 20240620 to 20241022: 13 of its 14 groups had changed
prompts (an instruction line repeated in the older release) and were dropped;
GSM8K (1,000 questions) loaded. So some test groups may also drop; the plan's
rule stands, and an update with fewer than 4 eligible groups gets no checks and is
reported as such.

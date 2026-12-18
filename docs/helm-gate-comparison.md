# Release gates on real model updates: HELM medical questions

## Plan

Fixed on 18 December 2026 and pushed before the comparison was run. Script:
[`examples/helm_gate_comparison.py`](../examples/helm_gate_comparison.py). Data:
the per-question answers that [`examples/helm_medical_updates.py`](../examples/helm_medical_updates.py)
fetches from HELM's public runs. Their accuracies are already published (see
[vendor-updates-medical.md](vendor-updates-medical.md)); no gate's decision on
them has been computed.

### Why

The [rematch](update-gate-rematch.md) ranked Prediction Diff's release decision
first of four, narrowly, on simulated releases. Simulated flips are independent and
evenly spread. Real vendor updates are not: changes cluster in subjects and in kinds
of question. This comparison puts the same four gates on real updates.

### Methods

The four ranked gates of the rematch, called through the same code
(`examples/update_gate_rematch.py`): Prediction Diff's `release` decision, NeMo
Evaluator 0.3.0's `nel gate` rule, rift-eval 1.0.0 `compare_runs` and a
point-estimate threshold. Each gets the same limits.

### Limits

The limits of the HELM study's plan: the whole question set may lose at most
1 point, and each of the six MMLU subjects at most 5 points, decided together.
MedQA pooled runs and reruns have the 1-point overall limit only.

### Part A: one decision per real pair

Each gate decides once on each of the 5 MMLU updates, the 3 updates pooled with
MedQA, and the 6 real no-update reruns (stored repeats that HELM copied are left
out, as in the HELM study). There is no known truth for a real update, so Part A
is descriptive. It shows whether a gate ships a rerun with no changed answer, and
where gates disagree.

### Part B: half-samples with a known answer (ranked)

For each of the 5 MMLU updates, the full 1,089 questions are the population, and
its own changes are the truth. An update is harmful if, on all 1,089 questions,
the overall drop exceeds 1 point or any subject's drop exceeds 5 points. Each of
1,000 draws (seed 20261218) keeps half of every subject's questions, without
replacement, and each gate decides on the draw.

The rank rule is the rematch's: gates whose go rate on any harmful update exceeds
5% are ranked after those that do not; among the rest, a higher mean go rate on
harmless updates ranks first.

### Limits known in advance

Five updates, of which the HELM study showed one clearly harmful (Gemini 1.5
Flash 001 to 002); the others may sit near a limit, so a half-sample rank rests on
very few populations. Half-samples of one question set are not new questions. The
answers come from vendors' models through HELM, at temperature 0; whether other
runs would match is shown only for the reruns in the control. Exam questions say
nothing about clinical use.

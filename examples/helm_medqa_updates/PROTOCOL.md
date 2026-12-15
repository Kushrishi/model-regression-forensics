# Protocol: what changed when model vendors updated a snapshot, on medical exam questions

Fixed on 15 December 2026, before any of the answers below were downloaded or
looked at. The script that carries it out,
[`examples/helm_medqa_updates.py`](../helm_medqa_updates.py), is committed with
this file. Results go in [`docs/vendor-updates-medqa.md`](../../docs/vendor-updates-medqa.md)
and must report every measure below, whatever it shows.

## Why

Every earlier Prediction Diff result compares versions built in this project.
This study uses updates made by others: model vendors who replaced a dated
snapshot of a model with a newer one under the same name. The answers come from
Stanford CRFM's HELM Lite runs, which are public, so nothing here is run or
chosen by this project except the comparison.

## Question

When a vendor updated a model snapshot, how many answers to medical licensing
exam questions changed, and could a 1,000-question benchmark rule out a drop of
more than 1 point in accuracy?

## Data

- **Questions:** the 1,000 MedQA questions (US medical licensing exam style,
  4 options; Jin et al., *Applied Sciences* 11, 6421, 2021; MIT licence) that
  HELM Lite evaluates, with HELM's 5 in-context examples and prompt.
- **Answers:** HELM Lite's published per-question predictions, read from
  `storage.googleapis.com/crfm-helm-public/lite/benchmark_output/runs/` (Apache
  2.0). Temperature 0, one output token.

## Pairs compared

A pair is eligible only if the vendor released the newer model as a dated
snapshot of the same model name, and HELM sent both versions the identical
prompt for all 1,000 questions (checked by SHA-256 of each prompt). Prompts were
compared before this plan was fixed; answers were not. Five pairs qualify:

| Old snapshot (HELM release) | New snapshot (HELM release) |
| --- | --- |
| gpt-4o-2024-05-13 (v1.4.0) | gpt-4o-2024-08-06 (v1.10.0) |
| gemini-1.5-pro-001 (v1.5.0) | gemini-1.5-pro-002 (v1.10.0) |
| gemini-1.5-flash-001 (v1.5.0) | gemini-1.5-flash-002 (v1.10.0) |
| claude-2.0 (v1.0.0) | claude-2.1 (v1.0.0) |
| claude-instant-v1 (v1.0.0) | claude-instant-1.2 (v1.0.0) |

Left out, because HELM's prompts differed between the two runs:
claude-3-5-sonnet 20240620 to 20241022, gemini-1.0-pro 001 to 002, and
mistral-large 2402 to 2407. Left out because the newer model has a different
name: gpt-4-0613 to gpt-4-1106-preview (GPT-4 Turbo). While checking HELM's file
format, one answer of claude-3-5-sonnet-20240620 (an excluded pair) was printed.

## Measures

For each pair, run separately, as a team checking one update would:

1. **Primary.** An answer is correct when the predicted letter is the correct
   option. Output that is not a single option letter counts as "no answer", a
   wrong answer. Limit: overall accuracy drops by no more than 1 point, decided
   by `prediction-diff import` with a 95% Tango score interval (one limit per
   pair): shown met, shown violated or inconclusive, with the number of
   questions that would settle an inconclusive limit.
2. Answers that changed (any letter change), new errors, fixes, and the negative
   flip rate with its exact 95% interval.
3. **Group search.** `prediction-diff discover` on the question and option
   text (built-in TF-IDF embedding, seed 0, defaults: 5% chance of any false
   report). MedQA has no topic labels, so this is the only group check.
4. Check: the number of questions where this script's correctness disagrees with
   HELM's own `exact_match`. It should be 0.

No pair is combined with another, and the pairs are not ranked.

**Expected.** If about 10% of answers change and accuracy barely moves, the
interval on 1,000 questions is roughly ±2 points, so the 1-point limit is likely
to be inconclusive for most pairs. That would itself be the finding: the
benchmark that a leaderboard reports is too small to check a 1-point limit.

## What this cannot show

MedQA questions are exam-style text, not patient data, and an exam score says
nothing about clinical use. HELM ran each model once, so there is no rerun to
show how many answers change with no update at all. Some API models are not
fully deterministic even at temperature 0, which would inflate the changed
answers; the report cannot separate that from the update. The two runs of a pair
were sometimes months apart, so a vendor may have changed a model behind the same
name in between. HELM uses 1,000 of MedQA's questions, not all of them.

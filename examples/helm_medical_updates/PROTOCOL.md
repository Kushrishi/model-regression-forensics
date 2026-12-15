# Protocol: vendor model updates on medical MMLU questions, against a no-update control

Fixed on 15 December 2026, before any of the answers below were downloaded or
looked at. The script that carries it out,
[`examples/helm_medical_updates.py`](../helm_medical_updates.py), is committed
with this file. Results go in
[`docs/vendor-updates-medical.md`](../../docs/vendor-updates-medical.md) and must
report every measure below, whatever it shows.

## Why

The first study ([protocol](../helm_medqa_updates/PROTOCOL.md),
[result](../../docs/vendor-updates-medqa.md)) had two gaps. One update
(Gemini 1.5 Flash 001 to 002) could not be checked against a 1-point accuracy
limit with 1,000 questions, and HELM ran each model once, so there was no way to
tell how many answers change with no update at all. This study adds new
questions for the same kind of update, and a control: the same model sent the
same prompts in two separate MedHELM releases.

It also changes which claim is primary. A 1,000-question benchmark cannot settle
a 1-point accuracy limit when many answers change, but it can measure how many
right answers an update turns wrong, and compare that with how many turn wrong
when nothing was updated.

## Questions

1. When a vendor updated a model snapshot, what share of medical questions it
   answered correctly did it now get wrong (the negative flip rate), and is that
   share larger than with no update?
2. Can 1,089 questions rule out a drop of more than 1 point in accuracy, and if
   not, how many questions would?

## Data

- **Update questions:** the six medical MMLU subjects in HELM's MMLU runs
  (Hendrycks et al., ICLR 2021; MIT licence): anatomy (135), clinical knowledge
  (265), college biology (144), college medicine (173), medical genetics (100)
  and professional medicine (272), 1,089 questions in all, 5 in-context
  examples, temperature 0, one output token. None of these questions were used
  in the first study.
- **Control questions:** MedHELM's MedQA, MedMCQA and HEAD-QA (English) runs,
  1,000 questions each, zero-shot, temperature 0, one output token.
- **Answers:** HELM's published per-question predictions, read from
  `storage.googleapis.com/crfm-helm-public/` (Apache 2.0).

## Updates compared

Eligible: a dated or numbered snapshot replaced by a newer one of the same model
name, both stored in HELM's MMLU runs, with the identical prompt for all 1,089
questions (checked by SHA-256 of each prompt). Prompts were compared before this
plan was fixed; answers were not.

| Old snapshot (HELM MMLU release) | New snapshot (release) | Kind |
| --- | --- | --- |
| gpt-4o-2024-05-13 (v1.3.0) | gpt-4o-2024-08-06 (v1.10.0) | update |
| gemini-1.5-pro-001 (v1.4.0) | gemini-1.5-pro-002 (v1.10.0) | update |
| gemini-1.5-flash-001 (v1.4.0) | gemini-1.5-flash-002 (v1.10.0) | update |
| gemini-1.5-pro-preview-0409 (v1.2.0) | gemini-1.5-pro-001 (v1.4.0) | preview to release |
| gemini-1.5-flash-preview-0514 (v1.3.0) | gemini-1.5-flash-001 (v1.4.0) | preview to release |

Left out because HELM's prompts differed between the two runs: claude-3-5-sonnet
20240620 to 20241022, mistral-large 2402 to 2407, gpt-3.5-turbo 0613 to 0125.
Left out because the name changed: gpt-4-0613 to gpt-4-1106-preview and
gpt-4-turbo-2024-04-09. claude-2.0 and claude-instant-v1 have no MMLU runs.
The first three updates are the same as in the first study, on new questions.

## Control

Each of 7 models is stored in MedHELM releases v3.0.0 and v4.0.0 with identical
prompts (checked as above): claude-3-5-sonnet-20241022,
claude-3-7-sonnet-20250219, gemini-1.5-pro-001, gemini-2.0-flash-001,
llama-3.3-70b-instruct, gpt-4o-2024-05-13 and gpt-4o-mini-2024-07-18, on
3 question sets: 21 repeats of 1,000 questions. deepseek-r1 and o3-mini are left
out because their stored runs answer in free text, not one letter.

A repeat counts as **copied**, not rerun, if HELM's recorded inference time is
the same for every question in both releases. Copied repeats are counted and
reported but excluded from the control. If every repeat is copied, the control
is reported as unavailable and question 1 is answered without it.

## Measures

An answer is correct when the predicted letter is the correct option. Output
that is not a single option letter counts as "no answer", a wrong answer.

1. **Primary.** For each update: the negative flip rate (questions the old
   snapshot got right and the new one got wrong, divided by 1,089) with its exact
   (Clopper-Pearson) 95% interval. For the same repeats of the control: the same
   rate, pooled. An update's flip rate counts as **beyond the control** if the
   lower end of its interval is above the upper end of the control's interval.
   The control is the same model's repeats where the old snapshot is one of the
   7 control models (gpt-4o-2024-05-13 and gemini-1.5-pro-001), and all
   rerun repeats pooled otherwise.
2. **Accuracy limit.** No drop of more than 1 point over all 1,089 questions,
   decided by `prediction-diff import` with a 95% Tango score interval: shown met,
   shown violated or inconclusive, with the number of questions that would settle
   an inconclusive limit at the observed rates.
3. **Subjects.** A 5-point limit for each of the six subjects, decided together
   (Bonferroni, as `prediction-diff import` does for several limits).
4. **Group search.** `prediction-diff discover` on question and option text
   (built-in TF-IDF embedding, seed 0, defaults), reporting groups searched,
   groups with enough flips to be testable, and groups shown worse.
5. **Pooled with MedQA.** For the three updates also in the first study, items
   1 and 2 again on the 1,089 MMLU questions plus that study's 1,000 MedQA
   questions (2,089). This is reported beside, never instead of, the MMLU-only
   result.
6. Answers that changed (any letter change) for every update and repeat, "no
   answer" counts, and the number of questions where this script's scoring
   disagrees with HELM's own `exact_match`. It should be 0.

While writing this script, a bug was found in the first study's summary: it
read the group search's findings under the wrong key. All five group searches
there had printed "No group of similar inputs is shown to have lost accuracy",
and rerunning the fixed summary gives a byte-identical `result.json`.

No update is ranked against another, and the updates are not combined.

**Expected.** If the control's answers barely change, most updates' flip rates
will be beyond it. If Gemini 1.5 Flash's accuracy change on MMLU is like its
MedQA change, the 1-point limit will stay inconclusive, and the number of
questions needed will again exceed what the benchmark holds.

## What this cannot show

These are exam-style questions, not patient data, and an exam score says nothing
about clinical use. The control repeats are other runs of other question sets,
so they estimate how much answers move without an update, not that exact amount
for MMLU. MedHELM ran its models through a different deployment
(Stanford Health Care's) than HELM's MMLU runs. The updates' runs were months
apart, so a vendor may also have changed a model behind the same name in between.

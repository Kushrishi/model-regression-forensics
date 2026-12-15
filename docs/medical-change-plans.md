# Setting limits for a medical model update

A change plan for a medical model fixes, before the update is tested, what the
new version has to show. The US FDA's guidance on predetermined change control
plans for AI-enabled device software (4 December 2024) asks for the test data,
acceptance criteria and statistical tests to be set in advance. This page shows
how to write those limits for Prediction Diff and what each kind of limit can and
cannot catch. It uses the [skin-lesion studies](medical-device-update.md) as the
example. It is about checking a research model, not about any clinical product.

## Three questions a plan has to answer

1. **Did any group get worse?** A largest acceptable drop per group
   (`maximum_accuracy_drop`). This compares the new version with the old one on
   the same cases.
2. **Is each group good enough?** A minimum accuracy per group
   (`minimum_accuracy`). This looks at the new version alone.
3. **Is the test set big enough to tell?** Prediction Diff passes a limit only
   when its interval shows the limit met. For a limit it cannot settle, it gives
   `cases_to_decide`, the number of cases that would settle it if the observed
   rates held.

A plan that answers only the first question can pass a model that is poor in a
group, as long as it was already poor there.

## What happened in the skin-lesion update

The plan for the outside test
([protocol](../examples/skin_lesion_external/PROTOCOL.md)) set two drop limits
and no minimum. On 966 melanomas from two other hospitals:

| Limit | Version 1 | Version 2 | Result |
| --- | --- | --- | --- |
| Melanoma called melanoma, drop of at most 5 points | 13.3% | 12.5% | shown met |
| Benign not called melanoma, drop of at most 5 points | 96.0% | 96.4% | shown met |

The update passed. Both versions call only about 1 in 8 of these melanomas
melanoma, and the plan had no limit that could fail them for it.

**With a minimum.** The same predictions, run again with one added limit, show
what a floor does. The added limit is a minimum melanoma accuracy of 40%, a
number picked here only to show the mechanics. This run is an illustration made
after the data had been seen, not a test of the update:

| Limit | Result |
| --- | --- |
| Melanoma called melanoma, drop of at most 5 points | shown met |
| Melanoma called melanoma, at least 40% | shown violated (version 2: 10.1% to 15.3%, simultaneous interval over 3 limits) |
| Benign not called melanoma, drop of at most 5 points | shown met |

The update now fails, and it would fail for version 1 too. That is the point: a
floor tests the model, not only the change.

## Plan review in the report

Since this case, `prediction-diff import` reviews the plan itself. It changes
no result, but adds a note to the HTML report, `report.json`
(`candidate.plan_review`) and the Markdown summary when:

- no limit sets a minimum accuracy, so the plan only bounds change; or
- a group without a minimum had baseline accuracy below 50%.

For the outside test above, the note names the melanoma group (13.3%). For the
first HAM10000 test, it names five diagnoses, melanoma (48.8%) among them.

## Writing the limits

- **Pick the groups that matter clinically first,** such as each cancer
  diagnosis, then the groups the data records (sex, age, body site). Each group
  is one more limit, and the simultaneous intervals widen with the number of
  limits.
- **Give critical groups a floor as well as a drop limit.** The floor should
  come from what the use needs, set before testing, not from what the model
  happens to score.
- **Check the size before testing.** On HAM10000, ruling out a 5-point melanoma
  drop needed about 693 test melanomas when the whole dataset had 614. If a
  limit cannot be settled by the data you have, the plan should say where more
  cases will come from.
- **Test on data from other sites.** Both skin-lesion versions found 48.8% of
  HAM10000 melanomas and about 13% of melanomas from other hospitals. A test set
  from the training source alone would not have shown that.

## Reproduce the illustration

From the outside test's output folder, add the floor to a copy of the policy and
import again:

```bash
python - <<'PY'
import json
policy = json.load(open("OUT/policy.json"))
for item in policy["slices"]:
    if item["name"].startswith("melanoma"):
        item["minimum_accuracy"] = 0.4
json.dump(policy, open("OUT/policy-with-floor.json", "w"))
PY
prediction-diff import OUT/policy-with-floor.json OUT/predictions.csv OUT/report-with-floor
```

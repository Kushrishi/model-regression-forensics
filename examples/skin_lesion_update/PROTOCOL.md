# Protocol: checking a skin-lesion classifier update group by group

Fixed on 15 December 2026, before any test-set prediction was made. The script
that carries it out, [`examples/skin_lesion_update.py`](../skin_lesion_update.py),
is committed with this file. Results go in
[`docs/medical-device-update.md`](../../docs/medical-device-update.md) and must
report every measure below, whatever it shows.

## Question

A medical AI product is cleared, then retrained on more data. Before the new
version ships, can its maker show that no patient group got worse, or does the
test set only allow that claim for some groups?

The US FDA's guidance on predetermined change control plans (PCCPs) for
AI-enabled device software (issued 4 December 2024) lets a maker agree a planned
change in advance, such as retraining on new data. The plan must fix the test
data, the acceptance criteria and the statistical tests before the change is
made, and the guidance asks whether identifiable subpopulations are adequately
represented. This study runs that kind of check on a public dataset. It is a
demonstration of the method. No product, maker or regulator is involved.

## Data

HAM10000 (Tschandl, Rosendahl and Kittler, *Scientific Data* 5, 180161, 2018;
CC BY-NC 4.0): 10,015 dermoscopic images of 7,470 skin lesions in 7 diagnoses,
with age, sex, body site and how each diagnosis was confirmed. Images are read
from the Zenodo copy (record 7895907) and are not committed. The metadata file
must have SHA-256 `06aee5e603d313ba69de38263053c792a1dff030eb9c44a96ceb477ceefb99a5`.

**Split by lesion**, never by image, so no lesion appears in two parts. Seed
20261215, stratified by diagnosis: 60% development, 20% tuning, 20% test. Every
image of a development lesion is used for training. Tuning and test use one image
per lesion (the lowest image ID), so each test case is a different lesion and the
cases are as close to independent as this dataset allows.

## Model

Image preparation is `asl-imagenet-center-v1` (shortest side to 256, centre crop
224, Pillow 12.3.0 bilinear), the contract used by Navigation & Replay. Features
are the 1,280 pooled outputs of the pinned ONNX Model Zoo MobileNetV2 (SHA-256
`c0c3f76d...2ad5`), kept frozen. The classifier is multinomial logistic regression
on standardized features (scikit-learn, lbfgs, 3,000 iterations), with C chosen
from {0.01, 0.03, 0.1, 0.3, 1} by tuning-set accuracy. The standardization and
the classifier are folded into one ONNX file per version, and test predictions
come from running that file, as a device would.

## Versions compared

| Name in the report | Trained on |
| --- | --- |
| `baseline` (version 1, the cleared product) | a random half of the development lesions (seed 20261216, stratified by diagnosis) |
| `candidate` (version 2, the planned update) | all development lesions, twice the data |
| `reference` (rerun) | the other half of the development lesions |

The rerun is version 1's recipe on different data of the same size. It shows how
many answers change when nothing but the training sample changes, so the update's
changes can be read against it.

## Acceptance criteria

Primary measure: the predicted diagnosis is correct (7 classes), on every test
lesion. The update passes only if every limit below is **shown met** by its
simultaneous 95% interval (Bonferroni across all limits). A limit is a largest
acceptable drop in accuracy from version 1 to version 2.

| Group | Limits | Largest drop |
| --- | --- | --- |
| All test lesions | 1 | 1 point |
| Sex: female, male | 2 | 5 points |
| Age: under 30, 30 to 49, 50 to 69, 70 and over | 4 | 5 points |
| Body site: head and neck (face, scalp, ear, neck); trunk (back, trunk, chest, abdomen); arms and hands; legs and feet (lower extremity, foot, acral); other or unknown | 5 | 5 points |
| Diagnosis confirmed by histopathology; by follow-up, consensus or confocal | 2 | 5 points |
| True diagnosis: each of the 7 | 7 | 5 points |

That is 21 limits. Lesions with unknown sex or age are left out of those groups
only. For each limit the report gives shown met, shown violated or inconclusive,
and for each inconclusive one an estimate of how many test lesions would settle it.

## Secondary measures

1. **Cancer referral.** On test lesions whose true diagnosis is melanoma, basal
   cell carcinoma or actinic keratosis (intraepithelial carcinoma), a pass is a
   prediction of any of those three. Compared with `mrf-outcomes`, largest
   acceptable drop 2 points.
2. **Group search with metadata.** `mrf-slices` (defaults: 5% chance of any
   false report, groups and pairs of groups from sex, age band, body site,
   confirmation and true diagnosis) on the primary and the referral comparison.
3. **Group search without metadata.** `mrf-discover` on the MobileNetV2 features
   of the test images (defaults, seed 0), to look for groups of similar-looking
   lesions that got worse.
4. Overall accuracy of each version with its interval, flips in each direction,
   and the rerun's flips for comparison.

## What this cannot show

It is one public dataset from two centres (Vienna and Queensland), mostly light
skin, with no skin-tone labels, so it says nothing about groups the data does
not record. Version 1 and 2 are built here, not taken from a real product. A
lesion-level split still leaves some patients with several lesions, which the
dataset does not identify.

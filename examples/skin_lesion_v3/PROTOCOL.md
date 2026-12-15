# Protocol: can a version 3 trained on several hospitals find melanomas from a hospital source no version has seen?

Fixed on 15 December 2026, before version 3 was trained and before any version
made a prediction on the test images below. The script that carries it out,
[`examples/skin_lesion_v3.py`](../skin_lesion_v3.py), is committed with this
file. Results go in [`docs/medical-device-update.md`](../../docs/medical-device-update.md)
and must report every measure below, whatever it shows.

## Why

The [outside test](../skin_lesion_external/PROTOCOL.md) showed that versions 1
and 2, trained only on HAM10000, found about 1 in 8 melanomas from two other
hospitals (13.3% for version 1), against 48.8% on HAM10000 test lesions. The
change plan passed anyway, because it limited only the change between versions.
This study makes a real improvement and checks it under a plan with a minimum.

Like the earlier studies, this demonstrates how a planned update could be checked
under a change-control plan (US FDA guidance on predetermined change control plans
for AI-enabled device software, 4 December 2024). No product, maker or regulator
is involved, and no version is a clinical tool.

## Question

On melanomas from a hospital source that no version has seen, does version 3
find more melanomas than version 1, and at least 40% of them, without calling
more benign lesions melanoma?

## Version 3

Built by `develop`, from the same frozen MobileNetV2 backbone as versions 1 and 2
(`mobilenetv2-12.onnx`, SHA-256 `c0c3f76d…2ad5`), with a new 7-class logistic
head. Three changes, all standard for dermoscopy from more than one hospital:

1. **Training data from three sources**, all already used in earlier studies, so
   they are development data now: the HAM10000 development lesions that
   trained version 2 (6,001 images); BCN20000 from the ISIC 2019 training set
   (80% of lesions by diagnosis, seed 20261218: 9,858 images); and the ISIC 2020
   images of the outside test whose diagnosis maps to a HAM10000 class (737).
   ISIC 2019 labels map to HAM10000's classes (squamous cell carcinoma and
   actinic keratosis to `akiec`); `UNK` and lesions with two labels are left out.
2. **Shades-of-grey colour constancy** (Minkowski norm 6; Barata et al., IEEE
   JBHI 2015), applied to every image before the crop, at training and at test.
3. **Colour jitter**: two extra copies of each training image with brightness,
   contrast and saturation scaled by 0.8 to 1.2 and hue shifted by up to 5%
   (seeded per image from 20261219).

The head's regularization C is chosen from 0.001, 0.003, 0.01, 0.03, 0.1, 0.3 by
balanced accuracy (mean recall over the 7 classes) on a tuning set: the first
image of each HAM10000 tuning lesion (1,495) and of each held-back BCN20000
lesion (716). Versions 1 and 2 were chosen by plain accuracy; balanced accuracy
is used here because the tuning set now mixes hospitals with different class
mixes. No test image is used to build version 3.

## Test data: ISIC 2019 lesions from neither HAM10000 nor BCN20000

The ISIC 2019 training set (CC BY-NC; same three CSV files and SHA-256 as the
outside test) has 2,903 images whose lesion is neither HAM10000's nor
BCN20000's: 819 tagged `MSK` and 2,084 with no lesion ID (from the older ISIC
Archive). No version has made a prediction on them.

- One image per lesion: the lowest image ID for `MSK` lesions; each untagged
  image counts as its own lesion.
- **Melanoma lesions** are labelled `MEL`; **benign lesions** are labelled nevus,
  benign keratosis, dermatofibroma or vascular lesion. Other labels and lesions
  with two labels are left out. Before screening: 538 melanoma lesions (201
  `MSK`, 337 untagged) and 2,347 benign (600 and 1,747).
- **Duplicate screen**, before any prediction, with the outside test's 64-bit
  difference hash (within 4 bits): a test image is dropped if it matches any
  HAM10000 image, any BCN20000 or ISIC 2020 image used to build version 3, or a
  test image already kept (in image ID order).

## Measures

All three are primary, and the plan **passes** only if all three hold.

1. **Superiority.** Version 3's melanoma recall (melanoma lesions called
   melanoma) minus version 1's, with a 95% Tango score interval on the paired
   lesions. Shown if the interval's lower end is above 0.
2. **Minimum.** Version 3's melanoma recall is at least 40%, decided by
   `prediction-diff import` as a `minimum_accuracy` limit (Clopper-Pearson, with
   the plan's other limits held together by Bonferroni). The same slice also
   carries a 5-point drop limit against version 1.
3. **Benign lesions.** Benign lesions not called melanoma: no more than a 5-point
   drop from version 1, also decided by `prediction-diff import`.

Every limit is reported as met, shown violated or inconclusive, with the number
of lesions that would settle an inconclusive one.

Also reported, not part of the decision:

- Melanoma recall and benign specificity for versions 1, 2 and 3, each with an
  exact 95% interval; version 2 against version 1.
- Melanoma recall, version 3 against version 1, by sex, age band (under 50,
  50 to 69, 70 and over), body site (head, neck, oral or genital; arms or legs;
  torso) and source (`MSK`, untagged). These groups are not limits and are not
  adjusted for multiple comparisons.
- What each version called the melanomas it missed.
- How many images the screen dropped, and why.

**Why 40%.** Version 1 found 48.8% of HAM10000 melanomas, which is the level the
model reaches on its own hospital's images. 40% asks version 3 to come within
about 9 points of that on a new source, where version 1 found 13.3% on the
outside test. It is a floor for a demonstration model, not a clinical standard.

**Size.** About 500 melanomas after screening is enough to show a gain of about
4 points or more when about 15% of answers change, and puts the 40% minimum's
interval within about ±4.5 points.

## What this cannot show

The test images come from the older ISIC Archive and Memorial Sloan Kettering,
and their provenance is coarser than BCN20000's: untagged images may include
more than one image of the same lesion that the hash does not catch. Version 3
changes three things at once, so the study cannot say which one matters. A
better recall on one new source does not show the model works on every source,
and none of these numbers make it a clinical tool.

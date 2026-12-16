# Protocol: does a stronger image model separate melanomas better on a 2025 source no version has seen?

Fixed on 16 December 2026, before any version made a prediction on the test
images below. The script that carries it out,
[`examples/skin_lesion_v4.py`](../skin_lesion_v4.py), is committed with this
file. Version 4's development stage (image features and the head fit, on
development data only) ran while this file was written; it reads no test image.
Results go in [`docs/medical-device-update.md`](../../docs/medical-device-update.md)
and must report every measure below, whatever it shows.

## Why

[Version 3](../skin_lesion_v3/PROTOCOL.md) found far more melanomas than
version 1 on an unseen source (58.0% against 18.5%) but cleared far fewer benign
lesions (67.3% against 95.2%), so its plan failed. A check made after the result
showed why: version 3 did not separate melanoma from benign lesions better than
version 1 (area under the ROC curve 0.680 against 0.712). It mostly called
melanoma more often. Two lessons shape this plan:

1. The next change should be to the image model itself, which is what limits
   separation. Versions 1 to 3 all use a 2018 MobileNetV2.
2. The plan must test separation directly, and must fix the operating point on
   development data before the test, so a gain cannot come from moving the
   threshold.

Like the earlier studies, this demonstrates how a planned update could be checked
under a change-control plan (US FDA guidance on predetermined change control plans
for AI-enabled device software, 4 December 2024). No product, maker or regulator
is involved, and no version is a clinical tool.

## Question

On melanomas and benign lesions from MILK10k, a 2025 ISIC source that no version
has seen, does version 4 separate melanoma from benign lesions better than
version 1? At an operating point fixed in advance to clear about as many benign
lesions as version 1, does it find more melanomas, at least 40% of them, without
calling more benign lesions melanoma?

## Version 4

Built by `develop`:

- **Image model:** ConvNeXt-Small (Liu et al., CVPR 2022), ImageNet weights from
  timm, as exported to ONNX in the ONNX Model Zoo
  (`Computer_Vision/convnext_small_Opset17_timm/convnext_small_Opset17.onnx`,
  SHA-256 `52226d15…c4f`). Frozen. The 768 features after its pooling and layer
  norm feed a new 7-class logistic head, which replaces its ImageNet classifier.
- **Training and tuning data:** exactly version 3's images, all development data
  now: HAM10000 development lesions (6,001 images), 80% of BCN20000 lesions
  (9,858) and the mapped ISIC 2020 images (737) to train; the first image of each
  HAM10000 tuning lesion (1,495) and each held-back BCN20000 lesion (716) to tune.
- **Same preparation as version 3:** shades-of-grey colour constancy (norm 6),
  shorter side to 256 pixels, centre 224-pixel crop, ImageNet mean and standard
  deviation (timm's settings for this model). No colour-jitter copies: one view
  per image.
- **Head:** C chosen from 0.001, 0.003, 0.01, 0.03, 0.1, 0.3 by balanced accuracy
  on the tuning set, as for version 3.
- **Operating point:** version 4 calls a lesion melanoma when its melanoma
  probability is at or above a cut-off; otherwise it gives its most likely other
  class. The cut-off is set on the tuning set: it is the quantile of version 4's
  melanoma probability on benign tuning lesions (nevus, benign keratosis,
  dermatofibroma, vascular) that clears the same share of them as version 1 does
  (version 1 calls melanoma by its most likely class). It is written to
  `version4.json` before the test.

## Test data

**Primary: MILK10k** (ISIC Archive challenge files, `MILK10k_Training_*`; 5,240
lesions, each with one dermoscopic and one clinical close-up image; CC BY-NC,
"MILK study team"). Only the dermoscopic image is used. Diagnoses are
histopathology for most lesions.

- **Melanoma lesions** are labelled `MEL` (450); **benign lesions** are labelled
  `NV`, `BKL`, `DF` or `VASC` (746, 544, 52 and 47: 1,389). All other labels are
  left out.
- **Duplicate screen**, before any prediction, with the earlier studies' 64-bit
  difference hash (within 4 bits): a test image is dropped if it matches any
  HAM10000 image, any image used to build or tune versions 3 and 4, any image of
  version 3's test, or a test image already kept (in image ID order).

**Secondary: the ISIC 2019 challenge test set** (`ISIC_2019_Test_*`, CC BY-NC):
1,327 `MEL` and 3,350 `NV`, `BKL`, `DF` or `VASC` images, the same screen. It has
no lesion IDs and comes from the same sources as the ISIC 2019 training images,
so it is reported but does not decide the plan.

## Measures

The **primary question** is separation:

1. **Separation.** Area under the ROC curve of the melanoma probability,
   melanoma against benign lesions, version 4 minus version 1, with a 95%
   percentile interval from 2,000 paired bootstrap draws (melanoma and benign
   lesions resampled separately, seed 20261220). Shown if the interval's lower end
   is above 0.

The **change plan** passes only if separation is shown and all of these hold:

2. **Superiority.** Version 4's melanoma recall minus version 1's, with a 95%
   Tango score interval on the paired lesions. Shown if the lower end is above 0.
3. **Minimum.** Version 4's melanoma recall is at least 40%, decided by
   `prediction-diff import` as a `minimum_accuracy` limit (Clopper-Pearson, with
   the plan's other limits held together by Bonferroni). The same slice also
   carries a 5-point drop limit against version 1.
4. **Benign lesions.** Benign lesions not called melanoma: no more than a 5-point
   drop from version 1, decided by `prediction-diff import`.

Also reported, not part of the decision: area under the ROC curve for versions 1
to 4, with version 4 minus version 3; recall and benign clearance for every
version with exact 95% intervals; melanoma recall, version 4 against version 1, by
sex, age band, body site and MILK10k's skin tone class (not limits, not adjusted
for multiple comparisons); what each version called the melanomas it missed; the
tuning-set numbers behind the cut-off; and how many images the screen dropped.

**Size.** With about 450 melanomas and 1,389 benign lesions, the standard error of
one AUC near 0.7 is about 0.015 (Hanley and McNeil, 1982). If the two versions'
AUCs correlate at 0.3 to 0.5 across bootstrap draws, the plan has 80% power to
show a gain of about 0.04 to 0.05. The 40% minimum's interval is about ±5.5
points at the Bonferroni level for three limits.

## What this cannot show

MILK10k lesions were chosen for a study of mostly biopsied lesions, so its
benign lesions are ones a clinician found worrying enough to biopsy, and its mix
(mostly basal cell carcinoma, left out here) is unlike a clinic's. Version 4
changes the image model and drops colour jitter at once, and its head sees the
same development data as version 3, so the study cannot say which change matters.
The cut-off comes from development data, so the share of benign lesions cleared on
the test can still move. A frozen ImageNet model with a linear head is far from
the fine-tuned models in published dermoscopy work, and none of these numbers make
any version a clinical tool.

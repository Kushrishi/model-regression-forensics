# Protocol: does the skin-lesion update hold up on melanomas from other hospitals?

Fixed on 15 December 2026, before any prediction was made on these images. The
script that carries it out,
[`examples/skin_lesion_external.py`](../skin_lesion_external.py), is committed
with this file. Results go in
[`docs/medical-device-update.md`](../../docs/medical-device-update.md) and must
report every measure below, whatever it shows.

## Why this follow-up

The [first study](../skin_lesion_update/PROTOCOL.md) compared two versions of a
skin-lesion classifier on 1,493 HAM10000 test lesions. Melanoma accuracy was 48.8%
in both, but 27 of the 123 melanoma answers changed, and the test could not rule
out a drop of up to 12.8 points. Ruling out a 5-point drop would have needed about
693 test melanomas, more than HAM10000's 614 in total. This follow-up asks the
same question of melanomas from other hospitals, which no version has seen.

Like the first study, this demonstrates how a planned update could be checked
under a change-control plan (US FDA guidance on predetermined change control plans
for AI-enabled device software, 4 December 2024). No product, maker or regulator
is involved, and neither version is a clinical tool.

## Question

Is version 2's melanoma accuracy shown to be no more than 5 points below version
1's on melanomas from other hospitals, without version 2 calling more benign
lesions melanoma?

## Data

Images are read from the ISIC Archive's challenge files on
`isic-archive.s3.amazonaws.com` and are not committed. Only the selected images
are downloaded. The three files that decide the selection must have these SHA-256:

| File | SHA-256 |
| --- | --- |
| `ISIC_2019_Training_GroundTruth.csv` | `aa88e9638fe4df9ef330dc4ba22fa4bd475c44af692fffb870c73091ab25cdcd` |
| `ISIC_2019_Training_Metadata.csv` | `d93994a8ed201d474de9a7af7e17ec30929cbc4a5220659ecbde17cbe83e9316` |
| `ISIC_2020_Training_GroundTruth_v2.csv` | `a1c7c97c59e5f49232dfe3b6f6817efaaee5dbf9bcb4ce584c1889e641be5c4e` |

1. **BCN20000** (Hospital Clínic de Barcelona; Combalia et al., arXiv:1908.02288,
   2019; part of the ISIC 2019 training set, CC BY-NC): every lesion whose
   `lesion_id` starts with `BCN_`. Melanoma lesions are those labelled `MEL`;
   benign lesions are those labelled nevus, benign keratosis, dermatofibroma or
   vascular lesion. Basal cell carcinoma, actinic keratosis and squamous cell
   carcinoma lesions are not used. A lesion with images under two labels is left
   out.
2. **ISIC 2020** (Rotemberg et al., *Scientific Data* 8, 34, 2021; CC BY-NC):
   every lesion with a melanoma image, and a random 1,000 of the lesions whose
   images are all benign (seed 20261217, from lesion IDs in sorted order).

**One image per lesion**: the lowest image ID (for an ISIC 2020 melanoma lesion,
the lowest ID among its melanoma images). Counted before screening, that is 1,105
melanoma lesions (524 BCN20000, 581 ISIC 2020) and 2,711 benign lesions (1,711 and
1,000).

**Duplicate screen**, before any prediction: a 64-bit difference hash of each
prepared 224-pixel crop (grayscale, 9 by 8 bilinear). A selected image within 4
bits of any HAM10000 image is dropped, because HAM10000 trained both versions and
shares hospitals with ISIC 2020. An ISIC 2020 image within 4 bits of a kept
BCN20000 image is dropped too. The report gives both counts.

## Versions compared

Exactly the three ONNX files from the first study, checked by SHA-256 before use:
version 1 `bc2c140f...4c15`, version 2 `5a90d5aa...05a1`, and the rerun
`59534683...2670` (version 1's recipe on the other half of the training lesions).
Nothing is retrained or tuned. Image preparation is `asl-imagenet-center-v1`, as
before.

## Acceptance criteria

Two limits, decided by `prediction-diff import` with simultaneous 95% intervals
(Bonferroni over the 2 limits, so 97.5% each, Tango score intervals for paired
proportions, one lesion per case):

| Limit | Pass on a lesion | Largest drop |
| --- | --- | --- |
| Melanoma lesions | the predicted diagnosis is melanoma | 5 points |
| Benign lesions | the predicted diagnosis is not melanoma | 5 points |

The update passes only if both limits are **shown met**. The second limit stops
version 2 from passing by calling more lesions melanoma. If a limit is
inconclusive, the report gives the tool's estimate of how many lesions would
settle it.

**Expected power.** On HAM10000, 22% of melanoma answers moved between right and
wrong (27 of 123). If that rate holds and the true change is zero, about 1,100
melanomas give roughly 90% power to show the 5-point limit met. Images from other
hospitals may change more answers, which would lower the power. Version 1's
melanoma accuracy is expected to be lower here than on HAM10000, because the
images come from other cameras and hospitals. That does not decide the limit,
which compares the two versions on the same lesions.

## Secondary measures

1. Each limit's result for BCN20000 and ISIC 2020 separately, with its own 95%
   interval (descriptive, not part of the decision).
2. **Patient clusters.** ISIC 2020 has several lesions from some patients. A
   bootstrap that resamples patients (BCN20000 lesions count as their own
   patient; 10,000 draws, seed 0) gives a second 95% interval for the melanoma
   change, to show whether treating lesions as independent narrowed it.
3. The rerun against version 1 on the same lesions, so version 2's changes can
   be read against changes from the training sample alone.
4. The number of melanoma answers that changed, and how often each version
   predicted each of the 7 diagnoses for a melanoma.
5. Melanoma accuracy of each version here against HAM10000, to show how much
   both lose on images from other hospitals.

## What this cannot show

The screen only catches near-identical images. The same lesion photographed
twice, or the same patient in both HAM10000 and ISIC 2020, would get through, and
the datasets do not link patients. BCN20000 has no patient IDs, so its lesions
count as independent. Both sets are mostly light skin, without skin-tone labels.
Versions 1 and 2 were built for the first study, not taken from a real product,
and both were trained only on HAM10000.

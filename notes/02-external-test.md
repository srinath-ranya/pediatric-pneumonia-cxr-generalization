# 02. Kermany-trained models at another hospital

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

**Question.** Do models fine-tuned on the cleaned Kermany split work, unchanged, on children's radiographs from another hospital (VinDr-PCXR, Vietnam)?

**Code.** `code/scripts/pcxr_external_vindr.py` (each script's docstring holds its rules, fixed before the run).

**Result files** (aggregates, not in this repository): `pcxr_external_vindr_20261221-075639.json`.

## Results

VinDr-PCXR official test split: 170 pneumonia, 907 normal films.

Sensitivity is at the threshold that gave 99% sensitivity on the Kermany validation split.

| Model | Kermany test AUC | VinDr-PCXR AUC (95% CI) | VinDr-PCXR sensitivity at that threshold |
| --- | --- | --- | --- |
| ResNet-50 | 97.6 | 75.5 (71.6-79.2) | 8.8% |
| DenseNet-121 | 98.1 | 74.9 (70.7-78.8) | 14.1% |
| EfficientNet-B0 | 97.9 | 69.7 (65.4-73.9) | 6.5% |
| Inception-v3 | 98.6 | 72.4 (67.8-76.5) | 15.3% |
| ResNet-18 | 97.3 | 72.4 (68.0-76.5) | 11.2% |
| MobileNetV3-Small | 98.0 | 69.8 (65.8-74.1) | 18.2% |

- Every model loses 20-30 AUC points, and at the threshold chosen on Kermany most pneumonia films at VinDr-PCXR are missed.
- The Kermany size shortcut does not travel: at VinDr-PCXR, aspect ratio alone gives AUC 53.9 and pixel count 59.6.

## Caveats

- VinDr-PCXR labels come from different radiologists and a different definition of pneumonia; part of the gap may be label shift rather than model failure.
- Four VinDr-PCXR test films with inverted grey levels were corrected before scoring; their identifiers are not published (set `VINDR_INVERTED_IDS` from your own copy).

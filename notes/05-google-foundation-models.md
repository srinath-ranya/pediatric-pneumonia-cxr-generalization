# 05. Google's medical foundation models

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

**Question.** Are newer, larger medical foundation models (CXR Foundation, MedSigLIP, MedGemma 1.5 and 2) better than RAD-DINO as frozen features, and how do they compare with our distilled models?

**Code.** `code/scripts/fm_google_report.py and the feature scripts it lists` (each script's docstring holds its rules, fixed before the run).

**Result files** (aggregates, not in this repository): `fm_google_20261229-075348_q4.json`.

| Model | Kermany AUC | VinDr-PCXR AUC | NIH children AUC | NIH adults AUC | VinDr-PCXR, minus distilled MobileNetV3-S (0.87 M) [95% CI] |
| --- | --- | --- | --- | --- | --- |
| RAD-DINO probe (teacher's features) | 99.4 (98.9-99.7) | 87.1 (84.3-89.9) | 74.9 (67.1-83.5) | 78.1 (75.9-80.2) | +0.8 [-1.0, +2.6] (no clear difference) |
| EmbeddingGemma probe | 98.8 (97.9-99.4) | 86.8 (83.7-89.7) | 77.7 (71.9-85.0) | 80.1 (78.1-82.1) | +0.5 [-2.0, +2.8] (no clear difference) |
| MedSigLIP probe | 98.6 (97.9-99.3) | 84.9 (81.7-88.1) | 76.6 (70.6-82.4) | 78.7 (76.7-80.7) | -1.4 [-3.8, +0.9] (no clear difference) |
| CXR Foundation ELIXR-C probe | 97.4 (96.1-98.5) | 85.9 (82.9-89.0) | 71.2 (64.2-77.4) | 75.0 (72.6-77.2) | -0.4 [-2.7, +1.9] (no clear difference) |
| CXR Foundation ELIXR-B probe | 98.4 (97.6-99.2) | 85.1 (82.0-88.1) | 71.3 (63.3-78.8) | 74.0 (71.5-76.4) | -1.2 [-3.4, +1.1] (no clear difference) |
| EmbeddingGemma, zero-shot | 95.9 (94.4-97.2) | 83.0 (79.8-86.0) | 80.0 (74.2-85.8) | 79.1 (76.8-81.2) | -3.3 [-6.2, -0.5] (lower) |
| MedSigLIP, zero-shot | 96.0 (94.5-97.3) | 80.3 (76.9-83.5) | 80.6 (75.1-86.2) | 77.2 (75.0-79.3) | -6.0 [-9.2, -3.0] (lower) |
| CXR Foundation, zero-shot | 97.6 (96.4-98.7) | 78.7 (74.9-82.7) | 76.1 (68.6-82.6) | 73.0 (70.5-75.3) | -7.6 [-11.4, -3.9] (lower) |
| MedGemma 1.5 4B, zero-shot | 89.9 (87.3-92.3) | 78.6 (74.8-81.9) | 77.8 (71.5-84.1) | 77.2 (74.9-79.4) | -7.7 [-11.4, -4.2] (lower) |
| MedGemma 2 E4B, 1,120 tokens, zero-shot | 79.6 (76.0-83.2) | 73.4 (69.4-77.5) | not run | not run | -12.9 [-17.2, -8.3] (lower) |
| MedGemma 2 E4B, 280 tokens, zero-shot | 83.2 (80.0-86.3) | 66.3 (61.5-70.8) | 74.9 (66.8-82.5) | 71.7 (69.2-74.1) | -20.0 [-25.2, -15.1] (lower) |
| Distilled ConvNeXt-Tiny (27.8 M) | 99.5 (99.1-99.8) | 88.1 (85.2-90.9) | 79.4 (72.0-86.7) | 79.5 (77.4-81.4) | - |
| Distilled MobileNetV3-S, blocks 0-11 (0.871 M) | 99.1 (98.5-99.6) | 86.3 (83.3-89.2) | 76.3 (67.8-84.3) | 77.6 (75.4-79.6) | - |

NIH columns: children (under 18) and adults in the official NIH ChestX-ray14 test split. Read them with care: NIH labels are mined from report text and are noisy for pneumonia, the children's test set is small (wide intervals), and RAD-DINO (the teacher), EmbeddingGemma and the Google models were pretrained on ChestX-ray14, so these are not independent tests.

- No Google probe was clearly better than the RAD-DINO probe on VinDr-PCXR (paired differences: MedSigLIP: no clear difference; CXR Foundation ELIXR-C: no clear difference; CXR Foundation ELIXR-B: no clear difference).
- Used zero-shot (no labels), 6 of 6 scores were clearly below the distilled 0.87 M-parameter MobileNet on VinDr-PCXR. Asking MedGemma a yes-or-no question was the weakest approach.

## Caveats

- Inputs were 448 px (NIH 224 px), not the 1,024 px Google recommends for CXR Foundation; MedGemma ran in 4-bit; prompts were fixed, not tuned. Each choice may understate these models.
- The comparisons with our distilled models were added after the results were seen (exploratory).
- The Google models are used under the Health AI Developer Foundations terms; no Google weights or embeddings are published here, and none was used as a teacher.

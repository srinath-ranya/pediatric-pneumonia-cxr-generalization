# 03. Training on several hospitals, and distillation

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

**Question.** Does adding a second and third source of training data fix the external gap, and does a foundation-model teacher help small models?

**Code.** `code/scripts/cxr_threesite.py`, `code/scripts/cxr3_distill.py` (each script's docstring holds its rules, fixed before the run).

**Result files** (aggregates, not in this repository): `cxr_threesite_20261222-194954.json`, `cxr3_distill_20261223-080933.json`.

## Training data (ConvNeXt-Tiny, 3-seed ensembles, 224 px)

| Training set | Kermany AUC | VinDr-PCXR AUC | NIH children AUC | NIH adults AUC |
| --- | --- | --- | --- | --- |
| Kermany + VinDr-PCXR | 98.2 (97.3-99.0) | 84.8 (81.7-87.9) | 68.9 (61.6-76.0) | 66.9 (64.5-69.3) |
| + NIH children | 98.2 (97.1-99.1) | 85.1 (81.9-88.3) | 65.9 (57.2-75.1) | 68.6 (65.9-71.1) |
| + all NIH (children and adults) | 98.4 (97.4-99.2) | 86.0 (82.8-89.1) | 73.6 (66.0-81.2) | 76.3 (74.0-78.4) |

## Distillation from a frozen RAD-DINO probe (three-site training set)

The teacher is a logistic-regression probe on frozen RAD-DINO features (VinDr-PCXR AUC 87.1 (84.3-89.9)). Students learn from its soft labels.

| Student | Without teacher, VinDr-PCXR | With teacher, VinDr-PCXR | Difference [95% CI] | With teacher, NIH children | With teacher, NIH adults |
| --- | --- | --- | --- | --- | --- |
| ConvNeXt-Tiny | 86.0 (82.8-89.1) | 88.1 (85.1-90.9) | +2.2 [+0.6, +3.8] (higher) | 80.1 (73.2-86.9) | 79.5 (77.4-81.5) |
| ResNet-50 | 86.5 (83.3-89.4) | 87.6 (84.6-90.5) | +1.1 [-0.5, +2.6] (no clear difference) | 76.5 (68.0-85.4) | 77.4 (75.1-79.3) |
| ResNet-34 | 85.0 (81.7-88.2) | 87.7 (84.7-90.6) | +2.7 [+1.1, +4.4] (higher) | 78.2 (70.5-85.9) | 78.4 (76.2-80.5) |
| ResNet-18 | 85.8 (82.5-88.8) | 87.5 (84.4-90.3) | +1.7 [+0.1, +3.3] (higher) | 77.4 (69.1-85.7) | 78.7 (76.6-80.7) |

NIH columns: children (under 18) and adults in the official NIH ChestX-ray14 test split. Read them with care: NIH labels are mined from report text and are noisy for pneumonia, the children's test set is small (wide intervals), and RAD-DINO (the teacher), EmbeddingGemma and the Google models were pretrained on ChestX-ray14, so these are not independent tests.

- A second pediatric hospital in training closes much of the gap at VinDr-PCXR.
- Adding all NIH films moves VinDr-PCXR little (84.8 to 86.0) but raises the NIH scores (adults 66.9 to 76.3), as expected once NIH is part of training.
- Every model is weakest on NIH (AUC 65.9-80.1 in these tables), well below its Kermany and VinDr-PCXR scores.
- Distilled students match or beat their teacher's features at a fraction of the cost.

## Caveats

- The VinDr-PCXR test split was used in earlier studies, so these are no longer strictly external results; a third pediatric hospital is needed.
- RAD-DINO was pretrained on public adult data that include NIH ChestX-ray14, so NIH results built on it are not independent.
- Several of the one- to two-point distillation gains do not survive multiple-testing correction (see note 09).

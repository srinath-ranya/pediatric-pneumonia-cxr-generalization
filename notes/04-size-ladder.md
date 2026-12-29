# 04. How small can the model be?

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

**Question.** With the three-site data and the RAD-DINO teacher, what is the smallest model that keeps accuracy?

**Code.** `code/scripts/cxr3_size.py` (each script's docstring holds its rules, fixed before the run).

**Result files** (aggregates, not in this repository): `cxr3_size_20261226-232240.json`.

| Model | Parameters (M) | Kermany AUC | VinDr-PCXR AUC | NIH children AUC | NIH adults AUC | VinDr-PCXR, no teacher |
| --- | --- | --- | --- | --- | --- | --- |
| ConvNeXt-Tiny | 27.822 | 99.5 (99.0-99.8) | 88.1 (85.1-90.9) | 80.1 (73.2-86.9) | 79.5 (77.4-81.5) | - |
| ResNet-18 | 11.178 | 99.4 (99.0-99.7) | 87.5 (84.4-90.3) | 77.4 (69.1-85.7) | 78.7 (76.6-80.7) | - |
| MobileNetV3-Small | 1.521 | 99.1 (98.6-99.6) | 85.9 (82.8-88.8) | 77.3 (69.4-84.6) | 77.6 (75.4-79.7) | 83.2 (79.8-86.4) |
| MobileNetV3-S, blocks 0-11 | 0.871 | 99.1 (98.5-99.6) | 86.3 (83.3-89.2) | 76.3 (67.8-84.3) | 77.6 (75.4-79.6) | 83.8 (80.6-86.8) |
| ResNet-18 to layer 2 | 0.683 | 99.3 (98.7-99.7) | 86.0 (82.8-89.0) | 74.5 (65.4-83.2) | 76.7 (74.6-78.8) | 85.5 (82.3-88.6) |
| Small CNN, width 16 | 0.294 | 98.9 (98.1-99.5) | 82.7 (79.3-86.1) | 72.9 (65.3-80.2) | 73.4 (71.1-75.7) | 79.4 (75.7-83.1) |
| MobileNetV3-S, blocks 0-8 | 0.191 | 98.9 (98.2-99.5) | 84.0 (80.8-87.1) | 73.0 (64.1-81.9) | 76.3 (74.0-78.5) | 82.6 (79.1-85.8) |
| Small CNN, width 8 | 0.074 | 98.4 (97.5-99.2) | 80.5 (76.9-84.1) | 71.3 (63.2-79.1) | 72.9 (70.5-75.3) | 77.7 (73.9-81.4) |
| Small CNN, width 4 | 0.019 | 97.0 (95.7-98.2) | 76.2 (72.4-80.1) | 69.2 (62.6-75.6) | 71.1 (68.7-73.5) | 75.3 (71.4-79.2) |
| MobileNetV3-S, blocks 0-3 | 0.011 | 95.9 (94.2-97.4) | 74.5 (70.6-78.5) | 68.8 (61.4-75.6) | 68.2 (65.5-70.8) | 73.9 (70.0-78.1) |

NIH columns: children (under 18) and adults in the official NIH ChestX-ray14 test split. Read them with care: NIH labels are mined from report text and are noisy for pneumonia, the children's test set is small (wide intervals), and RAD-DINO (the teacher), EmbeddingGemma and the Google models were pretrained on ChestX-ray14, so these are not independent tests.

- About one million parameters is the floor: models of 0.7-1.5 M parameters lose one to two AUC points against ResNet-18 (11.2 M); below 0.2 M the loss grows quickly.
- On the Kermany test every distilled model, down to 11,000 parameters, stays above AUC 95, so that benchmark cannot show the floor.

## Caveats

- One training recipe and one teacher; a different recipe could move the floor.
- The comparisons against ResNet-18 use the reused VinDr-PCXR test split (note 09).

# 01. The Kermany benchmark, cleaned and reproduced

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

**Question.** How much of the published accuracy on the Kermany pediatric pneumonia benchmark survives once its duplicates and patient overlap are removed?

**Code.** `code/scripts/build_pediatric_cxr.py`, `code/scripts/pcxr_reproduce.py` (each script's docstring holds its rules, fixed before the run).

**Result files** (aggregates, not in this repository): `pcxr_reproduction_20261125-193513.json`, `seg_descriptive_20261229-145544.json`.

## What we did

- Kermany et al. distributed 5,856 pediatric chest radiographs (Guangzhou, China). We removed 32 exact duplicates and 453 images whose patient also appears in the test split, keeping 5,371, and re-split by patient.
- We re-ran the original method (frozen ImageNet Inception-v3 features, retrained top layer) three times on the original split and on the cleaned split.

## Results

| | Accuracy | Sensitivity | Specificity | AUC |
| --- | --- | --- | --- | --- |
| Original study, as published | 92.8 | 93.2 | 90.1 | not reported |
| Our reproduction, original split (checkpoint chosen on test) | 82.7 | 98.2 | 56.8 | 93.6 |
| Our reproduction, cleaned split (checkpoint chosen on validation) | 81.9 | 98.4 | 54.1 | 92.2 |

- The published specificity was not reproduced: the frozen-feature method flags most normal films as pneumonia (54.1% specificity on the cleaned split).
- **Image size alone** (width, height and aspect ratio, random forest) predicts pneumonia vs normal with AUC 87.7 on the cleaned test split. Any model that sees the raw film can use this shortcut.

## Caveats

- Patient grouping is inferred from file names; normal films cannot be linked to a patient's pneumonia films.
- Labels are the distributed folder labels; no film was re-graded.

# 06. Do lung crops help?

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

**Question.** Does cropping each film to the lungs, to remove text, markers and body outside the chest, improve external accuracy?

**Code.** `code/scripts/cxr3_lungcrop.py`, `code/scripts/cxr3_lungcrop_ours.py` (each script's docstring holds its rules, fixed before the run).

**Result files** (aggregates, not in this repository): `cxr3_lungcrop_20261224-181041.json`, `cxr3_lungcrop_ours_20261226-174519.json`.

| Comparison (ResNet-18, three-site training) | VinDr-PCXR AUC difference [95% CI] | Kermany |
| --- | --- | --- |
| Crop minus full film, no teacher | -2.5 [-5.0, -0.3] (lower) | +0.9 [+0.2, +1.6] (higher) |
| Crop minus full film, with teacher | -1.4 [-3.0, +0.1] (no clear difference) | +0.2 [-0.0, +0.4] (no clear difference) |
| Pediatric-segmenter crop minus adult-segmenter crop | -0.7 [-2.7, +1.2] (no clear difference) | +0.1 [-0.1, +0.3] (no clear difference) |

- Crops did not raise external accuracy; without a teacher they lowered it.
- The crop box itself carries the label: its geometry alone predicts Kermany pneumonia with AUC 70.4 (66.4-74.4). Pneumonia films are framed more tightly around the chest (note 08).

## Caveats

- One architecture (ResNet-18) and one crop margin were tested.

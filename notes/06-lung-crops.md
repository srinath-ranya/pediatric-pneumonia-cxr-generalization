# 06. Do lung crops help?

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

**Question.** Does cropping each film to the lungs, to remove text, markers and body outside the chest, improve external accuracy? And does a better, pediatric segmenter (pedlung, note 07) make the crops work?

**Code.** `code/scripts/cxr3_lungcrop.py`, `code/scripts/cxr3_lungcrop_ours.py` (each script's docstring holds its rules, fixed before the run).

**Result files** (aggregates, not in this repository): `cxr3_lungcrop_20261224-181041.json`, `cxr3_lungcrop_ours_20261226-174519.json`.

**What a crop is.** A lung segmenter finds both lungs; the film is cut to the box around them plus 5% on each side, then resized. Everything inside the box is kept (heart, spine, ribs, part of the abdomen). Models were trained on crops of Kermany, VinDr-PCXR and NIH training films (three-site training, note 03) and tested on crops. Two segmenters made the boxes: an adult-trained one (TorchXRayVision PSPNet) and pedlung, our pediatric segmenter.

## Short answer

| Comparison (ResNet-18, three-site training) | VinDr-PCXR AUC difference [95% CI] | Kermany |
| --- | --- | --- |
| Adult-segmenter crop minus full film, no teacher | -2.5 [-5.0, -0.3] (lower) | +0.9 [+0.2, +1.6] (higher) |
| Adult-segmenter crop minus full film, with teacher | -1.4 [-3.0, +0.1] (no clear difference) | +0.2 [-0.0, +0.4] (no clear difference) |
| pedlung crop minus adult-segmenter crop, no teacher | -0.7 [-2.7, +1.2] (no clear difference) | +0.1 [-0.1, +0.3] (no clear difference) |
| pedlung crop minus full film, no teacher | -3.2 [-5.7, -0.8] (lower) | +1.0 [+0.2, +1.7] (higher) |

- Crops did not raise accuracy at the other hospital (VinDr-PCXR); several lowered it. On Kermany, the hospital most models already score about 98-99 on, crops gave small gains.
- A better segmenter did not change that: pedlung crops and adult-segmenter crops were never clearly different.

## Full results with pedlung crops

AUC (%) of 3-seed ensembles, 95% CI in brackets for differences (2,000 paired bootstrap resamples; patients for NIH). *Teacher*: distilled from the frozen RAD-DINO probe (note 03).

| Model | Teacher | Test set | Full film | Adult-segmenter crop | pedlung crop | pedlung minus adult | pedlung minus full |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | no | VinDr-PCXR | 85.8 | 83.2 | 82.6 | -0.7 [-2.7, +1.2] no clear difference | -3.2 [-5.7, -0.8] lower |
| ResNet-18 | no | Kermany | 98.2 | 99.1 | 99.2 | +0.1 [-0.1, +0.3] no clear difference | +1.0 [+0.2, +1.7] higher |
| ResNet-18 | no | NIH children | 74.9 | 74.1 | 75.2 | +1.1 [-3.5, +4.6] no clear difference | +0.3 [-3.9, +4.1] no clear difference |
| ResNet-18 | no | NIH adults | 76.3 | 76.1 | 76.0 | -0.1 [-1.0, +0.8] no clear difference | -0.3 [-1.3, +0.7] no clear difference |
| ResNet-18 | yes | VinDr-PCXR | 87.5 | 86.1 | 85.5 | -0.5 [-1.5, +0.4] no clear difference | -1.9 [-3.7, -0.4] lower |
| ResNet-18 | yes | Kermany | 99.4 | 99.6 | 99.6 | +0.0 [-0.1, +0.1] no clear difference | +0.2 [+0.0, +0.4] higher |
| ResNet-18 | yes | NIH children | 77.4 | 76.4 | 78.0 | +1.6 [-0.9, +4.3] no clear difference | +0.6 [-3.2, +4.1] no clear difference |
| ResNet-18 | yes | NIH adults | 78.7 | 77.6 | 77.7 | +0.2 [-0.5, +0.7] no clear difference | -1.0 [-1.9, -0.2] lower |
| ConvNeXt-Tiny | no | VinDr-PCXR | 86.0 | 85.3 | 83.8 | -1.5 [-3.1, +0.2] no clear difference | -2.2 [-4.9, +0.4] no clear difference |
| ConvNeXt-Tiny | no | Kermany | 98.4 | 99.5 | 99.4 | -0.1 [-0.3, +0.1] no clear difference | +1.1 [+0.3, +1.9] higher |
| ConvNeXt-Tiny | no | NIH children | 73.6 | 77.6 | 78.4 | +0.8 [-2.2, +3.6] no clear difference | +4.7 [+0.5, +8.8] higher |
| ConvNeXt-Tiny | no | NIH adults | 76.3 | 76.7 | 76.3 | -0.4 [-1.2, +0.3] no clear difference | -0.0 [-1.0, +1.1] no clear difference |
| ConvNeXt-Tiny | yes | VinDr-PCXR | 88.1 | 86.9 | 86.6 | -0.3 [-1.0, +0.5] no clear difference | -1.5 [-3.1, -0.1] lower |
| ConvNeXt-Tiny | yes | Kermany | 99.5 | 99.6 | 99.7 | +0.1 [-0.0, +0.2] no clear difference | +0.2 [+0.1, +0.5] higher |
| ConvNeXt-Tiny | yes | NIH children | 80.1 | 79.5 | 78.5 | -1.0 [-3.0, +0.7] no clear difference | -1.6 [-4.1, +0.4] no clear difference |
| ConvNeXt-Tiny | yes | NIH adults | 79.5 | 78.3 | 78.3 | -0.0 [-0.4, +0.4] no clear difference | -1.2 [-1.9, -0.5] lower |

- pedlung crop minus adult-segmenter crop: 0 clear differences in 16 test comparisons.
- pedlung crop minus full film at VinDr-PCXR: lower in 3 of 4 models, no clear difference in the rest. The one clear gain anywhere is ConvNeXt-Tiny without a teacher on NIH children, a small test set (49 pneumonia films from 21 children), which did not repeat with the teacher.
- Validation-set results are in the result file; pedlung and adult-segmenter crops were not clearly different there either.

## Why a better segmenter does not help: the box gives the label away

Without any classifier, the box's position and shape alone (and the lung area alone) predict pneumonia:

| Test set | Segmenter | Box geometry alone, AUC | Lung area alone, AUC |
| --- | --- | --- | --- |
| Kermany | adult (PSPNet) | 70.4 (66.4-74.4) | 61.2 (56.8-65.8) |
| Kermany | pedlung | 69.7 (65.6-73.7) | 55.1 (50.4-59.7) |
| VinDr-PCXR | adult (PSPNet) | 64.7 (60.4-68.9) | 64.3 (60.0-68.5) |
| VinDr-PCXR | pedlung | 63.7 (59.4-67.8) | 63.3 (59.0-67.6) |

pedlung weakens the lung-area signal on Kermany (it no longer misses lung filled in by pneumonia, note 07). The box geometry signal is the same with either segmenter at both hospitals: pneumonia and normal films are framed differently (note 08). That comes from how the films were taken, so better outlines cannot remove it.

## What was not tested

- **Lungs only.** We did not train on films with everything outside the pedlung outline blacked out. A lungs-only version was tested only with the adult segmenter and only for models trained on Kermany alone (shortcut study, `code/scripts/cxr_shortcut.py`): ResNet-18 scored 98.8 on Kermany but 75.1 at VinDr-PCXR (72.4 on full films, no clear difference), ConvNeXt-Tiny 99.4 and 73.9 (68.7 on full films, no clear difference). Blanking the body around the lungs left most of the gap between hospitals.
- Other crop margins.

## Caveats

- Two architectures (ResNet-18, ConvNeXt-Tiny) and one crop margin (5%).
- pedlung was trained on Kermany training and validation films, so its Kermany crops are not fully independent of the segmenter; the Kermany test films were held out from it.
- NIH labels are text-mined, and RAD-DINO (the teacher) was pretrained on NIH ChestX-ray14.

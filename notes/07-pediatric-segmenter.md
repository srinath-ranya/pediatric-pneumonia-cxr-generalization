# 07. A pediatric lung segmenter

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

**Question.** Adult lung segmenters miss diseased lung on children's films. Does a segmenter trained on pediatric outlines do better, and does it change classification?

**Code.** `pedlung/ (package) and code/scripts/autoseg_report.py` (each script's docstring holds its rules, fixed before the run).

**Result files** (aggregates, not in this repository): `autoseg_20261226-174540.json`.

Reference standard: V7 Labs' public lung outlines on the Kermany test films (n = 618). Dice is the overlap with the reference (1 = perfect).

| Segmenter | Median Dice (95% CI) | Films with Dice < 0.85 | Ours minus this, median Dice [95% CI] |
| --- | --- | --- | --- |
| Ours, pediatric (seed 0) | 0.969 (0.968-0.971) | 0.3% | - |
| PSPNet lungs | 0.917 (0.915-0.919) | 9.4% | +0.062 [+0.059, +0.066] |
| PSPNet lungs+heart | 0.891 (0.888-0.893) | 15.5% | +0.087 [+0.083, +0.090] |
| HybridGNet lungs | 0.803 (0.797-0.811) | 77.8% | +0.170 [+0.165, +0.175] |
| HybridGNet lungs+heart | 0.867 (0.862-0.870) | 36.4% | +0.109 [+0.106, +0.112] |
| MedSAM auto boxes | 0.814 (0.806-0.819) | 77.0% | +0.162 [+0.157, +0.168] |
| MedSAM oracle boxes | 0.821 (0.815-0.829) | 70.4% | +0.158 [+0.152, +0.164] |

- The pediatric segmenter fixes the adult segmenter's misses, mostly in diseased lung behind the heart.
- It does not change downstream classification accuracy (note 06).
- The package, CLI and model card are in `pedlung/`; weights are release assets (see WEIGHTS.md).

## Caveats

- The reference outlines are one annotation source (V7 Labs), not independent radiologists, and their convention appears to include the left lung behind the heart (note 08); other masks will differ there.
- Trained and tested on one hospital's films; outlines for other sites are not available.

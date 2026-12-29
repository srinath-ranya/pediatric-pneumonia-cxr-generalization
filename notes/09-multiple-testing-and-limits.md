# 09. Multiple testing and overall limitations

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

**Question.** How many of the reported differences survive correction for multiple testing, and what limits all of these results?

**Code.** `code/scripts/cxr_multiplicity.py` (each script's docstring holds its rules, fixed before the run).

**Result files** (aggregates, not in this repository): `cxr_multiplicity_20261224-182042.json`.

## Multiple testing

Of 875 paired comparisons across the chest X-ray studies, 416 had 95% intervals excluding zero. 349 survive Benjamini-Hochberg correction and 208 survive Holm correction. The large effects (the external gap, multi-site training) stand; some one- to two-point differences, including several distillation gains, do not survive the stricter correction.

## Limitations that apply to every note

- **No independent external test remains.** The VinDr-PCXR test split has been used repeatedly; a third pediatric hospital is needed to confirm any of the multi-site results.
- **Labels.** Kermany labels are folder labels, VinDr-PCXR and NIH labels follow their own definitions, and none was re-graded by us.
- **Pretraining overlap.** RAD-DINO, EmbeddingGemma and the Google models were pretrained on public adult chest radiographs that include NIH ChestX-ray14; some model cards list VinDr-Mammo (same provider as VinDr-PCXR). No card we read names VinDr-PCXR or VinDr-CXR, but unnamed sources cannot be checked.
- **Thresholds do not travel.** On VinDr-PCXR no threshold gave both 95% sensitivity and 50% specificity; each site would need its own operating point.
- **Exploratory parts.** Comparisons added after results were seen are marked as exploratory in their notes.
- **Not used:** VinDr-CXR and the VinBigData competition data.

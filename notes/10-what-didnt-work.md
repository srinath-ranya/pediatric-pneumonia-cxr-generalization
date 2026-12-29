# 10. What didn't work

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

**Question.** Which ideas, including some we expected to work, failed or made no clear difference?

**Code.** `see the note linked in each item` (each script's docstring holds its rules, fixed before the run).

**Result files** (aggregates, not in this repository): `pcxr_external_vindr_20261221-075639.json`, `cxr3_lungcrop_20261224-181041.json`, `cxr3_lungcrop_ours_20261226-174519.json`, `cxr_threesite_20261222-194954.json`, `cxr_multiplicity_20261224-182042.json`, `pcxr_reproduction_20261125-193513.json`.

Negative results are results. Each item links to its note; differences are paired bootstraps, and "no clear difference" means the 95% interval includes zero.

## Ideas that did not help

1. **Wavelet inputs (the project's starting idea).** On lung-cancer CT, the wavelet-input networks looked as good as ResNet-50 in cross-validation, but on the held-out scans they scored 77.6-84.3% against ResNet-50's 96.6% (12.3-19.0 points lower): cross-validation had rewarded recognising nearby slices of scans already seen. On pediatric X-rays, Haar-wavelet inputs gave no consistent gain at VinDr-PCXR (MobileNetV3-Small: 224 px 69.8, 112 px 67.0, Haar 1 level 66.7, 2 levels 65.2; ResNet-18: 224 px 72.4, 112 px 72.6, Haar 1 level 74.3, 2 levels 72.9; intervals overlap).
2. **Cropping to the lungs, even with our own pediatric segmenter** ([note 06](06-lung-crops.md)). Without a teacher, adult-segmenter crops lowered VinDr-PCXR AUC by -2.5 [-5.0, -0.3] (lower). Crops from pedlung, which outlines children's lungs far better (note 07), were no better than the adult crops (-0.7 [-2.7, +1.2], no clear difference; no clear difference in any of 16 test comparisons) and lowered VinDr-PCXR AUC against the full film by -3.2 [-5.7, -0.8] (lower; lower for 3 of 4 models). The crop box's shape alone predicts pneumonia (AUC about 70 on Kermany) with either segmenter. Blanking everything outside the lungs (tested with the adult segmenter, Kermany-trained models only) also left most of the gap between hospitals.
3. **Adding NIH children** to two-hospital training ([note 03](03-multisite-distillation.md)). VinDr-PCXR 84.8 to 85.1; NIH children 68.9 to 65.9. Only adding all NIH films (adults included) moved the NIH scores.
4. **A teacher for students trained on Kermany only.** MobileNetV3-Small, VinDr-PCXR, against training without a teacher: CNN teacher -0.2 [-2.3, +1.8] (no clear difference), vision-transformer teacher -1.2 [-3.1, +0.7] (no clear difference). In our runs, distillation helped only once the training data came from several hospitals.
5. **Bigger medical foundation models** ([note 05](05-google-foundation-models.md)). As frozen features, no Google model was clearly better than RAD-DINO (VinDr-PCXR, all 3 probes: no clear difference); zero-shot, 6 of 6 scores were clearly below a distilled 0.87 M-parameter model.
6. **Showing MedGemma 2 more of the image.** 1,120 image tokens instead of 280: VinDr-PCXR 66.3 to 73.4, but Kermany 83.2 to 79.6. No reliable gain.
7. **Models below about 0.2 million parameters** ([note 04](04-size-ladder.md)). With the same data and teacher, VinDr-PCXR AUC fell steeply; the Kermany test did not show it.

## Things that did not transfer

8. **The original study's accuracy** ([note 01](01-kermany-benchmark.md)). Re-running its method on the cleaned split gave specificity 54.1% against the published 90.1%.
9. **Thresholds.** A threshold set for 99% sensitivity on Kermany validation caught a median 13.2% (range 2.9-49.4%) of pneumonia films at VinDr-PCXR across 24 Kermany-trained models ([note 02](02-external-test.md)).
10. **Small gains under strict correction** ([note 09](09-multiple-testing-and-limits.md)). Of 416 clear differences, 208 do not survive Holm correction, including several one- to two-point distillation gains.

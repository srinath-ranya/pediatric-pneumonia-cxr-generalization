# 08. The datasets, described

> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use these models or results to make decisions about patients.

**Question.** Who and what is in each dataset, and what properties could a model exploit?

**Code.** `code/scripts/seg_descriptive_stats.py` (each script's docstring holds its rules, fixed before the run).

**Result files** (aggregates, not in this repository): `seg_descriptive_20261229-145544.json`.

Aggregates only. VinDr-PCXR counts below 5 would be shown as "<5"; no minimum or maximum of any per-person value is given.

## Kermany (Guangzhou, China)

| Split | Films | Patients | Pneumonia films |
| --- | --- | --- | --- |
| train | 4,181 | 2,369 | 2,997 |
| val | 572 | 322 | 408 |
| test | 618 | 426 | 387 |

- Film size differs by class: median 1,654 x 1,323 px for normal and 1,120 x 752 px for bacterial pneumonia.
- In the test split, 240 bacterial-pneumonia films come from 77 patients (231 normal films from 224), so that class rests on few children.
- No age or sex is provided per film.

## V7 Labs lung outlines on Kermany

- 5,366 cleaned Kermany films have lung outlines. V7's own diagnosis tag agrees with the folder label on 5,305; 61 have no tag; none disagree.
- Lung area, % of the image: normal 30.5 (27.0-33.8), bacterial 33.6 (29.6-37.7), viral 35.7 (31.9-39.2).
- **Framing shortcut:** the box around the lungs spans 71% of the image height on normal films and 85% on pneumonia films; a crop box can carry the diagnosis even with perfect outlines.
- The patient's left outline is larger than the right (median right/left area ratio 0.94): it is taller and reaches lower, and the outlines appear not to exclude the lung behind the heart.

## VinDr-PCXR (Vietnam; PhysioNet, restricted)

- 7,135 films used (pneumonia or no finding). Median age 1.0 years (IQR 0.5-3.0); age missing for 260.
- Sex: female 2,913, male 4,180, other or unrecorded 42.
- View position is not recorded in the DICOM headers.

## NIH ChestX-ray14 (USA)

- Training and validation: 2,818 films of children (median age 12) and 48,558 of adults.
- Official test: 438 films of children (median age 12) and 9,978 of adults.

## Caveats

- Kermany patient identity is inferred from file names.
- NIH labels are text-mined from reports and noisy for pneumonia.

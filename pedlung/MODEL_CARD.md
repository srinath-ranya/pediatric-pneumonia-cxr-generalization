# Model card: pedlung v0.1 (seed 0)

**Research use only. Not a medical device. Not validated for clinical use.**

## What it does

Segments the two lung fields on a frontal pediatric chest radiograph. Outputs a mask for the patient's right lung and one
for the left lung, the lung bounding box, a chest (rib-cage) box derived from the lung box, and quality-control checks.

## Model

- U-Net decoder on a ResNet-34 encoder, 24.4 M parameters, 2 sigmoid outputs, input 1 x 256 x 256 grayscale in [0, 1].
- Weights: `weights/pedlung_v0.1_seed0.pt` (state dict, fp32, 97.9 MB). SHA-256 in `weights/SHA256SUMS`.
- Encoder initialised from torchvision's ImageNet ResNet-34 weights, then trained end to end.

## Training data

- Images: Kermany et al. 2018 pediatric chest X-rays (Guangzhou Women and Children's Medical Center; children aged
  1-5; normal, bacterial and viral pneumonia), CC BY 4.0. Exact duplicates removed and split by patient.
- Labels: V7 Labs lung outlines for the same images (Darwin JSON), CC BY 4.0. V7's "Lung" label covers the lung fields
  **including most of the heart shadow and the retrocardiac lung**; pedlung reproduces that convention. Regions marked
  "Ignore" in V7 were excluded from the loss.
- 5,366 matched images: train 4,176 / validation 572 / test 618 (`eval/kermany_v7_split.csv`, patient-grouped).
- Training: 40 epochs, AdamW, BCE + soft Dice, augmentation (rotation, scale, shift, gamma, contrast, noise, blur; no
  flips). Epoch chosen on validation Dice (seed 0: epoch 25, validation Dice 0.958).

## Results

Kermany test set (618 images, held out by patient), both lungs together, 224 x 224 grid, V7 "Ignore" excluded. Medians.

| Group | n | pedlung Dice | TorchXRayVision PSPNet Dice | Share with Dice < 0.85, pedlung / PSPNet |
| --- | --- | --- | --- | --- |
| All | 618 | 0.969 | 0.917 | 0.3% / 9.4% |
| Normal | 231 | 0.975 | 0.927 | |
| Bacterial pneumonia | 240 | 0.963 | 0.898 | 0% / 22.5% |
| Viral pneumonia | 147 | 0.971 | 0.919 | |

- Paired mean difference, pedlung minus PSPNet: +0.062 (95% CI 0.059 to 0.066).
- Seeds 1 and 2 (not released) reach the same validation Dice (0.958) and test Dice within 0.002.
- Pneumonia leakage: lower lung recall still predicts pneumonia with AUC 0.69 (PSPNet 0.73). pedlung reduces, but does
  not remove, the dependence of the outline on the diagnosis. Do not assume a pedlung crop is label-free.
- Other published models on the same 618 images (median Dice, all / normal / pneumonia):

| Model | All | Normal | Pneumonia | Low recall predicts pneumonia (AUC) |
| --- | --- | --- | --- | --- |
| pedlung (seed 0) | 0.969 | 0.975 | 0.966 | 0.69 |
| TorchXRayVision PSPNet, lungs | 0.917 | 0.927 | 0.909 | 0.73 |
| TorchXRayVision PSPNet, lungs + heart | 0.891 | 0.904 | 0.881 | |
| CheXmask HybridGNet, lungs | 0.803 | 0.836 | 0.785 | 0.72 |
| CheXmask HybridGNet, lungs + heart | 0.867 | 0.885 | 0.852 | 0.69 |
| MedSAM ViT-B, box from PSPNet lungs | 0.814 | 0.831 | 0.799 | 0.63 |
| MedSAM ViT-B, box from the reference (oracle) | 0.821 | 0.841 | 0.806 | 0.63 |

  The comparison favours pedlung, because it learned the V7 convention (lung field including the heart shadow) and
  the others did not. HybridGNet and MedSAM have high precision (median 0.95) but low recall against V7 (0.71 and 0.73).

Other sites (no reference outlines; anatomical plausibility only: both lungs present, each in one piece, correct sides,
total area 10-55% of the image):

| Group | pedlung pass | PSPNet pass |
| --- | --- | --- |
| VinDr-PCXR, under 1 year | 96.1% | 92.2% |
| VinDr-PCXR, 1-2 years | 97.8% | 96.0% |
| VinDr-PCXR, 3-5 years | 98.9% | 98.6% |
| VinDr-PCXR, 6+ years | 99.9% | 99.9% |
| NIH ChestX-ray14, 0-5 years | 59.1% | 49.4% |
| NIH ChestX-ray14, 6-11 years | 94.5% | 87.4% |
| NIH ChestX-ray14, 12-17 years | 97.8% | 96.2% |
| NIH ChestX-ray14, adults | 99.5% | 98.8% |

Passing these checks does not mean the outline is right. Many NIH films of children under 6 show much of the body,
which the area check catches.

## Chest box

Lung box widened by fixed shares of its size (left 3.8%, top 2.9%, right 4.4%, bottom 0.05%), the median offsets between
the lung box and the rib cage on 498 CT-derived radiographs. On 72 held-out CT-derived radiographs the box from exact
lungs reaches median IoU 0.937 with the rib-cage box, 0.920 from predicted lungs. Not yet checked against
hand-drawn boxes on real films.

## Quality control

`predict()` returns checks C1-C4 above and a consistency score: the lowest Dice between the prediction and predictions on
a shifted copy (about 7%) and two gamma-changed copies (0.7, 1.4). `qc["ok"]` requires C1-C4 and consistency >= 0.9.
On the Kermany test set every image passes (`ok` is never false there), so the flag is untested on in-distribution
failures. The consistency score still ranks them: Spearman 0.53 with Dice, and AUC 0.94 for picking out the 8 images
(1.3%) with Dice below 0.9. Median consistency is 0.994 (5th percentile 0.981). On other sites, see the plausibility
table above.

The packaged model, run from the raw public files on CPU, reproduces the research test: median per-image Dice
difference 0.0003, and at most 0.016.

## Speed

On a 20-thread desktop CPU (Intel 13th/14th generation, PyTorch 2.5.1), median seconds per image, measured while another
job was training on the same machine:

| Step | 1 thread | 20 threads |
| --- | --- | --- |
| One network pass | 0.27 | 0.20 |
| `predict()` without QC | 0.84 | 0.28 |
| `predict()` with QC (4 passes) | 2.41 | 0.67 |

## Limits

- One training hospital (Guangzhou), ages about 1-5, one label convention (V7, lung + heart). Infants under 1 year,
  older children, other hospitals, portable AP films, lines and tubes are less well covered.
- No expert pediatric reference exists for other sites; the plausibility checks are not accuracy.
- The outline still depends slightly on the diagnosis (see above). Any classifier that uses pedlung crops should be
  tested for this.
- Not tested on lateral films, adults (beyond the plausibility checks), or non-chest images; it will produce something
  for any input.

## Licences

Code: MIT (`LICENSE`). Weights: CC BY 4.0 (`WEIGHTS_LICENSE.md`), with attribution to Kermany et al. and V7 Labs.

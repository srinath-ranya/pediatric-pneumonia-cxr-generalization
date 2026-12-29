# Pediatric pneumonia on chest X-rays: do models hold up at other hospitals?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25757789.svg)](https://doi.org/10.5281/zenodo.25757789)
[![Model weights: release v0.2](https://img.shields.io/badge/model%20weights-release%20v0.2-0072B2)](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/tag/v0.2)

**A pneumonia model with AUC 97 at the hospital it learned from drops to AUC 72 at another hospital.** This
repository shows why that happens, what recovers most of the loss, and how small a model can be and still do the
job, with every number traceable to code and a pre-written rule.

> **Research only. Not a medical device and not tested for clinical use.** Do not use these models or results to
> make decisions about patients. The models have been checked on two pediatric hospitals' data, and the results
> show that accuracy does not carry over between hospitals without retraining.

![Near-perfect at home, much worse elsewhere](figures/summary.png)

## At a glance

| Question | Answer | Where |
| --- | --- | --- |
| Is the popular Kermany benchmark a good test? | No: it is too easy, and file properties alone predict the label | [note 01](notes/01-kermany-benchmark.md) |
| Do Kermany-trained models work at another hospital? | No: AUC 97-99 at home, 64-76 at VinDr-PCXR (Vietnam) | [note 02](notes/02-external-test.md) |
| What helps most? | Training on several hospitals plus a teacher: AUC 87.5 at VinDr-PCXR (with VinDr-PCXR training films included) | [note 03](notes/03-multisite-distillation.md) |
| How small can the model be? | About 1 M parameters: a 0.87 M model scores 86.3 | [note 04](notes/04-size-ladder.md) |
| Do large medical foundation models do better? | No clear gain as features; worse zero-shot | [note 05](notes/05-google-foundation-models.md) |
| Does cropping to the lungs help? | No, not even with our own pediatric segmenter | [note 06](notes/06-lung-crops.md) |

AUC is the area under the ROC curve for pneumonia vs normal, as a percentage: 50 is guessing, 100 is perfect.

## The story

**1. A benchmark that looks solved.** Classifiers trained on the Kermany pediatric chest X-ray dataset report
near-perfect accuracy. We rebuilt it without its leaks (exact duplicates, and the same child in both training and
test) and looked more closely.

**2. The files give the answer away.** On the cleaned test set, image size and shape alone predict pneumonia with
AUC 87.7, without looking at a single pixel's content. In the training split, normal films were also saved with
much lighter JPEG compression than pneumonia films (about 0.25 against 0.08 bytes per pixel), enough to separate
them almost perfectly there. Every model we distilled, down to 11,000 parameters, scores above 95 on the Kermany test set.
High scores on this benchmark say little about real-world performance.

**3. A second hospital.** Tested on VinDr-PCXR, children's chest X-rays from Vietnam that the models never saw,
Kermany-trained networks fall from AUC 97-99 to **64-76**.

**4. What recovers most of the loss.** Training on three sources (Kermany, VinDr-PCXR's training films and NIH
ChestX-ray14) and learning from a frozen RAD-DINO model as teacher gives a ResNet-18 with **AUC 87.5 on the
VinDr-PCXR test set**, in 11 MB with 8-bit weights. Because that hospital's own training films were used, this
shows the value of diverse training data, not generalisation to an unseen hospital; no fully independent test
remains ([note 09](notes/09-multiple-testing-and-limits.md)).

**5. How small can it go?** A distilled MobileNet with 0.87 M parameters scores 86.3. Models of 0.7-1.5 M
parameters lose only 1-2 points; below 0.2 M, accuracy falls steeply.

**6. Do large foundation models help?** Not here. Google's MedSigLIP, CXR Foundation and MedGemma were no better
than RAD-DINO as frozen features, and zero-shot they scored below the 0.87 M-parameter MobileNet.

## Try it yourself

| | What it does | Start here |
| --- | --- | --- |
| 🫁 **Demo** | Drop a child's chest X-ray into a web page that runs on your own computer. It outlines both lungs, checks its own answer, and shows the file properties that can leak labels. Sample films included; runs on an ordinary laptop CPU in under a second per film. | [demo/README.md](demo/README.md) |
| 🔎 **Shortcut test** | Point it at any image dataset (one folder per class). It tells you whether file size, image dimensions or compression alone predict the labels, before a model learns that instead of the disease. No GPU needed. | [tools/SHORTCUT_TEST.md](tools/SHORTCUT_TEST.md) |
| 🧰 **pedlung** | A lung segmenter for children's chest X-rays: Python package and command-line tool with built-in quality checks. On 618 held-out films, median Dice 0.97 against human outlines; an adult-trained segmenter scores 0.92. | [pedlung/README.md](pedlung/README.md) |

## Download the models

The trained weights are files attached to **[release v0.2](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/tag/v0.2)** (later releases hold only code and
text). Click a file name to download it. Each zip holds the seed files, a model card with results, its licence and
checksums.

| Model | Download | Licence |
| --- | --- | --- |
| pedlung, the pediatric lung segmenter (for the demo and `pedlung/`) | [pedlung_v0.1_seed0.pt](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/pedlung_v0.1_seed0.pt) (98 MB) | 🟢 Open |
| Headline model: ResNet-18, three-site training, distilled (AUC 87.5 on VinDr-PCXR) | [threesite-distilled-resnet18.zip](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-resnet18.zip) (202 MB) | 🟠 Research only |
| Smallest strong model: MobileNet, 0.87 M parameters (AUC 86.3) | [threesite-distilled-size-mnv3s_b12.zip](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-size-mnv3s_b12.zip) (11 MB) | 🟠 Research only |
| ResNet-18 trained on Kermany only (the model that drops to 72.4 at VinDr-PCXR) | [kermany-resnet18.zip](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/kermany-resnet18.zip) (67 MB) | 🟢 Open |

All 21 files (nine Kermany-only models, the ConvNeXt-Tiny and the full size ladder) with checksums:
[release v0.2](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/tag/v0.2). What each licence allows, and the full list: [WEIGHTS.md](WEIGHTS.md). Load a
package with `code/scripts/load_released.py` (its model card shows how).

## The figures

![Lung outlines: adult-trained vs pediatric segmenter](figures/example_films.png)

*Why a pediatric segmenter: the adult-trained one (orange) tends to leave out lung that pneumonia has filled in;
ours (blue) follows the human outlines more closely. Typical Kermany test films, chosen by a fixed rule (the median
improvement in each class), not the best cases. Films: Kermany et al., CC BY 4.0.*

![Models trained on one hospital fail at another](figures/external_gap.png)

*Each model's AUC on the Kermany test (China) and the VinDr-PCXR test (Vietnam). Orange: trained on Kermany only.
Blue: trained on three sources, including VinDr-PCXR training films, and distilled from RAD-DINO.*

![Size ladder](figures/size_ladder.png)

*VinDr-PCXR test AUC against model size: accuracy holds down to about one million parameters.*

![Google foundation models vs distilled models](figures/foundation_models.png)

*Large medical foundation models (with a trained classifier, or zero-shot) against our small distilled models.
Dashed line: the 0.87 M-parameter MobileNet.*

## What didn't work

Negative results save others time. In short (details and numbers: [notes/10](notes/10-what-didnt-work.md)):

- **Wavelet inputs**, the project's starting idea: on lung CT they looked as good as ResNet-50 in cross-validation
  but fell 12-19 points behind on held-out scans; on pediatric X-rays they gave no consistent gain.
- **Cropping to the lungs, even with our own pediatric segmenter.** Crops from `pedlung` were no better than
  crops from an adult segmenter and lowered accuracy at the other hospital: the crop box's shape alone predicts
  pneumonia, whichever segmenter draws it.
- **Bigger medical foundation models**, as features or zero-shot, and showing MedGemma more of the image.
- **Distillation from a single hospital's data**: the teacher helped only once training data came from several
  hospitals.
- **Thresholds and published accuracy did not transfer**, and several small gains do not survive strict
  multiple-testing correction.

## How the results were checked

- **Rules before results.** Every experiment's questions, metrics and decision thresholds were written into its
  script before it ran.
- **Uncertainty shown.** Results are three-seed ensembles with bootstrap 95% confidence intervals.
- **Multiple testing counted.** Of 875 paired comparisons, 416 had intervals excluding zero; 349
  survive Benjamini-Hochberg correction and 208 survive the stricter Holm correction. The large effects stand;
  some one- to two-point gains do not ([note 09](notes/09-multiple-testing-and-limits.md)).
- **Restricted data stays restricted.** Only aggregate numbers are published for VinDr-PCXR: no images, IDs or
  per-image outputs.

Full tables: [RESULTS.md](RESULTS.md). One short note per study, with its question, code, results and caveats:
[notes/](notes/README.md). New here? Read notes 01, 02 and 09 first.

## What is here

| Folder | Contents |
| --- | --- |
| `code/` | Training and evaluation scripts for every experiment (`code/scripts/`, each with its rules in the docstring), the wavelet-input model package (`code/wavescreen/`), the LCRP reproduction (`code/lcrp/`) |
| `pedlung/` | Pediatric lung-field segmenter v0.1: Python package, CLI, model card, evaluation script (weights: [release v0.2](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/tag/v0.2)) |
| `notes/` | Technical notes, one per study, generated from aggregate results |
| `demo/` | A local browser demo of the segmenter: drop in an X-ray, see the lung outlines and self-checks ([demo/README.md](demo/README.md)) |
| `tools/shortcut_test.py` | Shortcut test: can file properties alone (size, compression, format) predict your dataset's labels? ([guide](tools/SHORTCUT_TEST.md)) |
| `figures/` | Charts drawn from aggregate results only |
| `tools/check_release.py` | The pre-publish check run before every push |

## Getting started

**Just want to see it work?** Run the local demo: `pip install -e pedlung`, download the
[pedlung weights](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/pedlung_v0.1_seed0.pt) into `pedlung/weights/`, then
`python demo/app.py` and drop an X-ray into the page that opens (or press a sample button). It runs on an ordinary
laptop CPU in well under a second per film, and on a remote server through an SSH tunnel. Requirements and setup:
[demo/README.md](demo/README.md).

**Just want lung masks for pediatric chest X-rays?** Use the segmenter package: see [pedlung/README.md](pedlung/README.md)
(`pip install -e pedlung`, then `python -m pedlung images/ --out results`). Weights:
[pedlung_v0.1_seed0.pt](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/pedlung_v0.1_seed0.pt), into `pedlung/weights/`.

**Want the pneumonia models?** Download a package from [release v0.2](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/tag/v0.2) (see
[Download the models](#download-the-models)) and read its model card. The Open ones
(trained on Kermany only) allow commercial use with attribution; the research-only ones (trained with VinDr-PCXR)
are for scientific research only. Overview and conditions: [WEIGHTS.md](WEIGHTS.md).

**Have your own image dataset?** Before training on it, run the shortcut test:
`python tools/shortcut_test.py my_dataset` (one folder per class). It reports whether file properties alone, such as
image size or JPEG compression, can predict the labels, which is how a model scores well without looking at the
image. It needs only numpy, pillow and scikit-learn (pydicom for DICOM), no GPU. Guide: [tools/SHORTCUT_TEST.md](tools/SHORTCUT_TEST.md).

<details>
<summary><b>Reproducing the experiments</b> (click to open)</summary>

The work was run with Python 3.12, PyTorch 2.5.1 and torchvision 0.20.1 on one
8 GB NVIDIA laptop GPU; a CUDA GPU is needed for training, not for reading the results.

1. **Install.** Install PyTorch and torchvision for your system first ([pytorch.org](https://pytorch.org)), then:

   ```bash
   pip install -r code/requirements.txt
   ```

2. **Get the data** you need from the links in [DATA.md](DATA.md), under each dataset's own terms. The scripts treat
   `code/` as the project folder, so place (or link) each dataset there:

   | Folder | Contents | Needed for |
   | --- | --- | --- |
   | `code/datasets/Pediatric-CXR-raw/` | Kermany images, as downloaded: `train/`, `val/`, `test/` with `NORMAL/` and `PNEUMONIA/` | everything |
   | `code/datasets/V7-lung-outlines/darwin_json/` | V7 Labs lung outlines (JSON) | segmenter, crop studies, dataset notes |
   | `code/datasets/VinDr-PCXR/` | the PhysioNet download (`physionet.org/files/vindr-pcxr/1.0.0/`), with its CSV files and `SHA256SUMS.txt` also copied to this folder's top level | external test, multi-site training |
   | `code/datasets/ChestX-ray14/` | `Data_Entry_2017_v2020.csv`, `train_val_list.txt`, `test_list.txt`, `BBox_List_2017.csv`, `images/images_001/images/` ... `images_012/` | multi-site training |

   Data, model downloads (`code/models/`), runs (`code/runs/`) and generated reports stay out of git
   (`.gitignore`). Never commit VinDr-PCXR files or anything derived per image from them.

3. **Run the main chain.** Each script's docstring lists its rules, inputs, outputs and sub-commands; run from
   `code/`:

   ```bash
   cd code
   python scripts/build_pediatric_cxr.py                  # clean Kermany, patient-grouped split (seed 0)
   python scripts/pcxr_finetune.py train --exps resnet18-img224 --seeds 0,1,2
   python scripts/pcxr_finetune.py report
   python scripts/pcxr_external_vindr.py cache            # then: score, report (external test, note 02)
   python scripts/cxr_threesite.py split                  # then: train, report (multi-site, note 03)
   python scripts/cxr3_distill.py prep                    # then: raddino, teacher, train, report
   python scripts/cxr3_size.py train --stage 1            # then stages 2-3, cost, report (note 04)
   ```

4. **Settings you provide.**
   - `VINDR_INVERTED_IDS`: four VinDr-PCXR test images have inverted grey levels. Their IDs are restricted data and
     are not published; find them in your own copy (the `sheet` sub-command of `pcxr_external_vindr.py` makes
     contact sheets for checking) and set them, space-separated, before scoring.
   - Hugging Face models (RAD-DINO, EmbeddingGemma, Google's models) download to `code/models/hf/`. Google's
     Health AI Developer Foundations models require accepting their terms on Hugging Face first. CXR Foundation
     needs TensorFlow on Linux or WSL (`code/scripts/wsl_setup_cxr_foundation.sh`, with `WAVESCREEN_DATA` pointing
     to the project data folder).

Results will differ slightly from ours (GPU non-determinism, library versions); the notes report our runs.

</details>

## Data

No data is included. Every dataset is linked with its own terms in [DATA.md](DATA.md); download it yourself and
follow those terms. VinDr-PCXR is restricted (PhysioNet credentialed access): this repository holds only aggregate
results for it, no images, IDs or per-image outputs.

## Licences

- Code: MIT ([LICENSE](LICENSE)). Text and figures: CC BY 4.0 ([LICENSE-CONTENT.md](LICENSE-CONTENT.md)).
- Model weights: **what you may do depends on what each model learned from** ([WEIGHTS.md](WEIGHTS.md)):
  - 🟢 **Open, commercial use allowed** (CC BY 4.0): `pedlung` and models trained only on public data (Kermany, NIH).
  - 🟠 **Research only** ([Research-Only Model Licence](LICENSE-RESEARCH-WEIGHTS.md)): every model that saw VinDr-PCXR, including the headline
    distilled models.
  - ⛔ **Not released**: models taught by Google's EmbeddingGemma, and the lung-CT models trained on Kaggle images.

## Citation

Ranya S. *Pediatric pneumonia on chest X-rays: do models hold up at other hospitals?* Software, version
0.2.1. Zenodo; 2026. doi:[10.5281/zenodo.25757790](https://doi.org/10.5281/zenodo.25757790). All versions:
doi:[10.5281/zenodo.25757789](https://doi.org/10.5281/zenodo.25757789).

Machine-readable: [CITATION.cff](CITATION.cff). Preprints: links will be added here.

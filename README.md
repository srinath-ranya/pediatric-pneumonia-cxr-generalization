# Pediatric pneumonia on chest X-rays: do models hold up at other hospitals?

> **Research only. Not a medical device and not tested for clinical use.** Do not use these models or results to
> make decisions about patients. The models have been checked on two pediatric hospitals' data, and the results
> show that accuracy does not carry over between hospitals without retraining.

![Near-perfect at home, much worse elsewhere](figures/summary.png)

Pneumonia classifiers trained on the popular Kermany pediatric chest X-ray benchmark report near-perfect accuracy.
We rebuilt that benchmark without its leaks and asked whether such models work at other hospitals, what makes them
generalise, and how small they can be.

## Main findings

- **The benchmark is too easy.** After removing duplicates and patient overlap, image size alone still predicts
  pneumonia with AUC 87.7, and every model we distilled, down to 11,000 parameters, scores above 95 on it.
- **Models trained on one hospital fail at another.** Kermany-trained networks reach AUC 97-99 at home but
  64-76 on VinDr-PCXR, a pediatric dataset from Vietnam.
- **Diverse data is the biggest lever.** Training on three sources (Kermany, VinDr-PCXR, NIH ChestX-ray14) and
  distilling from a frozen RAD-DINO probe gives ResNet-18 AUC 87.5 on VinDr-PCXR, in 11 MB with 8-bit weights.
- **About one million parameters is the floor.** Distilled models of 0.7-1.5 M parameters lose 1-2 AUC points;
  below 0.2 M, accuracy falls steeply.
- **Bigger medical foundation models do not help here.** Google's MedSigLIP, CXR Foundation and MedGemma were no
  better than RAD-DINO as frozen features, and zero-shot they were worse than a distilled 0.87 M-parameter MobileNet.
- **Lung crops do not help**, and a pediatric lung segmenter we trained (`pedlung/`) fixes the adult segmenter's
  misses but not the shortcut the crop box carries.

![Lung outlines: adult-trained vs pediatric segmenter](figures/example_films.png)

*Typical Kermany test films (the median improvement in each class, not the best cases). Orange: an adult-trained
lung segmenter; blue: our pediatric segmenter. Films: Kermany et al., CC BY 4.0.*

![Models trained on one hospital fail at another](figures/external_gap.png)
![Size ladder](figures/size_ladder.png)
![Google foundation models vs distilled models](figures/foundation_models.png)

Every experiment's rules (questions, metrics, decision thresholds) were written into its script before it ran;
results are three-seed ensembles with bootstrap 95% confidence intervals, corrected for multiple testing where
stated. Tables: [RESULTS.md](RESULTS.md). One short note per study, with its question, code, results and caveats:
[notes/](notes/README.md); read notes 01, 02 and 09 first.

## What didn't work

Negative results, in short (details and numbers: [notes/10](notes/10-what-didnt-work.md)):

- **Wavelet inputs**, the project's starting idea: on lung CT they looked as good as ResNet-50 in cross-validation
  but fell 12-19 points behind on held-out scans; on pediatric X-rays they gave no consistent gain.
- **Cropping to the lungs**, even with a better pediatric segmenter.
- **Bigger medical foundation models**, as features or zero-shot, and showing MedGemma more of the image.
- **Distillation from a single hospital's data**: the teacher helped only once training data came from several hospitals.
- **Thresholds and published accuracy did not transfer**, and several small gains do not survive strict
  multiple-testing correction.

## What is here

| Folder | Contents |
| --- | --- |
| `code/` | Training and evaluation scripts for every experiment (`code/scripts/`, each with its rules in the docstring), the wavelet-input model package (`code/wavescreen/`), the LCRP reproduction (`code/lcrp/`) |
| `pedlung/` | Pediatric lung-field segmenter v0.1: Python package, CLI, model card, evaluation script (weights as a release asset) |
| `notes/` | Technical notes, one per study, generated from aggregate results |
| `figures/` | Charts drawn from aggregate results only |
| `tools/check_release.py` | The pre-publish check run before every push |

## Getting started

**Just want lung masks for pediatric chest X-rays?** Use the segmenter package: see [pedlung/README.md](pedlung/README.md)
(`pip install -e pedlung`, then `python -m pedlung images/ --out results`). Its weights are a release asset.

**Reproducing the experiments.** The work was run with Python 3.12, PyTorch 2.5.1 and torchvision 0.20.1 on one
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

## Data

No data is included. Every dataset is linked with its own terms in [DATA.md](DATA.md); download it yourself and
follow those terms. VinDr-PCXR is restricted (PhysioNet credentialed access): this repository holds only aggregate
results for it, no images, IDs or per-image outputs.

## Licences

- Code: MIT ([LICENSE](LICENSE)). Text and figures: CC BY 4.0 ([LICENSE-CONTENT.md](LICENSE-CONTENT.md)).
- Model weights: licence depends on the training data; see [WEIGHTS.md](WEIGHTS.md).

## Citation

See [CITATION.cff](CITATION.cff). Preprints: links will be added here.

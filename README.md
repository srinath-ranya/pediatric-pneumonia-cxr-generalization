# Pediatric pneumonia on chest X-rays: do models hold up at other hospitals?

> **Research only. Not a medical device and not tested for clinical use.** Do not use these models or results to
> make decisions about patients. The models have been checked on two pediatric hospitals' data, and the results
> show that accuracy does not carry over between hospitals without retraining.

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

![Models trained on one hospital fail at another](figures/external_gap.png)
![Size ladder](figures/size_ladder.png)
![Google foundation models vs distilled models](figures/foundation_models.png)

Every experiment's rules (questions, metrics, decision thresholds) were written into its script before it ran;
results are three-seed ensembles with bootstrap 95% confidence intervals, corrected for multiple testing where
stated. Tables: [RESULTS.md](RESULTS.md). One short note per study, with its question, code, results and caveats:
[notes/](notes/README.md); read notes 01, 02 and 09 first.

## What is here

| Folder | Contents |
| --- | --- |
| `code/` | Training and evaluation scripts for every experiment (`code/scripts/`, each with its rules in the docstring), the wavelet-input model package (`code/wavescreen/`), the LCRP reproduction (`code/lcrp/`) |
| `pedlung/` | Pediatric lung-field segmenter v0.1: Python package, CLI, model card, evaluation script (weights as a release asset) |
| `notes/` | Technical notes, one per study, generated from aggregate results |
| `figures/` | Charts drawn from aggregate results only |
| `tools/check_release.py` | The pre-publish check run before every push |

## Data

No data is included. Every dataset is linked with its own terms in [DATA.md](DATA.md); download it yourself and
follow those terms. VinDr-PCXR is restricted (PhysioNet credentialed access): this repository holds only aggregate
results for it, no images, IDs or per-image outputs.

## Licences

- Code: MIT ([LICENSE](LICENSE)). Text and figures: CC BY 4.0 ([LICENSE-CONTENT.md](LICENSE-CONTENT.md)).
- Model weights: licence depends on the training data; see [WEIGHTS.md](WEIGHTS.md).

## Citation

See [CITATION.cff](CITATION.cff). Preprints: links will be added here.

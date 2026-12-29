# Data sources

No data is distributed with this repository. Download each dataset from its source and follow its terms. The
licences below are as stated by the sources when we used them; check the source before use.

| Dataset | Used for | Source | Terms |
| --- | --- | --- | --- |
| Pediatric chest X-ray (Kermany et al., 2018) | Training, internal test | [Mendeley Data, doi:10.17632/rscbjbr9sj.2](https://data.mendeley.com/datasets/rscbjbr9sj/2) | CC BY 4.0 |
| VinDr-PCXR v1.0.0 | External test; training in the multi-site experiments | [PhysioNet](https://physionet.org/content/vindr-pcxr/1.0.0/) | PhysioNet Restricted Health Data License 1.5.0; credentialed access, data use agreement |
| NIH ChestX-ray14 | Children and adults as further test and training data | [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC) | Public; acknowledge the NIH Clinical Center and cite Wang et al. (2017) |
| V7 Labs lung outlines (COVID-19 X-ray dataset annotations) | Training the pediatric lung segmenter | [GitHub, v7labs/covid-19-xray-dataset](https://github.com/v7labs/covid-19-xray-dataset) | CC BY 4.0 |
| Lung-PET-CT-Dx | CT companion experiment | [TCIA, doi:10.7937/TCIA.2020.NNC2-0461](https://doi.org/10.7937/TCIA.2020.NNC2-0461) | CC BY 4.0 (TCIA data usage policy) |
| IQ-OTH/NCCD lung cancer dataset | CT audit | [Mendeley Data, bhmdr45bh2](https://data.mendeley.com/datasets/bhmdr45bh2) | CC BY 4.0 |
| Chest CT-Scan images (Kaggle) | Re-test of LCRP (Tawfeek et al., 2025) | [Kaggle, mohamedhanyyy/chest-ctscan-images](https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images) | See the Kaggle page |

VinDr-CXR (the adult dataset of the VinBigData Kaggle competition) was **not** used.

## Pretrained models

| Model | Source | Terms |
| --- | --- | --- |
| RAD-DINO | [Hugging Face, microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino) | MIT |
| TorchXRayVision weights | [mlmed/torchxrayvision](https://github.com/mlmed/torchxrayvision) | Apache 2.0 |
| ImageNet weights | torchvision, timm | as distributed |
| EmbeddingGemma for Biomedicine, MedSigLIP, CXR Foundation, MedGemma 1.5 and 2 | [Google Health AI Developer Foundations](https://developers.google.com/health-ai-developer-foundations) | HAI-DEF terms; evaluated only, no Google weights or embeddings here, and none used as a distillation teacher |

## Restricted data: what this repository does and does not contain

For VinDr-PCXR it contains code and aggregate results (AUCs, confidence intervals, paired differences). It does not
contain images, image IDs, split files, per-image labels, scores or predictions, or image galleries.

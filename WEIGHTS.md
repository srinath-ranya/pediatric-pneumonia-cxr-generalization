# Model weights: what you may do with each

Weights are published as release assets, not in the git tree. **What you may do with a model depends on what it
learned from.** Each released file is named in the release notes with its permission level below. If a model is not
in a release, it is not available.

| Level | You may | Which models | Why |
| --- | --- | --- | --- |
| 🟢 **Open** (CC BY 4.0) | Use, share and adapt, **including commercially**, with attribution to us and to the datasets in [DATA.md](DATA.md) | `pedlung` (the lung segmenter); models trained only on Kermany; models trained only on NIH ChestX-ray14, or on NIH then Kermany | Every input is public and permissively licensed |
| 🟠 **Research only** ([Research-Only Model Licence 1.0](LICENSE-RESEARCH-WEIGHTS.md)) | Use for **scientific research only**; share only under the same licence. Not for clinical use, not commercial, no attempt to identify any person or institution | Every model that saw VinDr-PCXR in training: the two-hospital and three-site models, the distilled three-site models (including the headline ResNet-18 and the 0.87 M MobileNet), the size ladder | VinDr-PCXR's licence (PhysioNet Restricted Health Data License 1.5.0) limits its use to scientific research |
| ⛔ **Not released** | | Models taught by Google's EmbeddingGemma; lung-CT models trained on the Kaggle Chest CT images; toy benchmarks and experimental runs | Google's Health AI Developer Foundations terms would follow them; the Kaggle dataset has no clear licence; no value to others |

## Released packages (v0.2)

Download from **[release v0.2](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/tag/v0.2)** (the release that carries the weight files; later releases are code
and text only). Click a file name below to download it.
Each zip holds the seed files of one published result, a model card (`MODEL_CARD.md`, with its results), its
licence (`LICENSE.md`), `model.json` and checksums. Load with `code/scripts/load_released.py` (see any model card).

| Package | What it is | Level |
| --- | --- | --- |
| [`pedlung_v0.1_seed0.pt`](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/pedlung_v0.1_seed0.pt) | Pediatric lung segmenter (use with `pedlung/`) | 🟢 Open |
| `kermany-<model>.zip`: [resnet50](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/kermany-resnet50.zip), [densenet121](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/kermany-densenet121.zip), [efficientnet_b0](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/kermany-efficientnet_b0.zip), [resnet18](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/kermany-resnet18.zip), [mobilenet_v3_small](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/kermany-mobilenet_v3_small.zip), [convnext_tiny](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/kermany-convnext_tiny.zip), [swin_tiny](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/kermany-swin_tiny.zip), [deit_small](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/kermany-deit_small.zip), [dinov2_small](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/kermany-dinov2_small.zip) | Pneumonia classifiers trained on Kermany only, 3 seeds each (note 02) | 🟢 Open |
| [`threesite-distilled-resnet18.zip`](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-resnet18.zip), [`threesite-distilled-convnext_tiny.zip`](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-convnext_tiny.zip) | The headline three-site distilled models, 9 seeds each (seeds 0-2 = the 3-seed results) (notes 03, 05) | 🟠 Research only |
| `threesite-distilled-size-<model>.zip`: [mnv3s](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-size-mnv3s.zip), [mnv3s_b12](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-size-mnv3s_b12.zip), [r18_l2](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-size-r18_l2.zip), [tiny16](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-size-tiny16.zip), [mnv3s_b9](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-size-mnv3s_b9.zip), [tiny8](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-size-tiny8.zip), [tiny4](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-size-tiny4.zip), [mnv3s_b4](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/threesite-distilled-size-mnv3s_b4.zip) | The size ladder, 3 seeds each; `mnv3s_b12` is the 0.87 M-parameter MobileNet (note 04) | 🟠 Research only |

We checked the released files by rescoring the Kermany test set from raw images with `load_released.py`. They
reproduce the published AUCs exactly (for example 97.29 for the Kermany-only ResNet-18).

Also worth knowing:

- No weights contain or reproduce training images.
- Most models start from ImageNet-pretrained weights (torchvision, timm). These are shared widely, but ImageNet's
  own terms are for non-commercial research; if you plan commercial use of an Open model, check this for yourself.
- The MobileViT model starts from Apple's ml-cvnets weights; it ships with Apple's licence notice.
- Distilled models learned from a RAD-DINO teacher (Microsoft, MIT licence; its card says research use, not clinical).
- None of these models is a medical device. Do not use them for decisions about patients.

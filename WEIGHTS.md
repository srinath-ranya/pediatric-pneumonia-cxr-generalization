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

Download from the repository's [Releases page](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases).
Each zip holds the seed files of one published result, a model card (`MODEL_CARD.md`, with its results), its
licence (`LICENSE.md`), `model.json` and checksums. Load with `code/scripts/load_released.py` (see any model card).

| Package | What it is | Level |
| --- | --- | --- |
| `pedlung_v0.1_seed0.pt` | Pediatric lung segmenter (use with `pedlung/`) | 🟢 Open |
| `kermany-<model>.zip` (resnet50, densenet121, efficientnet_b0, resnet18, mobilenet_v3_small, convnext_tiny, swin_tiny, deit_small, dinov2_small) | Pneumonia classifiers trained on Kermany only, 3 seeds each (note 02) | 🟢 Open |
| `threesite-distilled-resnet18.zip`, `threesite-distilled-convnext_tiny.zip` | The headline three-site distilled models, 9 seeds each (seeds 0-2 = the 3-seed results) (notes 03, 05) | 🟠 Research only |
| `threesite-distilled-size-<model>.zip` (mnv3s, mnv3s_b12, r18_l2, tiny16, mnv3s_b9, tiny8, tiny4, mnv3s_b4) | The size ladder, 3 seeds each; `mnv3s_b12` is the 0.87 M-parameter MobileNet (note 04) | 🟠 Research only |

We checked the released files by rescoring the Kermany test set from raw images with `load_released.py`. They
reproduce the published AUCs exactly (for example 97.29 for the Kermany-only ResNet-18).

Also worth knowing:

- No weights contain or reproduce training images.
- Most models start from ImageNet-pretrained weights (torchvision, timm). These are shared widely, but ImageNet's
  own terms are for non-commercial research; if you plan commercial use of an Open model, check this for yourself.
- The MobileViT model starts from Apple's ml-cvnets weights; it ships with Apple's licence notice.
- Distilled models learned from a RAD-DINO teacher (Microsoft, MIT licence; its card says research use, not clinical).
- None of these models is a medical device. Do not use them for decisions about patients.

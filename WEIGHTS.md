# Model weights: what you may do with each

Weights are published as release assets, not in the git tree. **What you may do with a model depends on what it
learned from.** Each released file is named in the release notes with its permission level below. If a model is not
in a release, it is not available.

| Level | You may | Which models | Why |
| --- | --- | --- | --- |
| 🟢 **Open** (CC BY 4.0) | Use, share and adapt, **including commercially**, with attribution to us and to the datasets in [DATA.md](DATA.md) | `pedlung` (the lung segmenter); models trained only on Kermany; models trained only on NIH ChestX-ray14, or on NIH then Kermany | Every input is public and permissively licensed |
| 🟠 **Research only** (CC BY-NC 4.0 + conditions) | Use for **scientific research only**. Not for clinical use, not commercial, no attempt to identify any person or institution | Every model that saw VinDr-PCXR in training: the two-hospital and three-site models, the distilled three-site models (including the headline ResNet-18 and the 0.87 M MobileNet), the size ladder | VinDr-PCXR's licence (PhysioNet Restricted Health Data License 1.5.0) limits its use to scientific research |
| ⛔ **Not released** | | Models taught by Google's EmbeddingGemma; lung-CT models trained on the Kaggle Chest CT images; toy benchmarks and experimental runs | Google's Health AI Developer Foundations terms would follow them; the Kaggle dataset has no clear licence; no value to others |

Also worth knowing:

- No weights contain or reproduce training images.
- Most models start from ImageNet-pretrained weights (torchvision, timm). These are shared widely, but ImageNet's
  own terms are for non-commercial research; if you plan commercial use of an Open model, check this for yourself.
- The MobileViT model starts from Apple's ml-cvnets weights; it ships with Apple's licence notice.
- Distilled models learned from a RAD-DINO teacher (Microsoft, MIT licence; its card says research use, not clinical).
- None of these models is a medical device. Do not use them for decisions about patients.

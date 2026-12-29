# Model weights

Weights are published as release assets, not in the git tree. The licence depends on the data a model was trained on.

| Models | Training data | Licence |
| --- | --- | --- |
| `pedlung` v0.1 (pediatric lung segmenter) and models trained on Kermany only | Public CC BY 4.0 data | CC BY 4.0, with attribution to the datasets in [DATA.md](DATA.md) |
| Models that saw VinDr-PCXR in training (two-hospital, three-site and distilled models) | Includes data under the PhysioNet Restricted Health Data License 1.5.0 | CC BY-NC 4.0 **plus**: research use only, not for clinical use, no attempt to identify any individual or institution |

No weights contain or distribute training images. Models trained with VinDr-PCXR are released for research only
because that dataset's licence limits its use to scientific research. No model distilled from a Google HAI-DEF model
exists in this project.

Which weights are released is listed with each release.

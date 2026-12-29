# Results

Aggregate results only. AUC is pneumonia vs normal, in %, with 95% bootstrap confidence intervals; differences are paired bootstraps. VinDr-PCXR numbers are aggregates over the official test split, as its licence allows. Full methods, every model and every comparison are in the article (preprint link to follow).

## 1. Kermany-trained models on another hospital

Fine-tuned on the leakage-free Kermany split, tested unchanged on VinDr-PCXR (Vietnam).

| Model | VinDr-PCXR AUC |
| --- | --- |
| ResNet-50 | 75.5 (71.6-79.2) |
| DenseNet-121 | 74.9 (70.7-78.8) |
| EfficientNet-B0 | 69.7 (65.4-73.9) |
| ResNet-18 | 72.4 (68.0-76.5) |
| MobileNetV3-Small | 69.8 (65.8-74.1) |
| ConvNeXt-Tiny | 68.7 (63.9-73.0) |
| Swin-Tiny | 70.3 (65.8-74.5) |
| DeiT-Small | 68.8 (64.2-73.1) |
| DINOv2-S | 69.4 (65.2-73.6) |

## 2. Three hospitals plus distillation, and the size ladder

Trained on Kermany + VinDr-PCXR + NIH ChestX-ray14 (3-seed ensembles, 224 px). NIH results are not independent of the RAD-DINO teacher, which was pretrained on NIH images.

| Model | Params (M) | Kermany | VinDr-PCXR | NIH children | NIH adults | VinDr-PCXR, no teacher |
| --- | --- | --- | --- | --- | --- | --- |
| ConvNeXt-Tiny | 27.822 | 99.5 (99.0-99.8) | 88.1 (85.1-90.9) | 80.1 (73.2-86.9) | 79.5 (77.4-81.5) | - |
| ResNet-18 | 11.178 | 99.4 (99.0-99.7) | 87.5 (84.4-90.3) | 77.4 (69.1-85.7) | 78.7 (76.6-80.7) | - |
| MobileNetV3-Small | 1.521 | 99.1 (98.6-99.6) | 85.9 (82.8-88.8) | 77.3 (69.4-84.6) | 77.6 (75.4-79.7) | 83.2 (79.8-86.4) |
| MobileNetV3-S, blocks 0-11 | 0.871 | 99.1 (98.5-99.6) | 86.3 (83.3-89.2) | 76.3 (67.8-84.3) | 77.6 (75.4-79.6) | 83.8 (80.6-86.8) |
| ResNet-18 to layer 2 | 0.683 | 99.3 (98.7-99.7) | 86.0 (82.8-89.0) | 74.5 (65.4-83.2) | 76.7 (74.6-78.8) | 85.5 (82.3-88.6) |
| Small CNN, width 16 | 0.294 | 98.9 (98.1-99.5) | 82.7 (79.3-86.1) | 72.9 (65.3-80.2) | 73.4 (71.1-75.7) | 79.4 (75.7-83.1) |
| MobileNetV3-S, blocks 0-8 | 0.191 | 98.9 (98.2-99.5) | 84.0 (80.8-87.1) | 73.0 (64.1-81.9) | 76.3 (74.0-78.5) | 82.6 (79.1-85.8) |
| Small CNN, width 8 | 0.074 | 98.4 (97.5-99.2) | 80.5 (76.9-84.1) | 71.3 (63.2-79.1) | 72.9 (70.5-75.3) | 77.7 (73.9-81.4) |
| Small CNN, width 4 | 0.019 | 97.0 (95.7-98.2) | 76.2 (72.4-80.1) | 69.2 (62.6-75.6) | 71.1 (68.7-73.5) | 75.3 (71.4-79.2) |
| MobileNetV3-S, blocks 0-3 | 0.011 | 95.9 (94.2-97.4) | 74.5 (70.6-78.5) | 68.8 (61.4-75.6) | 68.2 (65.5-70.8) | 73.9 (70.0-78.1) |

NIH columns: children (under 18) and adults in the official NIH ChestX-ray14 test split. Read them with care: NIH labels are mined from report text and are noisy for pneumonia, the children's test set is small, and RAD-DINO (the teacher), EmbeddingGemma and the Google models were pretrained on ChestX-ray14, so these are not independent tests.

## 3. Google's medical foundation models vs our distilled models

Frozen-feature classifiers were trained on the same three-site training set; zero-shot scores used no labels. MedGemma ran in 4-bit. Comparisons with the distilled models were added after the results were seen (exploratory, unadjusted).

| Model | Kermany | VinDr-PCXR | NIH children | NIH adults | VinDr-PCXR minus distilled ConvNeXt-Tiny | VinDr-PCXR minus distilled MobileNetV3-S (0.87 M) |
| --- | --- | --- | --- | --- | --- | --- |
| RAD-DINO probe (teacher's features) | 99.4 (98.9-99.7) | 87.1 (84.3-89.9) | 74.9 (67.1-83.5) | 78.1 (75.9-80.2) | -1.0 [-2.6, +0.5] | +0.8 [-1.0, +2.6] |
| EmbeddingGemma probe | 98.8 (97.9-99.4) | 86.8 (83.7-89.7) | 77.7 (71.9-85.0) | 80.1 (78.1-82.1) | -1.4 [-3.5, +0.8] | +0.5 [-2.0, +2.8] |
| MedSigLIP probe | 98.6 (97.9-99.3) | 84.9 (81.7-88.1) | 76.6 (70.6-82.4) | 78.7 (76.7-80.7) | -3.3 [-5.5, -1.1] | -1.4 [-3.8, +0.9] |
| CXR Foundation ELIXR-C probe | 97.4 (96.1-98.5) | 85.9 (82.9-89.0) | 71.2 (64.2-77.4) | 75.0 (72.6-77.2) | -2.2 [-4.4, -0.2] | -0.4 [-2.7, +1.9] |
| CXR Foundation ELIXR-B probe | 98.4 (97.6-99.2) | 85.1 (82.0-88.1) | 71.3 (63.3-78.8) | 74.0 (71.5-76.4) | -3.1 [-5.3, -0.7] | -1.2 [-3.4, +1.1] |
| EmbeddingGemma, zero-shot | 95.9 (94.4-97.2) | 83.0 (79.8-86.0) | 80.0 (74.2-85.8) | 79.1 (76.8-81.2) | -5.2 [-7.9, -2.6] | -3.3 [-6.2, -0.5] |
| MedSigLIP, zero-shot | 96.0 (94.5-97.3) | 80.3 (76.9-83.5) | 80.6 (75.1-86.2) | 77.2 (75.0-79.3) | -7.8 [-11.0, -4.8] | -6.0 [-9.2, -3.0] |
| CXR Foundation, zero-shot | 97.6 (96.4-98.7) | 78.7 (74.9-82.7) | 76.1 (68.6-82.6) | 73.0 (70.5-75.3) | -9.5 [-13.2, -5.9] | -7.6 [-11.4, -3.9] |
| MedGemma 1.5 4B, zero-shot | 89.9 (87.3-92.3) | 78.6 (74.8-81.9) | 77.8 (71.5-84.1) | 77.2 (74.9-79.4) | -9.6 [-13.2, -6.1] | -7.7 [-11.4, -4.2] |
| MedGemma 2 E4B, 1,120 tokens, zero-shot | 79.6 (76.0-83.2) | 73.4 (69.4-77.5) | not run | not run | -14.7 [-19.1, -10.2] | -12.9 [-17.2, -8.3] |
| MedGemma 2 E4B, 280 tokens, zero-shot | 83.2 (80.0-86.3) | 66.3 (61.5-70.8) | 74.9 (66.8-82.5) | 71.7 (69.2-74.1) | -21.8 [-27.2, -16.9] | -20.0 [-25.2, -15.1] |
| Distilled ConvNeXt-Tiny (27.8 M) | 99.5 (99.1-99.8) | 88.1 (85.2-90.9) | 79.4 (72.0-86.7) | 79.5 (77.4-81.4) | - | - |
| Distilled ResNet-18 (11.2 M) | 99.4 (99.0-99.8) | 87.9 (84.9-90.8) | 77.3 (69.2-85.6) | 78.7 (76.5-80.7) | - | - |
| Distilled MobileNetV3-Small (1.52 M) | 99.1 (98.6-99.6) | 85.9 (82.8-88.8) | 77.3 (69.4-84.6) | 77.6 (75.4-79.7) | - | - |
| Distilled MobileNetV3-S, blocks 0-11 (0.871 M) | 99.1 (98.5-99.6) | 86.3 (83.3-89.2) | 76.3 (67.8-84.3) | 77.6 (75.4-79.6) | - | - |

NIH columns: children (under 18) and adults in the official NIH ChestX-ray14 test split. Read them with care: NIH labels are mined from report text and are noisy for pneumonia, the children's test set is small, and RAD-DINO (the teacher), EmbeddingGemma and the Google models were pretrained on ChestX-ray14, so these are not independent tests.

Google's models are used under the Health AI Developer Foundations terms; only our evaluation results are published here, no Google weights or embeddings.

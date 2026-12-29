# Research-Only Model Licence, version 1.0

Copyright (c) 2026 Srinath Ranya

This licence applies to the model weights marked **Research only** in the pediatric-pneumonia-cxr-generalization
repository (https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization) and its release assets (the
"Model"). It also applies to any **Derivative**: any fine-tuned, distilled, quantised, pruned, merged or otherwise
modified version of the Model, and any model trained on the Model's outputs in order to reproduce its behaviour.

**In short:** use it for scientific research, credit it, pass these terms on, never use it on patients, and never
try to identify anyone.

## 1. What you may do

You may use, copy, study, modify and share the Model and Derivatives, free of charge, **only for Scientific
Research**, and only under the conditions below.

**Scientific Research** means investigation that aims to produce knowledge that can be shared, including academic
research, teaching, and reproducing or checking published results. Publishing papers, results, figures and code
from work that uses the Model is allowed.

## 2. What you may not do

1. **No commercial use.** You may not sell, rent or license the Model or a Derivative, offer it as part of a paid
   or commercial product or service, or use it to develop a commercial product or service.
2. **No clinical use.** You may not use the Model, a Derivative or their outputs for the diagnosis, treatment,
   triage or screening of any person, or for any decision about a person's care. The Model is not a medical device
   and has not been tested for clinical use.
3. **No re-identification.** You may not use the Model, a Derivative or their outputs to identify, or try to
   identify, any person or institution, or to recover or reconstruct any training image or record.
4. **No other unlawful use.** You must comply with the laws that apply to you.

## 3. Sharing

You may share copies of the Model or a Derivative only:

- under this licence, with a copy of this file included; and
- with the attribution notice in section 4.

You may not offer the Model or a Derivative under terms that allow anything this licence forbids. Anyone who
receives the Model or a Derivative from you is bound by this licence.

## 4. Attribution

Credit this work (the repository above; see its `CITATION.cff`) and the training data:

- VinDr-PCXR v1.0.0 (https://physionet.org/content/vindr-pcxr/1.0.0/); Pham HH, Nguyen NH, Tran TT, Nguyen TNM,
  Nguyen HQ. PediCXR: an open, large-scale chest radiograph dataset for interpretation of common thoracic diseases
  in children. Sci Data. 2023;10:240.
- Kermany D, Zhang K, Goldbaum M (2018). Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for
  Classification. Mendeley Data v2, doi:10.17632/rscbjbr9sj.2.
- NIH ChestX-ray14, NIH Clinical Center; Wang X et al., CVPR 2017 (where the model card lists it).

## 5. Why these terms exist

The Model was trained with VinDr-PCXR, which is licensed under the PhysioNet Restricted Health Data License 1.5.0
and may be used only for scientific research. This licence passes that limit on. It gives you no rights to
VinDr-PCXR or any other dataset; to use the data, obtain it from its source under its own terms.

## 6. Other components

The Model was built from third-party starting weights (for example ImageNet-pretrained torchvision weights) and, for
distilled models, taught by RAD-DINO (Microsoft, MIT licence). Their own terms also apply to the parts they cover;
the model card names them.

## 7. Ending this licence

If you break any term of this licence, your rights under it end automatically. You must then stop using the Model
and any Derivative and delete your copies.

## 8. No warranty, no liability

The Model is provided "as is", without warranty of any kind, express or implied, including fitness for any
purpose. The authors are not liable for any claim, damage or other liability arising from the Model or its use.

# pedlung

Lung-field segmentation for **pediatric** chest X-rays, with a chest box and built-in quality checks, plus an offline
outlining tool for building reference outlines.

**Research use only. Not a medical device.** Read [MODEL_CARD.md](MODEL_CARD.md) before using the outputs.

Why: common lung segmenters are trained on adult films. On children with pneumonia they miss consolidated lung, so any
crop or mask built from them depends on the diagnosis. pedlung is trained on human-reviewed outlines of pediatric films
(Kermany images with V7 Labs outlines) and reaches a median Dice of 0.969 on 618 held-out children (adult-trained
TorchXRayVision PSPNet: 0.917; bacterial pneumonia 0.963 vs 0.898).

## Install

Python 3.10+, PyTorch 2.x and torchvision. Then, from this folder:

```bash
pip install -e .            # installs numpy, pillow, scipy (torch/torchvision must already be installed)
pip install pydicom         # optional, for .dcm input
```

Download the weights file `pedlung_v0.1_seed0.pt` (98 MB) from
[release v0.2](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/tag/v0.2)
([direct link](https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization/releases/download/v0.2/pedlung_v0.1_seed0.pt))
into `weights/`. It is checked against `weights/SHA256SUMS` on load.

## Use

```python
import pedlung
seg = pedlung.load()                   # GPU if available, else CPU
r = seg.predict("chest.png")           # path, PIL image or numpy array; PNG, JPEG, 16-bit PNG, DICOM
r.right_lung, r.left_lung              # bool masks at the input size (patient's right lung is on the image left)
r.lung_box, r.chest_box                # (x0, y0, x1, y1) pixels
r.qc                                   # {"C1_both_lungs", "C2_one_piece", "C3_sides", "C4_area", "consistency", "ok", ...}
```

Command line:

```bash
python -m pedlung path/to/images --out results --overlay
```

writes `<name>_mask.png` (0 background, 1 right lung, 2 left lung), optional overlays, and `results.csv` with the boxes
and QC fields.

Treat `qc["ok"] == False` as "look at this image": a missing lung, a lung in several pieces, lungs on the wrong sides,
an implausible area, or an output that changes when the image is shifted or its contrast changed.

## Reproduce the test result

Download the Kermany images and the V7 lung annotations yourself (both CC BY 4.0), then:

```bash
python eval/evaluate_v7.py --images PATH/TO/KERMANY --v7 PATH/TO/darwin_json --which test --out test_results.csv
```

The split is in `eval/kermany_v7_split.csv` (file name, size, Kermany folder, label, split; patient-grouped).

## Outlining tool

`tools/outliner/outliner.html` is a single offline page (Chrome or Edge) for drawing chest boxes, lung, heart and
mediastinum outlines and rib points. Nothing is uploaded. Protocol: [OUTLINING_PROTOCOL.md](OUTLINING_PROTOCOL.md).

## Contributing

Reference outlines on openly licensed pediatric films are the most useful contribution. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Licences and attribution

- Code: MIT ([LICENSE](LICENSE)).
- Weights: CC BY 4.0 ([WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md)). They were trained on:
  - Kermany D, Zhang K, Goldbaum M. Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for
    Classification. Mendeley Data, v2, 2018. doi:10.17632/rscbjbr9sj.2 (CC BY 4.0).
  - V7 Labs COVID-19 X-ray dataset lung annotations (CC BY 4.0).
- Encoder initialised from torchvision ImageNet ResNet-34 weights.

## Cite

See [CITATION.cff](CITATION.cff).

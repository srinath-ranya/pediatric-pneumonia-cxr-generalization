"""Load a released pneumonia model package and score chest X-rays (research use only; not a medical device).

    from scripts.load_released import load, score      # run from the repository's code/ folder
    nets = load("downloads/threesite-distilled-resnet18")   # an unzipped release package (has model.json)
    p = score(nets, "chest.png")                       # ensemble pneumonia score in [0, 1] = 1 - mean P(normal)

    python scripts/load_released.py PACKAGE_DIR IMAGE [IMAGE ...]

Read the package's MODEL_CARD.md and LICENSE.md first: some packages are research-only. Building an architecture
downloads its ImageNet starting weights once (torchvision or timm); the package's weights then replace them.
Image preparation follows training: greyscale; 8-bit images scaled by 1/255; 16-bit images and DICOM stretched from
the 0.5th to the 99.5th percentile (DICOM MONOCHROME1 inverted); resized to 448 x 448 (bilinear, aspect ratio not kept).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load(package_dir, device=None):
    d = Path(package_dir)
    meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
    b = meta["builder"]
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    nets = []
    for p in sorted(d.glob(f"{meta['id']}_seed*.pt")):
        if b["kind"] == "finetune":
            import pcxr_finetune as f
            net = f.build(b["exp"])[0]
        else:
            import cxr3_size as cs
            net = cs.SmallNet(b["name"], b["res"])
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True), strict=True)
        nets.append(net.to(device).eval())
    if not nets:
        raise FileNotFoundError(f"no {meta['id']}_seed*.pt files in {d}")
    return nets


def prepare(src) -> torch.Tensor:
    """Path, PIL image or array -> (1, 1, 448, 448) float tensor in [0, 1]."""
    from PIL import Image
    if isinstance(src, (str, Path)) and Path(src).suffix.lower() in (".dcm", ".dicom"):
        import pydicom
        ds = pydicom.dcmread(str(src))
        a = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            a = a.max() - a
    else:
        im = Image.open(src) if isinstance(src, (str, Path)) else src
        if isinstance(im, np.ndarray):
            a = im.astype(np.float32) if im.dtype != np.uint8 else im
        elif im.mode in ("I;16", "I;16B", "I", "F"):
            a = np.asarray(im, np.float32)
        else:
            a = np.asarray(im.convert("L"))
    if a.ndim == 3:
        a = a[..., :3].mean(-1)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    else:
        lo, hi = np.percentile(a, (0.5, 99.5))
        a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    im8 = Image.fromarray((a * 255).round().astype(np.uint8)).resize((448, 448), Image.BILINEAR, reducing_gap=None)
    return torch.from_numpy(np.asarray(im8, np.float32) / 255.0)[None, None]


@torch.no_grad()
def probabilities(nets, src) -> np.ndarray:
    """Mean softmax over the seed networks: [P(normal), P(bacterial), P(viral)]."""
    x = prepare(src)
    P = [net(x.to(next(net.parameters()).device)).float().softmax(1).cpu().numpy()[0] for net in nets]
    return np.mean(P, 0)


def score(nets, src) -> float:
    """Pneumonia score of the ensemble: 1 - P(normal)."""
    return float(1 - probabilities(nets, src)[0])


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    nets = load(sys.argv[1])
    for p in sys.argv[2:]:
        print(f"{score(nets, p):.4f}  {p}")

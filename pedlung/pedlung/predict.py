"""Load the model, segment a chest X-ray, and return lung masks, lung and chest boxes, and quality-control checks.

    import pedlung
    seg = pedlung.load()                      # finds weights/pedlung_v0.1_seed0.pt next to the package
    r = seg.predict("film.png")
    r.right_lung, r.left_lung                 # bool arrays at the input image's size (patient's right / left)
    r.lung_box, r.chest_box                   # (x0, y0, x1, y1) in pixels of the input image
    r.qc                                      # dict: checks C1-C4, consistency score, ok flag

"Right" and "left" are the patient's sides on a standard frontal (PA/AP) film viewed in the usual way, so the right
lung appears on the left of the image.
"""
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import UNet

R = 256  # working resolution of the network
THR = 0.5
# Chest box = lung box widened by these shares of the lung-box width (left, right) and height (top, bottom).
# Calibrated as the median offset between the lung box and the rib-cage box on 498 CT-derived radiographs.
MARGINS = {"left": 0.0383, "top": 0.0294, "right": 0.0441, "bottom": 0.0005}
SHIFT = 18  # consistency check: shift by 18 px at 256 (about 7% of the image)
GAMMAS = (0.7, 1.4)
WEIGHTS_NAME = "pedlung_v0.1_seed0.pt"
WEIGHTS_SHA256 = None  # filled in by SHA256SUMS; checked when present


@dataclass
class Result:
    right_lung: np.ndarray
    left_lung: np.ndarray
    prob: np.ndarray            # (2, 256, 256) float32, network output on the working grid
    lung_box: tuple | None
    chest_box: tuple | None
    qc: dict = field(default_factory=dict)

    @property
    def lungs(self):
        return self.right_lung | self.left_lung


# ------------------------------------------------------------------------------------------------------------ input
def read_image(src):
    """Path (PNG/JPEG/TIFF/DICOM), PIL image or numpy array -> float32 (H, W) in [0, 1].

    8-bit images are scaled by 1/255. Anything with more bits (16-bit PNG, DICOM) gets a 0.5-99.5 percentile stretch,
    which is how the 16-bit training-adjacent data were prepared. DICOM MONOCHROME1 is inverted.
    """
    from PIL import Image
    if isinstance(src, (str, Path)):
        p = Path(src)
        if p.suffix.lower() in (".dcm", ".dicom"):
            import pydicom  # optional dependency
            d = pydicom.dcmread(str(p))
            a = d.pixel_array.astype(np.float32)
            if getattr(d, "PhotometricInterpretation", "") == "MONOCHROME1":
                a = a.max() - a
            return _stretch(a)
        src = Image.open(p)
    if not isinstance(src, np.ndarray):
        im = src
        if im.mode in ("I;16", "I;16B", "I", "F"):
            return _stretch(np.asarray(im, np.float32))
        src = np.asarray(im.convert("L"))
    a = np.asarray(src)
    if a.ndim == 3:
        a = a[..., :3].mean(-1) if a.shape[-1] >= 3 else a[..., 0]
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    a = a.astype(np.float32)
    if a.min() >= 0 and a.max() <= 1:
        return a
    return _stretch(a)


def _stretch(a):
    lo, hi = np.percentile(a, (0.5, 99.5))
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------ checks
def _dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def anatomy_checks(pr):
    """pr: (2, H, W) bool [right, left]. C1 both lungs >= 2% of the image; C2 each lung mostly one piece (largest
    component >= 90%); C3 right lung centroid left of left lung centroid (image coordinates); C4 total 10-55%."""
    from scipy import ndimage as ndi
    a = pr.reshape(2, -1).mean(1)
    c1 = bool((a >= 0.02).all())
    c2 = True
    for s in range(2):
        m = pr[s]
        if not m.any():
            c2 = False; continue
        lab, k = ndi.label(m)
        if k > 1 and ndi.sum(m, lab, range(1, k + 1)).max() < 0.9 * m.sum():
            c2 = False
    c3 = False
    if pr[0].any() and pr[1].any():
        xs = np.arange(pr.shape[-1])
        c3 = bool((pr[0].sum(0) * xs).sum() / pr[0].sum() < (pr[1].sum(0) * xs).sum() / pr[1].sum())
    tot = float(a.sum())
    return {"C1_both_lungs": c1, "C2_one_piece": c2, "C3_sides": c3, "C4_area": 0.10 <= tot <= 0.55,
            "area_right": float(a[0]), "area_left": float(a[1])}


def _box(m):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def chest_box_from_lungs(lung_box, w, h, mg=MARGINS):
    x0, y0, x1, y1 = lung_box
    bw, bh = x1 - x0, y1 - y0
    return (max(0, round(x0 - mg["left"] * bw)), max(0, round(y0 - mg["top"] * bh)),
            min(w, round(x1 + mg["right"] * bw)), min(h, round(y1 + mg["bottom"] * bh)))


# ------------------------------------------------------------------------------------------------------------ model
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def default_weights():
    here = Path(__file__).resolve().parent
    for c in (here / "weights" / WEIGHTS_NAME, here.parent / "weights" / WEIGHTS_NAME):
        if c.exists():
            return c
    raise FileNotFoundError(f"{WEIGHTS_NAME} not found; pass weights=<path>")


def _expected_sha(p):
    f = Path(p).parent / "SHA256SUMS"
    if f.exists():
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*") == Path(p).name:
                return parts[0]
    return None


class Segmenter:
    def __init__(self, weights=None, device=None, verify=True):
        p = Path(weights) if weights else default_weights()
        exp = _expected_sha(p)
        if verify and exp and sha256(p) != exp:
            raise RuntimeError(f"checksum mismatch for {p}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(p, map_location="cpu", weights_only=True)
        self.net = UNet()
        self.net.load_state_dict(ck["state"] if "state" in ck else ck)
        self.net.to(self.device).eval()

    @torch.no_grad()
    def _probs(self, x):  # x (n,1,R,R)
        return torch.sigmoid(self.net(x.to(self.device)).float()).cpu()

    def predict(self, image, qc=True):
        a = read_image(image)
        h, w = a.shape
        x = F.interpolate(torch.from_numpy(a)[None, None], size=(R, R), mode="area")
        p = self._probs(x)[0]                                     # (2,R,R)
        pr = (p > THR).numpy()
        full = F.interpolate(p[None], size=(h, w), mode="bilinear", align_corners=False)[0].numpy() > THR
        lb = _box(full[0] | full[1])
        res = Result(right_lung=full[0], left_lung=full[1], prob=p.numpy(), lung_box=lb,
                     chest_box=chest_box_from_lungs(lb, w, h) if lb else None)
        if qc:
            q = anatomy_checks(pr)
            q.update(self._consistency(x, pr))
            q["ok"] = bool(q["C1_both_lungs"] and q["C2_one_piece"] and q["C3_sides"] and q["C4_area"]
                           and q["consistency"] >= 0.9)
            res.qc = q
        return res

    def _consistency(self, x, pr):
        """Dice (both lungs together) between the prediction and predictions on a shifted and two gamma-changed copies.
        A low score means the output is unstable under changes that should not move the lungs."""
        base = pr[0] | pr[1]
        s = SHIFT
        xs = torch.roll(x, shifts=(s, s), dims=(2, 3)); xs[:, :, :s] = 0; xs[:, :, :, :s] = 0
        batch = torch.cat([xs] + [x.clamp(1e-4, 1) ** g for g in GAMMAS])
        P = (self._probs(batch) > THR).numpy()
        m = P[:, 0] | P[:, 1]
        back = np.roll(m[0], (-s, -s), (0, 1)); bb = base.copy()
        back[-s:] = 0; back[:, -s:] = 0; bb[-s:] = 0; bb[:, -s:] = 0
        d = [_dice(back, bb)] + [_dice(m[i], base) for i in range(1, len(GAMMAS) + 1)]
        return {"consistency": float(min(d)), "consistency_shift": d[0], "consistency_gamma": d[1:]}


def load(weights=None, device=None, verify=True):
    return Segmenter(weights, device, verify)

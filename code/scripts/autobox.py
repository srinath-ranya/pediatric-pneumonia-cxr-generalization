"""Track 4: automatic chest box = lung box + margins calibrated on CT-derived radiographs (D-122).

Why: the rib model does not transfer to real films (rib_seg v1/v2), so the box cannot rely on predicted ribs. The chest
box (outer rib edges, apices, lowest diaphragm) differs from the lung box by a margin that is roughly proportional to
the lung box. The DRRs know both exactly, so the margins can be learned there and applied to any lung segmentation.

Rules (fixed before the run):
  Calibration  DRR train split, lung QC pass: lung box from the exact DRR lung masks; for each edge the offset to the
               CT chest box as a share of lung-box width (left/right edges) or height (top/bottom). Margin = median.
  Test         DRR test split: box = lung box (exact DRR lungs) + calibrated margins, IoU vs the CT chest box (shows
               how much the margin model alone loses), and the same with lungs predicted by rib_seg v2 on the DRR.
  Real         Lung field from the pediatric segmenter (cxr_lungseg seed 0) on the outlining sample: boxes written to
               runs/autobox/outline_sample_boxes.csv (fractions of the image) for scoring against the owner's boxes
               once outlines/*.json exist (IoU, per-edge error). Note: the V7 lung field includes part of the heart and
               the retrocardiac lung; its lateral, top and bottom extents are what the box uses.
Usage: python scripts/autobox.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs" / "autobox"


def lbox(m):
    ys, xs = np.nonzero(m)
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def expand(b, mg):
    w, h = b[2] - b[0], b[3] - b[1]
    return [b[0] - mg[0] * w, b[1] - mg[1] * h, b[2] + mg[2] * w, b[3] + mg[3] * h]


def main():
    sys.argv = [sys.argv[0], "--v", "2"]
    import rib_seg as RS
    OUT.mkdir(parents=True, exist_ok=True)
    X, Y, meta = RS.load_drr()
    R = RS.R

    def ref(k):
        m = meta[k]; sx, sy = R / m["w"], R / m["h"]
        c = m["chest_box"]
        return [c[0] * sx, c[1] * sy, c[2] * sx, c[3] * sy]

    tr = [k for k, m in enumerate(meta) if m["split"] == "train" and m["lung_ok"]]
    te = [k for k, m in enumerate(meta) if m["split"] == "test" and m["lung_ok"]]
    off = []
    for k in tr:
        b = lbox(Y[k, 0] | Y[k, 1]); c = ref(k); w, h = b[2] - b[0], b[3] - b[1]
        off.append([(b[0] - c[0]) / w, (b[1] - c[1]) / h, (c[2] - b[2]) / w, (c[3] - b[3]) / h])
    off = np.array(off); mg = np.median(off, 0)
    J = {"n_calib": len(tr), "margins_lrtb": {"left": mg[0], "top": mg[1], "right": mg[2], "bottom": mg[3]},
         "margin_iqr": np.percentile(off, (25, 75), 0).tolist()}
    net, _ = RS.load_model()
    p = RS.predict(net, torch.from_numpy(X[te]).cuda().float() / 255).cpu().numpy()
    a, b2, raw = [], [], []
    for q, k in enumerate(te):
        c = ref(k)
        g = lbox(Y[k, 0] | Y[k, 1]); a.append(iou(expand(g, mg), c)); raw.append(iou(g, c))
        pl = (p[q, 0] > 0.5) | (p[q, 1] > 0.5)
        b2.append(iou(expand(lbox(pl), mg), c) if pl.sum() > 50 else 0.0)
    f = lambda v: dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), share_ge_0_9=float(np.mean(np.array(v) >= 0.9)))
    J["test_n"] = len(te)
    J["test_lungbox_no_margin"] = f(raw); J["test_exact_lungs_plus_margin"] = f(a); J["test_predicted_lungs_plus_margin"] = f(b2)
    # real: outlining sample with the pediatric lung segmenter
    import cxr_lungseg as LS
    ln, _ = LS.load_model(0)
    samp = ROOT / "datasets" / "Outline-sample-v1"
    rows = []
    for r in csv.DictReader(open(samp / "key.csv", newline="")):
        im = np.array(Image.open(samp / "images" / f"{r['code']}.png").convert("L").resize((LS.R, LS.R), Image.BILINEAR), np.float32) / 255
        pr = (LS.predict(ln, torch.from_numpy(im)[None, None].cuda(), LS.R) > 0.5).cpu().numpy()[0]
        m = pr[0] | pr[1]
        if m.sum() < 50:
            rows.append(dict(code=r["code"], ok=0)); continue
        bb = np.clip(np.array(expand(lbox(m), mg)) / LS.R, 0, 1)
        rows.append(dict(code=r["code"], ok=1, x0=bb[0], y0=bb[1], x1=bb[2], y1=bb[3],
                         touches_edge=int(bb[0] <= 0.005 or bb[1] <= 0.005 or bb[2] >= 0.995 or bb[3] >= 0.995)))
    with open(OUT / "outline_sample_boxes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["code", "ok", "x0", "y0", "x1", "y1", "touches_edge"]); w.writeheader(); w.writerows(rows)
    J["sample_n"] = len(rows); J["sample_found"] = int(sum(r["ok"] for r in rows))
    J["sample_touches_edge"] = float(np.mean([r.get("touches_edge", 1) for r in rows]))
    J["sample_box_area_median"] = float(np.median([(r["x1"] - r["x0"]) * (r["y1"] - r["y0"]) for r in rows if r["ok"]]))
    # owner's boxes, if any exist already
    od = ROOT / "outlines"
    sc = []
    if od.exists():
        key = {r["code"]: r for r in csv.DictReader(open(samp / "key.csv", newline=""))}
        for r in rows:
            f2 = od / f"{r['code']}.json"
            if r["ok"] and f2.exists():
                O = json.loads(f2.read_text())
                cb = O.get("chest_box")
                if cb:
                    W, H = float(key[r["code"]]["w"]), float(key[r["code"]]["h"])
                    sc.append(iou([r["x0"], r["y0"], r["x1"], r["y1"]], [cb["x0"] / W, cb["y0"] / H, cb["x1"] / W, cb["y1"] / H]))
    J["owner_boxes_scored"] = len(sc)
    if sc:
        J["owner_iou"] = f(sc)
    (OUT / "autobox.json").write_text(json.dumps(J, indent=1, default=float))
    print(json.dumps(J, indent=1, default=float))


if __name__ == "__main__":
    main()

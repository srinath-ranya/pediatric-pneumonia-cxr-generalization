"""Lung-mask quality proxies by age on NIH ChestX-ray14 (owner's request 2026-12-25; D-110).

There are no reference (hand-drawn) lung outlines for our datasets, so true segmentation accuracy (Dice) cannot be
measured here. This reports proxies from `runs/lungcrop3/boxes.npz`, by age band, for all NIH images and for normal
films only (to separate age from disease): QC failure rate, median lung area (% of image), share of QC-passing masks
covering < 15% of the image (small, likely partial masks), and median crop-box height and width (% of image).
Kermany (children, 1-5 years) and VinDr-PCXR (children) are shown as pediatric references.
No images, no GPU.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cxr_threesite as c3  # noqa: E402
import cxr3_lungcrop as lc  # noqa: E402

BANDS = [(0, 5), (6, 11), (12, 17), (18, 39), (40, 59), (60, 200)]


def stats(Q, A, B):
    h, w = (B[:, 1] - B[:, 0]) / 448, (B[:, 3] - B[:, 2]) / 448
    return {"n": int(len(Q)), "qc_fail": float(1 - Q.mean()), "area_med": float(np.median(A[Q])),
            "small15": float((A[Q] < 0.15).mean()), "box_h": float(np.median(h[Q])), "box_w": float(np.median(w[Q]))}


def main():
    _, _, tgt, site, split, child, pid = c3.load_light()
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    age = np.array([int(r["age"]) for r in rows if r["site"] == "nih"])
    Z = np.load(lc.OUT / "boxes.npz")
    B, Q, A = Z["boxes"], Z["qc"].astype(bool), Z["area"]
    nih = np.nonzero(site == 2)[0]
    assert len(nih) == len(age)
    y = tgt != 0
    R = {"ref": {}, "nih_all": {}, "nih_normal": {}}
    for g, k in (("Kermany", site == 0), ("VinDr-PCXR", site == 1)):
        R["ref"][g] = stats(Q[k], A[k], B[k])
        R["ref"][g + " normal"] = stats(Q[k & ~y], A[k & ~y], B[k & ~y])
    for lo, hi in BANDS:
        sel = nih[(age >= lo) & (age <= hi)]
        nm = f"{lo}-{hi}" if hi < 200 else f"{lo}+"
        R["nih_all"][nm] = stats(Q[sel], A[sel], B[sel])
        s2 = sel[~y[sel]]
        R["nih_normal"][nm] = stats(Q[s2], A[s2], B[s2])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "reports" / f"cxr_mask_age_{stamp}"
    out.with_suffix(".json").write_text(json.dumps(R, indent=1))
    pc = lambda v: f"{100 * v:.1f}"
    L = ["# Lung-mask quality proxies by age (D-110)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr_mask_age.py`. No reference outlines "
         "exist for these datasets, so these are proxies, not accuracy. Small mask = QC-passing mask covering < 15% "
         "of the image. Box = lung crop box incl. 5% margin, as % of image height / width.", ""]
    hdr = ["| Group | Images | QC fail (%) | Median lung area (%) | Small masks (%) | Median box height (%) | Median box width (%) |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    line = lambda g, s: (f"| {g} | {s['n']:,} | {pc(s['qc_fail'])} | {pc(s['area_med'])} | {pc(s['small15'])} | "
                         f"{pc(s['box_h'])} | {pc(s['box_w'])} |")
    for title, key in (("Pediatric references", "ref"), ("NIH, all images, by age (years)", "nih_all"),
                       ("NIH, normal films only, by age (years)", "nih_normal")):
        L += [f"## {title}", ""] + hdr + [line(g, s) for g, s in R[key].items()] + [""]
    out.with_suffix(".md").write_text("\n".join(L), encoding="utf-8")
    print(out.with_suffix(".md"))
    print("\n".join(L))


if __name__ == "__main__":
    main()

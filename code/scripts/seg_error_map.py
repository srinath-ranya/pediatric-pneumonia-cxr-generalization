"""B1: where do the segmenters miss V7 lung, and does that depend on the diagnosis? (D-124)

Rules (fixed before the run):
  Images   the 618 Kermany test images with V7 outlines (release/pedlung-v0.1/eval/kermany_v7_split.csv, split test),
           read from the raw Kermany files; CPU.
  Models   pedlung seed 0 (the release package, predict() as shipped); TorchXRayVision PSPNet lungs (channels 4, 5) and
           PSPNet lungs + heart (+ channel 8), on the image area-resized to 448 (x * 2048 - 1024, sigmoid > 0.5).
  Grid     224 x 224 of the whole squashed image, V7 "Ignore" excluded (as the D-121 test).
  Zones    per V7 lung side (polygons split by centroid, as D-121): the side's bounding box cut into upper / middle /
           lower thirds by height and medial / lateral halves by width (medial = towards the image centre): 6 zones per
           side, 12 in all. Zone recall = share of V7 pixels in the zone covered by the prediction.
  Summary  mean zone recall by label (normal, pneumonia = bacterial + viral); pneumonia minus normal with 2,000
           stratified bootstrap 95% CIs; for pedlung and PSPNet. Miss-frequency maps: each image's V7 lung box
           (both sides together) mapped to 64 x 64; mean of (V7 and not predicted) by model x label; also false
           positives (predicted and not V7). Figure for viewing by the owner; numbers in the report.
Usage: python scripts/seg_error_map.py
Writes runs/error_map/{per_image.npz, error_map.json}, reports/seg_error_map_<stamp>.md, reports/figures/seg_error_map_<stamp>.png
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "release" / "pedlung-v0.1"
OUT = ROOT / "runs" / "error_map"
sys.path.insert(0, str(REL)); sys.path.insert(0, str(REL / "eval"))
import pedlung  # noqa: E402
import evaluate_v7 as E  # noqa: E402

RT, MAP, NB = 224, 64, 2000
ZN = [f"{s}_{v}_{h}" for s in ("right", "left") for v in ("upper", "middle", "lower") for h in ("medial", "lateral")]


def sides(J, w, h):
    lungs = E.polys(J, "Lung")
    cx = [np.mean([q[0] for q in p]) for p in lungs]
    return (E.raster([p for p, c in zip(lungs, cx) if c < w / 2], w, h), E.raster([p for p, c in zip(lungs, cx) if c >= w / 2], w, h),
            E.raster(E.polys(J, "Ignore"), w, h))


def zones(m, side):
    """12-way zone index map (-1 outside) for one side's mask."""
    Z = np.full(m.shape, -1, int)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return Z
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]
    v = np.clip(((yy - y0) * 3) // max(y1 - y0, 1), 0, 2)
    xm = (xx - x0) / max(x1 - x0, 1)
    med = (xm >= 0.5) if side == 0 else (xm < 0.5)   # right lung (image left): medial = towards the right of its box
    hz = np.where(med, 0, 1)
    Z[m] = (side * 6 + v * 2 + hz)[m]
    return Z


def boxmap(a, box):
    y0, y1, x0, x1 = box
    t = torch.from_numpy(a[y0:y1, x0:x1].astype(np.float32))[None, None]
    return F.interpolate(t, size=(MAP, MAP), mode="area")[0, 0].numpy()


def main():
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    import torchxrayvision as xrv
    sys.path.insert(0, str(ROOT / "scripts"))
    import cxr_shortcut as cs
    psp = xrv.baseline_models.chestx_det.PSPNet(cache_dir=str(cs.XRV)).eval()
    seg = pedlung.load(device="cpu")
    split = [r for r in csv.DictReader(open(REL / "eval" / "kermany_v7_split.csv", newline="")) if r["split"] == "test"]
    v7 = {}
    for fj in (ROOT / "datasets" / "V7-lung-outlines" / "darwin_json").glob("*.json"):
        J = json.load(open(fj, encoding="utf-8")); im = J["image"]
        v7[(im["original_filename"], im["width"], im["height"])] = J
    raw = ROOT / "datasets" / "Pediatric-CXR-raw"
    M = {"pedlung": "pedlung", "psp": "PSPNet lungs", "psph": "PSPNet lungs+heart"}
    rec = {k: np.full((len(split), 12), np.nan) for k in M}
    dice = {k: np.zeros(len(split)) for k in M}
    miss = {k: np.zeros((len(split), MAP, MAP), np.float32) for k in M}
    fp = {k: np.zeros((len(split), MAP, MAP), np.float32) for k in M}
    lab = np.array([r["label"] for r in split])
    t0 = time.time()
    for n, r in enumerate(split):
        w, h = int(r["w"]), int(r["h"])
        J = v7[(r["fname"], w, h)]
        Rr, Ll, ig = sides(J, w, h)
        V = (Rr | Ll) & ~ig
        Z = np.maximum(zones(Rr & ~ig, 0), zones(Ll & ~ig, 1))
        img = np.asarray(Image.open(raw / r["kermany_folder"] / r["fname"]).convert("L"), np.float32) / 255
        res = seg.predict(img, qc=False)
        P = {"pedlung": np.asarray(Image.fromarray(res.prob.max(0)).resize((RT, RT), Image.BILINEAR)) > 0.5}
        x = F.interpolate(torch.from_numpy(img)[None, None], size=(448, 448), mode="area")
        with torch.no_grad():
            pp = F.interpolate(torch.sigmoid(psp(x * 2048 - 1024)), size=(RT, RT), mode="bilinear", align_corners=False)[0].numpy() > 0.5
        P["psp"] = pp[4] | pp[5]; P["psph"] = P["psp"] | pp[8]
        ys, xs = np.nonzero(V)
        box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
        for k, p in P.items():
            p = p & ~ig
            dice[k][n] = 2 * (p & V).sum() / max(p.sum() + V.sum(), 1)
            for z in range(12):
                zz = Z == z
                if zz.sum() >= 20:
                    rec[k][n, z] = (p & zz).sum() / zz.sum()
            miss[k][n] = boxmap(V & ~p, box); fp[k][n] = boxmap(p & ~V, box)
        if n % 100 == 0:
            print(f"{n}/{len(split)} ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "per_image.npz", label=lab, **{f"rec_{k}": v for k, v in rec.items()}, **{f"dice_{k}": v for k, v in dice.items()})
    pn = lab != "normal"
    rng = np.random.default_rng(0)
    ip, iq = np.nonzero(pn)[0], np.nonzero(~pn)[0]
    bs = [(rng.choice(ip, len(ip)), rng.choice(iq, len(iq))) for _ in range(NB)]
    R = {"n": len(split), "n_pneumonia": int(pn.sum()), "median_dice": {k: float(np.median(v)) for k, v in dice.items()},
         "median_dice_by_label": {k: {g: float(np.median(v[lab == g])) for g in ("normal", "bacterial", "viral")} for k, v in dice.items()},
         "zones": {}}
    for k in M:
        for z, zn in enumerate(ZN):
            a = rec[k][:, z]
            d0 = np.nanmean(a[pn]) - np.nanmean(a[~pn])
            ds = [np.nanmean(a[b1]) - np.nanmean(a[b2]) for b1, b2 in bs]
            R["zones"][f"{k}/{zn}"] = {"normal": float(np.nanmean(a[~pn])), "pneumonia": float(np.nanmean(a[pn])),
                                        "diff": [float(d0), *map(float, np.percentile(ds, (2.5, 97.5)))]}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (OUT / "error_map.json").write_text(json.dumps(R, indent=1))
    # figure: miss and false-positive frequency maps, model x label
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 6, figsize=(15, 5.6))
    for j, (k, nm) in enumerate(M.items()):
        for i, (g, sel) in enumerate((("normal", ~pn), ("pneumonia", pn))):
            for q, (what, A) in enumerate((("missed V7 lung", miss), ("extra (not V7)", fp))):
                a_ = ax[q, j * 2 + i]
                im_ = a_.imshow(A[k][sel].mean(0), cmap="magma", vmin=0, vmax=0.5)
                a_.set_title(f"{nm}\n{g}: {what}", fontsize=8); a_.axis("off")
    fig.colorbar(im_, ax=ax, shrink=0.6, label="share of images")
    fig.suptitle("Kermany test, V7 lung box (both lungs) mapped to a square; image left = patient's right", fontsize=9)
    figp = ROOT / "reports" / "figures" / f"seg_error_map_{stamp}.png"
    fig.savefig(figp, dpi=110, bbox_inches="tight")
    L = ["# Where the segmenters miss V7 lung (B1, D-124)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/seg_error_map.py`. Rules in the docstring. Kermany test "
         f"({R['n']} images, {R['n_pneumonia']} pneumonia), raw files, CPU; 224 grid, V7 Ignore excluded. Figure: `{figp.relative_to(ROOT).as_posix()}`.", "",
         "Median Dice (this run): " + "; ".join(f"{M[k]} {v:.3f}" for k, v in R["median_dice"].items()) + ".", "",
         "## Mean zone recall, normal vs pneumonia", "",
         "| Zone | " + " | ".join(f"{M[k]} normal | {M[k]} pneumonia | {M[k]} diff [95% CI]" for k in M) + " |",
         "| --- |" + " --- |" * (3 * len(M))]
    for zn in ZN:
        cells = []
        for k in M:
            z = R["zones"][f"{k}/{zn}"]; d = z["diff"]
            cells += [f"{z['normal']:.3f}", f"{z['pneumonia']:.3f}", f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"]
        L.append(f"| {zn.replace('_', ' ')} | " + " | ".join(cells) + " |")
    md = ROOT / "reports" / f"seg_error_map_{stamp}.md"
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md, json.dumps(R["median_dice"]))


if __name__ == "__main__":
    main()

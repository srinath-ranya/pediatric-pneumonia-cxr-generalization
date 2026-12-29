"""Check the TorchXRayVision PSPNet lung outlines against human-reviewed lung outlines on Kermany (D-116).

Reference: V7 Labs COVID-19 chest X-ray dataset (github.com/v7labs/covid-19-xray-dataset, annotations/all-images.zip,
CC BY 4.0), downloaded 2026-12-25 to datasets/V7-lung-outlines/ (annotations only; the images are our own Kermany
files). Two "Lung" polygons per image, drawn with Auto-Annotate then adjusted and reviewed by annotators; V7 states the
polygons "include most of the heart" and the region behind it. "Ignore" polygons (devices, markup) are excluded from
all pixel counts.

Rules (fixed before the run):
  - Match: V7 original_filename == Kermany manifest fname AND V7 width/height == manifest w/h; only cleaned images in
    the three-site index (runs/cxr3/split_v1.csv, site kermany).
  - Both outlines on the same grid as the audit (D-113): the 448 px square cache, predictions at 224 px; V7 polygons
    rasterised at 224 px after scaling by 224/w, 224/h (the same squashing the cache applies).
  - PSPNet lungs = left OR right lung channel > 0.5 (fp16 autocast, as in the audit). Also lungs OR heart, because the
    V7 lung includes most of the heart.
  - Per image: Dice, recall (share of the V7 lung covered by the PSPNet lung), precision, box IoU (tight boxes around
    the union), and per side (V7 polygon on the image left = patient's right lung).
  - Groups: normal / bacterial / viral (our labels); audit check ALL pass vs fail (features.npz, D-113/D-114).
  - Medians with 1,000-resample bootstrap CIs; differences of medians pneumonia - normal with bootstrap CIs.
  - Contact sheets for the owner: 48 lowest-Dice and 48 random images, V7 outline green, PSPNet lungs red, heart blue.

Usage: python scripts/cxr_v7_lung_check.py
Writes runs/v7check/per_image.csv, runs/v7check/sheets/*.png, reports/cxr_v7_lungcheck_<stamp>.md/.json.
"""
import csv
import glob
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cxr_seg_audit as S  # noqa: E402
import cxr_threesite as c3  # noqa: E402

V7 = ROOT / "datasets" / "V7-lung-outlines" / "darwin_json"
OUT = ROOT / "runs" / "v7check"
R, NB = 224, 1000


def polys(J, name):
    return [[(p["x"], p["y"]) for p in a["polygon"]["path"]] for a in J["annotations"]
            if a["name"] == name and "polygon" in a]


def raster(ps, w, h):
    im = Image.new("L", (R, R), 0)
    d = ImageDraw.Draw(im)
    for p in ps:
        if len(p) >= 3:
            d.polygon([(x * R / w, y * R / h) for x, y in p], fill=1)
    return np.array(im, bool)


def match():
    man = {(r["fname"], int(r["w"]), int(r["h"])): r for r in csv.DictReader(open(ROOT / "splits/pcxr_manifest_v2.csv"))}
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    kidx = {r["key"]: i for i, r in enumerate(rows) if r["site"] == "kermany"}
    out = []
    for f in sorted(glob.glob(str(V7 / "*.json"))):
        J = json.load(open(f, encoding="utf-8"))
        im = J["image"]
        r = man.get((im["original_filename"], im["width"], im["height"]))
        if r is None or r["clean_path"] not in kidx:
            continue
        lungs = polys(J, "Lung")
        if len(lungs) == 0:
            continue
        out.append(dict(i=kidx[r["clean_path"]], key=r["clean_path"], label=r["label"], w=im["width"], h=im["height"],
                        lungs=lungs, ignore=polys(J, "Ignore")))
    return out


def bbox(m):
    ys, xs = np.nonzero(m)
    return (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) if len(ys) else None


def biou(a, b):
    if a is None or b is None:
        return 0.0
    iy = max(0, min(a[1], b[1]) - max(a[0], b[0])); ix = max(0, min(a[3], b[3]) - max(a[2], b[2]))
    i = iy * ix
    u = (a[1] - a[0]) * (a[3] - a[2]) + (b[1] - b[0]) * (b[3] - b[2]) - i
    return i / u


def scores(P, V, ign):
    P, V = P & ~ign, V & ~ign
    i, sp, sv = (P & V).sum(), P.sum(), V.sum()
    return dict(dice=2 * i / max(sp + sv, 1), recall=i / max(sv, 1), precision=i / max(sp, 1) if sp else np.nan)


def med_ci(x, rng):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    b = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(NB)]
    return [float(np.median(x)), *map(float, np.percentile(b, (2.5, 97.5)))]


def diff_ci(a, b, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    d = [np.median(a[rng.integers(0, len(a), len(a))]) - np.median(b[rng.integers(0, len(b), len(b))]) for _ in range(NB)]
    return [float(np.median(a) - np.median(b)), *map(float, np.percentile(d, (2.5, 97.5)))]


def sheet(items, X, P, path):
    tiles = []
    for k in items:
        g = X[k]
        im = Image.fromarray(g).convert("RGB")
        px = np.array(im)
        for m, col in ((P["v7"][k], (0, 255, 0)), (P["psp"][k], (255, 0, 0)), (P["heart"][k], (0, 128, 255))):
            e = m & ~np.pad(m, 1)[2:, 1:-1] | m & ~np.pad(m, 1)[:-2, 1:-1] | m & ~np.pad(m, 1)[1:-1, 2:] | m & ~np.pad(m, 1)[1:-1, :-2]
            px[e] = col
        tiles.append(Image.fromarray(px))
    W = Image.new("RGB", (8 * R, 6 * R))
    for j, t in enumerate(tiles):
        W.paste(t, ((j % 8) * R, (j // 8) * R))
    W.save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    M = match()
    print(f"matched {len(M)} Kermany images", flush=True)
    XG, XN, *_ = c3.load()
    fetch = c3.Fetch(XG, XN)
    del XG, XN
    net = S.load_net()
    Fz = dict(np.load(S.OUT / "features.npz"))
    Pchk, _, _ = S.derived(Fz)
    allpass = Pchk["ALL"]
    rows, keep = [], {"v7": [], "psp": [], "heart": [], "x": []}
    t0 = time.time()
    for j in range(0, len(M), S.BS):
        chunk = M[j:j + S.BS]
        ix = np.array([m["i"] for m in chunk])
        x = fetch(ix)
        pr = S.predict(net, x).cpu().numpy() > 0.5
        x224 = torch.nn.functional.interpolate(x, size=(R, R), mode="area")[:, 0].cpu().numpy()
        for k, m in enumerate(chunk):
            V = raster(m["lungs"], m["w"], m["h"])
            ign = raster(m["ignore"], m["w"], m["h"]) if m["ignore"] else np.zeros((R, R), bool)
            Lp, Rp, H = pr[k, 4], pr[k, 5], pr[k, 8]
            P = Lp | Rp
            # V7 sides by polygon centroid: image-left polygon = patient's right lung
            side = sorted(m["lungs"], key=lambda p: np.mean([q[0] for q in p]))
            vR = raster(side[:1], m["w"], m["h"]); vL = raster(side[1:], m["w"], m["h"])
            s1, s2 = scores(P, V, ign), scores(P | H, V, ign)
            row = dict(key=m["key"], label=m["label"], audit_all_pass=int(allpass[m["i"]]), v7_polys=len(m["lungs"]),
                       v7_area=float(V.mean()), psp_area=float(P.mean()), box_iou=biou(bbox(P), bbox(V)),
                       **{f"lungs_{a}": float(b) for a, b in s1.items()},
                       **{f"lungsheart_{a}": float(b) for a, b in s2.items()},
                       right_dice=scores(Rp, vR, ign)["dice"] if len(side) == 2 else np.nan,
                       left_dice=scores(Lp, vL, ign)["dice"] if len(side) == 2 else np.nan)
            rows.append(row)
            keep["v7"].append(V); keep["psp"].append(P); keep["heart"].append(H); keep["x"].append((x224[k] * 255).astype(np.uint8))
        if j % (S.BS * 100) == 0:
            print(f"{j}/{len(M)} ({time.time() - t0:.0f} s)", flush=True)
    with open(OUT / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    col = lambda c, sel=None: np.array([r[c] for r in rows if sel is None or sel(r)], float)
    groups = {"all": None, "normal": lambda r: r["label"] == "normal", "bacterial": lambda r: r["label"] == "bacterial",
              "viral": lambda r: r["label"] == "viral", "pneumonia": lambda r: r["label"] != "normal",
              "audit: all checks pass": lambda r: r["audit_all_pass"] == 1, "audit: any check fails": lambda r: r["audit_all_pass"] == 0}
    mets = ["lungs_dice", "lungs_recall", "lungs_precision", "lungsheart_dice", "box_iou", "right_dice", "left_dice",
            "v7_area", "psp_area"]
    J = {"n": len(rows), "groups": {}, "diff_pneu_minus_norm": {}, "diff_fail_minus_pass": {}, "share_dice_lt": {}}
    for g, sel in groups.items():
        J["groups"][g] = {"n": int(len(col("lungs_dice", sel))), **{m: med_ci(col(m, sel), rng) for m in mets}}
        d = col("lungs_dice", sel)
        J["share_dice_lt"][g] = {"0.8": float((d < 0.8).mean()), "0.7": float((d < 0.7).mean())}
    for m in mets:
        J["diff_pneu_minus_norm"][m] = diff_ci(col(m, groups["pneumonia"]), col(m, groups["normal"]), rng)
        J["diff_fail_minus_pass"][m] = diff_ci(col(m, groups["audit: any check fails"]), col(m, groups["audit: all checks pass"]), rng)
    # AUC: lower recall -> pneumonia
    from sklearn.metrics import roc_auc_score
    y = np.array([r["label"] != "normal" for r in rows]); rc = col("lungs_recall")
    J["auc_low_recall_pneumonia"] = float(roc_auc_score(y, -rc))

    d = col("lungs_dice")
    worst = list(np.argsort(d)[:48]); rnd = list(rng.choice(len(rows), 48, replace=False))
    KP = {k: np.stack(v) for k, v in keep.items()}
    sheet(worst, KP["x"], KP, OUT / "sheets" / "v7_vs_psp_lowest_dice.png")
    sheet(rnd, KP["x"], KP, OUT / "sheets" / "v7_vs_psp_random.png")
    J["sheet_lowest_keys"] = [rows[k]["key"] for k in worst]

    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"cxr_v7_lungcheck_{stamp}.json").write_text(json.dumps(J, indent=1))
    f3 = lambda v: f"{v[0]:.3f} ({v[1]:.3f}-{v[2]:.3f})"
    L = [f"# PSPNet lungs vs human-reviewed V7 lung outlines, Kermany (D-116)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr_v7_lung_check.py`. Rules in the script "
         "docstring. Reference: V7 Labs COVID-19 X-ray dataset lung polygons (CC BY 4.0; Auto-Annotate, adjusted and "
         "reviewed by annotators; include most of the heart and the retrocardiac lung). Grid: 224 px of the squashed "
         "448 px cache, as in the D-113 audit. Medians with 95% bootstrap CIs.", "",
         f"Matched images: {len(rows):,} of 5,371 cleaned Kermany images.", "",
         "| Group | n | Dice, lungs | Recall (V7 lung covered) | Precision | Dice, lungs+heart | Box IoU | Dice, right | Dice, left | V7 area | PSPNet area | Dice < 0.8 (%) |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for g, v in J["groups"].items():
        L.append(f"| {g} | {v['n']:,} | " + " | ".join(f3(v[m]) for m in mets) + f" | {100 * J['share_dice_lt'][g]['0.8']:.1f} |")
    L += ["", "## Differences of medians (95% CI)", "", "| Metric | pneumonia - normal | audit fail - audit pass |", "| --- | --- | --- |"]
    for m in mets:
        L.append(f"| {m} | {J['diff_pneu_minus_norm'][m][0]:+.3f} ({J['diff_pneu_minus_norm'][m][1]:+.3f} to {J['diff_pneu_minus_norm'][m][2]:+.3f}) | "
                 f"{J['diff_fail_minus_pass'][m][0]:+.3f} ({J['diff_fail_minus_pass'][m][1]:+.3f} to {J['diff_fail_minus_pass'][m][2]:+.3f}) |")
    L += ["", f"AUC with which lower recall (more of the reference lung missed) indicates pneumonia: {100 * J['auc_low_recall_pneumonia']:.1f}.",
          "", "Contact sheets (owner only): `runs/v7check/sheets/v7_vs_psp_lowest_dice.png`, `runs/v7check/sheets/v7_vs_psp_random.png` "
          "(green V7 outline, red PSPNet lungs, blue PSPNet heart)."]
    p = ROOT / "reports" / f"cxr_v7_lungcheck_{stamp}.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print(p)


if __name__ == "__main__":
    main()

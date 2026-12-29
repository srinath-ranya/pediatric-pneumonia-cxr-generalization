"""Reproduce the pedlung test result on the public Kermany images with the public V7 lung outlines.

You need (both CC BY 4.0, download them yourself):
  * Kermany et al. 2018 pediatric chest X-rays ("ChestXRay2017" / Mendeley Data 10.17632/rscbjbr9sj), any folder layout;
  * V7 Labs COVID-19 X-ray dataset lung annotations (Darwin JSON files, one per image).

    python eval/evaluate_v7.py --images PATH/TO/KERMANY --v7 PATH/TO/darwin_json --split eval/kermany_v7_split.csv \
        --which test --out results_test.csv

Images are matched to annotations by original file name plus width and height (as in the paper). Scoring, as in the
paper: both lungs together, on a 224 x 224 grid of the whole (squashed) image, V7 "Ignore" polygons excluded; Dice,
recall, precision; medians by label (normal / bacterial / viral). Note that the V7 "Lung" label includes most of the
heart shadow and the retrocardiac lung, and pedlung learned that convention.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

RT = 224


def polys(J, name):
    """Simple polygons with the given class name (the form the V7 lung files use)."""
    return [[(p["x"], p["y"]) for p in a["polygon"]["path"]] for a in J["annotations"]
            if a["name"] == name and "polygon" in a]


def raster(ps, w, h, size=RT):
    im = Image.new("L", (size, size), 0); d = ImageDraw.Draw(im)
    for p in ps:
        if len(p) >= 3:
            d.polygon([(x * size / w, y * size / h) for x, y in p], fill=1)
    return np.array(im, bool)


def scores(P, V, ign):
    P, V = P & ~ign, V & ~ign
    i, sp, sv = (P & V).sum(), P.sum(), V.sum()
    return dict(dice=2 * i / max(sp + sv, 1), recall=i / max(sv, 1), precision=i / sp if sp else float("nan"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--v7", required=True)
    ap.add_argument("--split", default=str(Path(__file__).with_name("kermany_v7_split.csv")))
    ap.add_argument("--which", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--out", default="results_v7.csv")
    ap.add_argument("--weights")
    ap.add_argument("--device")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import pedlung

    want = {(r["fname"], int(r["w"]), int(r["h"])): r for r in csv.DictReader(open(a.split, newline=""))
            if a.which == "all" or r["split"] == a.which}
    files = {}
    for p in Path(a.images).rglob("*"):
        if p.suffix.lower() in (".jpeg", ".jpg", ".png"):
            files.setdefault(p.name, []).append(p)
    ann = {}
    for f in Path(a.v7).glob("*.json"):
        J = json.load(open(f, encoding="utf-8"))
        im = J["image"]
        k = (im["original_filename"], im["width"], im["height"])
        if k in want:
            ann[k] = J
    items = []
    for k in sorted(want):
        if k not in ann:
            continue
        for p in files.get(k[0], []):
            with Image.open(p) as im:
                if im.size == (k[1], k[2]):
                    items.append((k, p)); break
    print(f"{len(want)} split rows, {len(ann)} with annotations, {len(items)} matched to image files")
    if a.limit:
        items = items[:a.limit]
    seg = pedlung.load(a.weights, a.device)
    rows = []
    for n, (k, p) in enumerate(items):
        J = ann[k]; w, h = k[1], k[2]
        V = raster(polys(J, "Lung"), w, h); ig = raster(polys(J, "Ignore"), w, h)
        r = seg.predict(p, qc=True)
        P = np.asarray(Image.fromarray(r.prob.max(0)).resize((RT, RT), Image.BILINEAR)) > 0.5
        row = dict(fname=k[0], w=w, h=h, label=want[k]["label"], **scores(P, V, ig),
                   qc_ok=r.qc["ok"], consistency=r.qc["consistency"])
        rows.append(row)
        if n % 50 == 0:
            print(f"{n}/{len(items)}", flush=True)
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    for g in ("all", "normal", "bacterial", "viral"):
        d = [r["dice"] for r in rows if g == "all" or r["label"] == g]
        if d:
            print(f"{g:9s} n={len(d):4d} median Dice {np.median(d):.3f}  mean {np.mean(d):.3f}  share <0.85 {np.mean(np.array(d) < 0.85):.3f}")


if __name__ == "__main__":
    main()

"""Trust audit of the Kaggle chest CT data (D-032): how many independent scans, and can non-anatomical features
predict the label?

    python scripts/kaggle_trust_audit.py

Inputs: datasets/Kaggle-orig-clean (841 images, manifest.csv; D-014). No model trained in step 2/3 is used and no
test-split model score is looked at; the Kaggle test split is used only as a scan-separated hold-out for the
nuisance classifiers.

Part 1, nuisance features (per image, from the file as stored):
  meta     width, height, aspect, area, PIL mode, file format, bytes per pixel, alpha present, RGB channels equal,
           number of distinct grey levels
  intens   grey-level histogram (16 bins), percentiles 1/5/50/95/99, mean, SD, fraction of pixels at 0 and at 255,
           border-strip (8 px) mean and SD on each side
  Classifiers: logistic regression (standardised) and random forest (500 trees), trained on train+valid and scored on
  Kaggle's test split (4-class and cancer-only 3-class), against chance (majority class and 1/K balanced accuracy).
  Caveat: intensity histograms carry some anatomy (lung area); the meta set carries none.

Part 2, scan clustering: ImageNet ResNet-50 embeddings (grey -> RGB, resize 256, centre crop 224, global-average-pool
features, L2-normalised); two images are linked if they have the same label, the same stored size and cosine
similarity >= t; scans = connected components (single linkage on the thresholded graph) and, as a stricter variant,
average-linkage clusters cut at 1 - t. Reported for t in 0.80-0.95; per-class scan counts, clusters spanning Kaggle
splits, and the nearest-neighbour similarity of each test image to train+valid. Contact sheets (one per class, one
row per cluster at t = 0.90) go to runs/trust/ (git-ignored: they contain the images).

Writes reports/kaggle_trust_audit_<stamp>.md and .json, splits/kaggle_scan_clusters_<stamp>.csv. Refuses to
overwrite.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("datasets/Kaggle-orig-clean")
STAMP = time.strftime("%Y%m%d-%H%M%S")
THRESHOLDS = {"emb": (0.90, 0.93, 0.95, 0.97, 0.98, 0.99), "thumb": (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)}
# v1 (20261124-220323) also required the same stored size; every cancer image has a unique size, so v1 found no
# clusters at all. v2 links on label only and adds the 64 x 64 thumbnail correlation of D-015 as a second measure.
CLASSES = ["adenocarcinoma", "large_cell", "normal", "squamous_cell"]


def features(p: Path) -> dict:
    im = Image.open(p)
    f = {"width": im.width, "height": im.height, "aspect": im.width / im.height, "area": im.width * im.height,
         "mode_" + im.mode: 1, "fmt_" + (im.format or "none"): 1,
         "bytes_per_px": p.stat().st_size / (im.width * im.height), "alpha": int("A" in im.getbands())}
    rgb = np.asarray(im.convert("RGB"), np.int16)
    f["rgb_equal"] = int(np.abs(rgb[..., 0] - rgb[..., 1]).max() == 0 and np.abs(rgb[..., 1] - rgb[..., 2]).max() == 0)
    g = np.asarray(im.convert("L"), np.float32)
    f["grey_levels"] = len(np.unique(g))
    meta = dict(f)
    h = np.histogram(g, bins=16, range=(0, 256))[0] / g.size
    it = {f"hist{i:02d}": v for i, v in enumerate(h)}
    for q in (1, 5, 50, 95, 99):
        it[f"p{q}"] = float(np.percentile(g, q))
    it.update(mean=float(g.mean()), sd=float(g.std()), frac0=float((g == 0).mean()), frac255=float((g == 255).mean()))
    b = 8
    for name, strip in (("top", g[:b]), ("bottom", g[-b:]), ("left", g[:, :b]), ("right", g[:, -b:])):
        it[f"border_{name}_mean"], it[f"border_{name}_sd"] = float(strip.mean()), float(strip.std())
    return meta, it


@torch.no_grad()
def embeddings(paths):
    os.environ.setdefault("TORCH_HOME", "models/torch")
    from torchvision import models, transforms
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.eval().to(dev)
    tf = transforms.Compose([transforms.Grayscale(3), transforms.Resize(256), transforms.CenterCrop(224),
                             transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    for i in range(0, len(paths), 64):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + 64]]).to(dev)
        out.append(torch.nn.functional.normalize(m(x), dim=1).cpu())
    return torch.cat(out).numpy()


def nuisance(X, df, name, rows):
    tr = df["original_split"].isin(["train", "valid"]).to_numpy()
    te = ~tr
    y = df["label"].to_numpy()
    for task, keep in (("4-class", np.ones(len(df), bool)), ("cancer-only", (df["label"] != "normal").to_numpy())):
        a, b = tr & keep, te & keep
        maj = pd.Series(y[a]).value_counts().idxmax()
        K = len(set(y[keep]))
        base = {"set": name, "task": task, "n_train": int(a.sum()), "n_test": int(b.sum()),
                "majority_acc": float((y[b] == maj).mean()), "chance_bal_acc": 1 / K}
        for cname, clf in (("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))),
                           ("forest", RandomForestClassifier(500, random_state=0, class_weight="balanced"))):
            clf.fit(X[a], y[a])
            pr = clf.predict(X[b])
            rows.append(base | {"clf": cname, "acc": float((pr == y[b]).mean()),
                                "bal_acc": float(balanced_accuracy_score(y[b], pr))})
            if cname == "forest" and name == "meta+intens" and task == "cancer-only":
                imp = pd.Series(clf.feature_importances_, index=X.columns if hasattr(X, "columns") else None)
                rows[-1]["top_features"] = ", ".join(imp.sort_values(ascending=False).index[:8])


def thumbs(paths):
    T = np.stack([np.asarray(Image.open(p).convert("L").resize((64, 64), Image.BILINEAR), np.float32).ravel()
                  for p in paths])
    T -= T.mean(1, keepdims=True)
    return T / np.linalg.norm(T, axis=1, keepdims=True)  # rows: unit vectors, so T @ T.T = Pearson r


def clusters(E, df, t, method):
    S = E @ E.T
    same = df["label"].to_numpy()[:, None] == df["label"].to_numpy()[None]
    if method == "components":
        return connected_components((S >= t) & same, directed=False)[1]
    D = np.clip(1 - S, 0, 2)
    D[~same] = 2.0  # never merge across label or stored size
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), "average")
    return fcluster(Z, 1 - t, "distance") - 1


def contact_sheets(df, lab, outdir: Path, thumb=72, max_per_row=14):
    outdir.mkdir(parents=True, exist_ok=True)
    for c in CLASSES:
        d = df[df["label"] == c].assign(cl=lab[df["label"] == c])
        groups = [g for _, g in sorted(d.groupby("cl"), key=lambda kv: -len(kv[1]))]
        H = sum(1 + (len(g) - 1) // max_per_row for g in groups)
        sheet = Image.new("RGB", (max_per_row * thumb, H * thumb + 4 * len(groups)), "white")
        y = 0
        for g in groups:
            for i, (_, r) in enumerate(g.iterrows()):
                im = Image.open(ROOT / r["path"]).convert("RGB")
                im.thumbnail((thumb, thumb))
                col = {"train": (40, 120, 214), "valid": (27, 175, 122), "test": (235, 104, 52)}[r["original_split"]]
                tile = Image.new("RGB", (thumb, thumb), col)
                tile.paste(im, ((thumb - im.width) // 2, (thumb - im.height) // 2))
                sheet.paste(tile, ((i % max_per_row) * thumb, y + (i // max_per_row) * thumb))
            y += (1 + (len(g) - 1) // max_per_row) * thumb + 4
        sheet.save(outdir / f"{c}.png")


def main():
    rep = Path(f"reports/kaggle_trust_audit_{STAMP}.md")
    csv_out = Path(f"splits/kaggle_scan_clusters_{STAMP}.csv")
    for p in (rep, csv_out):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    df = pd.read_csv(ROOT / "manifest.csv")
    meta, inten = zip(*[features(ROOT / p) for p in df["path"]])
    M = pd.DataFrame(meta).fillna(0)
    I = pd.DataFrame(inten)
    df = pd.concat([df, M[["width", "height"]]], axis=1)

    # ---- descriptive: stored geometry by class and split
    geo = (pd.concat([df[["label", "original_split"]], M], axis=1)
           .assign(size=lambda d: d["width"].astype(str) + "x" + d["height"].astype(str)))
    modes = [c for c in M.columns if c.startswith(("mode_", "fmt_"))]
    desc = geo.groupby(["label", "original_split"]).agg(
        n=("size", "size"), distinct_sizes=("size", "nunique"), rgb_equal=("rgb_equal", "mean"),
        alpha=("alpha", "mean"), grey_levels_median=("grey_levels", "median"),
        **{m: (m, "mean") for m in modes}).reset_index()

    # ---- part 1: nuisance classifiers
    rows = []
    nuisance(M, df, "meta", rows)
    nuisance(pd.concat([M, I], axis=1), df, "meta+intens", rows)
    border = I[[c for c in I.columns if c.startswith("border_")]]
    nuisance(pd.concat([M, border], axis=1), df, "meta+border", rows)
    nres = pd.DataFrame(rows)

    # ---- part 2: scan clustering
    feats = {"emb": embeddings([ROOT / p for p in df["path"]]), "thumb": thumbs([ROOT / p for p in df["path"]])}
    E = feats["emb"]
    cl_rows, labels_at = [], {}
    for sim, F_ in feats.items():
        for method in ("components", "average"):
            for t in THRESHOLDS[sim]:
                lab = clusters(F_, df, t, method)
                labels_at[(sim, method, t)] = lab
                d = df.assign(cl=lab)
                te = d["original_split"] == "test"
                mixed = d.groupby("cl")["original_split"].agg(lambda s: "test" in set(s) and len(set(s)) > 1)
                span = d.groupby("cl")["original_split"].nunique()
                r = {"sim": sim, "method": method, "t": t, "clusters": int(d["cl"].nunique()),
                     "test_imgs_in_mixed_clusters": round(float(d.loc[te, "cl"].map(mixed).mean()), 3),
                     "clusters_spanning_splits": int((span > 1).sum())}
                for c in CLASSES:
                    for s in ("train", "valid", "test"):
                        r[f"{c}|{s}"] = int(d[(d["label"] == c) & (d["original_split"] == s)]["cl"].nunique())
                    r[f"{c}|all"] = int(d[d["label"] == c]["cl"].nunique())
                cl_rows.append(r)
    cres = pd.DataFrame(cl_rows)

    # nearest neighbour similarity (same class) of each test image to train+valid, and train to train (other images)
    S = E @ E.T
    lab_arr = df["label"].to_numpy()
    trv = df["original_split"].isin(["train", "valid"]).to_numpy()
    nn = {}
    for c in CLASSES:
        te_i = np.where((lab_arr == c) & ~trv)[0]
        tr_i = np.where((lab_arr == c) & trv)[0]
        if len(te_i) and len(tr_i):
            nn[c] = {"test_to_trainvalid_median": float(np.median(S[np.ix_(te_i, tr_i)].max(1))),
                     "trainvalid_to_trainvalid_median": float(np.median(
                         np.where(np.eye(len(tr_i), dtype=bool), -1, S[np.ix_(tr_i, tr_i)]).max(1)))}

    out_cl = df[["path", "label", "original_split"]].copy()
    for (sim, method, t), lab in labels_at.items():
        out_cl[f"{sim}_{method}_{t:.2f}"] = lab
    out_cl.to_csv(csv_out, index=False)
    for t in (0.70, 0.80):
        contact_sheets(df, labels_at[("thumb", "average", t)],
                       Path(f"runs/trust/contact_sheets_{STAMP}/thumb_avg_{t:.2f}"))

    # ---- report
    L = [f"# Kaggle chest CT trust audit ({STAMP})", "",
         "D-032. Data: `datasets/Kaggle-orig-clean` (841 images). Script: `scripts/kaggle_trust_audit.py`.", "",
         "## 1. Stored image properties by class and split", "", desc.to_markdown(index=False, floatfmt=".2f"), "",
         "## 2. Nuisance-feature classifiers (train+valid -> Kaggle test split)", "",
         "`meta` = geometry and file properties only (no pixel content); `meta+intens` adds grey-level histogram, "
         "percentiles and border statistics.", "",
         nres.to_markdown(index=False, floatfmt=".3f"), "",
         "## 3. Estimated scans (clusters)", "",
         "Links only between images with the same label. `sim`: `emb` = cosine of ImageNet ResNet-50 embeddings, "
         "`thumb` = Pearson r of 64 x 64 grey thumbnails (D-015). `components` = connected components of the graph "
         "sim >= t (loose: chains merge); `average` = average-linkage clusters cut at 1 - t (stricter). "
         "`test_imgs_in_mixed_clusters` = fraction of test images whose cluster also holds train/valid images; Kaggle "
         "split by scan (D-030), so a high value means the threshold merges different scans (calibration). Columns "
         "`class|split` give the number of clusters containing images of that class and split. (v1 of this audit, "
         "20261124-220323, also required equal stored size; every cancer image has a unique size, so it found none.)",
         "", cres.to_markdown(index=False), "",
         "## 4. Nearest-neighbour embedding similarity (same class)", "",
         pd.DataFrame(nn).T.to_markdown(floatfmt=".3f"), "",
         f"Cluster labels: `{csv_out}`. Contact sheets (thumbnail r, average linkage, t = 0.70 and 0.80; tile colour: blue train, green "
         f"valid, orange test): `runs/trust/contact_sheets_{STAMP}/` (git-ignored).", ""]
    rep.write_text("\n".join(L), encoding="utf-8")
    Path(rep.with_suffix(".json")).write_text(json.dumps(
        {"nuisance": rows, "clusters": cl_rows, "nn": nn, "descriptive": desc.to_dict("records")}, indent=1, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    main()

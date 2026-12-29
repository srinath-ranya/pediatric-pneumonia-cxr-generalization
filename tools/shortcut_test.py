"""Shortcut test: can a dataset's labels be predicted from file properties alone, without looking at the image content?

If yes, a model trained on the raw images can learn that shortcut (for example "small files are pneumonia") instead of
the disease, and its accuracy on that dataset will overstate how well it works elsewhere. The full guide, with how to
read the output, is in SHORTCUT_TEST.md next to this file.

    python shortcut_test.py DATA_DIR                                  # one sub-folder per class
    python shortcut_test.py DATA_DIR --merge pneumonia=bacterial,viral --positive pneumonia
    python shortcut_test.py TRAIN_DIR --test TEST_DIR                 # fit on one split, score another
    python shortcut_test.py DATA_DIR --group-regex "person(\\d+)_"     # keep a patient's images in one fold
    python shortcut_test.py DATA_DIR --intensity --json report.json

Method (fixed; the defaults are what the guide describes):
  Features  File properties read from the file header, never the pixel content: width, height, aspect ratio, pixel
            count, file size, bytes per pixel, colour (grey or colour), bit depth, file format. With --intensity, also
            four whole-image grey-level summaries (mean, standard deviation, mean of a 5% border, share of near-black
            pixels): these can reveal different processing or scanners but also touch content, so they are reported
            separately.
  Model     Random forest (500 trees, minimum 5 samples per leaf, balanced class weights, seed 0).
  Scoring   Without --test: 5-fold cross-validation, stratified by class and, if groups are given, keeping each group in
            one fold; every image is scored by a model that did not see it (or its group). With --test: fit on
            DATA_DIR, score TEST_DIR. AUC is computed for each class against the rest (or for --positive against the
            rest), with a 95% bootstrap interval (2,000 resamples; by group if groups are given).
  Single    Each property on its own: its direction (higher values mean the class, or lower) is learned from DATA, and
            its AUC with a 95% bootstrap interval is measured on the scored images (TEST with --test; otherwise DATA,
            where learning one direction adds almost no optimism). A single property can beat the forest when the
            two splits differ, because a simple "bigger means normal" rule transfers better than learned cut-offs.
  Verdict   The strongest evidence: the highest lower end of a 95% interval, from the forest or any single property:
            >= 0.70 "strong shortcut", >= 0.60 "shortcut", >= 0.55 "weak signal", otherwise "no clear shortcut".
            Rules of thumb, explained in the guide.

Needs Python 3.9+, numpy, pillow and scikit-learn; pydicom only for DICOM files. Reads files; writes nothing unless
--json is given. Part of the WaveScreen pediatric pneumonia study (D-137); research use only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp"}
DCM_EXT = {".dcm", ".dicom"}
FILE_FEATURES = ["width", "height", "aspect_ratio", "pixel_count", "file_size_bytes", "bytes_per_pixel",
                 "is_colour", "bit_depth", "format"]
INT_FEATURES = ["mean_grey", "std_grey", "border_mean_grey", "share_near_black"]
BIT_DEPTH = {"1": 1, "L": 8, "P": 8, "RGB": 8, "RGBA": 8, "I;16": 16, "I;16B": 16, "I": 32, "F": 32, "LA": 8, "CMYK": 8}


def list_files(root: Path) -> list[tuple[Path, str]]:
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))):
        for f in sorted(d.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMG_EXT | DCM_EXT:
                out.append((f, d.name))
    return out


def read(f: Path, intensity: bool) -> dict:
    ext = f.suffix.lower()
    r = {"file_size_bytes": f.stat().st_size, "format": ext.lstrip(".").replace("jpeg", "jpg").replace("dicom", "dcm")}
    if ext in DCM_EXT:
        import pydicom
        d = pydicom.dcmread(f, stop_before_pixels=not intensity)
        w, h = int(d.Columns), int(d.Rows)
        r.update(width=w, height=h, is_colour=int(getattr(d, "SamplesPerPixel", 1) > 1),
                 bit_depth=int(getattr(d, "BitsStored", getattr(d, "BitsAllocated", 16))))
        arr = d.pixel_array.astype(np.float32) if intensity else None
    else:
        from PIL import Image
        with Image.open(f) as im:
            w, h = im.size
            r.update(width=w, height=h, is_colour=int(im.mode not in ("1", "L", "I;16", "I;16B", "I", "F", "LA", "P")),
                     bit_depth=BIT_DEPTH.get(im.mode, 8))
            arr = np.asarray(im.convert("L"), np.float32) if intensity else None
    r["aspect_ratio"] = w / h
    r["pixel_count"] = w * h
    r["bytes_per_pixel"] = r["file_size_bytes"] / (w * h)
    if intensity:
        a = (arr - arr.min()) / max(float(arr.max() - arr.min()), 1e-6)
        b = max(1, int(0.05 * min(a.shape)))
        border = np.concatenate([a[:b].ravel(), a[-b:].ravel(), a[:, :b].ravel(), a[:, -b:].ravel()])
        r.update(mean_grey=float(a.mean()), std_grey=float(a.std()), border_mean_grey=float(border.mean()),
                 share_near_black=float((a < 0.05).mean()))
    return r


def table(files, intensity, fmt_codes=None):
    rows, labels, keep = [], [], []
    for f, lab in files:
        try:
            rows.append(read(f, intensity))
            labels.append(lab)
            keep.append(f)
        except Exception as e:  # unreadable file: report and skip
            print(f"  skipped {f.name}: {e}", file=sys.stderr)
    fmt_codes = fmt_codes or {v: i for i, v in enumerate(sorted({r["format"] for r in rows}))}
    for r in rows:
        r["format"] = fmt_codes.get(r["format"], -1)
    return rows, labels, keep, fmt_codes


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def boot_ci(y, s, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.nonzero(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        v = auc(y[ii], s[ii])
        if v == v:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def verdict(lo):
    return ("strong shortcut" if lo >= 0.70 else "shortcut" if lo >= 0.60 else "weak signal" if lo >= 0.55
            else "no clear shortcut")


def scores(X, y, groups, Xte=None, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    rf = lambda: RandomForestClassifier(500, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=-1)
    k = len(np.unique(y))
    if Xte is not None:
        return rf().fit(X, y).predict_proba(Xte)
    P = np.zeros((len(y), k))
    cv = (StratifiedGroupKFold(5, shuffle=True, random_state=seed) if len(np.unique(groups)) < len(y)
          else StratifiedKFold(5, shuffle=True, random_state=seed))
    for tr, te in cv.split(X, y, groups):
        m = rf().fit(X[tr], y[tr])
        P[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
    return P


def main() -> int:
    ap = argparse.ArgumentParser(description="Can file properties alone predict the labels? (see SHORTCUT_TEST.md)")
    ap.add_argument("data", type=Path, help="folder with one sub-folder of images per class")
    ap.add_argument("--test", type=Path, help="optional second folder (same class names): fit on DATA, score TEST")
    ap.add_argument("--merge", action="append", default=[], metavar="NEW=A,B",
                    help="merge classes, e.g. pneumonia=bacterial,viral (repeatable)")
    ap.add_argument("--positive", help="class to score against all others (default: every class, one at a time)")
    ap.add_argument("--group-regex", help="regex whose first group in the file name is a patient or study ID")
    ap.add_argument("--groups-csv", type=Path, help="CSV with columns file,group (file name or path relative to DATA)")
    ap.add_argument("--intensity", action="store_true", help="also test four grey-level summaries (see the guide)")
    ap.add_argument("--json", type=Path, help="write the full report as JSON")
    a = ap.parse_args()

    merge = {}
    for m in a.merge:
        new, olds = m.split("=", 1)
        merge.update({o.strip(): new.strip() for o in olds.split(",")})
    files = [(f, merge.get(lab, lab)) for f, lab in list_files(a.data)]
    if not files:
        print(f"no images found in sub-folders of {a.data}")
        return 1
    print(f"reading {len(files)} files from {a.data} ...")
    rows, labels, paths, codes = table(files, a.intensity)
    gmap = {}
    if a.groups_csv:
        import csv
        for r in csv.DictReader(open(a.groups_csv, newline="")):
            gmap[r["file"]] = r["group"]
    rx = re.compile(a.group_regex) if a.group_regex else None

    def group_of(p: Path):
        if gmap:
            return gmap.get(p.name, gmap.get(p.relative_to(a.data).as_posix(), p.name))
        if rx and (m_ := rx.search(p.name)):
            return m_.group(1)
        return str(p)
    groups = np.array([group_of(p) for p in paths])

    classes = sorted(set(labels))
    if len(classes) < 2:
        print("need at least two classes (sub-folders)")
        return 1
    y = np.array([classes.index(l) for l in labels])
    feats = FILE_FEATURES + (INT_FEATURES if a.intensity else [])
    sets = {"file properties": FILE_FEATURES} | ({"file properties + grey-level summaries": feats} if a.intensity else {})
    X_all = np.array([[r[f] for f in feats] for r in rows], float)

    Xte_all = yte = gte = None
    if a.test:
        tfiles = [(f, merge.get(lab, lab)) for f, lab in list_files(a.test)]
        print(f"reading {len(tfiles)} test files from {a.test} ...")
        trows, tlabels, tpaths, _ = table(tfiles, a.intensity, codes)
        tlabels = [l for l in tlabels]
        unknown = set(tlabels) - set(classes)
        if unknown:
            print(f"test classes not in DATA: {sorted(unknown)}")
            return 1
        Xte_all = np.array([[r[f] for f in feats] for r in trows], float)
        yte = np.array([classes.index(l) for l in tlabels])
        gte = np.array([group_of(p) for p in tpaths]) if (rx or gmap) else np.array([str(p) for p in tpaths])

    targets = [a.positive] if a.positive else (classes if len(classes) > 2 else [classes[1]])
    if a.positive and a.positive not in classes:
        print(f"--positive {a.positive!r} is not a class; classes: {classes}")
        return 1
    ys, gs = (yte, gte) if a.test else (y, groups)
    rep = {"data": str(a.data), "test": str(a.test) if a.test else None, "n": len(y),
           "classes": {c: int((y == i).sum()) for i, c in enumerate(classes)},
           "test_classes": ({c: int((yte == i).sum()) for i, c in enumerate(classes)} if a.test else None),
           "groups": int(len(np.unique(groups))), "scoring": "train/test" if a.test else "5-fold cross-validation",
           "feature_sets": {}, "single_features": {}}
    print(f"\nclasses: {rep['classes']}" + (f"; test: {rep['test_classes']}" if a.test else "") +
          f"; groups: {rep['groups']}" + ("" if (rx or gmap) else " (one per image: no --group-regex/--groups-csv)"))
    print(f"scoring: {rep['scoring']}\n")
    for name, fs in sets.items():
        cols = [feats.index(f) for f in fs]
        P = scores(X_all[:, cols], y, groups, None if Xte_all is None else Xte_all[:, cols])
        res = {}
        for t in targets:
            i = classes.index(t)
            yy = (ys == i).astype(int)
            v = auc(yy, P[:, i])
            lo, hi = boot_ci(yy, P[:, i], gs)
            res[t] = {"auc": v, "ci95": [lo, hi], "verdict": verdict(lo)}
        rep["feature_sets"][name] = res
        print(f"== {name} ({', '.join(fs)})")
        for t, r in res.items():
            print(f"   {t} vs rest: AUC {r['auc']:.3f} (95% CI {r['ci95'][0]:.3f}-{r['ci95'][1]:.3f})  ->  {r['verdict']}")
    main_t = targets[0]
    i = classes.index(main_t)
    yfit = (y == i).astype(int)
    Xs, yy = (Xte_all, (yte == i).astype(int)) if a.test else (X_all, yfit)
    print(f"\n== each property on its own ({main_t} vs rest; direction learned from {a.data.name}; 0.5 = no information)")
    single = {}
    for j, f in enumerate(feats):
        d = auc(yfit, X_all[:, j])
        sign = -1.0 if d == d and d < 0.5 else 1.0
        if np.ptp(np.concatenate([X_all[:, j], Xs[:, j]])) == 0:
            single[f] = {"auc": float("nan"), "ci95": [float("nan")] * 2, "direction": "constant"}
            continue
        v = auc(yy, sign * Xs[:, j])
        lo, hi = boot_ci(yy, sign * Xs[:, j], gs) if v == v else (float("nan"), float("nan"))
        single[f] = {"auc": v, "ci95": [lo, hi], "direction": "higher" if sign > 0 else "lower"}
    for f, r in sorted(single.items(), key=lambda kv: -(kv[1]["auc"] if kv[1]["auc"] == kv[1]["auc"] else 0)):
        if r["auc"] == r["auc"]:
            print(f"   {f:18s} AUC {r['auc']:.3f} (95% CI {r['ci95'][0]:.3f}-{r['ci95'][1]:.3f}); "
                  f"{main_t} has {r['direction']} values")
        else:
            print(f"   {f:18s} constant: no information")
    rep["single_features"] = {main_t: single}
    lows = [r["ci95"][0] for r in rep["feature_sets"]["file properties"].values()]
    lows += [r["ci95"][0] for f, r in single.items() if f in FILE_FEATURES and r["ci95"][0] == r["ci95"][0]]
    worst = max(lows)
    rep["verdict"] = verdict(worst)
    print(f"\nVerdict (file properties): {verdict(worst)} (best lower 95% bound {worst:.3f})")
    print("\nSummary: " + {"strong shortcut": "file properties alone predict the labels well. Models trained on these "
                           "images can score highly without learning the disease; check them on data from elsewhere.",
                           "shortcut": "file properties predict the labels clearly better than chance. Treat high "
                           "accuracy on this dataset with caution.",
                           "weak signal": "a small but measurable signal. Worth checking with --intensity and by source.",
                           "no clear shortcut": "no clear signal from file properties. This does not rule out other "
                           "shortcuts (text markers, borders, positioning)."}[verdict(worst)])
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1))
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

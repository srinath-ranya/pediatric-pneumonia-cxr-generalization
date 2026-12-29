"""Clean the pediatric chest X-ray dataset of Kermany et al. (Cell 2018) and build its splits (D-038), version 2.

v2 (2026-11-25) replaces v1 (datasets/Pediatric-CXR, reports/pcxr_cleaning.md, kept unchanged): v1 used thumbnail
r >= 0.95 for near-duplicates, and checking its 12 flagged pairs by eye showed different radiographs (different rib
positions, markers, timestamps); no flagged pair reached r 0.98, while true re-saved copies sit above 0.99. v1 thus
dropped 48 images as label conflicts and merged unrelated children into shared groups. v2 requires r >= 0.98. v1 also
rejected person447_virus_921_1.jpeg (extra "_1" suffix); v2 accepts that suffix.

Source (read-only, never modified): datasets/Pediatric-CXR-raw, a junction to <data>/chest_xray
(Kaggle "Chest X-Ray Images (Pneumonia)" layout of Mendeley rscbjbr9sj v2: {train,val,test}/{NORMAL,PNEUMONIA}).
Cleaned copy: datasets/Pediatric-CXR-v2/{train,val,test}/{normal,bacterial,viral}/<original file name>, byte-for-byte
copies of the kept files (no re-encoding, no resizing), each verified by MD5 against its source (step 9).

Steps (each logged with counts in reports/pcxr_cleaning_v2.md):
  1. Inventory both copies (top level and the nested chest_xray/chest_xray), confirm the nested copy is byte-identical,
     ignore __MACOSX and .DS_Store; use the top-level copy.
  2. Labels: 3 classes from the file name (normal / bacterial / viral); check folder and file name agree.
  3. Decode every image; record size, mode, bytes; check whether RGB files are grey images stored as RGB.
  4. Exact duplicates: same pixel content (MD5 of the decoded greyscale array). Same label: keep one (the test copy if
     the group touches test, else the first path in sort order). Different labels: drop every copy (label conflict).
  5. Near-duplicates: perceptual hash (pHash, Hamming <= 10) as candidates, confirmed by Pearson r >= 0.98 between
     64 x 64 greyscale thumbnails. Same label: linked into one group (so they never straddle splits). Different
     labels: reported and dropped (likely the same radiograph with two labels).
  6. Patient groups: pneumonia files person<N>_<bacteria|virus>_<k> -> group P<N>, the same group for bacterial and
     viral files with the same N (conservative: the file names cannot tell whether the numbering is shared);
     normal files IM-<N>-<k> -> NA<N>, NORMAL2-IM-<N>-<k> -> NB<N>. Groups are then merged through near-duplicate
     links (union-find).
  7. Splits. Test = Kaggle/paper test split (624 images) minus step 4/5 drops. Train pool = Kaggle train + val.
     Any train-pool image whose group also has a test image is removed (patient leakage). Validation = a group-wise
     random 12% of the remaining train pool, stratified by the group's label set, seed 0.
  8. Nuisance-feature (shortcut) check on the clean split: random forest on image width, height, aspect, pixel count,
     RGB flag and JPEG bytes per pixel, trained on clean train, scored on clean test.
  9. Copy the kept files into datasets/Pediatric-CXR-v2 (refuses to run if that folder already exists, so an earlier
     copy is never overwritten), verify every copy's MD5, write datasets/Pediatric-CXR-v2/README.md and manifest.csv.

Outputs: splits/pcxr_manifest_v2.csv (every source file, status, reason), splits/pcxr_clean_split_v2.csv (kept files and
split), reports/pcxr_cleaning_v2.md, reports/pcxr_cleaning_dropped_v2.csv, reports/figures/pcxr_cleaning_v2/*.png.

    python scripts/build_pediatric_cxr.py
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets" / "Pediatric-CXR-raw"
DST = ROOT / "datasets" / "Pediatric-CXR-v2"
SPLITS = ("train", "val", "test")
PH_MAX, R_MIN, VAL_FRAC, SEED = 10, 0.98, 0.12, 0
WORKERS = 4  # 16 workers exhausted the Windows paging file on 2026-11-25 (C: nearly full)


def parse(fname: str):
    m = re.fullmatch(r"person(\d+)_(bacteria|virus)_(\d+)(_\d+)?\.jpe?g", fname, re.I)
    if m:
        return ("bacterial" if m.group(2).lower() == "bacteria" else "viral"), f"P{m.group(1)}"
    m = re.fullmatch(r"(NORMAL2-)?IM-(\d+)-\d+(-\d+)?\.jpe?g", fname, re.I)
    if m:
        return "normal", ("NB" if m.group(1) else "NA") + m.group(2)
    return None, None


def file_md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def describe(path: str):
    import imagehash
    im = Image.open(path)
    w, h, mode = im.width, im.height, im.mode
    im.load()
    rgb_is_grey = None
    if mode == "RGB":
        a = np.asarray(im)
        rgb_is_grey = bool(np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2]))
    g = im.convert("L")
    ga = np.asarray(g)
    pix_md5 = hashlib.md5(ga.tobytes() + f"{w}x{h}".encode()).hexdigest()
    thumb = np.asarray(g.resize((64, 64), Image.BILINEAR), np.float32).ravel()
    ph = int(str(imagehash.phash(g)), 16)
    return dict(w=w, h=h, mode=mode, rgb_is_grey=rgb_is_grey, bytes=os.path.getsize(path), file_md5=file_md5(path),
                pix_md5=pix_md5, phash=ph, mean=float(ga.mean()), std=float(ga.std())), thumb


class UF:
    def __init__(s):
        s.p = {}

    def find(s, x):
        s.p.setdefault(x, x)
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]
            x = s.p[x]
        return x

    def union(s, a, b):
        s.p[s.find(a)] = s.find(b)


def main():
    t0 = time.time()
    if DST.exists():
        raise SystemExit(f"{DST} already exists; refusing to overwrite an earlier cleaned copy (CLAUDE.md section 2)")
    log = []
    L = log.append

    # ---- 1. inventory ----
    junk = Counter()
    recs = []
    for dirpath, _, files in os.walk(SRC):
        rel = Path(dirpath).relative_to(SRC)
        for f in files:
            parts = rel.parts
            if "__MACOSX" in parts or f == ".DS_Store" or f.startswith("._"):
                junk["__MACOSX" if "__MACOSX" in parts else ".DS_Store"] += 1
                continue
            if parts and parts[0] == "chest_xray":
                continue
            recs.append(dict(split=parts[0], folder=parts[1], fname=f, path=str(SRC / rel / f)))
    recs.sort(key=lambda r: r["path"])
    nested_mismatch, nested_missing = 0, 0
    for r in recs:
        q = SRC / "chest_xray" / r["split"] / r["folder"] / r["fname"]
        if not q.exists():
            nested_missing += 1
        elif file_md5(q) != file_md5(r["path"]):
            nested_mismatch += 1
    n_nested = sum(1 for dp, _, fs in os.walk(SRC / "chest_xray") for f in fs
                   if f.lower().endswith((".jpeg", ".jpg")))
    L(f"1. Inventory: {len(recs)} images in the top-level copy; nested copy chest_xray/chest_xray has {n_nested} images, "
      f"{nested_missing} missing and {nested_mismatch} differing from the top-level copy (byte MD5), so it is an exact "
      f"duplicate and is ignored. Ignored system files: {dict(junk)}.")

    # ---- 2. labels ----
    bad = 0
    for r in recs:
        r["label"], r["group0"] = parse(r["fname"])
        ok = r["label"] is not None and ((r["folder"] == "NORMAL") == (r["label"] == "normal"))
        bad += not ok
        r["status"], r["reason"] = ("keep", "") if ok else ("drop", "unparseable name or folder/name mismatch")
    tab = Counter((r["split"], r["label"]) for r in recs)
    L(f"2. Labels from file names: {bad} files unparseable or in the wrong folder. Counts by original split: " +
      "; ".join(f"{s}: " + ", ".join(f"{c} {tab[(s, c)]}" for c in ("normal", "bacterial", "viral")) for s in SPLITS) + ".")

    # ---- 3. decode ----
    with Pool(WORKERS) as pool:
        out = pool.map(describe, [r["path"] for r in recs], chunksize=32)
    thumbs = np.stack([t for _, t in out])
    for r, (d, _) in zip(recs, out):
        r.update(d)
    modes = Counter((r["label"], r["mode"]) for r in recs)
    rgb = [r for r in recs if r["mode"] == "RGB"]
    L(f"3. Decoding: all {len(recs)} files decode. Modes by class: {dict(modes)}. Of {len(rgb)} RGB files, "
      f"{sum(r['rgb_is_grey'] for r in rgb)} have identical R, G and B channels (grey images saved as RGB). "
      "Models read every image as greyscale, so the mode itself carries no pixel information, but it is a file-format "
      "cue (only pneumonia files are RGB).")

    # ---- 4. exact duplicates ----
    by_pix = defaultdict(list)
    for i, r in enumerate(recs):
        by_pix[r["pix_md5"]].append(i)
    ex_groups = [v for v in by_pix.values() if len(v) > 1]
    n_conf, n_dup_drop, cross_split = 0, 0, 0
    for g in ex_groups:
        labs = {recs[i]["label"] for i in g}
        splits = {recs[i]["split"] for i in g}
        cross_split += len(splits) > 1
        if len(labs) > 1:
            for i in g:
                recs[i]["status"], recs[i]["reason"] = "drop", "exact duplicate with a different label"
                n_conf += 1
            continue
        g = sorted(g, key=lambda i: (recs[i]["split"] != "test", recs[i]["path"]))
        for i in g[1:]:
            recs[i]["status"], recs[i]["reason"] = "drop", f"exact duplicate of {Path(recs[g[0]]['path']).name}"
            n_dup_drop += 1
    same_file = sum(1 for v in Counter(r["file_md5"] for r in recs).values() if v > 1)
    L(f"4. Exact duplicates (identical decoded pixels): {len(ex_groups)} groups ({same_file} with identical file bytes), "
      f"{cross_split} spanning more than one split. Dropped {n_dup_drop} redundant copies and {n_conf} files in "
      f"label-conflicting groups.")

    # ---- 5. near duplicates ----
    idx = [i for i, r in enumerate(recs) if r["status"] == "keep"]
    ph = np.array([recs[i]["phash"] for i in idx], dtype=np.uint64)
    tz = thumbs[idx] - thumbs[idx].mean(1, keepdims=True)
    tz /= np.linalg.norm(tz, axis=1, keepdims=True) + 1e-8
    pairs = []
    for a in range(len(idx)):
        x = np.bitwise_xor(ph[a], ph[a + 1:])
        ham = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        for b in np.nonzero(ham <= PH_MAX)[0] + a + 1:
            r_ = float(tz[a] @ tz[b])
            if r_ >= R_MIN:
                pairs.append((idx[a], idx[b], int(ham[b - a - 1]), r_))
    uf = UF()
    for r in recs:
        uf.find(r["group0"])
    near_conf, near_same, near_cross = [], 0, 0
    for i, j, ham, r_ in pairs:
        if recs[i]["label"] != recs[j]["label"]:
            near_conf.append((i, j, ham, r_))
        else:
            near_same += 1
            near_cross += recs[i]["split"] != recs[j]["split"]
            uf.union(recs[i]["group0"], recs[j]["group0"])
    for i, j, _, _ in near_conf:
        for k in (i, j):
            recs[k]["status"], recs[k]["reason"] = "drop", "near-duplicate of an image with a different label"
    n_nc = len({k for i, j, _, _ in near_conf for k in (i, j)})
    L(f"5. Near-duplicates (pHash Hamming <= {PH_MAX} and thumbnail r >= {R_MIN}): {len(pairs)} pairs; {near_same} "
      f"with the same label ({near_cross} of them across original splits) are linked into one patient group; "
      f"{len(near_conf)} pairs with different labels -> {n_nc} files dropped. (v1 of this cleaning used r >= 0.95 and "
      "flagged 94 pairs, all with r 0.950-0.972; the 12 shown on its contact sheet "
      "(`reports/figures/pcxr_cleaning/near_duplicate_pairs.png`) were checked by eye and are different radiographs, "
      "so the threshold was raised to 0.98.)")

    # ---- 6. groups ----
    for r in recs:
        r["group"] = uf.find(r["group0"])
    g_labels = defaultdict(set)
    for r in recs:
        if r["status"] == "keep":
            g_labels[r["group"]].add(r["label"])
    both = sum(1 for v in g_labels.values() if {"bacterial", "viral"} <= v)
    ipg = Counter(r["group"] for r in recs if r["status"] == "keep")
    L(f"6. Patient groups: {len(g_labels)} groups among kept files ({both} contain both bacterial and viral files "
      f"because the person number is shared); images per group: median {int(np.median(list(ipg.values())))}, "
      f"max {max(ipg.values())}; {sum(v > 1 for v in ipg.values())} groups have more than one image.")

    # ---- 7. splits ----
    test_groups = {r["group"] for r in recs if r["status"] == "keep" and r["split"] == "test"}
    leak = 0
    for r in recs:
        if r["status"] == "keep" and r["split"] in ("train", "val") and r["group"] in test_groups:
            r["status"], r["reason"] = "drop", "patient group also in the test split (leakage)"
            leak += 1
    pool_groups = sorted({r["group"] for r in recs if r["status"] == "keep" and r["split"] != "test"})
    strata = defaultdict(list)
    for g in pool_groups:
        strata["+".join(sorted(g_labels[g]))].append(g)
    rng = np.random.default_rng(SEED)
    val_groups = set()
    for k in sorted(strata):
        gs = strata[k]
        rng.shuffle(gs)
        val_groups.update(gs[:int(round(VAL_FRAC * len(gs)))])
    for r in recs:
        if r["status"] == "keep":
            r["clean_split"] = "test" if r["split"] == "test" else ("val" if r["group"] in val_groups else "train")
        else:
            r["clean_split"] = ""
    ct = Counter((r["clean_split"], r["label"]) for r in recs if r["status"] == "keep")
    L(f"7. Splits: {leak} train/val images dropped because their patient group is also in test. Clean split " +
      "; ".join(f"{s}: " + ", ".join(f"{c} {ct[(s, c)]}" for c in ("normal", "bacterial", "viral")) +
                f" (total {sum(ct[(s, c)] for c in ('normal', 'bacterial', 'viral'))})" for s in SPLITS) + ".")

    # ---- 8. nuisance features ----
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    lab_id = {"normal": 0, "bacterial": 1, "viral": 2}

    def feats(split):
        rs = [r for r in recs if r["status"] == "keep" and r["clean_split"] == split]
        X = np.array([[r["w"], r["h"], r["w"] / r["h"], r["w"] * r["h"], r["mode"] == "RGB", r["bytes"] / (r["w"] * r["h"])]
                      for r in rs], float)
        return X, np.array([lab_id[r["label"]] for r in rs])
    Xtr, ytr = feats("train")
    Xte, yte = feats("test")
    sc = []
    for name, cols in (("size and aspect only", [0, 1, 2, 3]), ("all six file features", list(range(6)))):
        rf = RandomForestClassifier(500, min_samples_leaf=5, random_state=0, class_weight="balanced").fit(Xtr[:, cols], ytr)
        p = rf.predict_proba(Xte[:, cols])
        m = yte > 0
        sc.append((name, balanced_accuracy_score(yte, p.argmax(1)), roc_auc_score(yte > 0, 1 - p[:, 0]),
                   roc_auc_score(yte[m] == 1, p[m, 1] / (p[m, 1] + p[m, 2]))))
    L("8. Shortcut check (random forest on file properties only, clean train -> clean test): " + "; ".join(
        f"{n}: 3-class balanced accuracy {b:.3f} (chance 0.333), normal-vs-pneumonia AUC {a1:.3f}, "
        f"bacterial-vs-viral AUC {a2:.3f}" for n, b, a1, a2 in sc) + ".")

    # ---- 9. copy ----
    import shutil
    kept = [r for r in recs if r["status"] == "keep"]
    for r in kept:
        dst = DST / r["clean_split"] / r["label"] / r["fname"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise SystemExit(f"name clash in the cleaned copy: {dst}")
        shutil.copy2(r["path"], dst)
        r["clean_path"] = str(dst.relative_to(ROOT)).replace("\\", "/")
    bad_copy = [r["clean_path"] for r in kept if file_md5(ROOT / r["clean_path"]) != r["file_md5"]]
    if bad_copy:
        raise SystemExit(f"{len(bad_copy)} copies differ from their source, e.g. {bad_copy[:3]}")
    n_bytes = sum(r["bytes"] for r in kept)
    L(f"9. Copied {len(kept)} kept files ({n_bytes / 1e9:.2f} GB) byte-for-byte into `datasets/Pediatric-CXR-v2/"
      "{train,val,test}/{normal,bacterial,viral}/` under their original names; every copy's MD5 matches its source.")
    for r in recs:
        r.setdefault("clean_path", "")

    # ---- outputs ----
    (ROOT / "splits").mkdir(exist_ok=True)
    cols = ["path", "split", "folder", "fname", "label", "group0", "group", "status", "reason", "clean_split",
            "clean_path", "w", "h",
            "mode", "rgb_is_grey", "bytes", "file_md5", "pix_md5", "mean", "std"]
    rel = lambda p: str(Path(p).relative_to(ROOT)).replace("\\", "/")
    with open(ROOT / "splits" / "pcxr_manifest_v2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow({**r, "path": rel(r["path"])})
    with open(ROOT / "splits" / "pcxr_clean_split_v2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "group", "split", "orig_split", "source_path"])
        for r in kept:
            w.writerow([r["clean_path"], r["label"], r["group"], r["clean_split"], r["split"], rel(r["path"])])
    import shutil as _sh
    _sh.copy2(ROOT / "splits" / "pcxr_clean_split_v2.csv", DST / "manifest.csv")
    with open(ROOT / "reports" / "pcxr_cleaning_dropped_v2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "orig_split", "label", "group", "reason"])
        for r in recs:
            if r["status"] == "drop":
                w.writerow([rel(r["path"]), r["split"], r["label"], r["group"], r["reason"]])
    with open(ROOT / "reports" / "pcxr_cleaning_nearpairs_v2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path_a", "label_a", "split_a", "path_b", "label_b", "split_b", "phash_hamming", "thumb_r"])
        for i, j, ham, r_ in pairs:
            w.writerow([rel(recs[i]["path"]), recs[i]["label"], recs[i]["split"], rel(recs[j]["path"]),
                        recs[j]["label"], recs[j]["split"], ham, f"{r_:.4f}"])

    # contact sheet of near-duplicate pairs (label conflicts first, then cross-split)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir = ROOT / "reports" / "figures" / "pcxr_cleaning_v2"
    figdir.mkdir(parents=True, exist_ok=True)
    show = near_conf[:6] + [p for p in pairs if recs[p[0]]["label"] == recs[p[1]]["label"]
                            and recs[p[0]]["split"] != recs[p[1]]["split"]][:6]
    if show:
        fig, axs = plt.subplots(len(show), 2, figsize=(5, 2.4 * len(show)))
        axs = np.atleast_2d(axs)
        for row, (i, j, ham, r_) in zip(axs, show):
            for ax, k in zip(row, (i, j)):
                ax.imshow(Image.open(recs[k]["path"]).convert("L"), cmap="gray")
                ax.set_title(f"{recs[k]['split']}/{recs[k]['fname']}\n{recs[k]['label']}", fontsize=6)
                ax.axis("off")
            row[0].text(0, -0.25, f"pHash {ham}, r {r_:.3f}", transform=row[0].transAxes, fontsize=6)
        fig.tight_layout()
        fig.savefig(figdir / "near_duplicate_pairs.png", dpi=110)
        plt.close(fig)

    md = ["# Pediatric chest X-ray (Kermany 2018): cleaning log (D-038)", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/build_pediatric_cxr.py` in "
          f"{time.time() - t0:.0f} s. Source: `datasets/Pediatric-CXR-raw` (junction to `<data>/chest_xray`, "
          "read-only; no image was copied, moved or modified). Rules are in the script's docstring and were fixed "
          "before the run.", "", "## Steps and counts", ""]
    md += [f"- {s}" for s in log]
    md += ["", "## Outputs", "",
           "- `splits/pcxr_manifest_v2.csv`: every source image with label, patient group, measured properties, status "
           "and drop reason.",
           "- `splits/pcxr_clean_split_v2.csv`: the kept images with the clean split (train / val / test) and the original "
           "split.",
           "- `reports/pcxr_cleaning_dropped_v2.csv`: every dropped image and why.",
           "- `reports/pcxr_cleaning_nearpairs_v2.csv`, `reports/figures/pcxr_cleaning_v2/near_duplicate_pairs.png`: "
           "near-duplicate pairs for checking by eye."]
    (ROOT / "reports" / "pcxr_cleaning_v2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    readme = ["# Pediatric-CXR-v2 (cleaned copy)", "",
              "Pediatric chest X-rays (anterior-posterior, children aged 1-5, Guangzhou Women and Children's Medical "
              "Center) from Kermany et al., Cell 2018, doi:10.1016/j.cell.2018.02.010; data: Mendeley rscbjbr9sj v2, "
              "CC BY 4.0, as redistributed on Kaggle (\"Chest X-Ray Images (Pneumonia)\"). Research only.", "",
              "Layout: `{train,val,test}/{normal,bacterial,viral}/<original file name>`; `manifest.csv` lists every "
              "file with its label, patient group, split and source path. Files are byte-for-byte copies of the "
              "source JPEGs. Test = the paper's test split minus duplicates; train/val = the paper's train + val minus "
              "duplicates and patients also in test, re-split by patient group (decision D-038).", "",
              f"Built {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/build_pediatric_cxr.py` from "
              "`datasets/Pediatric-CXR-raw` (junction to `<data>/chest_xray`). Full log with "
              "drop reasons: `reports/pcxr_cleaning_v2.md`, `reports/pcxr_cleaning_dropped_v2.csv`.", "",
              "## Cleaning steps", ""] + [f"- {s}" for s in log] + [
              "", "## Known limitations", "",
              "- Image dimensions and file format still differ by class (step 8): resize every image to a fixed size "
              "and read it as greyscale; report the file-property baseline next to every model.",
              "- The patient grouping assumes person numbers are shared between bacterial and viral files; the file "
              "names cannot confirm this.",
              "- Bacterial vs viral labels come from physicians' reading of the radiographs; no laboratory "
              "confirmation is described in the paper."]
    (DST / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()

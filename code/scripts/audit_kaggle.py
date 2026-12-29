"""Audit the Kaggle Chest CT-Scan dataset for duplicates and train/test leakage.

Step 1 of the WaveScreen plan (Week 1: "Kaggle dedup audit" + "Patient splits").

What it does
------------
1. Indexes every image under <root>/{train,valid,test}/<class folder>/.
2. Finds exact duplicates (identical file bytes, MD5).
3. Finds near-duplicates: images whose 64x64 grayscale versions correlate at
   >= --corr-threshold (default 0.92). These are re-saved copies or adjacent
   slices of the same scan, a stand-in for "same patient" because the dataset
   ships no patient IDs. (Perceptual hashes were tried first and wrongly merged
   different patients: CT slices all look alike to a hash. On the test set, no
   pair from two different classes correlates above 0.87.)
4. Groups images with union-find over both kinds of match.
5. Reports duplicates inside each split, groups that cross splits (leakage),
   groups that carry more than one class label, and per-class image-size stats
   (a model can "cheat" if one class has a different size or format).
6. Writes a grouped re-split (70/10/20, stratified by class, no group crosses
   splits) to splits/kaggle_grouped_split.csv for every later experiment.

Usage (from the repo root)
--------------------------
    pip install -r requirements.txt
    python scripts/audit_kaggle.py --root datasets/Kaggle-data

Outputs
-------
    reports/kaggle_audit.md          human-readable summary
    reports/kaggle_audit_files.csv   one row per image (hashes, size, group)
    splits/kaggle_grouped_split.csv  path, label, group, original split, new split
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

SPLITS = ("train", "valid", "test")
CLASS_MAP = {
    "adenocarcinoma": "adenocarcinoma",
    "large.cell.carcinoma": "large_cell",
    "squamous.cell.carcinoma": "squamous_cell",
    "normal": "normal",
}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def canonical_label(folder: str) -> str:
    """Map folder names like 'adenocarcinoma_left.lower.lobe_T2_N0_M0_Ib' to a class."""
    for prefix, label in CLASS_MAP.items():
        if folder.startswith(prefix):
            return label
    raise ValueError(f"Unknown class folder: {folder}")


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def index_images(root: Path) -> list[dict]:
    rows = []
    for split in SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            print(f"[warn] missing split folder: {split_dir}")
            continue
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            label = canonical_label(class_dir.name)
            for f in sorted(class_dir.iterdir()):
                if f.suffix.lower() not in IMG_EXT:
                    continue
                data = f.read_bytes()
                with Image.open(f) as im:
                    w, h = im.size
                    mode = im.mode
                    gray = im.convert("L")
                    phash = imagehash.phash(gray)
                    small = np.asarray(gray.resize((64, 64), Image.BILINEAR), dtype=np.float32)
                small = (small - small.mean()) / (small.std() + 1e-6)
                rows.append(
                    {
                        "path": f.relative_to(root).as_posix(),
                        "split": split,
                        "label": label,
                        "bytes": len(data),
                        "md5": hashlib.md5(data).hexdigest(),
                        "width": w,
                        "height": h,
                        "mode": mode,
                        "phash": phash,
                        "vec": small.ravel() / np.sqrt(small.size),
                    }
                )
    return rows


def group_images(rows: list[dict], corr_threshold: float) -> tuple[list[int], list[tuple]]:
    """Union exact duplicates and near-duplicates; return group id per row and near pairs."""
    n = len(rows)
    uf = UnionFind(n)
    by_md5 = defaultdict(list)
    for i, r in enumerate(rows):
        by_md5[r["md5"]].append(i)
    for idx in by_md5.values():
        for j in idx[1:]:
            uf.union(idx[0], j)

    vecs = np.stack([r["vec"] for r in rows])
    corr = vecs @ vecs.T
    near_pairs = []
    ii, jj = np.where(np.triu(corr, k=1) >= corr_threshold)
    for i, j in zip(ii.tolist(), jj.tolist()):
        near_pairs.append((i, j, float(corr[i, j])))
        uf.union(i, j)

    roots = [uf.find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [remap[r] for r in roots], near_pairs


def grouped_split(rows, groups, ratios=(0.7, 0.1, 0.2), seed=0):
    """Assign whole groups to train/valid/test, balancing image counts per class."""
    rng = random.Random(seed)
    group_rows = defaultdict(list)
    for i, g in enumerate(groups):
        group_rows[g].append(i)
    # majority label per group (mixed-label groups are flagged in the report)
    group_label = {
        g: Counter(rows[i]["label"] for i in idx).most_common(1)[0][0]
        for g, idx in group_rows.items()
    }
    assignment = {}
    for label in sorted(set(group_label.values())):
        gs = [g for g, lab in group_label.items() if lab == label]
        rng.shuffle(gs)
        gs.sort(key=lambda g: -len(group_rows[g]))  # place big groups first
        total = sum(len(group_rows[g]) for g in gs)
        targets = {s: r * total for s, r in zip(SPLITS, ratios)}
        filled = {s: 0 for s in SPLITS}
        for g in gs:
            # put the group where it is furthest below target
            s = max(SPLITS, key=lambda s: targets[s] - filled[s])
            assignment[g] = s
            filled[s] += len(group_rows[g])
    return [assignment[g] for g in groups]


def size_stats(rows):
    out = {}
    for label in sorted({r["label"] for r in rows}):
        rs = [r for r in rows if r["label"] == label]
        widths = [r["width"] for r in rs]
        heights = [r["height"] for r in rs]
        out[label] = {
            "n": len(rs),
            "w_med": statistics.median(widths),
            "w_min": min(widths),
            "w_max": max(widths),
            "h_med": statistics.median(heights),
            "distinct_sizes": len({(r["width"], r["height"]) for r in rs}),
            "modes": dict(Counter(r["mode"] for r in rs)),
            "kb_med": statistics.median(r["bytes"] for r in rs) / 1024,
        }
    return out


def write_report(path: Path, rows, groups, near_pairs, new_split, threshold):
    n = len(rows)
    by_md5 = defaultdict(list)
    for i, r in enumerate(rows):
        by_md5[r["md5"]].append(i)
    exact_groups = [idx for idx in by_md5.values() if len(idx) > 1]
    exact_extra = sum(len(idx) - 1 for idx in exact_groups)

    group_rows = defaultdict(list)
    for i, g in enumerate(groups):
        group_rows[g].append(i)
    cross_split = [idx for idx in group_rows.values() if len({rows[i]["split"] for i in idx}) > 1]
    mixed_label = [idx for idx in group_rows.values() if len({rows[i]["label"] for i in idx}) > 1]
    test_rows = [i for i, r in enumerate(rows) if r["split"] == "test"]
    leaked_test = sum(
        1
        for i in test_rows
        if any(rows[j]["split"] != "test" for j in group_rows[groups[i]])
    )

    lines = [
        "# Kaggle Chest CT audit",
        "",
        f"Images indexed: **{n}**. Near-duplicate rule: 64x64 grayscale correlation >= {threshold}.",
        "",
        "## Headline",
        "",
        f"- Exact duplicate files: **{exact_extra}** extra copies in {len(exact_groups)} groups.",
        f"- Unique image groups after merging exact and near duplicates: **{len(group_rows)}** "
        f"(from {n} files).",
        f"- Groups that appear in more than one split: **{len(cross_split)}**.",
        f"- Test images with a duplicate or near-duplicate in train/valid: **{leaked_test} of "
        f"{len(test_rows)}** ({100 * leaked_test / max(1, len(test_rows)):.1f}%).",
        f"- Groups carrying more than one class label: **{len(mixed_label)}** (check by eye).",
        "",
        "## Images per split and class",
        "",
        "| Split | Class | Files | Unique groups |",
        "| --- | --- | --- | --- |",
    ]
    for split in SPLITS:
        for label in sorted({r["label"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["split"] == split and r["label"] == label]
            if idx:
                lines.append(f"| {split} | {label} | {len(idx)} | {len({groups[i] for i in idx})} |")

    lines += [
        "",
        "## Image size and format by class (shortcut check)",
        "",
        "If one class has a different size range, colour mode or file size, a model can learn",
        "that instead of anatomy. Images are resized in training, but aspect ratio and borders survive.",
        "",
        "| Class | Files | Median width | Width range | Median height | Distinct sizes | Modes | Median KB |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label, s in size_stats(rows).items():
        lines.append(
            f"| {label} | {s['n']} | {s['w_med']:.0f} | {s['w_min']}-{s['w_max']} | {s['h_med']:.0f} | "
            f"{s['distinct_sizes']} | {s['modes']} | {s['kb_med']:.0f} |"
        )

    lines += [
        "",
        "Groups are a lower bound on patient overlap: slices far apart in the same scan",
        "correlate less and stay in separate groups.",
        "",
        "## Groups that cross splits (first 40)",
        "",
    ]
    for idx in cross_split[:40]:
        lines.append("- " + "; ".join(f"{rows[i]['split']}/{rows[i]['path'].split('/', 1)[1]}" for i in idx))

    if mixed_label:
        lines += ["", "## Groups with more than one label", ""]
        for idx in mixed_label[:40]:
            lines.append("- " + "; ".join(f"{rows[i]['path']} ({rows[i]['label']})" for i in idx))

    lines += [
        "",
        "## Grouped re-split (splits/kaggle_grouped_split.csv)",
        "",
        "| New split | Files | Groups |",
        "| --- | --- | --- |",
    ]
    for split in SPLITS:
        idx = [i for i, s in enumerate(new_split) if s == split]
        lines.append(f"| {split} | {len(idx)} | {len({groups[i] for i in idx})} |")
    lines.append("")
    lines.append(
        "Every group sits in exactly one split, so no duplicate or near-duplicate image can be in "
        "both training and test. Use this split for all audited results."
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="datasets/Kaggle-data", type=Path)
    ap.add_argument("--corr-threshold", default=0.92, type=float)
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument("--out-dir", default=Path("."), type=Path)
    args = ap.parse_args()

    rows = index_images(args.root)
    print(f"Indexed {len(rows)} images")
    groups, near_pairs = group_images(rows, args.corr_threshold)
    new_split = grouped_split(rows, groups, seed=args.seed)

    reports = args.out_dir / "reports"
    splits = args.out_dir / "splits"
    reports.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)

    with open(reports / "kaggle_audit_files.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "split", "label", "bytes", "md5", "width", "height", "mode", "phash", "group"])
        for r, g in zip(rows, groups):
            w.writerow([r["path"], r["split"], r["label"], r["bytes"], r["md5"], r["width"],
                        r["height"], r["mode"], str(r["phash"]), g])

    with open(splits / "kaggle_grouped_split.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "group", "original_split", "grouped_split"])
        for r, g, s in zip(rows, groups, new_split):
            w.writerow([r["path"], r["label"], g, r["split"], s])

    write_report(reports / "kaggle_audit.md", rows, groups, near_pairs, new_split, args.corr_threshold)
    print(f"Wrote {reports / 'kaggle_audit.md'}")


if __name__ == "__main__":
    main()

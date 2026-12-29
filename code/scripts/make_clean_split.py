"""Build the cleaned Kaggle split: drop exact (MD5) duplicate files, keep near-duplicates.

Reads the outputs of scripts/audit_kaggle.py and writes a new split file; it never deletes or
moves images and never overwrites the audit outputs (see decisions D-010).

Rules
-----
- Files with identical MD5 form one exact-copy set. Keep one file per set, drop the rest.
- Which copy is kept: the one with the shortest file name (the "original", e.g. `10.png` over
  `10 - Copy (2).png`), ties broken alphabetically by path.
- Near-duplicates (same audit group, different MD5) are all kept.
- The grouped split assignment from splits/kaggle_grouped_split.csv is kept unchanged, so no
  near-duplicate group crosses train/valid/test.
- An exact-copy set whose files carry different labels is a label conflict: all of its files are
  dropped (reason `label_conflict`), since there is no way to tell which label is right.

Usage (from the repo root, in the AI-ML env)
--------------------------------------------
    python scripts/make_clean_split.py

Outputs
-------
    splits/kaggle_grouped_split_md5dedup.csv   kept files (same columns as the grouped split + md5)
    reports/kaggle_md5_dropped.csv             dropped files, with the file kept in their place
    reports/kaggle_md5_dedup.md                counts per split and class
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "valid", "test")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", default=Path("reports/kaggle_audit_files.csv"), type=Path)
    ap.add_argument("--split", default=Path("splits/kaggle_grouped_split.csv"), type=Path)
    ap.add_argument("--out-dir", default=Path("."), type=Path)
    args = ap.parse_args()

    md5 = {r["path"]: r["md5"] for r in csv.DictReader(open(args.files, encoding="utf-8"))}
    rows = list(csv.DictReader(open(args.split, encoding="utf-8")))
    for r in rows:
        r["md5"] = md5[r["path"]]

    by_md5 = defaultdict(list)
    for r in rows:
        by_md5[r["md5"]].append(r)

    kept, dropped = [], []
    for h, rs in by_md5.items():
        if len({r["label"] for r in rs}) > 1:
            for r in rs:
                dropped.append({**r, "reason": "label_conflict", "kept_instead": ""})
            continue
        rs = sorted(rs, key=lambda r: (len(Path(r["path"]).name), r["path"]))
        kept.append(rs[0])
        for r in rs[1:]:
            dropped.append({**r, "reason": "exact_copy", "kept_instead": rs[0]["path"]})

    order = {r["path"]: i for i, r in enumerate(rows)}
    kept.sort(key=lambda r: order[r["path"]])
    dropped.sort(key=lambda r: order[r["path"]])

    splits_dir, reports_dir = args.out_dir / "splits", args.out_dir / "reports"
    out_split = splits_dir / "kaggle_grouped_split_md5dedup.csv"
    for p in (out_split, reports_dir / "kaggle_md5_dropped.csv", reports_dir / "kaggle_md5_dedup.md"):
        if p.exists():
            raise SystemExit(f"{p} already exists; not overwriting (save under a new name).")

    cols = ["path", "label", "group", "original_split", "grouped_split", "md5"]
    with open(out_split, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    with open(reports_dir / "kaggle_md5_dropped.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols + ["reason", "kept_instead"], extrasaction="ignore")
        w.writeheader()
        w.writerows(dropped)

    labels = sorted({r["label"] for r in rows})
    before = Counter((r["label"], r["grouped_split"]) for r in rows)
    after = Counter((r["label"], r["grouped_split"]) for r in kept)
    reasons = Counter(r["reason"] for r in dropped)
    lines = [
        "# Kaggle Chest CT: MD5 de-duplication",
        "",
        f"Files before: **{len(rows)}**. Kept: **{len(kept)}**. Dropped: **{len(dropped)}** "
        f"({reasons['exact_copy']} exact copies, {reasons['label_conflict']} in label-conflict sets).",
        "Near-duplicates are kept. Split assignment comes from `splits/kaggle_grouped_split.csv`.",
        "",
        "## Files per grouped split and class (before -> after)",
        "",
        "| Class | " + " | ".join(SPLITS) + " | Total |",
        "| --- | " + " | ".join("---" for _ in SPLITS) + " | --- |",
    ]
    for lab in labels:
        cells = [f"{before[(lab, s)]} -> {after[(lab, s)]}" for s in SPLITS]
        tb = sum(before[(lab, s)] for s in SPLITS)
        ta = sum(after[(lab, s)] for s in SPLITS)
        lines.append(f"| {lab} | " + " | ".join(cells) + f" | {tb} -> {ta} |")
    tot = [f"{sum(before[(l, s)] for l in labels)} -> {sum(after[(l, s)] for l in labels)}" for s in SPLITS]
    lines.append(f"| **all** | " + " | ".join(tot) + f" | {len(rows)} -> {len(kept)} |")
    conflicts = [r for r in dropped if r["reason"] == "label_conflict"]
    if conflicts:
        lines += ["", "## Label conflicts (all copies dropped)", ""]
        lines += [f"- {r['path']} ({r['label']})" for r in conflicts]
    lines.append("")
    (reports_dir / "kaggle_md5_dedup.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

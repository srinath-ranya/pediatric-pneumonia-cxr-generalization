"""Build the cleaned ORIGINAL Kaggle split (decision D-014): Kaggle's own train/valid/test, minus leakage.

Kaggle's original test set is scan-disjoint from training for the cancer classes (Step 2c,
`reports/lcrp_2c_clean_split.md`); its leakage is in the normal class. This script keeps the original
split assignment and removes only what leaks. It reads the audit outputs and writes new files; it never
deletes or moves images and refuses to overwrite.

Rules (applied in this order)
-----------------------------
1. Label conflict: an MD5 set whose files carry different labels (`l4.png` / `sq2.png`) is dropped entirely.
2. Cross-split leakage: each audit group (exact + near-duplicates, correlation >= 0.92) belongs to the
   earliest split it appears in, in the order train -> valid -> test. Its files in later splits are dropped.
   So train keeps everything, valid loses files whose group is in train, test loses files whose group is
   in train or valid.
3. Exact copies within a split: one file is kept per MD5 (shortest file name, then alphabetical).
   Near-duplicates within the same split are kept.

Usage (from the repo root, in the AI-ML env)
--------------------------------------------
    python scripts/make_original_clean_split.py

Outputs
-------
    splits/kaggle_original_split_clean.csv     kept files: path, label, group, original_split, split, md5
    reports/kaggle_original_clean_dropped.csv  dropped files, reason, and the file/split that caused it
    reports/kaggle_original_clean.md           counts per split and class, before and after
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "valid", "test")
RANK = {s: i for i, s in enumerate(SPLITS)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", default=Path("reports/kaggle_audit_files.csv"), type=Path)
    ap.add_argument("--out-dir", default=Path("."), type=Path)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.files, encoding="utf-8")))
    for r in rows:
        r["original_split"] = r["split"]

    out_split = args.out_dir / "splits" / "kaggle_original_split_clean.csv"
    out_drop = args.out_dir / "reports" / "kaggle_original_clean_dropped.csv"
    out_md = args.out_dir / "reports" / "kaggle_original_clean.md"
    for p in (out_split, out_drop, out_md):
        if p.exists():
            raise SystemExit(f"{p} already exists; not overwriting (save under a new name).")

    dropped = []

    # 1. Label conflicts.
    labels_by_md5 = defaultdict(set)
    for r in rows:
        labels_by_md5[r["md5"]].add(r["label"])
    stage = []
    for r in rows:
        if len(labels_by_md5[r["md5"]]) > 1:
            dropped.append({**r, "reason": "label_conflict", "because_of": ""})
        else:
            stage.append(r)

    # 2. Cross-split leakage by audit group.
    home = {}
    first_file = {}
    for r in sorted(stage, key=lambda r: (RANK[r["split"]], r["path"])):
        if r["group"] not in home:
            home[r["group"]] = r["split"]
            first_file[r["group"]] = r["path"]
    stage2 = []
    for r in stage:
        if r["split"] != home[r["group"]]:
            dropped.append({**r, "reason": f"group_in_{home[r['group']]}", "because_of": first_file[r["group"]]})
        else:
            stage2.append(r)

    # 3. Exact copies within a split.
    by_key = defaultdict(list)
    for r in stage2:
        by_key[(r["split"], r["md5"])].append(r)
    kept = []
    for rs in by_key.values():
        rs = sorted(rs, key=lambda r: (len(Path(r["path"]).name), r["path"]))
        kept.append(rs[0])
        for r in rs[1:]:
            dropped.append({**r, "reason": "exact_copy_same_split", "because_of": rs[0]["path"]})

    order = {r["path"]: i for i, r in enumerate(rows)}
    kept.sort(key=lambda r: order[r["path"]])
    dropped.sort(key=lambda r: order[r["path"]])

    # Sanity: no group crosses splits, no MD5 repeats.
    gsplits = defaultdict(set)
    for r in kept:
        gsplits[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in gsplits.values()), "a group still crosses splits"
    assert len({r["md5"] for r in kept}) == len(kept), "duplicate MD5 left"

    cols = ["path", "label", "group", "original_split", "split", "md5"]
    with open(out_split, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(kept)
    with open(out_drop, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols + ["reason", "because_of"], extrasaction="ignore")
        w.writeheader()
        w.writerows(dropped)

    labels = sorted({r["label"] for r in rows})
    before = Counter((r["label"], r["split"]) for r in rows)
    after = Counter((r["label"], r["split"]) for r in kept)
    reasons = Counter(r["reason"] for r in dropped)
    drop_by = Counter((r["split"], r["label"], r["reason"]) for r in dropped)
    lines = [
        "# Kaggle Chest CT: original split, cleaned (D-014)",
        "",
        "Made by `scripts/make_original_clean_split.py` from `reports/kaggle_audit_files.csv`.",
        "Kaggle's own train/valid/test assignment, with leaked and duplicate files removed.",
        "",
        f"Files before: **{len(rows)}**. Kept: **{len(kept)}**. Dropped: **{len(dropped)}**.",
        "",
        "| Reason | Files |",
        "| --- | --- |",
        *[f"| {k} | {v} |" for k, v in sorted(reasons.items())],
        "",
        "## Files per split and class (before -> after)",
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
    lines.append("| **all** | " + " | ".join(tot) + f" | {len(rows)} -> {len(kept)} |")
    lines += ["", "## Dropped, by split, class and reason", "", "| Split | Class | Reason | Files |",
              "| --- | --- | --- | --- |"]
    for (s, lab, why), n in sorted(drop_by.items(), key=lambda kv: (RANK[kv[0][0]], kv[0][1], kv[0][2])):
        lines.append(f"| {s} | {lab} | {why} | {n} |")
    lines += ["", f"Distinct audit groups kept: {len(gsplits)}. No group crosses splits; no MD5 repeats.", ""]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

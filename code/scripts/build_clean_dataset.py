"""Materialise the cleaned Kaggle dataset as an image folder (decision D-011).

Copies every file listed in splits/kaggle_grouped_split_md5dedup.csv (exact MD5 copies removed,
near-copies kept, grouped split; see D-010) from the original dataset into

    <out>/{train,valid,test}/{adenocarcinoma,large_cell,normal,squamous_cell}/<file name>

The original dataset is only read, never changed. The script refuses to run if <out> already
exists, so an earlier cleaned dataset is never overwritten. If two kept files would land on the
same name in one folder, the second gets its original split as a prefix (e.g. `test__10.png`).

After copying, every file is re-hashed (MD5) and compared with its source.

Usage (from the repo root, in the AI-ML env)
--------------------------------------------
    python scripts/build_clean_dataset.py

Outputs
-------
    <out>/...                images in ImageFolder layout (torchvision.datasets.ImageFolder works on each split)
    <out>/manifest.csv       new path, source path, label, group, original split, split, md5
    <out>/README.md          what this folder is and how it was made
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from collections import Counter
from pathlib import Path

SPLITS = ("train", "valid", "test")


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=Path("datasets/Kaggle-data"), type=Path)
    ap.add_argument("--split", default=Path("splits/kaggle_grouped_split_md5dedup.csv"), type=Path)
    ap.add_argument("--out", default=Path("datasets/Kaggle-clean"), type=Path)
    ap.add_argument("--split-col", default="grouped_split",
                    help="CSV column holding train/valid/test (grouped_split for D-011, split for D-014)")
    ap.add_argument("--title", default="cleaned dataset", help="README title")
    ap.add_argument("--note", action="append", default=None,
                    help="README bullet; repeatable. Default: the D-010/D-011 bullets")
    args = ap.parse_args()

    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; not overwriting. Use --out with a new name.")

    rows = list(csv.DictReader(open(args.split, encoding="utf-8")))

    # Plan destinations first so a name clash is resolved before anything is written.
    used, plan = set(), []
    for r in rows:
        name = Path(r["path"]).name
        rel = Path(r[args.split_col]) / r["label"] / name
        if rel in used:
            rel = rel.with_name(f"{r['original_split']}__{name}")
        if rel in used:
            raise SystemExit(f"Unresolvable name clash: {rel}")
        used.add(rel)
        plan.append((r, rel))

    notes = args.note or [
        "Exact MD5 copies removed (one file kept per identical set); near-duplicates kept.",
        "`l4.png` / `sq2.png` (same image, two labels) dropped.",
        "Grouped 70/10/20 split: no exact or near-duplicate group crosses train/valid/test.",
    ]
    renamed = [rel for r, rel in plan if rel.name != Path(r["path"]).name]

    for r, rel in plan:
        dst = args.out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.src / r["path"], dst)

    bad = [rel for r, rel in plan if md5(args.out / rel) != r["md5"]]
    if bad:
        raise SystemExit(f"MD5 mismatch after copy for {len(bad)} files, e.g. {bad[0]}")

    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "source_path", "label", "group", "original_split", "split", "md5"])
        for r, rel in plan:
            w.writerow([rel.as_posix(), r["path"], r["label"], r["group"], r["original_split"],
                        r[args.split_col], r["md5"]])

    counts = Counter((r["label"], r[args.split_col]) for r, _ in plan)
    labels = sorted({r["label"] for r in rows})
    table = ["| Class | " + " | ".join(SPLITS) + " | Total |", "| --- | --- | --- | --- | --- |"]
    for lab in labels:
        table.append(f"| {lab} | " + " | ".join(str(counts[(lab, s)]) for s in SPLITS)
                     + f" | {sum(counts[(lab, s)] for s in SPLITS)} |")
    table.append("| **all** | " + " | ".join(str(sum(counts[(l, s)] for l in labels)) for s in SPLITS)
                 + f" | {len(plan)} |")

    readme = [
        f"# Kaggle Chest CT: {args.title}",
        "",
        f"Built by `scripts/build_clean_dataset.py` from `{args.src.as_posix()}` using `{args.split.as_posix()}`",
        "(audit write-up in `reports/auditResults.md`; decisions in `decisions.md`).",
        "",
        *[f"- {n}" for n in notes],
        "- Every copied file was re-hashed and matches its source.",
        f"- Files renamed to avoid a clash: {len(renamed)}.",
        "",
        *table,
        "",
        "`manifest.csv` maps each file back to its source path and audit group.",
        "Research only, not for clinical use.",
        "",
    ]
    (args.out / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print("\n".join(readme))
    for rel in renamed:
        print("renamed:", rel.as_posix())


if __name__ == "__main__":
    main()

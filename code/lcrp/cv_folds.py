"""Build grouped, class-stratified k-fold cross-validation folds on train+valid of a cleaned dataset (D-015).

    python -m lcrp.cv_folds                      # datasets/Kaggle-orig-clean, 5 folds, threshold 0.80

Why not the audit groups (correlation >= 0.92): they leave neighbouring slices of the same scan in different groups
(Step 2c). Here, within each class, images are chained together (single linkage) whenever their 64x64 grayscale
correlation is >= the threshold, and each chain is kept in one fold. So no two same-class images correlating at the
threshold or above are ever in different folds. Same-scan slices share a label, so chaining within a class is enough;
chaining across classes would merge everything into one giant group. Chains are then assigned to folds, largest
first, to balance the class counts. The test split is not used.

Outputs (refuses to overwrite):
    splits/<name>.csv      path (relative to the dataset root), label, cv_group, fold
    reports/<name>.md      fold sizes per class, chain sizes, cross-fold similarity check
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def vec(path: Path) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("L").resize((64, 64)), dtype=np.float32).ravel()
    a -= a.mean()
    n = np.linalg.norm(a)
    return a / (n if n else 1.0)


def chain_within_class(S: np.ndarray, labels: np.ndarray, t: float) -> np.ndarray:
    n = len(labels)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(S >= t, 1))):
        if labels[i] == labels[j]:
            parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots])


def assign_folds(groups: np.ndarray, labels: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    keys = list(members)
    rng.shuffle(keys)
    keys.sort(key=lambda g: -len(members[g]))  # stable: shuffled order breaks ties
    total = Counter(labels)
    per_class = defaultdict(lambda: np.zeros(k))
    load = np.zeros(k)
    fold = np.empty(len(labels), int)
    for g in keys:
        lab = labels[members[g][0]]
        j = int(np.argmin(per_class[lab] / total[lab] + 0.1 * load / len(labels)))
        fold[members[g]] = j
        per_class[lab][j] += len(members[g])
        load[j] += len(members[g])
    return fold


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("datasets/Kaggle-orig-clean"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="kaggle_orig_clean_cv5")
    args = ap.parse_args()

    out_csv, out_md = Path("splits") / f"{args.name}.csv", Path("reports") / f"{args.name}.md"
    for p in (out_csv, out_md):
        if p.exists():
            raise SystemExit(f"{p} exists; not overwriting.")

    rows = [r for r in csv.DictReader(open(args.data / "manifest.csv", encoding="utf-8"))
            if r["split"] in ("train", "valid")]
    labels = np.array([r["label"] for r in rows])
    X = np.stack([vec(args.data / r["path"]) for r in rows])
    S = X @ X.T
    np.fill_diagonal(S, -1.0)

    groups = chain_within_class(S, labels, args.threshold)
    fold = assign_folds(groups, labels, args.k, args.seed)

    same = np.array([S[i][(fold != fold[i]) & (labels == labels[i])].max() for i in range(len(rows))])
    cross = np.array([S[i][(fold != fold[i]) & (labels != labels[i])].max() for i in range(len(rows))])
    gsize = Counter(groups)

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "cv_group", "fold", "original_split"])
        for r, g, f in zip(rows, groups, fold):
            w.writerow([r["path"], r["label"], int(g), int(f), r["split"]])

    classes = sorted(set(labels))
    lines = [
        f"# Cross-validation folds: {args.name}",
        "",
        f"`python -m lcrp.cv_folds --data {args.data.as_posix()} --k {args.k} --threshold {args.threshold} "
        f"--seed {args.seed}` (D-015). Pool: train + valid of `{args.data.as_posix()}`, {len(rows)} images. "
        "The test split is not used.",
        "",
        f"Chains (same-class single linkage at correlation >= {args.threshold}): {len(gsize)}; largest "
        f"{sorted(gsize.values(), reverse=True)[:5]}.",
        "",
        "| Fold | " + " | ".join(classes) + " | Total |",
        "| --- | " + " | ".join("---" for _ in classes) + " | --- |",
    ]
    for j in range(args.k):
        c = Counter(labels[fold == j])
        lines.append(f"| {j} | " + " | ".join(str(c[x]) for x in classes) + f" | {int((fold == j).sum())} |")
    lines += [
        "",
        "Most similar image in another fold, for every image:",
        "",
        "| Neighbour | Median | >= 0.85 | >= 0.80 |",
        "| --- | --- | --- | --- |",
        f"| Same class | {np.median(same):.3f} | {(same >= .85).mean() * 100:.1f}% | {(same >= .80).mean() * 100:.1f}% |",
        f"| Other class | {np.median(cross):.3f} | {(cross >= .85).mean() * 100:.1f}% | {(cross >= .80).mean() * 100:.1f}% |",
        "",
        "Same-class pairs at or above the threshold never cross folds, by construction. Other-class neighbours are",
        "different labels and so not leakage in the same-scan sense; they are listed as a data oddity.",
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

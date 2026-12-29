"""Extract and audit the IQ-OTH/NCCD lung cancer dataset (Mendeley Data, v4, CC BY 4.0), for external testing (D-029).

    python scripts/audit_iqoth.py

1. Extracts the owner's download (datasets/The IQ-OTHNCCD lung cancer dataset/*.zip, left untouched) into
   datasets/IQ-OTH-NCCD/{benign,malignant,normal}/ with the original file names (refuses if the folder exists).
2. Audits it as the Kaggle data were audited (D-003, D-015): format, mode and size per class; unreadable files;
   exact copies (MD5, within and across classes); near-copies (64 x 64 grayscale correlation >= 0.92) and same-class
   chains at r >= 0.80, which stand in for the 110 cases because the files carry no case IDs.
3. Writes reports/iqoth_audit.md and splits/iqoth_manifest.csv (path, label, md5, near-copy group, pseudo-case group,
   size, mode). Refuses to overwrite either.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from lcrp.cv_folds import chain_within_class, vec

SRC = Path("datasets/The IQ-OTHNCCD lung cancer dataset/The IQ-OTHNCCD lung cancer dataset.zip")
DST = Path("datasets/IQ-OTH-NCCD")
REPORT = Path("reports/iqoth_audit.md")
MANIFEST = Path("splits/iqoth_manifest.csv")
CLASS = {"Bengin cases": "benign", "Malignant cases": "malignant", "Normal cases": "normal"}


def union(pairs, n):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in pairs:
        parent[find(i)] = find(j)
    roots = [find(i) for i in range(n)]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots])


def main():
    for p in (DST, REPORT, MANIFEST):
        if p.exists():
            raise SystemExit(f"{p} exists; not overwriting")
    z = zipfile.ZipFile(SRC)
    assert z.testzip() is None, "zip CRC check failed"
    rows, bad = [], []
    for info in z.infolist():
        parts = info.filename.split("/")
        if info.is_dir() or len(parts) < 3 or parts[-2] not in CLASS:
            continue
        label = CLASS[parts[-2]]
        data = z.read(info)
        out = DST / label / parts[-1]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                size, mode, fmt = im.size, im.mode, im.format
        except Exception as e:  # noqa: BLE001  (report, do not hide)
            bad.append((out.as_posix(), str(e)))
            continue
        rows.append({"path": out.relative_to(DST).as_posix(), "label": label, "md5": hashlib.md5(data).hexdigest(),
                     "width": size[0], "height": size[1], "mode": mode, "format": fmt, "bytes": len(data)})
    df = pd.DataFrame(rows).sort_values(["label", "path"]).reset_index(drop=True)
    V = np.stack([vec(DST / p) for p in df.path])
    S = V @ V.T
    np.fill_diagonal(S, -1)
    lab = df.label.to_numpy()
    md5g = union([(i, j) for _, g in df.groupby("md5").groups.items() for i, j in zip(list(g)[:-1], list(g)[1:])], len(df))
    iu = np.triu_indices(len(df), 1)
    near = [(i, j) for i, j in zip(*iu) if S[i, j] >= 0.92]
    near_g = union(near + [(i, j) for i, j in zip(*iu) if df.md5[i] == df.md5[j]], len(df))
    case_g = chain_within_class(S, lab, 0.80)
    df["md5_group"], df["near_group"], df["pseudo_case"] = md5g, near_g, case_g
    df.to_csv(MANIFEST, index=False)

    L = ["# IQ-OTH/NCCD audit", "",
         f"Source: owner's download `{SRC}` (Mendeley Data, \"The IQ-OTH/NCCD lung cancer dataset\", v4, "
         "doi 10.17632/bhmdr45bh2.4, CC BY 4.0; zip CRC check passed). Extracted to `datasets/IQ-OTH-NCCD/` by "
         "`scripts/audit_iqoth.py`; manifest `splits/iqoth_manifest.csv`.", "",
         "## Contents", "", "| Class | Images | Stated cases | Formats | Modes | Sizes (w x h: count) |", "| --- | --- | --- | --- | --- | --- |"]
    stated = {"benign": 15, "malignant": 40, "normal": 55}
    for c, g in df.groupby("label"):
        sizes = Counter(zip(g.width, g.height)).most_common(4)
        L.append(f"| {c} | {len(g)} | {stated[c]} | {dict(Counter(g.format))} | {dict(Counter(g['mode']))} | "
                 + ", ".join(f"{w}x{h}: {n}" for (w, h), n in sizes) + " |")
    L += [f"| all | {len(df)} | 110 | | | |", "",
          f"Unreadable files: {len(bad)}" + (f" ({bad[:5]})" if bad else "") + ".",
          "The dataset description states 1,190 images; the archive contains "
          f"{len(df)}.", ""]
    dup = df[df.duplicated("md5", keep=False)]
    cross = dup.groupby("md5").label.nunique()
    L += ["## Exact copies (MD5)", "",
          f"{len(dup)} files in {dup.md5.nunique()} MD5 sets ({len(dup) - dup.md5.nunique()} extra copies); "
          f"sets spanning two labels: {int((cross > 1).sum())}.", ""]
    if (cross > 1).any():
        L += ["| MD5 | Files |", "| --- | --- |"]
        for m in cross[cross > 1].index:
            L.append(f"| {m[:10]} | {', '.join(df[df.md5 == m].path)} |")
        L.append("")
    nl = Counter(len(set(lab[near_g == g])) for g in np.unique(near_g))
    cross_near = [g for g in np.unique(near_g) if len(set(lab[near_g == g])) > 1]
    L += ["## Near-copies (r >= 0.92) and pseudo-cases (same-class chains, r >= 0.80)", "",
          f"Near-copy groups: {len(np.unique(near_g))} (groups with more than one file: "
          f"{int((np.bincount(near_g) > 1).sum())}); groups mixing labels: {len(cross_near)}.",
          f"Highest correlation between images of different labels: {S[lab[:, None] != lab[None, :]].max():.3f}.", "",
          "| Class | Images | Pseudo-cases (r >= 0.80 chains) | Largest chain | Stated cases |", "| --- | --- | --- | --- | --- |"]
    for c in ("benign", "malignant", "normal"):
        g = case_g[lab == c]
        L.append(f"| {c} | {(lab == c).sum()} | {len(np.unique(g))} | {np.bincount(g).max()} | {stated[c]} |")
    L.append("")
    if cross_near:
        L += ["Near-copy groups that mix labels (first 10):", ""]
        for g in cross_near[:10]:
            L.append(f"- {', '.join(df.path[near_g == g])}")
        L.append("")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()


def case_segments(threshold: float = 0.70):
    """Second pass (added 2026-11-24 after the first audit showed r >= 0.80 chains merge most of a class): files are
    numbered in slice order within each class (consecutive numbers correlate at median r 0.97-0.99, random pairs
    0.47-0.67), so a case boundary is placed wherever two consecutively numbered images correlate below `threshold`.
    Merging two neighbouring cases (under-splitting) only widens bootstrap CIs, so the rule errs on the safe side.
    Writes splits/iqoth_cases.csv (path, label, case) and appends a section to reports/iqoth_audit.md."""
    out = Path("splits/iqoth_cases.csv")
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    df = pd.read_csv(MANIFEST)
    df["num"] = df.path.str.extract(r"\((\d+)\)").astype(int)
    parts, lines = [], []
    for c, g in df.groupby("label"):
        g = g.sort_values("num").copy()
        V = np.stack([vec(DST / p) for p in g.path])
        r = np.r_[1.0, (V[:-1] * V[1:]).sum(1)]
        g["case"] = [f"{c}_{k:03d}" for k in np.cumsum(r < threshold)]
        parts.append(g)
        lines.append(f"| {c} | {len(g)} | {g.case.nunique()} | {g.groupby('case').size().median():.0f} |")
    res = pd.concat(parts)[["path", "label", "case"]]
    res.to_csv(out, index=False)
    add = ["", "## Addendum: case segments from slice order (used for patient-level results and the group bootstrap)", "",
           "The r >= 0.80 chains above merge most of each class (one chain holds 359 of 416 normal images), so they "
           "cannot stand in for cases. The files are numbered in slice order within each class: consecutively numbered "
           "images correlate at median r 0.970 / 0.988 / 0.991 (benign / malignant / normal), random pairs at "
           f"0.638 / 0.472 / 0.665. A case boundary is placed wherever consecutive images correlate below r = {threshold} "
           "(`splits/iqoth_cases.csv`). Merging neighbouring cases only widens CIs.", "",
           "| Class | Images | Case segments | Median slices per segment |", "| --- | --- | --- | --- |", *lines, "",
           "Checked by eye: the mixed-label near-copy group (benign 32-34, normal 81-87) shows the same patient "
           "(body habitus, table, anatomy) at the same levels under two labels. Benign images are excluded from the "
           "normal-vs-cancer metrics by the protocol, so this does not affect them; it is listed as a data issue.",
           "The 60 non-512 x 512 malignant images are one contiguous block (numbers 180 and 200-258), i.e. one or two "
           "cases reconstructed with a different field of view; preprocessing resizes every image to 256 x 256.", ""]
    with open(REPORT, "a", encoding="utf-8") as fh:
        fh.write("\n".join(add))
    print("\n".join(add))

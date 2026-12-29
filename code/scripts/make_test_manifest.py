"""Manifest of the Kaggle-orig-clean test split with pseudo-patient groups (D-028, docs/external_eval_protocol.md).

    python scripts/make_test_manifest.py        # writes splits/kaggle_orig_clean_test_manifest.csv (refuses to overwrite)

Groups are same-class single-linkage chains of images whose 64 x 64 grayscale thumbnails correlate at r >= 0.80, the
rule used for the cross-validation folds (D-015, lcrp.cv_folds). They stand in for patients in the group bootstrap.
Reads file names and pixels only; no model is involved.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lcrp.cv_folds import chain_within_class, vec

ROOT = Path("datasets/Kaggle-orig-clean")
OUT = Path("splits/kaggle_orig_clean_test_manifest.csv")

if OUT.exists():
    raise SystemExit(f"{OUT} exists; not overwriting")
paths = sorted(p for p in (ROOT / "test").glob("*/*") if p.is_file())
labels = np.array([p.parent.name for p in paths])
V = np.stack([vec(p) for p in paths])
groups = chain_within_class(V @ V.T, labels, 0.80)
df = pd.DataFrame({"path": [p.relative_to(ROOT).as_posix() for p in paths], "label": labels, "group": groups})
df.to_csv(OUT, index=False)
g = df.groupby("label").group.nunique()
print(f"{len(df)} images, {df.group.nunique()} groups; per class images/groups:")
print(pd.concat([df.label.value_counts(), g], axis=1, keys=["images", "groups"]))
print("wrote", OUT)

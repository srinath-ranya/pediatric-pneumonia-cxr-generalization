"""IQ-OTH/NCCD evaluation manifest (protocol docs/external_eval_protocol.md, IQ-OTH/NCCD specifics; D-029).

    python scripts/make_iqoth_eval_manifest.py   # writes splits/iqoth_eval_manifest.csv (refuses to overwrite)

One file per MD5 (the lowest file number), with the slice-order case segment as the group.
"""
from pathlib import Path

import pandas as pd

OUT = Path("splits/iqoth_eval_manifest.csv")
if OUT.exists():
    raise SystemExit(f"{OUT} exists; not overwriting")
m = pd.read_csv("splits/iqoth_manifest.csv").merge(pd.read_csv("splits/iqoth_cases.csv")[["path", "case"]], on="path")
m["num"] = m.path.str.extract(r"\((\d+)\)").astype(int)
m = m.sort_values(["label", "num"]).drop_duplicates("md5", keep="first")
m[["path", "label", "case", "md5"]].rename(columns={"case": "group"}).to_csv(OUT, index=False)
print(m.label.value_counts().to_dict(), m.case.nunique(), "groups; wrote", OUT)

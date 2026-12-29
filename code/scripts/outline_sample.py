"""Pick the sample of pediatric radiographs for the owner to outline by hand, and export them as PNG (D-116).

Purpose: reference outlines to measure the true accuracy of the TorchXRayVision PSPNet (and any later pediatric
segmenter) where no public outlines exist: VinDr-PCXR and NIH children, weighted to the youngest ages, and for the
heart and mediastinum as well as the lungs.

Sample (fixed before drawing; seed 0):
  VinDr-PCXR (train, val and test; known age only)  under 1 y: 24 | 1-2 y: 16 | 3-5 y: 12 | 6 y and over: 8
  NIH children                                       0-5 y: 12 | 6-11 y: 8
  Within each stratum half pneumonia, half normal, where enough pneumonia exists (NIH children: at most 1/4
  pneumonia, as there are few); NIH strata half AP, half PA where possible.
  80 distinct images + 8 repeats (a random 8 of the 80, at least 4 from VinDr-PCXR under 2) so the owner's own
  repeatability can be measured. Repeats get new codes.
  All 88 files are shuffled and named O001.png ... O088.png, so the outliner is blind to dataset, age, diagnosis and
  segmenter results. The key is datasets/Outline-sample-v1/key.csv (do not open while outlining).

Images are exported at native resolution with the same intensity handling as our caches: VinDr-PCXR DICOM with
0.5-99.5 percentile stretch, MONOCHROME1 inverted, polarity checked against the 448 px training cache; NIH PNG as is.
Everything stays under datasets/ (git-ignored); VinDr-PCXR is PhysioNet-restricted and must not be shared.

Usage: python scripts/outline_sample.py
"""
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cxr_seg_audit as S  # noqa: E402
import cxr_threesite as c3  # noqa: E402
import pcxr_external_vindr as v  # noqa: E402
import pcxr_twosite as t2  # noqa: E402

OUT = ROOT / "datasets" / "Outline-sample-v1"
STRATA = [("vindr", "<1", 0, 1, 24), ("vindr", "1-2", 1, 3, 16), ("vindr", "3-5", 3, 6, 12), ("vindr", "6+", 6, 99, 8),
          ("nih", "0-5", 0, 6, 12), ("nih", "6-11", 6, 12, 8)]
N_REPEAT = 8


def native(site, key, nih_where):
    if site == "nih":
        return np.array(Image.open(nih_where[key]).convert("L"))
    import pydicom
    d = t2.TRAIN_DIR if site == "vindr_train" else v.IMG
    ds = pydicom.dcmread(t2.VROOT / d / f"{key}.dicom")
    px = ds.pixel_array.astype(np.float32) * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
    lo, hi = np.percentile(px, (0.5, 99.5))
    return v.to8(px, lo, hi, ds.PhotometricInterpretation == "MONOCHROME1")


def main():
    if (OUT / "key.csv").exists():
        print("sample exists:", OUT)
        return
    rng = np.random.default_rng(0)
    md = S.meta()
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    Fz = dict(np.load(S.OUT / "features.npz"))
    allpass = S.derived(Fz)[0]["ALL"]
    site_s = np.array([r["site"] for r in rows])
    fam = np.where(np.char.startswith(site_s.astype(str), "vindr"), "vindr", np.where(site_s == "nih", "nih", "kermany"))
    pneu = md["tgt"] != 0
    picked = []
    for f, lab, a0, a1, n in STRATA:
        pool = np.nonzero((fam == f) & (md["age"] >= a0) & (md["age"] < a1))[0]
        npos = n // 2 if f == "vindr" else n // 4
        pos, neg = pool[pneu[pool]], pool[~pneu[pool]]
        npos = min(npos, len(pos))
        if f == "nih":  # half AP, half PA within each diagnosis where possible
            sel = []
            for grp, k in ((pos, npos), (neg, n - npos)):
                ap, pa = grp[md["view"][grp] == "AP"], grp[md["view"][grp] == "PA"]
                kap = min(k // 2 + k % 2, len(ap)); kpa = k - kap
                sel += list(rng.choice(ap, kap, replace=False)) + list(rng.choice(pa, min(kpa, len(pa)), replace=False))
        else:
            sel = list(rng.choice(pos, npos, replace=False)) + list(rng.choice(neg, n - npos, replace=False))
        assert len(sel) == n, (f, lab, len(sel))
        picked += [(int(i), f"{f} {lab}") for i in sel]
    young = [k for k, (i, s) in enumerate(picked) if s in ("vindr <1", "vindr 1-2")]
    rep = list(rng.choice(young, 4, replace=False))
    rest = [k for k in range(len(picked)) if k not in rep]
    rep += list(rng.choice(rest, N_REPEAT - 4, replace=False))
    items = [(i, s, "") for i, s in picked] + [(picked[k][0], picked[k][1], "repeat") for k in rep]
    order = rng.permutation(len(items))
    # NIH file locations
    import nih_cxr14 as nh
    nih_where = {}
    for k in range(1, 13):
        d = nh.NIH / "images" / f"images_{k:03d}" / "images"
        for p in d.iterdir():
            nih_where[p.name] = p
    XG, XN, *_ = c3.load()
    fetch = c3.Fetch(XG, XN)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    key_rows, code_of = [], {}
    for n_, j in enumerate(order, 1):
        i, stratum, kind = items[j]
        code = f"O{n_:03d}"
        r = rows[i]
        # whichever copy comes first in the shuffled order is the original; the later one is the repeat
        kind = "repeat" if i in code_of else ""
        if kind:
            shutil.copyfile(OUT / "images" / f"{code_of[i]}.png", OUT / "images" / f"{code}.png")
            im = np.asarray(Image.open(OUT / "images" / f"{code}.png"))
        else:
            im = native(r["site"], r["key"], nih_where)
            ref = fetch(np.array([i]))[0, 0].cpu().numpy()
            small = np.asarray(Image.fromarray(im).resize((448, 448), Image.BILINEAR), np.float32) / 255
            if np.corrcoef(small.ravel(), ref.ravel())[0, 1] < 0:
                im = 255 - im
            Image.fromarray(im).save(OUT / "images" / f"{code}.png")
            code_of.setdefault(i, code)
        key_rows.append(dict(code=code, site=r["site"], key=r["key"], stratum=stratum, age=f"{md['age'][i]:.2f}",
                             view=md["view"][i], label="pneumonia" if pneu[i] else "normal", repeat=kind,
                             same_image_as=code_of[i] if kind == "repeat" else "", audit_all_pass=int(allpass[i]),
                             h=im.shape[0], w=im.shape[1]))
    with open(OUT / "key.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key_rows[0])); w.writeheader(); w.writerows(key_rows)
    import collections
    print(len(key_rows), "files;", collections.Counter((k["stratum"], k["label"]) for k in key_rows if not k["repeat"]))
    print("audit pass share:", np.mean([k["audit_all_pass"] for k in key_rows if not k["repeat"]]))


if __name__ == "__main__":
    main()

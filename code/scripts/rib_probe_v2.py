"""Rib finding, version 2: paravertebral sheared profiles (D-119). Version 1 (scripts/rib_probe.py, D-118) is kept.

Idea: next to the spine the posterior ribs are the clearest, most regular stripes on a frontal film, but they are
tilted. Instead of one vertical line, take a band beside the spine on each side, shear it by a range of angles
(sum along tilted lines) and keep the angle at which the summed profile is most periodic.

Rules (fixed before the run):
  Images   the 80 distinct sample images (datasets/Outline-sample-v1), and any CT-derived radiograph set passed with
           --drr (then scored against the exact projected rib centres; see scripts/ct_drr.py).
  Box/spine  box as in v1 (owner box if present, else segmenter lung box +5%). Spine x = centre of the PSPNet spine
           box when the spine was found, else the midpoint of the box. Vertical range = the box.
  Band     per side, columns from spine +- 0.06 to +- 0.22 of the box width (patient's right = image left).
  Shear    angles -30..+30 deg in 3 deg steps (mirrored for the left side, so the same angle means the same tilt
           relative to the spine). For each angle: each column is shifted vertically by tan(angle) x its distance
           from the spine, columns averaged -> profile over the box height, resampled to 512 samples, detrended
           (Gaussian sigma 24). Chosen angle = highest autocorrelation peak for lags 20-110 (as v1).
  Peaks    Mexican-hat filter at scale period / 4; peaks at least 0.6 period apart, prominence >= 0.5 MAD.
  Position each detected rib is reported at the middle of the band (y at the spine + tan(angle) x band-centre
           distance), the same place the CT reference centres are measured.
  Outputs  per side: count, period (share of box height), periodicity, angle; stability = count change when the band
           moves by +-0.03 box width; left-right period ratio.
  Scoring  against owner rib points (as v1) and, for --drr, against exact rib centres on the same profile.

Usage: python scripts/rib_probe_v2.py                 (80 sample images)
       python scripts/rib_probe_v2.py --drr <dir>     (CT-derived test images with known ribs)
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pywt
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

NPROF, SIG, LAG = 512, 24, (20, 110)
ANGLES = np.arange(-30, 31, 3)
BAND = (0.06, 0.22)
GROUPS = ["vindr <1", "vindr 1-2", "vindr 3-5", "vindr 6+", "nih 0-5", "nih 6-11"]


def periodicity(p):
    d = p - gaussian_filter1d(p, SIG)
    d = (d - d.mean()) / (d.std() + 1e-6)
    ac = np.correlate(d, d, "full")[len(d) - 1:] / len(d)
    lag = LAG[0] + int(np.argmax(ac[LAG[0]:LAG[1] + 1]))
    return d, lag, float(ac[lag])


def sheared_profile(im, box, sx, side, angle, off=0.0):
    """Average along lines tilted by `angle` (deg) through the paravertebral band; returns (profile over box height)."""
    x0, y0, x1, y1 = box
    bw = x1 - x0
    sgn = -1 if side == "right" else 1          # patient's right = image left of the spine
    xs = sx + sgn * (np.linspace(BAND[0], BAND[1], 24) + off) * bw
    xs = xs[(xs >= 0) & (xs < im.shape[1])]
    ys = np.linspace(y0, y1 - 1, NPROF)
    t = np.tan(np.radians(angle))
    rows = []
    for x in xs:
        dy = t * abs(x - sx)                     # same angle = same tilt relative to the spine on both sides
        yy = np.clip(ys + dy, 0, im.shape[0] - 1)
        rows.append(map_coordinates(im, [yy, np.full_like(yy, x)], order=1))
    return np.mean(rows, 0), ys


def detect(im, box, sx, side, off=0.0):
    best = None
    for a in ANGLES:
        p, ys = sheared_profile(im, box, sx, side, a, off)
        d, lag, st = periodicity(p)
        if best is None or st > best[2]:
            best = (a, lag, st, d, ys)
    a, lag, st, d, ys = best
    coef, _ = pywt.cwt(d, [max(1.0, lag / 4)], "mexh")
    f = coef[0]
    mad = np.median(np.abs(f - np.median(f))) + 1e-6
    pk, _ = find_peaks(f, distance=max(1, int(0.6 * lag)), prominence=0.5 * mad)
    # report rib positions at the middle of the band (not extrapolated to the spine), so they can be scored
    bw = box[2] - box[0]
    mid = (BAND[0] + BAND[1]) / 2 * bw
    return dict(angle=int(a), lag=lag, strength=st, peaks_y=ys[pk] + np.tan(np.radians(a)) * mid)


def score(det, ref):
    ref, det = sorted(ref), sorted(det)
    if len(ref) < 2:
        return None
    sp = float(np.median(np.diff(ref)))
    used, err = set(), []
    for r in ref:
        c = [(abs(d - r), j) for j, d in enumerate(det) if j not in used and abs(d - r) <= 0.5 * sp]
        if c:
            e, j = min(c); used.add(j); err.append(e / sp)
    return dict(n_ref=len(ref), n_det=len(det), count_err=len(det) - len(ref), recall=len(err) / len(ref),
                precision=len(err) / max(len(det), 1), pos_err=float(np.median(err)) if err else np.nan)


def run_one(im, box, sx):
    out = {}
    for side in ("right", "left"):
        r = detect(im, box, sx, side)
        cnt = [len(detect(im, box, sx, side, o)["peaks_y"]) for o in (-0.03, 0.03)]
        out[side] = dict(r, count=len(r["peaks_y"]), shift_diff=int(max(abs(c - len(r["peaks_y"])) for c in cnt)))
    return out


def summarise(R):
    both = lambda k: np.array([o[s][k] for o in R for s in ("right", "left")], float)
    lr = [o["right"]["lag"] / o["left"]["lag"] for o in R]
    J = {"n": len(R), "count_median": float(np.median(both("count"))), "count_iqr": list(np.percentile(both("count"), (25, 75))),
         "period_frac_median": float(np.median(both("lag")) / NPROF), "periodicity_median": float(np.median(both("strength"))),
         "shift_stable_share": float(np.mean(both("shift_diff") <= 1)),
         "lr_period_within_15pct": float(np.mean([0.85 <= x <= 1.15 for x in lr])),
         "angle_median": float(np.median(both("angle")))}
    sc = [o[s]["score"] for o in R for s in ("right", "left") if o[s].get("score")]
    if sc:
        J.update(scored_sides=len(sc), recall=float(np.mean([x["recall"] for x in sc])),
                 precision=float(np.mean([x["precision"] for x in sc])),
                 count_err_median=float(np.median([x["count_err"] for x in sc])),
                 count_exact_or_1=float(np.mean([abs(x["count_err"]) <= 1 for x in sc])),
                 pos_err_median=float(np.nanmedian([x["pos_err"] for x in sc])))
    return J


def sample_images():
    import cxr_seg_audit as S
    import cxr_threesite as c3
    SAMPLE = ROOT / "datasets" / "Outline-sample-v1"
    key = [r for r in csv.DictReader(open(SAMPLE / "key.csv")) if not r["repeat"]]
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    cidx = {(r["site"], r["key"]): i for i, r in enumerate(rows)}
    Fz = dict(np.load(S.OUT / "features.npz"))
    for r in key:
        im = np.asarray(Image.open(SAMPLE / "images" / f"{r['code']}.png").convert("L"), np.float32)
        H, W = im.shape
        own = SAMPLE / "outlines" / f"{r['code']}.json"
        J = json.loads(own.read_text()) if own.exists() else None
        i = cidx[(r["site"], r["key"])]
        if J and J.get("chest_box"):
            b = J["chest_box"]; box = (b["x0"], b["y0"], b["x1"], b["y1"]); src = "owner"
        else:
            y0 = min(Fz["y0"][i, 4], Fz["y0"][i, 5]); y1 = max(Fz["y1"][i, 4], Fz["y1"][i, 5])
            x0 = min(Fz["x0"][i, 4], Fz["x0"][i, 5]); x1 = max(Fz["x1"][i, 4], Fz["x1"][i, 5])
            my, mx = 0.05 * (y1 - y0), 0.05 * (x1 - x0)
            box = (max(0, x0 - mx) * W, max(0, y0 - my) * H, min(1, x1 + mx) * W, min(1, y1 + my) * H); src = "segmenter"
        sx = ((Fz["x0"][i, 13] + Fz["x1"][i, 13]) / 2 * W) if Fz["present"][i, 13] else (box[0] + box[2]) / 2
        ref = {s: [q[1] for q in J["ribs"][s]] for s in ("right", "left")} if J and J.get("ribs") else {}
        yield dict(code=r["code"], group=r["stratum"], label=r["label"], box_source=src), im, box, sx, ref


def drr_images(d):
    """Only DRRs with valid rib labels: qc_ribs = 1 in ../index.csv and slice thickness <= 3 mm (D-120, v4).
    Group = 'drr <split>' (the probe is untrained, so every split is a fair test; test is reported separately)."""
    idx = Path(d).parent / "index.csv"
    qc = {r["png"][:-4]: r["qc_ribs"] == "1" for r in csv.DictReader(open(idx, newline=""))} if idx.exists() else None
    for m in sorted(Path(d).glob("*.json")):
        J = json.loads(m.read_text())
        if qc is not None and (not qc.get(m.stem) or float(J.get("thick", 99)) > 3):
            continue
        im = np.asarray(Image.open(m.with_suffix(".png")).convert("L"), np.float32)
        yield (dict(code=m.stem, group=f"drr {J.get('split', '')}".strip(), label="", box_source="ct"), im,
               tuple(J["box"]), J["spine_x"], J["rib_centres"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drr", default=None)
    a = ap.parse_args()
    it = drr_images(a.drr) if a.drr else sample_images()
    R = []
    for info, im, box, sx, ref in it:
        o = run_one(im, box, sx)
        for s in ("right", "left"):
            if ref.get(s):
                o[s]["score"] = score(list(o[s]["peaks_y"]), ref[s])
            o[s]["peaks_y"] = [float(v) for v in o[s]["peaks_y"]]
        R.append(dict(info, **o))
    groups = ["drr train", "drr val", "drr test"] if a.drr else GROUPS
    J = {"groups": {g: summarise([o for o in R if o["group"] == g]) for g in groups if any(o["group"] == g for o in R)},
         "all": summarise(R), "per_image": R}
    if not a.drr:
        J["pneumonia"] = summarise([o for o in R if o["label"] == "pneumonia"])
        J["normal"] = summarise([o for o in R if o["label"] == "normal"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = "drr" if a.drr else "sample"
    (ROOT / "reports" / f"rib_probe_v2_{tag}_{stamp}.json").write_text(json.dumps(J, indent=1))
    L = [f"# Rib finding v2 (paravertebral sheared profiles), {tag} (D-119)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/rib_probe_v2.py{' --drr ' + a.drr if a.drr else ''}`; "
         "rules in the script docstring.", "",
         "| Group | Images | Ribs per side, median (IQR) | Period (share of box) | Periodicity | Stable when band moves ±3% (%) | L/R period within 15% (%) | Tilt (deg) | Recall | Precision | Count within ±1 (%) | Position error (share of spacing) |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows = list(J["groups"].items()) + ([("pneumonia", J["pneumonia"]), ("normal", J["normal"])] if not a.drr else []) + [("all", J["all"])]
    for g, v in rows:
        sc = (f"{v['recall']:.2f} | {v['precision']:.2f} | {100 * v['count_exact_or_1']:.0f} | {v['pos_err_median']:.2f}"
              if "recall" in v else "– | – | – | –")
        L.append(f"| {g} | {v['n']} | {v['count_median']:.0f} ({v['count_iqr'][0]:.0f}-{v['count_iqr'][1]:.0f}) | "
                 f"{v['period_frac_median']:.3f} | {v['periodicity_median']:.2f} | {100 * v['shift_stable_share']:.0f} | "
                 f"{100 * v['lr_period_within_15pct']:.0f} | {v['angle_median']:.0f} | {sc} |")
    p = ROOT / "reports" / f"rib_probe_v2_{tag}_{stamp}.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print(p)


if __name__ == "__main__":
    main()

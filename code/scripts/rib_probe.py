"""Can wavelets find the ribs? Feasibility probe on the 80-image outlining sample (D-118).

No rib reference exists yet; the owner's rib points (docs/outlining_protocol.md, layer 3) will be the reference. Until
then this probe reports what the detector finds, how stable it is, and contact sheets. When outlines/<code>.json with
rib points exist, the same script scores the detector against them.

Rules (fixed before the run):
  Images   the 80 distinct images of datasets/Outline-sample-v1 (repeats skipped), native resolution PNG.
  Box      the owner's chest box when outlines/<code>.json has one; otherwise the segmenter lung box (union of the
           PSPNet left and right lung boxes from runs/segaudit/features.npz, +5% margin each side, scaled from the
           square cache to native pixels). The box source is recorded per image.
  1-D      (the detector to be scored) For each side, a vertical strip centred on the guide line (1/4 and 3/4 of the
           box width, as in the outliner), 4% of the box width wide, averaged across x -> brightness profile over
           the box height, resampled to 512 samples. Detrended by subtracting a Gaussian-smoothed copy (sigma 24
           samples). Rib period = lag of the highest autocorrelation peak between 20 and 110 samples (box height / 25
           to / 4.6); periodicity strength = that autocorrelation value. Rib centres = peaks of the profile filtered
           by a Mexican-hat wavelet (pywt.cwt 'mexh') at scale period / 4, at least 0.6 period apart, prominence at
           least 0.5 x the median absolute deviation of the filtered profile.
  Stability Same detector with the guide line moved by -5% and +5% of the box width; the count difference is reported.
  2-D      Dual-tree complex wavelet (pytorch_wavelets DTCWTForward, J=4, near_sym_b / qshift_b) of the box crop
           resized to 256 px tall. "Rib-orientation share" = energy of the two subbands that respond to
           near-horizontal stripes (identified by a synthetic-stripe self-test at start-up) / energy of all six,
           levels 2-3. Shown as a heat map; reported by age band.
  Scoring  (only where owner rib points exist) Per side, detections are greedily matched to the owner's points
           within 0.5 x the owner's median rib spacing. Reported: count error, recall, precision, median position
           error as a fraction of that spacing.
  Groups   VinDr-PCXR <1, 1-2, 3-5, 6+; NIH 0-5, 6-11 (from key.csv).
Sheets   runs/ribprobe/sheets_view_after_outlining/ -- the owner should outline FIRST and look at these afterwards,
         so the detector's marks do not influence the reference.

Usage: python scripts/rib_probe.py
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pywt
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cxr_seg_audit as S  # noqa: E402
import cxr_threesite as c3  # noqa: E402

SAMPLE = ROOT / "datasets" / "Outline-sample-v1"
OUT = ROOT / "runs" / "ribprobe"
NPROF, SIG, LAG = 512, 24, (20, 110)
GROUPS = ["vindr <1", "vindr 1-2", "vindr 3-5", "vindr 6+", "nih 0-5", "nih 6-11"]


# ------------------------------------------------------------------------------------------------------------ 1-D
def profile(im, box, frac, shift=0.0):
    x0, y0, x1, y1 = box
    bw = x1 - x0
    gx = x0 + (frac + shift) * bw
    half = max(1, int(round(0.02 * bw)))
    xa, xb = int(max(0, gx - half)), int(min(im.shape[1], gx + half + 1))
    ya, yb = int(max(0, y0)), int(min(im.shape[0], y1))
    p = im[ya:yb, xa:xb].mean(1)
    yy = np.linspace(0, len(p) - 1, NPROF)
    return np.interp(yy, np.arange(len(p)), p), ya, yb, gx


def detect(p):
    d = p - gaussian_filter1d(p, SIG)
    d = (d - d.mean()) / (d.std() + 1e-6)
    ac = np.correlate(d, d, "full")[len(d) - 1:] / len(d)
    lag = LAG[0] + int(np.argmax(ac[LAG[0]:LAG[1] + 1]))
    strength = float(ac[lag])
    coef, _ = pywt.cwt(d, [max(1.0, lag / 4)], "mexh")
    f = coef[0]
    mad = np.median(np.abs(f - np.median(f))) + 1e-6
    pk, _ = find_peaks(f, distance=max(1, int(0.6 * lag)), prominence=0.5 * mad)
    return pk, lag, strength, d, f


def to_native(pk, ya, yb):
    return ya + pk / (NPROF - 1) * (yb - ya)


# ------------------------------------------------------------------------------------------------------------ 2-D
def dtcwt_setup():
    from pytorch_wavelets import DTCWTForward
    xf = DTCWTForward(J=4, biort="near_sym_b", qshift="qshift_b").cuda()
    # self-test: which of the six subbands respond to horizontal stripes (rows alternate) at level 2-3
    y = torch.arange(256, dtype=torch.float32)
    stripes = (torch.sin(2 * np.pi * y / 12)[:, None].expand(256, 256))[None, None].cuda()
    _, yh = xf(stripes)
    e = sum((yh[l][0, 0] ** 2).sum((-1, -2, -3)) for l in (1, 2)).cpu().numpy()
    horiz = list(np.argsort(e)[-2:])
    return xf, sorted(int(h) for h in horiz), e / e.sum()


def ribmap(xf, horiz, crop):
    h = 256
    w = max(16, int(round(crop.shape[1] * h / crop.shape[0])))
    x = torch.from_numpy(np.asarray(Image.fromarray(crop).resize((w, h), Image.BILINEAR), np.float32) / 255)[None, None].cuda()
    _, yh = xf(x)
    tot, hor, M = 0.0, 0.0, torch.zeros(h, w, device="cuda")
    for l in (1, 2):
        mag = (yh[l][0, 0] ** 2).sum(-1)  # (6, H, W)
        tot += float(mag.sum()); hor += float(mag[horiz].sum())
        M += torch.nn.functional.interpolate(mag[horiz].sum(0)[None, None], size=(h, w), mode="bilinear")[0, 0]
    M = M.cpu().numpy()
    return hor / tot, M / (np.percentile(M, 99) + 1e-9)


# ------------------------------------------------------------------------------------------------------------ scoring
def score(det, ref):
    ref = sorted(ref); det = sorted(det)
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


# ------------------------------------------------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sh = OUT / "sheets_view_after_outlining"
    sh.mkdir(exist_ok=True)
    key = [r for r in csv.DictReader(open(SAMPLE / "key.csv")) if not r["repeat"]]
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    cidx = {(r["site"], r["key"]): i for i, r in enumerate(rows)}
    Fz = dict(np.load(S.OUT / "features.npz"))
    xf, horiz, stripe_e = dtcwt_setup()
    print("DTCWT subbands responding to horizontal stripes:", horiz, np.round(stripe_e, 3), flush=True)
    res = []
    tiles = []
    for r in key:
        code = r["code"]
        im = np.asarray(Image.open(SAMPLE / "images" / f"{code}.png").convert("L"), np.float32)
        H, W = im.shape
        own = SAMPLE / "outlines" / f"{code}.json"
        J = json.loads(own.read_text()) if own.exists() else None
        if J and J.get("chest_box"):
            b = J["chest_box"]; box = (b["x0"], b["y0"], b["x1"], b["y1"]); src = "owner"
        else:
            i = cidx[(r["site"], r["key"])]
            y0 = min(Fz["y0"][i, 4], Fz["y0"][i, 5]); y1 = max(Fz["y1"][i, 4], Fz["y1"][i, 5])
            x0 = min(Fz["x0"][i, 4], Fz["x0"][i, 5]); x1 = max(Fz["x1"][i, 4], Fz["x1"][i, 5])
            my, mx = 0.05 * (y1 - y0), 0.05 * (x1 - x0)
            box = (max(0, x0 - mx) * W, max(0, y0 - my) * H, min(1, x1 + mx) * W, min(1, y1 + my) * H); src = "segmenter"
        out = dict(code=code, group=r["stratum"], age=float(r["age"]), label=r["label"], view=r["view"], box_source=src)
        marks = {}
        for side, frac in (("right", 0.25), ("left", 0.75)):
            p, ya, yb, gx = profile(im, box, frac)
            pk, lag, st, _, _ = detect(p)
            cnt = [len(detect(profile(im, box, frac, s)[0])[0]) for s in (-0.05, 0.05)]
            ys = to_native(pk, ya, yb)
            marks[side] = (gx, ys)
            out.update({f"{side}_count": len(pk), f"{side}_period_frac": lag / NPROF, f"{side}_periodicity": st,
                        f"{side}_count_shift_diff": int(max(abs(c - len(pk)) for c in cnt))})
            if J and J.get("ribs", {}).get(side):
                sc = score(list(ys), [q[1] for q in J["ribs"][side]])
                if sc:
                    out.update({f"{side}_{k}": v for k, v in sc.items()})
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        crop = im[max(0, y0):y1, max(0, x0):x1].astype(np.uint8)
        share, M = ribmap(xf, horiz, crop)
        out["rib_orientation_share"] = share
        res.append(out)
        tiles.append((r, crop, M, marks, box))
    with open(OUT / "per_image.csv", "w", newline="") as fh:
        keys = sorted({k for o in res for k in o}, key=lambda k: (k not in res[0], k))
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(res)

    # summary by group
    def agg(sel):
        R = [o for o in res if sel(o)]
        both = lambda k: np.array([o[f"{s}_{k}"] for o in R for s in ("right", "left") if f"{s}_{k}" in o], float)
        out = {"n": len(R), "count_median": float(np.median(both("count"))), "count_iqr": list(np.percentile(both("count"), (25, 75))),
               "lr_count_absdiff_median": float(np.median([abs(o["right_count"] - o["left_count"]) for o in R])),
               "period_frac_median": float(np.median(both("period_frac"))),
               "periodicity_median": float(np.median(both("periodicity"))),
               "shift_stable_share": float(np.mean(both("count_shift_diff") <= 1)),
               "rib_orientation_share_median": float(np.median([o["rib_orientation_share"] for o in R]))}
        rc = both("recall")
        if len(rc):
            out.update({"scored_sides": int(len(rc)), "recall": float(np.mean(rc)), "precision": float(np.mean(both("precision"))),
                        "count_err_median": float(np.median(both("count_err"))), "pos_err_median": float(np.nanmedian(both("pos_err")))})
        return out
    Jout = {"dtcwt_horizontal_subbands": horiz, "stripe_energy": list(map(float, stripe_e)),
            "box_source": {s: sum(o["box_source"] == s for o in res) for s in ("owner", "segmenter")},
            "groups": {g: agg(lambda o, g=g: o["group"] == g) for g in GROUPS},
            "all": agg(lambda o: True), "pneumonia": agg(lambda o: o["label"] == "pneumonia"),
            "normal": agg(lambda o: o["label"] == "normal")}

    # sheets: 20 tiles per sheet, each tile = crop with guide lines and detected ribs | DTCWT rib map
    TH = 300
    for s0 in range(0, len(tiles), 20):
        cells = []
        for r, crop, M, marks, box in tiles[s0:s0 + 20]:
            sc = TH / crop.shape[0]
            tw = max(60, int(round(crop.shape[1] * sc)))
            a = Image.fromarray(crop).resize((tw, TH)).convert("RGB")
            d = ImageDraw.Draw(a)
            for side, col in (("right", (99, 230, 190)), ("left", (116, 192, 252))):
                gx, ys = marks[side]
                X = (gx - box[0]) * sc
                d.line([(X, 0), (X, TH)], fill=col, width=1)
                for yv in ys:
                    Y = (yv - box[1]) * sc
                    d.ellipse([X - 4, Y - 4, X + 4, Y + 4], fill=col)
            d.text((3, 3), r["code"], fill=(255, 255, 0))
            hm = np.clip(M, 0, 1)
            hm = Image.fromarray((np.stack([hm, hm * 0.6, 1 - hm], -1) * 255).astype(np.uint8)).resize((tw, TH))
            cells.append((a, hm))
        cw = max(a.width + h.width for a, h in cells) + 6
        sheet = Image.new("RGB", (4 * cw, 5 * (TH + 6)), (20, 20, 20))
        for k, (a, h) in enumerate(cells):
            X, Y = (k % 4) * cw, (k // 4) * (TH + 6)
            sheet.paste(a, (X, Y)); sheet.paste(h, (X + a.width + 2, Y))
        sheet.save(sh / f"ribs_{s0 // 20 + 1}.png")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"rib_probe_{stamp}.json").write_text(json.dumps(Jout, indent=1))
    L = ["# Wavelet rib-finding probe on the 80-image outlining sample (D-118)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/rib_probe.py`; rules in the script docstring. "
         f"Box source: {Jout['box_source']['owner']} owner boxes, {Jout['box_source']['segmenter']} segmenter lung boxes. "
         "Without the owner's rib points there is no accuracy yet: the columns below describe what the detector finds "
         "and how stable it is.", "",
         f"DTCWT self-test: subbands {horiz} carry {100 * sum(stripe_e[h] for h in horiz):.0f}% of the energy of a "
         "horizontal-stripe image (used as the rib-orientation bands).", "",
         "| Group | Images | Ribs found per side, median (IQR) | Left-right count difference, median | Rib period (share of box height) | Periodicity (autocorr.) | Count stable when guide moves ±5% (%) | Rib-orientation energy share |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for g, v in list(Jout["groups"].items()) + [("pneumonia", Jout["pneumonia"]), ("normal", Jout["normal"]), ("all", Jout["all"])]:
        L.append(f"| {g} | {v['n']} | {v['count_median']:.0f} ({v['count_iqr'][0]:.0f}-{v['count_iqr'][1]:.0f}) | "
                 f"{v['lr_count_absdiff_median']:.0f} | {v['period_frac_median']:.3f} | {v['periodicity_median']:.2f} | "
                 f"{100 * v['shift_stable_share']:.0f} | {v['rib_orientation_share_median']:.2f} |")
    if "recall" in Jout["all"]:
        L += ["", "## Against the owner's rib points", "", "| Group | Sides scored | Recall | Precision | Count error, median | Position error (share of rib spacing) |", "| --- | --- | --- | --- | --- | --- |"]
        for g, v in list(Jout["groups"].items()) + [("all", Jout["all"])]:
            if "recall" in v:
                L.append(f"| {g} | {v['scored_sides']} | {v['recall']:.2f} | {v['precision']:.2f} | {v['count_err_median']:+.0f} | {v['pos_err_median']:.2f} |")
    L += ["", "Sheets (owner: view only after outlining): `runs/ribprobe/sheets_view_after_outlining/ribs_1-4.png`. "
          "Each tile: the box crop with guide lines and detected rib centres (green = patient's right, blue = left), "
          "and beside it the DTCWT rib-orientation map (bright = strong near-horizontal stripe energy)."]
    p = ROOT / "reports" / f"rib_probe_{stamp}.md"
    p.write_text("\n".join(L), encoding="utf-8")
    print(p)


if __name__ == "__main__":
    main()

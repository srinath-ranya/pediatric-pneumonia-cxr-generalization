"""Full audit of the TorchXRayVision PSPNet segmenter across all chest X-ray datasets, adults vs children (D-113).

Owner's request 2026-12-25: "Run all the possible checks (or outputs) of the segmenter across all the datasets.
Specifically, how well it does across adults and children. Leave no possibility unexplored." Rules fixed here before
the run. No reference (hand-drawn) outlines exist for any of our datasets, so accuracy is assessed by (a) anatomical
plausibility of all 14 outputs, (b) self-consistency under input changes, (c) the model's own confidence, and
(d) how these differ by dataset, age, sex, view and diagnosis. None of these is a true accuracy; together they show
where the segmenter can and cannot be trusted.

Images      The three-site index space (runs/cxr3/split_v1.csv): Kermany 5,371 (children aged 1-5 by the dataset
            description; no per-image age), VinDr-PCXR train+val 6,058 and test 1,077 (age in years from DICOM),
            NIH 61,792 (age, sex, view from Data_Entry_2017_v2020.csv). 448 px inputs as used for training
            (Kermany squashed, VinDr-PCXR stretched to square, NIH 224 px upsampled), scaled to [-1024, 1024].
Model       xrv.baseline_models.chestx_det.PSPNet (weights models/xrv), fp16 autocast (identical masks to fp32 on a
            test batch; agreement with the D-105 fp32 lung boxes is reported). 14 sigmoid outputs, threshold 0.5,
            analysed at 224 x 224.
Per-image outputs (base pass, all images), for each of the 14 structures: present, area, bounding box, centroid,
            mean probability inside the mask, boundary uncertainty (pixels with 0.3 < p < 0.7 relative to the mask
            area), number of connected components and share of the largest; overlaps lung/heart, lung/mediastinum,
            left/right lung, heart/mediastinum; spine tilt (principal axis of the spine mask, degrees from
            vertical); cardiothoracic ratio (heart width / outer lung width); right/left lung area ratio;
            mediastinum width / outer lung width.
Plausibility checks (image coordinates; the patient's left is on the image right):
  P1 all 14 structures present             P2 left lung centroid right of right lung centroid
  P3 heart centroid right of lung midpoint P4 heart centroid below the lungs' mean centroid
  P5 mediastinum centroid between the lungs P6 spine centroid within 10% of thorax width of the lung midpoint
  P7 trachea centroid above heart centroid and in the middle third of the thorax
  P8 both clavicles' centroids above their lung's centroid  P9 diaphragm centroid below the lungs' mean centroid
  P10 right/left lung area ratio 0.6-1.67  P11 each lung's largest component >= 90% of its area
  ALL = P1-P11 together. Reported separately (physiology / positioning, not errors): cardiothoracic ratio (share
  outside 0.30-0.70), mediastinum width ratio, spine tilt (share > 10 degrees).
Self-consistency (subset: every child image - Kermany, VinDr-PCXR, NIH < 18 - and 6,000 random NIH adults, seed 0):
  Dice of each structure between the base pass and the pass on a changed input mapped back to the base frame:
  flip (horizontal; left/right outputs swapped back), zoom-out (image scaled to 85% and padded), shift (5% right and
  down), gamma 0.7 and gamma 1.4, and for Kermany and VinDr-PCXR only: low resolution (down to 224 and back, as for
  NIH) and true aspect ratio (image restored to its original aspect ratio and padded to square). Summary: median
  Dice and share of images with Dice < 0.8, for lungs (union), heart, mediastinum, spine, trachea, clavicles (union),
  diaphragm, and the mean over all 14.
Groups      Dataset; age bands (VinDr-PCXR < 1, 1-2, 3-5, 6-10, 11+; NIH 0-5, 6-11, 12-17, 18-39, 40-59, 60+);
            NIH sex and view (AP / PA) within children and adults; pneumonia vs normal within each dataset.
            Rates with 95% Wilson intervals; medians with 95% bootstrap intervals (1,000).
Shortcut    5-fold logistic regression (standardised features, C = 1) of pneumonia vs normal from the per-image
            segmenter outputs, per dataset (AUC with fold-pooled 95% bootstrap CI): how much label information the
            segmentation alone carries.
Sheets      Contact sheets (for the owner; never viewed by the assistant): 48 random images per group (Kermany;
            VinDr-PCXR < 1, 1-5, 6+; NIH 0-5, 6-11, 12-17, adults) with outlines of lungs, heart, mediastinum,
            spine, trachea, clavicles and diaphragm, and the same groups restricted to images failing ALL.
Outputs     runs/segaudit/features.npz (per-image numbers), runs/segaudit/masks64.npy (14 masks at 64 x 64,
            bit-packed), runs/segaudit/consistency.npz, runs/segaudit/sheets/*.png,
            reports/cxr_seg_audit_<stamp>.md/.json.
Commands    run | report | sheets
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cxr_threesite as c3  # noqa: E402
import cxr_shortcut as cs  # noqa: E402
import cxr3_lungcrop as lc  # noqa: E402

OUT = ROOT / "runs" / "segaudit"
T = ['Left Clavicle', 'Right Clavicle', 'Left Scapula', 'Right Scapula', 'Left Lung', 'Right Lung',
     'Left Hilus Pulmonis', 'Right Hilus Pulmonis', 'Heart', 'Aorta', 'Facies Diaphragmatica', 'Mediastinum',
     'Weasand', 'Spine']
IX = {n: i for i, n in enumerate(T)}
SWAP = [1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 10, 11, 12, 13]
R = 224
BS = 16
NB = 1000
DICE_SETS = {"lungs": [4, 5], "heart": [8], "mediastinum": [11], "spine": [13], "trachea": [12], "clavicles": [0, 1],
             "diaphragm": [10]}
CONS = "consistency_v2.npz"  # v1 (consistency.npz, 2026-12-25 10:41) scored absent-in-both sets as 0; kept, not used
PASSES = ["flip", "zoom", "shift", "gamma07", "gamma14", "lowres", "aspect"]


# ------------------------------------------------------------------------------------------------------------ metadata
def meta():
    _, _, tgt, site, split, child, pid = c3.load_light()
    n = len(tgt)
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    age = np.full(n, np.nan)
    sex = np.full(n, "", object)
    view = np.full(n, "", object)
    hw = np.full((n, 2), np.nan)  # original height, width
    # Kermany sizes from the cleaning manifest
    man = {r["clean_path"]: r for r in csv.DictReader(open(ROOT / "splits" / "pcxr_manifest_v2.csv", newline=""))}
    K = [r for r in rows if r["site"] == "kermany"]
    for i, r in enumerate(K):
        m = man[r["key"]]
        hw[i] = float(m["h"]), float(m["w"])
    # VinDr-PCXR train+val and test metadata
    import pcxr_twosite as t2
    import pcxr_external_vindr as v
    M = json.loads((t2.OUT / "meta_train.json").read_text())["images"]
    tmeta, _ = v.load_meta()
    tix = {m["image_id"]: m for m in tmeta}
    vt = [r for r in rows if r["site"] == "vindr_train"]
    te = [r for r in rows if r["site"] == "vindr_test"]
    o = len(K)
    for j, m in enumerate(M + [tix[r["key"]] for r in te]):
        try:
            age[o + j] = float(m["age"])
        except (TypeError, ValueError):
            pass
        hw[o + j] = float(m["rows"]), float(m["cols"])
    # NIH
    import nih_cxr14 as nh
    D = list(csv.DictReader(open(nh.NIH / "Data_Entry_2017_v2020.csv", newline="")))
    nr = [r for r in rows if r["site"] == "nih"]
    n0 = o + len(vt) + len(te)
    for i, r in enumerate(nr):
        d = D[int(r["nih_row"])]
        assert str(int(d["Patient ID"])) == str(int(r["patient"]))
        age[n0 + i], sex[n0 + i], view[n0 + i] = int(d["Patient Age"]), d["Patient Sex"], d["View Position"]
        hw[n0 + i] = 1024, 1024
    return dict(tgt=tgt, site=site, split=split, child=child, pid=pid, age=age, sex=sex, view=view, hw=hw)


def subset(md):
    site, child = md["site"], md["child"]
    kids = np.nonzero((site < 2) | ((site == 2) & child))[0]
    adults = np.nonzero((site == 2) & ~child)[0]
    pick = np.random.default_rng(0).choice(adults, 6000, replace=False)
    return np.sort(np.r_[kids, pick])


# ------------------------------------------------------------------------------------------------------------ model
def load_net():
    import torchxrayvision as xrv
    return xrv.baseline_models.chestx_det.PSPNet(cache_dir=str(cs.XRV)).cuda().eval()


@torch.no_grad()
def predict(net, x):
    """x: (n, 1, 448, 448) in [0, 1]  ->  probabilities (n, 14, R, R) float32."""
    with torch.autocast("cuda"):
        y = net(x * 2048 - 1024)
    return F.interpolate(torch.sigmoid(y.float()), size=(R, R), mode="bilinear", align_corners=False)


def resize(x, h, w):
    return F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)


@torch.no_grad()
def perturbed(net, x, kind, hw=None):
    """Prediction on a changed input, mapped back to the base frame (n, 14, R, R)."""
    n = len(x)
    if kind == "flip":
        return predict(net, x.flip(-1)).flip(-1)[:, SWAP]
    if kind == "zoom":
        s = int(round(448 * 0.85)); o = (448 - s) // 2
        z = torch.zeros_like(x); z[..., o:o + s, o:o + s] = resize(x, s, s)
        p = predict(net, z)
        ss, oo = int(round(R * 0.85)), int(round(R * o / 448))
        return resize(p[..., oo:oo + ss, oo:oo + ss], R, R)
    if kind == "shift":
        d = 22
        z = torch.zeros_like(x); z[..., d:, d:] = x[..., :-d, :-d]
        p = predict(net, z)
        dd = d * R // 448
        q = torch.full_like(p, float("nan")); q[..., :-dd, :-dd] = p[..., dd:, dd:]
        return q
    if kind == "gamma07":
        return predict(net, x.clamp(0, 1) ** 0.7)
    if kind == "gamma14":
        return predict(net, x.clamp(0, 1) ** 1.4)
    if kind == "lowres":
        return predict(net, resize(resize(x, 224, 224), 448, 448))
    if kind == "aspect":
        out = torch.empty((n, 14, R, R), device="cuda")
        for i in range(n):
            h, w = hw[i]
            if w >= h:
                hh, ww = max(8, int(round(448 * h / w))), 448
            else:
                hh, ww = 448, max(8, int(round(448 * w / h)))
            z = torch.zeros((1, 1, 448, 448), device="cuda")
            oy, ox = (448 - hh) // 2, (448 - ww) // 2
            z[..., oy:oy + hh, ox:ox + ww] = resize(x[i:i + 1], hh, ww)
            with torch.autocast("cuda"):
                y = net(z * 2048 - 1024)
            p = torch.sigmoid(y.float())  # 512
            sy, sx = 512 / 448, 512 / 448
            crop = p[..., int(oy * sy):int((oy + hh) * sy), int(ox * sx):int((ox + ww) * sx)]
            out[i] = resize(crop, R, R)[0]
        return out
    raise ValueError(kind)



# ------------------------------------------------------------------------------------------------------------ features
def feats_batch(P):
    """P: (n, 14, R, R) float probabilities on GPU -> dict of numpy arrays and 64 px packed masks."""
    M = P > 0.5
    n = len(P)
    area = M.flatten(2).float().mean(2)                                        # (n, 14)
    present = area > 0
    conf = (P * M).flatten(2).sum(2) / M.flatten(2).sum(2).clamp_min(1)
    unc = ((P > 0.3) & (P < 0.7)).flatten(2).float().sum(2) / M.flatten(2).float().sum(2).clamp_min(1)
    ys = torch.arange(R, device="cuda", dtype=torch.float32) / R
    rowany, colany = M.any(3), M.any(2)                                          # (n, 14, R)
    big = torch.tensor(9.0, device="cuda")
    y0 = torch.where(rowany, ys, big).amin(2); y1 = torch.where(rowany, ys, -big).amax(2)
    x0 = torch.where(colany, ys, big).amin(2); x1 = torch.where(colany, ys, -big).amax(2)
    w = M.float(); s = w.sum((2, 3)).clamp_min(1)
    cy = (w * ys[None, None, :, None]).sum((2, 3)) / s
    cx = (w * ys[None, None, None, :]).sum((2, 3)) / s
    inter = lambda a, b: (M[:, a] & M[:, b]).flatten(1).float().sum(1)
    sz = M.flatten(2).float().sum(2)
    ov = {"lungL_heart": inter(4, 8) / sz[:, 8].clamp_min(1), "lungR_heart": inter(5, 8) / sz[:, 8].clamp_min(1),
          "lungs_med": (inter(4, 11) + inter(5, 11)) / sz[:, 11].clamp_min(1),
          "lungL_lungR": inter(4, 5) / torch.minimum(sz[:, 4], sz[:, 5]).clamp_min(1),
          "heart_med": inter(8, 11) / sz[:, 8].clamp_min(1)}
    # spine tilt: principal axis of the spine mask
    sp = w[:, 13]; ssum = sp.sum((1, 2)).clamp_min(1)
    my = (sp * ys[None, :, None]).sum((1, 2)) / ssum; mx = (sp * ys[None, None, :]).sum((1, 2)) / ssum
    dy = ys[None, :, None] - my[:, None, None]; dx = ys[None, None, :] - mx[:, None, None]
    syy = (sp * dy * dy).sum((1, 2)) / ssum; sxx = (sp * dx * dx).sum((1, 2)) / ssum; sxy = (sp * dx * dy).sum((1, 2)) / ssum
    tilt = 0.5 * torch.atan2(2 * sxy, syy - sxx) * 180 / np.pi                   # degrees from vertical
    Mc = M.cpu().numpy()
    ncomp = np.zeros((n, 14), np.int16); topshare = np.zeros((n, 14), np.float32)
    for i in range(n):
        for k in range(14):
            if not Mc[i, k].any():
                continue
            lab, nc = ndimage.label(Mc[i, k])
            ncomp[i, k] = nc
            cnt = np.bincount(lab.ravel())[1:]
            topshare[i, k] = cnt.max() / cnt.sum()
    m64 = F.interpolate(P, size=(64, 64), mode="area") > 0.5
    out = {"area": area, "present": present, "conf": conf, "unc": unc, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
           "cy": cy, "cx": cx, "tilt": tilt, **{f"ov_{k}": v for k, v in ov.items()}}
    out = {k: v.cpu().numpy() for k, v in out.items()}
    out["ncomp"], out["topshare"] = ncomp, topshare
    return out, np.packbits(m64.cpu().numpy(), axis=-1)


def dice(A, B):
    """A, B: (n, 14, R, R) probabilities (B may contain NaN = ignore) -> (n, 14) Dice; plus grouped sets."""
    valid = ~torch.isnan(B)
    a = (A > 0.5) & valid
    b = (torch.nan_to_num(B) > 0.5) & valid
    d14 = 2 * (a & b).flatten(2).float().sum(2) / (a.flatten(2).float().sum(2) + b.flatten(2).float().sum(2)).clamp_min(1)
    both_empty = (a.flatten(2).sum(2) == 0) & (b.flatten(2).sum(2) == 0)
    # v2 (D-114): a structure absent from both masks is not scored (NaN); v1 scored it 1 per structure and 0 per set
    d14 = torch.where(both_empty, torch.full_like(d14, float("nan")), d14)
    grp = {}
    for g, ks in DICE_SETS.items():
        ag, bg = a[:, ks].any(1), b[:, ks].any(1)
        sa, sb = ag.flatten(1).float().sum(1), bg.flatten(1).float().sum(1)
        v = 2 * (ag & bg).flatten(1).float().sum(1) / (sa + sb).clamp_min(1)
        grp[g] = torch.where((sa + sb) == 0, torch.full_like(v, float("nan")), v).cpu().numpy()
    pres = torch.stack([a.flatten(2).any(2), b.flatten(2).any(2)], 1)  # (n, 2, 14): present in original / changed image
    return d14.cpu().numpy(), grp, pres.cpu().numpy()


# ------------------------------------------------------------------------------------------------------------ run
def cmd_run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    md = meta()
    XG, XN, *_ = c3.load()
    fetch = c3.Fetch(XG, XN)
    del XG, XN
    net = load_net()
    N = len(md["tgt"])
    fp = OUT / "features.npz"
    if not fp.exists():
        t0, parts, masks = time.time(), [], []
        for i in range(0, N, BS):
            ix = np.arange(i, min(i + BS, N))
            f_, m_ = feats_batch(predict(net, fetch(ix)))
            parts.append(f_); masks.append(m_)
            if i % 8000 == 0:
                print(f"base {i}/{N} ({time.time() - t0:.0f} s)", flush=True)
        F_ = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.savez(fp, **F_)
        np.save(OUT / "masks64.npy", np.concatenate(masks))
        print(f"BASE DONE ({time.time() - t0:.0f} s)", flush=True)
    cp = OUT / CONS
    if not cp.exists():
        sub = subset(md)
        t0 = time.time()
        res = {p: {"d14": [], "pres": [], **{g: [] for g in DICE_SETS}} for p in PASSES}
        idx = {p: [] for p in PASSES}
        for j in range(0, len(sub), BS):
            ix = sub[j:j + BS]
            x = fetch(ix)
            base = predict(net, x)
            for p in PASSES:
                if p in ("lowres", "aspect"):
                    keep = md["site"][ix] < 2
                    if not keep.any():
                        continue
                    xi, ii = x[torch.from_numpy(np.nonzero(keep)[0]).cuda()], ix[keep]
                    bi = base[torch.from_numpy(np.nonzero(keep)[0]).cuda()]
                else:
                    xi, ii, bi = x, ix, base
                q = perturbed(net, xi, p, md["hw"][ii])
                d14, grp, pr = dice(bi, q)
                res[p]["d14"].append(d14); res[p]["pres"].append(pr); idx[p].append(ii)
                for g in DICE_SETS:
                    res[p][g].append(grp[g])
            if j % (BS * 250) == 0:
                print(f"consistency {j}/{len(sub)} ({time.time() - t0:.0f} s)", flush=True)
        save = {}
        for p in PASSES:
            save[f"{p}/idx"] = np.concatenate(idx[p])
            for k, v in res[p].items():
                save[f"{p}/{k}"] = np.concatenate(v)
        np.savez(cp, **save)
        print(f"CONSISTENCY DONE ({time.time() - t0:.0f} s)", flush=True)
    print("RUN DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def wilson(k, n):
    if n == 0:
        return [float("nan")] * 3
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(p), float(max(c - h, 0.0)), float(min(c + h, 1.0))]


def med_ci(x, rng):
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return [float("nan")] * 3
    b = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(NB)]
    return [float(np.median(x)), *map(float, np.percentile(b, (2.5, 97.5)))]


def derived(Fz):
    a, cx, cy, x0, x1 = Fz["area"], Fz["cx"], Fz["cy"], Fz["x0"], Fz["x1"]
    L, Rl, H, Med, Sp, Tr, D, CL, CR = 4, 5, 8, 11, 13, 12, 10, 0, 1
    thor_l = np.minimum(x0[:, L], x0[:, Rl]); thor_r = np.maximum(x1[:, L], x1[:, Rl])
    tw = np.clip(thor_r - thor_l, 1e-3, None)
    mid = (cx[:, L] + cx[:, Rl]) / 2
    lcy = (cy[:, L] + cy[:, Rl]) / 2
    pres = Fz["present"]
    ok = lambda *k: pres[:, list(k)].all(1)
    P = {}
    P["P1 all 14 present"] = pres.all(1)
    P["P2 lung laterality"] = ok(L, Rl) & (cx[:, L] > cx[:, Rl])
    P["P3 heart toward patient's left"] = ok(L, Rl, H) & (cx[:, H] > mid)
    P["P4 heart below lung centre"] = ok(L, Rl, H) & (cy[:, H] > lcy)
    P["P5 mediastinum between lungs"] = ok(L, Rl, Med) & (cx[:, Med] > cx[:, Rl]) & (cx[:, Med] < cx[:, L])
    P["P6 spine near midline"] = ok(L, Rl, Sp) & (np.abs(cx[:, Sp] - (thor_l + thor_r) / 2) < 0.1 * tw)
    P["P7 trachea above heart, central"] = ok(L, Rl, H, Tr) & (cy[:, Tr] < cy[:, H]) & \
        (np.abs(cx[:, Tr] - (thor_l + thor_r) / 2) < tw / 6)
    P["P8 clavicles above lungs"] = ok(L, Rl, CL, CR) & (cy[:, CL] < cy[:, L]) & (cy[:, CR] < cy[:, Rl])
    P["P9 diaphragm below lungs"] = ok(L, Rl, D) & (cy[:, D] > lcy)
    ratio = a[:, Rl] / np.clip(a[:, L], 1e-6, None)
    P["P10 lung size ratio 0.6-1.67"] = ok(L, Rl) & (ratio > 0.6) & (ratio < 1.67)
    P["P11 lungs in one piece"] = ok(L, Rl) & (Fz["topshare"][:, L] >= 0.9) & (Fz["topshare"][:, Rl] >= 0.9)
    P["ALL"] = np.all(np.stack(list(P.values())), 0)
    ctr = np.where(ok(L, Rl, H), (x1[:, H] - x0[:, H]) / tw, np.nan)
    medw = np.where(ok(L, Rl, Med), (x1[:, Med] - x0[:, Med]) / tw, np.nan)
    tilt = np.where(pres[:, Sp], np.abs(Fz["tilt"]), np.nan)
    Q = {"cardiothoracic ratio": ctr, "mediastinum width ratio": medw, "spine tilt (deg)": tilt,
         "right/left lung area ratio": np.where(ok(L, Rl), ratio, np.nan),
         "lung area (% of image)": a[:, L] + a[:, Rl], "boundary uncertainty, lungs": (Fz["unc"][:, L] + Fz["unc"][:, Rl]) / 2,
         "boundary uncertainty, heart": Fz["unc"][:, H], "boundary uncertainty, mediastinum": Fz["unc"][:, Med],
         "mean confidence, all present structures": np.nanmean(np.where(pres, Fz["conf"], np.nan), 1)}
    flags = {"CTR outside 0.30-0.70": ok(L, Rl, H) & ((ctr < 0.3) | (ctr > 0.7)), "spine tilt > 10 deg": tilt > 10}
    return P, Q, flags


def groups(md):
    site, age, child, sex, view, y = md["site"], md["age"], md["child"], md["sex"], md["view"], md["tgt"] != 0
    G = {"Kermany (children 1-5)": site == 0, "VinDr-PCXR (children)": site == 1, "NIH children (<18)": (site == 2) & child,
         "NIH adults": (site == 2) & ~child}
    for lo, hi, nm in ((0, 1, "<1"), (1, 3, "1-2"), (3, 6, "3-5"), (6, 11, "6-10"), (11, 99, "11+")):
        G[f"VinDr-PCXR age {nm}"] = (site == 1) & (age >= lo) & (age < hi)
    G["VinDr-PCXR age unknown"] = (site == 1) & np.isnan(age)
    for lo, hi in ((0, 5), (6, 11), (12, 17), (18, 39), (40, 59), (60, 200)):
        G[f"NIH age {lo}-{hi}" if hi < 200 else f"NIH age {lo}+"] = (site == 2) & (age >= lo) & (age <= hi)
    for who, k in (("children", child), ("adults", ~child)):
        for s_ in ("M", "F"):
            G[f"NIH {who}, sex {s_}"] = (site == 2) & k & (sex == s_)
        for v_ in ("AP", "PA"):
            G[f"NIH {who}, view {v_}"] = (site == 2) & k & (view == v_)
    for nm, k in (("Kermany", site == 0), ("VinDr-PCXR", site == 1), ("NIH children", (site == 2) & child),
                  ("NIH adults", (site == 2) & ~child)):
        G[f"{nm}, pneumonia"] = k & y
        G[f"{nm}, normal"] = k & ~y
    return G


def shortcut_auc(Fz, md):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    keys = ["area", "conf", "unc", "y0", "y1", "x0", "x1", "cy", "cx", "topshare"]
    X = np.concatenate([np.nan_to_num(Fz[k].reshape(len(Fz[k]), -1), nan=0, posinf=0, neginf=0) for k in keys] +
                       [np.nan_to_num(Fz[k])[:, None] for k in Fz if k.startswith("ov_")] + [np.abs(Fz["tilt"])[:, None]], 1)
    X = np.clip(X, -10, 10)
    y = md["tgt"] != 0
    out = {}
    for nm, k in (("Kermany", md["site"] == 0), ("VinDr-PCXR", md["site"] == 1),
                  ("NIH children", (md["site"] == 2) & md["child"]), ("NIH adults", (md["site"] == 2) & ~md["child"])):
        ix = np.nonzero(k)[0]
        s = np.zeros(len(ix))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(ix, y[ix]):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            m.fit(X[ix[tr]], y[ix[tr]])
            s[te] = m.predict_proba(X[ix[te]])[:, 1]
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(NB):
            b = rng.integers(0, len(ix), len(ix))
            if y[ix[b]].min() != y[ix[b]].max():
                bs.append(roc_auc_score(y[ix[b]], s[b]))
        out[nm] = [float(roc_auc_score(y[ix], s)), *map(float, np.percentile(bs, (2.5, 97.5)))]
    return out


def cmd_report(a):
    md = meta()
    Fz = dict(np.load(OUT / "features.npz"))
    C = dict(np.load(OUT / CONS))
    P, Q, flags = derived(Fz)
    G = groups(md)
    rng = np.random.default_rng(0)
    J = {"groups": {}, "consistency": {}, "presence": {}, "shortcut": {}, "agreement_d105": {}}
    for g, k in G.items():
        n = int(k.sum())
        if n == 0:
            continue
        J["groups"][g] = {"n": n, "checks": {c: wilson(int(v[k].sum()), n) for c, v in P.items()},
                          "flags": {c: wilson(int(v[k].sum()), n) for c, v in flags.items()},
                          "quant": {q: med_ci(v[k], rng) for q, v in Q.items()}}
        J["presence"][g] = {T[s]: float(Fz["present"][k, s].mean()) for s in range(14)}
    for p in PASSES:
        ii = C[f"{p}/idx"]
        J["consistency"][p] = {}
        for g, k in G.items():
            sel = k[ii]
            if sel.sum() < 20:
                continue
            row = {}
            for s in list(DICE_SETS) + ["mean14"]:
                d = np.nanmean(C[f"{p}/d14"][sel], 1) if s == "mean14" else C[f"{p}/{s}"][sel]
                d = d[~np.isnan(d)]
                row[s] = {"median": float(np.median(d)) if len(d) else float("nan"),
                          "lt08": float((d < 0.8).mean()) if len(d) else float("nan"), "n": int(sel.sum()), "scored": int(len(d))}
            pr = C[f"{p}/pres"][sel]
            row["presence_change"] = {T[t]: float((pr[:, 0, t] != pr[:, 1, t]).mean()) for t in range(14)}
            row["presence_change_any"] = float((pr[:, 0] != pr[:, 1]).any(1).mean())
            J["consistency"][p][g] = row
    J["shortcut"] = shortcut_auc(Fz, md)
    # agreement of the lung boxes with the D-105 boxes (fp32, 448 px)
    Z = np.load(lc.OUT / "boxes.npz")
    B0, Q0 = Z["boxes"].astype(np.float64) / 448, Z["qc"].astype(bool)
    lungs = Fz["present"][:, 4] & Fz["present"][:, 5]
    b1 = np.stack([np.minimum(Fz["y0"][:, 4], Fz["y0"][:, 5]), np.maximum(Fz["y1"][:, 4], Fz["y1"][:, 5]),
                   np.minimum(Fz["x0"][:, 4], Fz["x0"][:, 5]), np.maximum(Fz["x1"][:, 4], Fz["x1"][:, 5])], 1)
    my, mx = 0.05 * (b1[:, 1] - b1[:, 0]), 0.05 * (b1[:, 3] - b1[:, 2])
    b1 = np.clip(np.stack([b1[:, 0] - my, b1[:, 1] + my, b1[:, 2] - mx, b1[:, 3] + mx], 1), 0, 1)
    iy = np.clip(np.minimum(B0[:, 1], b1[:, 1]) - np.maximum(B0[:, 0], b1[:, 0]), 0, None)
    ixx = np.clip(np.minimum(B0[:, 3], b1[:, 3]) - np.maximum(B0[:, 2], b1[:, 2]), 0, None)
    inter = iy * ixx
    un = (B0[:, 1] - B0[:, 0]) * (B0[:, 3] - B0[:, 2]) + (b1[:, 1] - b1[:, 0]) * (b1[:, 3] - b1[:, 2]) - inter
    iou = inter / np.clip(un, 1e-9, None)
    k = Q0 & lungs
    J["agreement_d105"] = {"median_iou": float(np.median(iou[k])), "share_iou_gt_0.9": float((iou[k] > 0.9).mean()),
                           "n": int(k.sum())}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "reports" / f"cxr_seg_audit_{stamp}"
    out.with_suffix(".json").write_text(json.dumps(J, indent=1))
    write_md(out.with_suffix(".md"), J)
    print(out.with_suffix(".md"))


def write_md(path, J):
    pc = lambda v: f"{100 * v:.1f}"
    ci = lambda v: f"{100 * v[0]:.1f} ({100 * v[1]:.1f}-{100 * v[2]:.1f})"
    cq = lambda v, d=2: f"{v[0]:.{d}f} ({v[1]:.{d}f}-{v[2]:.{d}f})"
    G = J["groups"]
    L = ["# Segmenter audit: TorchXRayVision PSPNet across all datasets, adults vs children (D-113)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr_seg_audit.py report`. Rules: the "
         "script's docstring, fixed before the run. No reference outlines exist, so these are plausibility, "
         "consistency and confidence measures, not accuracy. Rates in % with 95% Wilson intervals.", "",
         f"Agreement of the lung crop boxes with the D-105 fp32 boxes: median IoU {J['agreement_d105']['median_iou']:.3f}, "
         f"IoU > 0.9 for {pc(J['agreement_d105']['share_iou_gt_0.9'])}% of {J['agreement_d105']['n']:,} images.", ""]
    checks = list(next(iter(G.values()))["checks"])
    L += ["## 1. Anatomical plausibility checks (% of images passing)", "",
          "| Group | n | " + " | ".join(checks) + " |", "| --- | --- | " + " | ".join(["---"] * len(checks)) + " |"]
    for g, r in G.items():
        L.append(f"| {g} | {r['n']:,} | " + " | ".join(ci(r["checks"][c]) for c in checks) + " |")
    fl = list(next(iter(G.values()))["flags"])
    qs = list(next(iter(G.values()))["quant"])
    L += ["", "## 2. Physiology and positioning (medians with 95% CIs; flags in %)", "",
          "| Group | " + " | ".join(qs) + " | " + " | ".join(fl) + " |",
          "| --- | " + " | ".join(["---"] * (len(qs) + len(fl))) + " |"]
    for g, r in G.items():
        L.append(f"| {g} | " + " | ".join(cq(r["quant"][q], 1 if "tilt" in q else (1 if "%" in q else 2))
                                          if "%" not in q else cq([100 * x for x in r["quant"][q]], 1) for q in qs)
                 + " | " + " | ".join(ci(r["flags"][c]) for c in fl) + " |")
    L += ["", "## 3. Presence of each structure (% of images with any pixel > 0.5)", "",
          "| Group | " + " | ".join(T) + " |", "| --- | " + " | ".join(["---"] * 14) + " |"]
    for g, r in J["presence"].items():
        L.append(f"| {g} | " + " | ".join(pc(r[t]) for t in T) + " |")
    L += ["", "## 4. Self-consistency: median Dice (share of scored images with Dice < 0.8, %; images scored)", "",
          "A structure absent from both the original and the changed prediction is not scored (v2 rule, D-114).", "",
          "Subset: every child image and 6,000 random NIH adults. 'lowres' and 'aspect' only for Kermany and VinDr-PCXR.", ""]
    sets = list(DICE_SETS) + ["mean14"]
    for p, rows in J["consistency"].items():
        L += [f"### {p}", "", "| Group | n | " + " | ".join(sets) + " |", "| --- | --- | " + " | ".join(["---"] * len(sets)) + " |"]
        for g, r in rows.items():
            L.append(f"| {g} | {r['lungs']['n']:,} | " + " | ".join(
                "n/a" if r[s]["scored"] == 0 else f"{r[s]['median']:.3f} ({pc(r[s]['lt08'])}; {r[s]['scored']:,})" for s in sets) + " |")
        L.append("")
    L += ["## 4b. Presence changes: % of images where a structure appears or disappears after the change", "",
          "Columns: any of the 14, then each structure. Flip compares the un-mirrored prediction, with left and right channels swapped back.", ""]
    for p, rows in J["consistency"].items():
        L += [f"### {p}", "", "| Group | any | " + " | ".join(T) + " |", "| --- | --- | " + " | ".join(["---"] * 14) + " |"]
        for g, r in rows.items():
            L.append(f"| {g} | {pc(r['presence_change_any'])} | " + " | ".join(pc(r["presence_change"][t]) for t in T) + " |")
        L.append("")
    L += ["## 5. Label information in the segmentation alone", "",
          "5-fold logistic regression of pneumonia vs normal on all per-image segmenter outputs (AUC %, 95% bootstrap CI).", "",
          "| Population | AUC |", "| --- | --- |"]
    for g, v in J["shortcut"].items():
        L.append(f"| {g} | {ci(v)} |")
    path.write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------ sheets
COL = {4: (255, 0, 0), 5: (255, 128, 0), 8: (0, 255, 0), 11: (0, 160, 255), 13: (255, 0, 255), 12: (255, 255, 0),
       0: (0, 255, 255), 1: (0, 255, 255), 10: (255, 255, 255)}


def cmd_sheets(a):
    from PIL import Image
    md = meta()
    Fz = dict(np.load(OUT / "features.npz"))
    P, _, _ = derived(Fz)
    XG, XN, *_ = c3.load()
    fetch = c3.Fetch(XG, XN)
    del XG, XN
    net = load_net()
    site, age, child = md["site"], md["age"], md["child"]
    SG = {"kermany": site == 0, "vindr_lt1": (site == 1) & (age < 1), "vindr_1to5": (site == 1) & (age >= 1) & (age < 6),
          "vindr_6plus": (site == 1) & (age >= 6), "nih_0to5": (site == 2) & (md["age"] <= 5),
          "nih_6to11": (site == 2) & (md["age"] >= 6) & (md["age"] <= 11),
          "nih_12to17": (site == 2) & (md["age"] >= 12) & (md["age"] <= 17), "nih_adult": (site == 2) & ~child}
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for nm, k in SG.items():
        for tag, sel in (("random", k), ("failing", k & ~P["ALL"])):
            ix = np.nonzero(sel)[0]
            if len(ix) == 0:
                continue
            ix = np.sort(rng.choice(ix, min(48, len(ix)), replace=False))
            x = fetch(ix)
            Pm = F.interpolate(predict(net, x), size=(224, 224), mode="bilinear", align_corners=False) > 0.5
            img = (resize(x, 224, 224)[:, 0] * 255).byte().cpu().numpy()
            tiles = []
            for i in range(len(ix)):
                t = np.stack([img[i]] * 3, -1)
                for s, c in COL.items():
                    m = Pm[i, s].cpu().numpy()
                    edge = m ^ ndimage.binary_erosion(m)
                    t[edge] = c
                tiles.append(t)
            while len(tiles) % 8:
                tiles.append(np.zeros_like(tiles[0]))
            rows = [np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)]
            Image.fromarray(np.vstack(rows)).save(OUT / "sheets" / f"seg_{nm}_{tag}.png")
            print(OUT / "sheets" / f"seg_{nm}_{tag}.png", flush=True)
    print("Colours: red left lung, orange right lung, green heart, blue mediastinum, magenta spine, yellow trachea, "
          "cyan clavicles, white diaphragm.", flush=True)
    print("SHEETS DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "sheets"])
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "sheets": cmd_sheets}[a.cmd](a)


if __name__ == "__main__":
    main()

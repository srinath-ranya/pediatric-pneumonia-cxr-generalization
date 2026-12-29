"""CT-derived frontal radiographs with exact rib and lung masks, from Lung-PET-CT-Dx (D-120).

Why: no rib labels exist for our radiographs (pediatric or adult), and the only pediatric rib masks are unreleased.
In CT, bone and lung are separable by density in 3-D, so projecting a chest CT front-to-back gives a synthetic frontal
radiograph (a digitally reconstructed radiograph, DRR) whose rib and lung outlines are known exactly. This is the
approach of PAX-Ray / PAX-Ray++ (Seibold et al.), done here on CT we already hold (TCIA Lung-PET-CT-Dx, CC BY;
adults, mostly lung-cancer patients). Nothing is downloaded.

Rules (fixed before the run):
  Series   one CT series per patient: thickness <= 5 mm and z coverage >= 220 mm; preference 1.25-3 mm, then 1 mm,
           then 5 mm; axial orientation (1,0,0,0,1,0) only. Inventory: runs/ribct/series_inventory.csv.
  Volume   HU = pixel x slope + intercept; slices sorted by z; resampled to 1.5 mm isotropic (trilinear, GPU).
  Body     HU > -400, largest 3-D component, holes filled per axial slice.
  Lungs    air (HU < -400) inside the body; 3-D components >= 50 mL whose z-range overlaps the largest one by >= 50%
           (drops bowel gas). Split at the body midline per slice (x increases to the patient's left). Small midline
           air (< 6 cm2 within 15 mm of the midline: trachea, main bronchi) removed per slice. Holes filled per axial
           slice and a 3 mm closing, so tumours, vessels and consolidation inside the lung count as lung.
  Ribs     ~~bone HU >= 250 inside the body, outside the per-slice convex hull of the lungs, within 30 mm of the lung
           surface, and more than 30 mm from the midline~~ (revised 2026-12-25 after the 3-CT smoke test, before the
           full run: the lung-based rule dropped ribs over collapsed or fluid-filled lungs, e.g. 5 vs 10 ribs; smoke
           outputs kept in runs/ribct/drr/ and index.csv): bone HU >= 250 inside the body, not inside the (filled)
           lungs, more than 30 mm from the midline (removes spine and sternum). 3-D components; a component is a rib
           if its volume >= 0.5 mL, its antero-posterior extent >= 35% of the body's AP depth (median over lung
           slices), its voxels fill <= 12% of its bounding box (thin and curved; drops heart / vessel blood pools with
           contrast, scapula plates), and its z-centroid lies within the lung z-range. Each such component = one rib;
           side by centroid. Posterior part = voxels behind the lungs' AP centre plane.
           ~~Shape rule above~~ (revised again 2026-12-25 after a 12-CT test, before the full run, outputs v2 kept:
           upper ribs fused with scapula/clavicle into one 140-150 mL component, and lower ribs failed the 35% rule).
           Final rule (outputs v3): bone HU >= 250 with marrow filled per axial slice, same exclusions; touching bones
           separated by a 1-voxel erosion (components > 45 mL eroded further, up to 4 voxels, until they split), then
           every voxel re-assigned to the nearest surviving piece. A piece is a rib if volume 1-60 mL, AP extent
           >= 25% of body depth, fill <= 12% of its box, z-centroid within the lung z-range, and it wraps around the
           chest: 10-90% of its voxels behind the lungs' AP centre plane (scapula is all posterior, clavicle all
           anterior).
           ~~Final rule (outputs v3)~~ (revised 2026-12-25 after the v3 12-CT test gave 0-8 ribs per side, outputs v3
           kept: the 1-voxel erosion broke intact ribs into fragments, and posterior-only lower ribs failed the 90%
           cap). Rule for outputs v4: 3-D components (26-connected) of the filled bone mask; components <= 45 mL are kept
           whole; only larger ones (ribs fused with scapula / clavicle / each other) are eroded 1-4 voxels until they
           split, and their voxels re-assigned to the nearest piece. A piece is a rib if volume 1-60 mL, AP extent >=
           25% of body depth, fill <= 12% of its box, z-centroid within the lung z-range, and >= 10% of its voxels
           behind the lungs' AP centre plane (drops clavicle and sternal pieces; the scapula is excluded by fill).
  Views    two per CT: no rotation, and a random axial rotation of -10..+10 deg (patient rotation). Line integral of
           mu = max(0, 1 + HU/1000) along AP, with a random bone boost 1.0-1.6 for HU > 150 (beam energy), display =
           0.5-99.5 percentile stretch of the integral inside the body (bone bright). Rows: lung apex - 8% to lung base
           + 15% of lung height; columns: body extent. Radiological orientation: patient's right on image left,
           head up.
  Masks    projected (any along AP): right lung, left lung, posterior ribs, anterior ribs, spine (bone within 30 mm of
           the midline behind the lung centre plane). Per posterior rib: its projected mask.
  Reference for rib finders: per side, the y-centroid of each posterior rib's projected mask inside the paravertebral
           band (spine +- 0.06-0.22 of the box width), box = lung box + 5% margin (as used for real images).
  Split    by patient: hash -> 80% train, 10% val, 10% test.
  QC       separate flags: qc_ribs (6-14 ribs on each side) and qc_lungs (each lung >= 0.6 L and total >= 2 L, lungs
           not touching the top or bottom of the volume). Rib labels are used only where qc_ribs, lung labels only where
           qc_lungs; qc_ok = both.

Outputs  runs/ribct/v4/drr/<patient>_<view>.png (+ .npz masks, .json metadata), runs/ribct/v4/index.csv, runs/ribct/v4/log.txt
Usage    python scripts/ct_drr.py [--limit N] [--thin]
"""
import argparse
import csv
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "ribct"
RUN = OUT / "v4"  # v3 (12-CT test, erosion-everywhere split): runs/ribct/v3; v1 (3-CT smoke test, lung-distance rule): runs/ribct/drr; v2 (12-CT test, shape rule): runs/ribct/v2
DRR = RUN / "drr"
VOX = 1.5


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def pick_series():
    rows = list(csv.DictReader(open(OUT / "series_inventory.csv", newline="")))
    best = {}
    for r in rows:
        t = fnum(r["thick"])
        if r["modality"] != "CT" or t is None or t > 5 or int(r["n"]) * t < 220:
            continue
        pref = 0 if 1.25 <= t <= 3 else (1 if t < 1.25 else 2)
        k = (pref, -int(r["n"]) if pref == 2 else int(r["n"]))
        if r["patient"] not in best or k < best[r["patient"]][0]:
            best[r["patient"]] = (k, r)
    return [v[1] for v in sorted(best.values(), key=lambda x: x[1]["patient"])]


def load_volume(path):
    import pydicom
    sl = []
    for f in Path(path).glob("*.dcm"):
        ds = pydicom.dcmread(f)
        if not hasattr(ds, "ImagePositionPatient"):
            continue
        sl.append(ds)
    io = [round(float(v)) for v in sl[0].ImageOrientationPatient]
    if io != [1, 0, 0, 0, 1, 0]:
        raise ValueError(f"orientation {io}")
    sl.sort(key=lambda d: float(d.ImagePositionPatient[2]))
    z = np.array([float(d.ImagePositionPatient[2]) for d in sl])
    keep = np.r_[True, np.diff(z) > 1e-3]
    sl, z = [d for d, k in zip(sl, keep) if k], z[keep]
    dz = float(np.median(np.diff(z)))
    vol = np.stack([d.pixel_array.astype(np.float32) * float(d.get("RescaleSlope", 1)) + float(d.get("RescaleIntercept", 0))
                    for d in sl])
    dy, dx = (float(v) for v in sl[0].PixelSpacing)
    return vol, (dz, dy, dx)


def resample(vol, sp):
    t = torch.from_numpy(vol).cuda()[None, None]
    size = [max(8, int(round(n * s / VOX))) for n, s in zip(vol.shape, sp)]
    r = F.interpolate(t, size=size, mode="trilinear", align_corners=False)[0, 0]
    return r.cpu().numpy()


def fill2d(m):
    return np.stack([ndi.binary_fill_holes(s) for s in m])


def hull2d(m):
    from skimage.morphology import convex_hull_image
    return np.stack([convex_hull_image(s) if s.any() else s for s in m])


def segment(hu):
    body = hu > -400
    lab, n = ndi.label(body)
    if n == 0:
        raise ValueError("no body")
    sizes = ndi.sum(body, lab, range(1, n + 1))
    body = fill2d(lab == 1 + int(np.argmax(sizes)))
    air = (hu < -400) & body
    lab, n = ndi.label(air)
    sizes = ndi.sum(air, lab, range(1, n + 1)) * VOX ** 3 / 1000  # mL
    order = np.argsort(sizes)[::-1]
    big = [i + 1 for i in order if sizes[i] >= 50]
    if not big:
        raise ValueError("no lungs")
    zr = lambda i: np.nonzero((lab == i).any((1, 2)))[0]
    z0 = zr(big[0])
    lungs = np.zeros_like(air)
    for i in big:
        zi = zr(i)
        ov = len(np.intersect1d(zi, z0)) / max(len(zi), 1)
        if i == big[0] or ov >= 0.5:
            lungs |= lab == i
    # body midline per slice
    xs = np.arange(hu.shape[2])
    mid = np.array([np.average(xs, weights=b.sum(0)) if b.any() else hu.shape[2] / 2 for b in body])
    # remove small midline air per slice (trachea / main bronchi)
    for zi in range(lungs.shape[0]):
        if not lungs[zi].any():
            continue
        l2, n2 = ndi.label(lungs[zi])
        for j in range(1, n2 + 1):
            c = l2 == j
            area = c.sum() * VOX ** 2 / 100  # cm2
            cx = np.nonzero(c)[1].mean()
            if area < 6 and abs(cx - mid[zi]) * VOX < 15:
                lungs[zi][c] = False
    right = lungs & (xs[None, None, :] < mid[:, None, None])
    left = lungs & ~right
    st = ndi.generate_binary_structure(3, 1)
    right = ndi.binary_closing(fill2d(right), st, iterations=2)
    left = ndi.binary_closing(fill2d(left), st, iterations=2)
    lungs = right | left
    if lungs.sum() * VOX ** 3 / 1e6 < 0.5:
        raise ValueError("lungs too small")
    # ribs (shape-based; independent of how much of the lung is aerated)
    bone = (hu >= 250) & body
    cand = bone & ~ndi.binary_dilation(lungs, iterations=1) & (np.abs(xs[None, None, :] - mid[:, None, None]) * VOX > 30)
    lz = np.nonzero(lungs.any((1, 2)))[0]
    depths = [np.ptp(np.nonzero(body[z].any(1))[0]) for z in lz if body[z].any()]
    ap_depth = float(np.median(depths)) * VOX
    yc = float(np.nonzero(lungs)[1].mean())
    cand = fill2d(cand)
    lab = split_bones(cand)
    ribs = []
    objs = ndi.find_objects(lab)
    for j, sl in enumerate(objs, 1):
        if sl is None:
            continue
        m = lab[sl] == j
        vol_ml = m.sum() * VOX ** 3 / 1000
        ap = (sl[1].stop - sl[1].start) * VOX
        fill = m.sum() / m.size
        zcen = m.nonzero()[0].mean() + sl[0].start
        post = float(((m.nonzero()[1] + sl[1].start) > yc).mean())
        if (1 <= vol_ml <= 60 and ap >= 0.25 * ap_depth and fill <= 0.12 and lz.min() <= zcen <= lz.max()
                and post >= 0.1):
            zz, yy, xx = np.nonzero(m)
            cx = xx.mean() + sl[2].start
            side = "right" if cx < mid[int(zz.mean() + sl[0].start)] else "left"
            ribs.append((j, side))
    spine = bone & (np.abs(xs[None, None, :] - mid[:, None, None]) * VOX <= 30) & (np.arange(hu.shape[1])[None, :, None] > yc)
    lr, ll = right.sum() * VOX ** 3 / 1e6, left.sum() * VOX ** 3 / 1e6
    qc_lungs = lr >= 0.6 and ll >= 0.6 and lr + ll >= 2 and lz.min() > 0 and lz.max() < hu.shape[0] - 1
    return dict(body=body, right=right, left=left, lab=lab, ribs=ribs, spine=spine, yc=yc, mid=mid,
                lung_l=float(lr + ll), lung_r=float(lr), lung_lft=float(ll), qc_lungs=bool(qc_lungs))


def split_bones(cand, big_ml=45.0, max_iter=4):
    """Separate touching bones. Components <= big_ml stay whole; larger ones are eroded until they split and their
    voxels re-assigned to the nearest piece (within the same component)."""
    st = np.ones((3, 3, 3))
    lab, n = ndi.label(cand, structure=st)
    out = np.zeros(cand.shape, np.int32)
    nxt = 1
    for j, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        m = lab[sl] == j
        if m.sum() * VOX ** 3 / 1000 <= big_ml:
            out[sl][m] = nxt
            nxt += 1
            continue
        parts = None
        for it in range(1, max_iter + 1):
            l2, n2 = ndi.label(ndi.binary_erosion(m, st, iterations=it), structure=st)
            sizes = ndi.sum(l2 > 0, l2, range(1, n2 + 1)) * VOX ** 3 / 1000
            keep = [k + 1 for k, v in enumerate(sizes) if v >= 0.5]
            if len(keep) >= 2:
                parts = (l2, keep)
                break
        if parts is None:
            out[sl][m] = nxt
            nxt += 1
            continue
        l2, keep = parts
        seeds = np.zeros(m.shape, np.int32)
        for k in keep:
            seeds[l2 == k] = nxt
            nxt += 1
        _, ind = ndi.distance_transform_edt(seeds == 0, return_indices=True)
        grown = seeds[tuple(ind)]
        sub = out[sl]
        sub[m] = grown[m]
    return out


def rotate(arrs, deg, order):
    if abs(deg) < 1e-6:
        return arrs
    return [ndi.rotate(a, deg, axes=(1, 2), reshape=False, order=o, mode="constant",
                       cval=(-1000 if o == 1 else 0)) for a, o in zip(arrs, order)]


def project(hu, seg, deg, boost, rng):
    lab = seg["lab"]
    rib_ids = [j for j, _ in seg["ribs"]]
    side_of = dict(seg["ribs"])
    post = np.isin(lab, rib_ids) & (np.arange(hu.shape[1])[None, :, None] > seg["yc"])
    ant = np.isin(lab, rib_ids) & ~post
    rid = np.where(post, lab, 0).astype(np.int32)
    hu_r, body, right, left, post_r, ant_r, spine, rid_r = rotate(
        [hu, seg["body"].astype(np.uint8), seg["right"].astype(np.uint8), seg["left"].astype(np.uint8),
         post.astype(np.uint8), ant.astype(np.uint8), seg["spine"].astype(np.uint8), rid], deg, [1, 0, 0, 0, 0, 0, 0, 0])
    mu = np.clip(1 + hu_r / 1000, 0, None)
    mu = np.where(hu_r > 150, mu * boost, mu) * (body > 0)
    L = mu.sum(1) * VOX * 0.02                               # (Z, X) line integral, mu_water ~0.02/mm
    P = {k: v.any(1) for k, v in (("right_lung", right), ("left_lung", left), ("ribs_post", post_r),
                                  ("ribs_ant", ant_r), ("spine", spine))}
    rows = np.nonzero((P["right_lung"] | P["left_lung"]).any(1))[0]
    z0, z1 = rows.min(), rows.max()
    h = z1 - z0
    za, zb = max(0, int(z0 - 0.15 * h)), min(L.shape[0], int(z1 + 0.08 * h) + 1)   # array z increases superiorly
    bcols = np.nonzero((body > 0).any((0, 1)))[0]
    w = bcols.max() - bcols.min()
    xa, xb = max(0, int(bcols.min() - 0.02 * w)), min(L.shape[1], int(bcols.max() + 0.02 * w) + 1)
    crop = lambda a: a[za:zb, xa:xb][::-1]                   # head up
    img = crop(L)
    bm = crop((body > 0).any(1))
    lo, hi = np.percentile(img[bm], (0.5, 99.5)) if bm.any() else (img.min(), img.max())
    img8 = np.round(255 * np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)).astype(np.uint8)
    masks = {k: crop(v) for k, v in P.items()}
    ribmaps = {}
    for j in np.unique(rid_r):
        if j == 0:
            continue
        m = crop((rid_r == j).any(1))
        if m.sum() >= 4:
            ribmaps[int(j)] = (side_of[j], m)
    return img8, masks, ribmaps


def reference(masks, ribmaps):
    lung = masks["right_lung"] | masks["left_lung"]
    ys, xs = np.nonzero(lung)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = 0.05 * (y1 - y0), 0.05 * (x1 - x0)
    H, W = lung.shape
    box = [max(0.0, x0 - mx), max(0.0, y0 - my), min(W, x1 + mx), min(H, y1 + my)]
    sp = masks["spine"]
    spine_x = float(np.nonzero(sp)[1].mean()) if sp.any() else (box[0] + box[2]) / 2
    bw = box[2] - box[0]
    cols = {"right": (spine_x - 0.22 * bw, spine_x - 0.06 * bw), "left": (spine_x + 0.06 * bw, spine_x + 0.22 * bw)}
    centres = {"right": [], "left": []}
    for j, (side, m) in ribmaps.items():
        a, b = (int(round(v)) for v in cols[side])
        sub = m[:, max(0, a):max(0, b)]
        if sub.sum() >= 3:
            centres[side].append(float(np.nonzero(sub)[0].mean()))
    rib_ys, rib_xs = np.nonzero(masks["ribs_post"] | masks["ribs_ant"] | lung)
    chest_box = [float(rib_xs.min()), float(rib_ys.min()), float(rib_xs.max() + 1), float(lung_bottom(lung))]
    return box, spine_x, {k: sorted(v) for k, v in centres.items()}, chest_box


def lung_bottom(lung):
    return np.nonzero(lung.any(1))[0].max() + 1


def split_of(pid):
    h = int(hashlib.md5(pid.encode()).hexdigest(), 16) % 10
    return "train" if h < 8 else ("val" if h == 8 else "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--thin", action="store_true", help="only series with slice thickness <= 3 mm")
    a = ap.parse_args()
    DRR.mkdir(parents=True, exist_ok=True)  # also creates RUN
    series = pick_series()
    if a.thin:
        series = [r for r in series if float(r["thick"]) <= 3]
    if a.limit:
        series = series[:a.limit]
    idx_p = RUN / "index.csv"
    done = {r["patient"] for r in csv.DictReader(open(idx_p))} if idx_p.exists() else set()
    log = open(RUN / "log.txt", "a")
    rng = np.random.default_rng(0)
    t0 = time.time()
    fields = ["patient", "view", "split", "deg", "boost", "png", "n_ribs_right", "n_ribs_left", "lung_l", "lung_r",
              "lung_left", "qc_ribs", "qc_lungs", "qc_ok",
              "ref_right", "ref_left", "h", "w"]
    new = not idx_p.exists()
    with open(idx_p, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        if new:
            wr.writeheader()
        for k, r in enumerate(series):
            pid = r["patient"]
            degs = [0.0, float(rng.uniform(-10, 10))]
            boosts = [float(rng.uniform(1.0, 1.6)) for _ in degs]
            if pid in done:
                continue
            try:
                vol, sp = load_volume(r["path"])
                hu = resample(vol, sp)
                seg = segment(hu)
                nr = sum(s == "right" for _, s in seg["ribs"]); nl = sum(s == "left" for _, s in seg["ribs"])
                qc_ribs = 6 <= nr <= 14 and 6 <= nl <= 14
                qc = qc_ribs and seg["qc_lungs"]
                for v, (deg, boost) in enumerate(zip(degs, boosts)):
                    img8, masks, ribmaps = project(hu, seg, deg, boost, rng)
                    box, spine_x, centres, chest_box = reference(masks, ribmaps)
                    name = f"{pid}_{v}"
                    Image.fromarray(img8).save(DRR / f"{name}.png")
                    np.savez_compressed(DRR / f"{name}.npz", **{kk: vv for kk, vv in masks.items()},
                                        rib_ids=np.array(list(ribmaps)), **{f"rib_{j}": m for j, (_, m) in ribmaps.items()})
                    (DRR / f"{name}.json").write_text(json.dumps(dict(patient=pid, view=v, deg=deg, boost=boost, box=box,
                                                                      spine_x=spine_x, rib_centres=centres, chest_box=chest_box,
                                                                      rib_sides={str(j): s for j, (s, _) in ribmaps.items()},
                                                                      series=r["series"], thick=r["thick"], split=split_of(pid))))
                    wr.writerow(dict(patient=pid, view=v, split=split_of(pid), deg=round(deg, 2), boost=round(boost, 3),
                                     png=f"{name}.png", n_ribs_right=nr, n_ribs_left=nl, lung_l=round(seg["lung_l"], 2),
                                     lung_r=round(seg["lung_r"], 2), lung_left=round(seg["lung_lft"], 2),
                                     qc_ribs=int(qc_ribs), qc_lungs=int(seg["qc_lungs"]), qc_ok=int(qc), ref_right=len(centres["right"]), ref_left=len(centres["left"]),
                                     h=img8.shape[0], w=img8.shape[1]))
                fh.flush()
                msg = f"{k + 1}/{len(series)} {pid} ribs R{nr} L{nl} lungs {seg['lung_l']:.1f} L qc={int(qc)} ({time.time() - t0:.0f} s)"
            except Exception as e:
                msg = f"{k + 1}/{len(series)} {pid} FAILED: {e!r}"
                log.write(traceback.format_exc())
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()
    print("DRR DONE", flush=True)


if __name__ == "__main__":
    main()

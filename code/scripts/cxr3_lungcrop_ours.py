"""B2: does a pediatric lung segmenter change the lung-crop classifiers of D-105? (D-124)

Why: the D-105 crops came from the adult-trained PSPNet, whose lung outline depends on the diagnosis on Kermany (D-116:
lower recall predicts pneumonia, AUC 0.73). The pediatric segmenter (scripts/cxr_lungseg.py, seed 0, D-121) reduces
but does not remove that (AUC 0.69). This experiment asks whether the crop source matters downstream. Rules fixed here
before any segmentation or training of this experiment.

Data      As D-105: the D-076 split (runs/cxr3/split_v1.csv), the same caches and Fetch (NIH 224 upsampled to 448).
Lungs     pedlung seed 0 (runs/lungseg/seed0/model.pt) on the 448 input each classifier sees (area-resized to 256 inside
          the segmenter's predict), probabilities upsampled to 448, union of both channels > 0.5. QC exactly as D-105:
          both lungs present and mask >= 5% of the image; QC failures keep the full frame. Box rule exactly as D-105
          (cxr_shortcut.boxes: lung box + 5% each side, clipped). The segmenter was trained on Kermany train/val images
          only; no test image of any site was used to fit it. Saved: runs/lungcrop_ours/boxes.npz (boxes, qc, area,
          area_right, area_left).
Leakage   (no training) Per box source (PSPNet D-105 vs pedlung) and site (Kermany, VinDr-PCXR): logistic regression on
          box geometry only (x0, y0, x1, y1 as shares of the image, box area, lung-mask area), fitted on the training
          split, AUC for pneumonia on the test split, 2,000 stratified bootstrap resamples; and the AUC of lung-mask area
          alone (smaller area -> pneumonia) without fitting. Lower = less label information in the crop geometry.
Crop/Models/Recipe  identical to D-105 (variant C crop, ResNet-18 and ConvNeXt-Tiny, seeds 0-2, plain and kd arms,
          same teacher logits), written to runs/lungcrop_ours/{all,kd}/<exp>/s<seed>.
Primary   Per student and arm (4 comparisons), 3-seed ensembles, VinDr-PCXR test pneumonia-vs-normal AUC, pedlung crop
          minus PSPNet crop, paired bootstrap (2,000, stratified by label): 'higher' / 'lower' if the 95% CI excludes 0,
          else 'no clear difference'.
Secondary Same on the Kermany test, the VinDr-PCXR and Kermany validation sets, NIH children and adults (patient
          bootstrap); pedlung crop minus full image; QC pass rates per site; Grad-CAM shares as D-105 (lung mask for the
          share = the D-098 PSPNet mask, as in D-105, so the numbers are comparable; descriptive only).
Caveats   The test sets have been used many times. The segmenter's training images overlap the classifiers' Kermany
          training images (same split), which is how it would be used in practice.

    python scripts/cxr3_lungcrop_ours.py seg | leak | train | gradcam | report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cxr3_lungcrop as LC  # noqa: E402
import cxr_shortcut as cs  # noqa: E402
import cxr_threesite as c3  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

PSP_OUT = LC.OUT
OUT = f.ROOT / "runs" / "lungcrop_ours"
CROP_OURS = {"plain": OUT / "all", "kd": OUT / "kd"}
NB = 2000


def cmd_seg(a):
    import cxr_lungseg as LS
    p = OUT / "boxes.npz"
    if p.exists():
        print("exists", p); return
    XG, XN, tgt, site, split, child, _ = c3.load()
    N = len(XG) + len(XN)
    fetch = c3.Fetch(XG, XN)
    del XG, XN
    net, ck = LS.load_model(0)
    print("segmenter epoch", ck["epoch"], "val dice", ck["val_dice"], flush=True)
    B = np.zeros((N, 4), np.int16); Q = np.zeros(N, bool); A = np.zeros((N, 3), np.float32)
    t0 = time.time()
    for i in range(0, N, 32):
        ix = np.arange(i, min(N, i + 32))
        pr = LS.predict(net, fetch(ix), 448) > 0.5                   # (n,2,448,448) [right, left]
        m = pr.any(1)
        ok = (m.flatten(1).float().mean(1) >= 0.05) & pr[:, 0].flatten(1).any(1) & pr[:, 1].flatten(1).any(1)
        mc, okc = m.cpu().numpy(), ok.cpu().numpy()
        B[ix], Q[ix] = cs.boxes(mc, okc), okc
        A[ix] = torch.stack([m.flatten(1).float().mean(1), pr[:, 0].flatten(1).float().mean(1), pr[:, 1].flatten(1).float().mean(1)], 1).cpu().numpy()
        if i % 16000 == 0:
            print(f"seg {i}/{N} ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(p, boxes=B, qc=Q, area=A[:, 0], area_right=A[:, 1], area_left=A[:, 2])
    for s_, nm in ((0, "Kermany"), (1, "VinDr-PCXR"), (2, "NIH")):
        k = site == s_
        print(f"{nm}: {k.sum()} images, QC pass {Q[k].sum()}, mean lung area {A[k, 0][Q[k]].mean():.3f}", flush=True)
    print(f"SEG DONE ({time.time() - t0:.0f} s)", flush=True)


def _feats(bx):
    b = bx["boxes"].astype(np.float32) / 448  # y0, y1, x0, x1
    return np.c_[b[:, 2], b[:, 0], b[:, 3], b[:, 1], (b[:, 1] - b[:, 0]) * (b[:, 3] - b[:, 2]), bx["area"]]


def cmd_leak(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    _, _, tgt, site, split, child, pid = c3.load_light()
    y = tgt != 0
    R = {}
    for src, path in (("pspnet", PSP_OUT / "boxes.npz"), ("pedlung", OUT / "boxes.npz")):
        bx = np.load(path)
        X = _feats(bx)
        for s_, nm in ((0, "kermany"), (1, "vindr")):
            tr = (site == s_) & (split == "train"); te = (site == s_) & (split == "test")
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
            sc = clf.predict_proba(X[te])[:, 1]
            yt = y[te]
            rng = np.random.default_rng(0)
            p_, n_ = np.nonzero(yt)[0], np.nonzero(~yt)[0]
            bs = [np.r_[rng.choice(p_, len(p_)), rng.choice(n_, len(n_))] for _ in range(NB)]
            ci = lambda s: [float(f.auc(yt, s)), *map(float, np.percentile([f.auc(yt[b], s[b]) for b in bs], (2.5, 97.5)))]
            R[f"{src}/{nm}"] = {"geometry_auc": ci(sc), "area_auc": ci(-bx["area"][te]), "n_test": int(te.sum()),
                                "qc_pass_test": float(bx["qc"][te].mean()),
                                "area_median_normal": float(np.median(bx["area"][te][~yt])),
                                "area_median_pneumonia": float(np.median(bx["area"][te][yt]))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "leak.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


def _patch():
    LC.OUT, LC.CROP = OUT, CROP_OURS


def cmd_train(a):
    _patch(); LC.cmd_train(a)


def cmd_gradcam(a):
    _patch(); LC.cmd_gradcam(a)


def cmd_report(a):
    _, _, tgt, site, split, child, pid = c3.load_light()
    y = tgt != 0
    te = np.nonzero(split == "test")[0]
    va = np.nonzero((split == "val") & (site < 2))[0]
    ts = site[te]
    G = {"vindr": (te, ts == 1), "kermany": (te, ts == 0), "vindr_val": (va, site[va] == 1), "kermany_val": (va, site[va] == 0),
         "nih_child": (te, (ts == 2) & child[te]), "nih_adult": (te, (ts == 2) & ~child[te])}
    GN = {"vindr": "VinDr-PCXR test", "kermany": "Kermany test", "vindr_val": "VinDr-PCXR validation",
          "kermany_val": "Kermany validation", "nih_child": "NIH children", "nih_adult": "NIH adults"}
    SRC = {"full": LC.FULL, "psp": LC.CROP, "ours": CROP_OURS}  # LC.CROP is the unpatched D-105 PSPNet folder here

    def scores(d, exp, g):
        out = []
        for s in LC.SEEDS:
            r = json.loads((d / exp / f"s{s}.json").read_text())
            assert r["test_idx"] == te.tolist() and r["val_idx"] == va.tolist()
            out.append(1 - np.array(r["val_probs" if g.endswith("_val") else "test_probs"])[:, 0])
        return np.mean(out, 0)

    boots = {}
    for g, (ix, k) in G.items():
        rng = np.random.default_rng(0)
        loc = np.nonzero(k)[0]
        if g.startswith("nih"):
            up, inv = np.unique(pid[ix][loc], return_inverse=True)
            mem = [loc[inv == i] for i in range(len(up))]
            boots[g] = [np.concatenate([mem[j] for j in rng.integers(0, len(mem), len(mem))]) for _ in range(NB)]
        else:
            yy = y[ix][loc]
            boots[g] = [np.r_[rng.choice(loc[yy], yy.sum()), rng.choice(loc[~yy], (~yy).sum())] for _ in range(NB)]

    def one(s_, g):
        ix, k = G[g]; loc = np.nonzero(k)[0]; yy = y[ix]
        return [float(f.auc(yy[loc], s_[loc])), *map(float, np.percentile([f.auc(yy[b], s_[b]) for b in boots[g]], (2.5, 97.5)))]

    def diff(a_, b_, g):
        ix, k = G[g]; loc = np.nonzero(k)[0]; yy = y[ix]
        vals = [f.auc(yy[b], a_[b]) - f.auc(yy[b], b_[b]) for b in boots[g]]
        return [float(f.auc(yy[loc], a_[loc]) - f.auc(yy[loc], b_[loc])), *map(float, np.percentile(vals, (2.5, 97.5)))]

    vd = lambda x: "higher" if x[1] > 0 else "lower" if x[2] < 0 else "no clear difference"
    R = {"auc": {}, "ours_minus_psp": {}, "ours_minus_full": {}}
    for exp in LC.EXPS:
        for arm in ("plain", "kd"):
            for g in G:
                S = {k: scores(v[arm], exp, g) for k, v in SRC.items()}
                for k, s_ in S.items():
                    R["auc"][f"{arm}/{k}/{exp}/{g}"] = one(s_, g)
                for nm, other in (("ours_minus_psp", "psp"), ("ours_minus_full", "full")):
                    x = diff(S["ours"], S[other], g)
                    R[nm][f"{arm}/{exp}/{g}"] = {"diff": x, "verdict": vd(x)}
    for nm in ("leak", "gradcam"):
        p = OUT / f"{nm}.json"
        R[nm] = json.loads(p.read_text()) if p.exists() else None
    bx = np.load(OUT / "boxes.npz"); bp = np.load(PSP_OUT / "boxes.npz")
    R["seg"] = {nm: {"n": int((site == s_).sum()), "qc_pass_pedlung": int(bx["qc"][site == s_].sum()),
                     "qc_pass_pspnet": int(bp["qc"][site == s_].sum())} for s_, nm in ((0, "kermany"), (1, "vindr"), (2, "nih"))}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = f.ROOT / "reports" / f"cxr3_lungcrop_ours_{stamp}.json"
    js.write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    d = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    L = ["# Lung crops from the pediatric segmenter vs the adult PSPNet (B2, D-124)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr3_lungcrop_ours.py report`. Rules: the script's "
         "docstring, fixed before segmentation and training. 3-seed ensembles, pneumonia-vs-normal AUC (%), differences "
         "in points with 95% CIs (2,000 paired bootstrap resamples; patients for NIH). Primary: VinDr-PCXR test, "
         "pedlung crop minus PSPNet crop. Aggregates only.", "",
         "Segmentation QC pass (pedlung / PSPNet): " + "; ".join(
             f"{k} {x['qc_pass_pedlung']:,} / {x['qc_pass_pspnet']:,} of {x['n']:,}" for k, x in R["seg"].items()) + ".", ""]
    if R["leak"]:
        L += ["## Label information in the crop geometry (no classifier)", "",
              "| Site (test) | Source | Geometry-only AUC | Lung-area-only AUC | Median lung area, normal / pneumonia |",
              "| --- | --- | --- | --- | --- |"]
        for nm, lab in (("kermany", "Kermany"), ("vindr", "VinDr-PCXR")):
            for src in ("pspnet", "pedlung"):
                r = R["leak"][f"{src}/{nm}"]
                L.append(f"| {lab} | {src} | {c(r['geometry_auc'])} | {c(r['area_auc'])} | "
                         f"{r['area_median_normal']:.3f} / {r['area_median_pneumonia']:.3f} |")
        L.append("")
    L += ["## pedlung crop vs PSPNet crop vs full image", "",
          "| Student | Arm | Set | Full image | PSPNet crop | pedlung crop | pedlung minus PSPNet | pedlung minus full |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for exp in LC.EXPS:
        for arm in ("plain", "kd"):
            for g in G:
                a1 = R["ours_minus_psp"][f"{arm}/{exp}/{g}"]; a2 = R["ours_minus_full"][f"{arm}/{exp}/{g}"]
                L.append(f"| {LC.SNAME[exp]} | {arm} | {GN[g]} | {c(R['auc'][f'{arm}/full/{exp}/{g}'])} | "
                         f"{c(R['auc'][f'{arm}/psp/{exp}/{g}'])} | {c(R['auc'][f'{arm}/ours/{exp}/{g}'])} | "
                         f"{d(a1['diff'])} **{a1['verdict']}** | {d(a2['diff'])} {a2['verdict']} |")
    if R["gradcam"]:
        old = json.loads((PSP_OUT / "gradcam.json").read_text())
        L += ["", "## Grad-CAM on the VinDr-PCXR test (share of the map, %; PSPNet D-098 lung mask)", "",
              "| Student | Arm | Crop source | In lungs (uniform) | Outer 10% border |", "| --- | --- | --- | --- | --- |"]
        for exp in LC.EXPS:
            for arm in ("plain", "kd"):
                for lab, G_ in (("PSPNet (D-105)", old), ("pedlung", R["gradcam"])):
                    r = G_[f"{arm}/{exp}"]
                    L.append(f"| {LC.SNAME[exp]} | {arm} | {lab} | {100 * r['lung_share'][0]:.0f} ({100 * r['uniform']:.0f}) | {100 * r['border_share'][0]:.0f} |")
    md = js.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["seg", "leak", "train", "gradcam", "report"])
    a = ap.parse_args()
    {"seg": cmd_seg, "leak": cmd_leak, "train": cmd_train, "gradcam": cmd_gradcam, "report": cmd_report}[a.cmd](a)

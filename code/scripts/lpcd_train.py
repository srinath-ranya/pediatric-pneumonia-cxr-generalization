"""CT: train on Lung-PET-CT-Dx with a patient-level split; adenocarcinoma vs squamous cell carcinoma (D-077).
Owner's go-ahead 2026-12-22 ("go ahead with both after article h"). Rules fixed here before any model was trained.

Why      Every CT model so far was trained on the small Kaggle set (no patient IDs, normal class from another source) and
         failed on Lung-PET-CT-Dx (patient macro AUC 0.53-0.62, D-035). This trains on the dataset that has patient IDs.
Data     splits/lpcd_manifest.csv (D-035): annotated axial slices, lung window PNGs (datasets/Lung-PET-CT-Dx/png/lung).
         Classes: A = adenocarcinoma (248 patients, 19,910 slices) vs G = squamous cell carcinoma (61 patients, 7,216
         slices). E (large cell, 5 patients) is too small and is left out; B (small cell) is not in the manifest.
         Positive class = squamous. No image is copied: the split is a CSV.
Split    runs/lpcd/folds_v1.csv: 5 folds of patients, stratified by class, seed 0 (refuses to overwrite). Fold k =
         test, fold (k + 1) mod 5 = validation, the other three = training (the D-062 protocol). Every patient is
         tested exactly once; no patient is in two of train / validation / test of a fold.
Images   As the Kaggle CT pipeline (lcrp.data): greyscale, 3 x 3 mean filter, resize 256 x 256 (cached once as uint8,
         runs/lpcd/cache_lung256.npy), then random 224 crop + horizontal flip (training) or centre crop (evaluation),
         three equal channels, ImageNet normalisation.
Models   The D-028 final CT set, recipes from D-028 (Adam, cosine, weight decay 5e-4, batch 32):
           resnet50 (ImageNet, lr 1e-4)               the reference
           mobilenet_v3_small (ImageNet, lr 1e-4)
           wav:ghm-ghm_full:cnns (scratch, lr 1e-3)  wavelet input (the ghm56_cnns finalist)
           wav:resize-56:cnns (scratch, lr 1e-3)     its matched control: same backbone, plain 4x downsampling
Training 25 epochs of 4,000 slices each, drawn with replacement so that each class gives half the slices and each patient
         within a class is equally likely (patients have 1 to several hundred slices). Plain cross-entropy (the
         sampling balances the classes). Epoch selection: validation patient-level AUC. One seed per fold.
Scores   Slice score = softmax p(squamous); patient score = mean slice score of the patient.
Primary  Patient-level AUC, fold-averaged (mean of the five held-out-fold AUCs, D-067 style), with 95% CIs from 2,000
         patient bootstrap resamples within folds (stratified by class); the pooled out-of-fold AUC is secondary.
  Q1  Learnable: ResNet-50 fold-averaged AUC. "Above chance" if the CI lower bound > 0.5.
  Q2  Wavelet input: wavelet minus resize control (same backbone). "Helps" if the lower bound > 0, "hurts" if the upper
      bound < 0, otherwise "no clear effect".
  Q3  Efficiency: wavelet minus ResNet-50. "Matches" if the lower bound > -3 points, otherwise "does not match".
  Q4  External test, Kaggle Chest CT (datasets/Kaggle-orig-clean, every adenocarcinoma and squamous image of all three
      Kaggle splits, 334 / 256; never used by these models): AUC of the 5-fold ensemble (mean of the fold models'
      scores), image bootstrap stratified by class. "Transfers" if the lower bound > 0.5. Before scoring, Kaggle images
      that near-match a Lung-PET-CT-Dx slice (pHash Hamming <= 10 and 64 x 64 thumbnail r >= 0.98, the D-038 rule)
      are dropped and counted. Caveat: Kaggle has no patient IDs and contains near-duplicate slices, so its CIs are too
      narrow.
Secondary  Slice-level AUC; accuracy / sensitivity / specificity at p = 0.5; parameters and multiply-accumulates.

    python scripts/lpcd_train.py folds | cache | overlap | train [--models ...] [--folds 0,1,2,3,4] | report
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch"))
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

OUT = ROOT / "runs" / "lpcd"
PNG = ROOT / "datasets" / "Lung-PET-CT-Dx" / "png" / "lung"
KAG = ROOT / "datasets" / "Kaggle-orig-clean"
MODELS = {"resnet50": (True, 1e-4), "mobilenet_v3_small": (True, 1e-4),
          "wav:ghm-ghm_full:cnns": (False, 1e-3), "wav:resize-56:cnns": (False, 1e-3)}
NF, EPOCHS, PER_EPOCH, BATCH, WD, N_BOOT = 5, 25, 4000, 32, 5e-4, 2000
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
safe = lambda m: m.replace(":", "_")


# ------------------------------------------------------------------------------------------------------------ data
def manifest():
    rows = [r for r in csv.DictReader(open(ROOT / "splits" / "lpcd_manifest.csv", newline="")) if r["label"] in ("A", "G")]
    return rows


def cmd_folds(a):
    p = OUT / "folds_v1.csv"
    if p.exists():
        sys.exit(f"{p} exists; the folds are fixed")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = manifest()
    pat = {}
    for r in rows:
        pat.setdefault(r["patient"], r["label"])
    rng = np.random.default_rng(0)
    fold = {}
    for lab in ("A", "G"):
        ps = sorted(p_ for p_, l in pat.items() if l == lab)
        rng.shuffle(ps)
        for i, p_ in enumerate(ps):
            fold[p_] = i % NF
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["patient", "label", "fold"])
        for p_ in sorted(fold):
            w.writerow([p_, pat[p_], fold[p_]])
    for k in range(NF):
        print(f"fold {k}: A {sum(1 for p_ in fold if fold[p_] == k and pat[p_] == 'A')}, "
              f"G {sum(1 for p_ in fold if fold[p_] == k and pat[p_] == 'G')}")


def _pre(path):
    from PIL import Image
    from lcrp.data import MeanFilter
    with Image.open(path) as im:
        g = MeanFilter(3)(im.convert("RGB")).resize((256, 256), Image.BILINEAR).convert("L")
    return np.asarray(g, np.uint8)


def cmd_cache(a):
    p = OUT / "cache_lung256.npy"
    if p.exists():
        print("cache exists")
        return
    rows = manifest()
    t0 = time.time()
    with Pool(8) as pool:
        X = np.stack(pool.map(_pre, [PNG / r["path"] for r in rows], chunksize=64))
    np.save(p, X)
    kp = []
    for s in ("train", "valid", "test"):
        for c in ("adenocarcinoma", "squamous_cell"):
            kp += [(str(q.relative_to(KAG)), c) for q in sorted((KAG / s / c).iterdir())]
    with Pool(8) as pool:
        XK = np.stack(pool.map(_pre, [KAG / q for q, _ in kp], chunksize=16))
    np.save(OUT / "kaggle256.npy", XK)
    (OUT / "cache_meta.json").write_text(json.dumps({"lpcd_paths": [r["path"] for r in rows], "kaggle": kp,
                                                     "seconds": time.time() - t0}))
    print(f"cached {len(X)} Lung-PET-CT-Dx slices and {len(XK)} Kaggle images in {time.time() - t0:.0f} s")


def cmd_overlap(a):
    sys.path.insert(0, str(ROOT / "scripts"))
    import pcxr_twosite as t2
    p = OUT / "kaggle_overlap.json"
    if p.exists():
        print(p.read_text()[:300])
        return
    X = np.load(OUT / "cache_lung256.npy", mmap_mode="r")
    XK = np.load(OUT / "kaggle256.npy")
    h, th = t2.phash_thumbs(X)
    hk, thk = t2.phash_thumbs(XK)
    pairs, rs = t2.near_pairs(hk, thk, h, th)
    hit = sorted({int(i) for i, _, _ in pairs})
    p.write_text(json.dumps({"rule": "pHash Hamming <= 10 and thumbnail r >= 0.98 (D-038)", "candidates": len(rs),
                             "confirmed_pairs": len(pairs), "kaggle_images_dropped": hit}))
    print(f"Kaggle vs Lung-PET-CT-Dx: {len(rs)} pHash candidates, {len(pairs)} confirmed pairs, {len(hit)} Kaggle images dropped")


def load():
    rows = manifest()
    meta = json.loads((OUT / "cache_meta.json").read_text())
    assert meta["lpcd_paths"] == [r["path"] for r in rows]
    fold = {r["patient"]: int(r["fold"]) for r in csv.DictReader(open(OUT / "folds_v1.csv", newline=""))}
    X = np.load(OUT / "cache_lung256.npy")
    y = np.array([r["label"] == "G" for r in rows])
    pat = np.array([r["patient"] for r in rows])
    fo = np.array([fold[p_] for p_ in pat])
    return X, y, pat, fo


def to_input(xb, train, g=None):
    """xb: (B,256,256) uint8 on the GPU -> (B,3,224,224) normalised; random crop + flip when training."""
    B = xb.shape[0]
    x = xb.float().div_(255).unsqueeze(1)
    if train:
        ox = torch.randint(0, 33, (B,), device=x.device, generator=g)
        oy = torch.randint(0, 33, (B,), device=x.device, generator=g)
        ar = torch.arange(224, device=x.device)
        rows_ = (oy[:, None] + ar)[:, :, None].expand(B, 224, 224)
        cols = (ox[:, None] + ar)[:, None, :].expand(B, 224, 224)
        x = x[torch.arange(B, device=x.device)[:, None, None], 0, rows_, cols].unsqueeze(1)
        flip = torch.rand(B, device=x.device, generator=g) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    else:
        x = x[:, :, 16:240, 16:240]
    x = x.expand(B, 3, 224, 224)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def predict(net, XG, ix, bs=128):
    net.eval()
    out = []
    for i in range(0, len(ix), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(net(to_input(XG[torch.from_numpy(ix[i:i + bs]).cuda()], False)).float().softmax(1)[:, 1])
    return torch.cat(out).cpu().numpy()


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def patient_scores(s, y, pat):
    up, inv = np.unique(pat, return_inverse=True)
    ps = np.bincount(inv, s) / np.bincount(inv)
    py = np.bincount(inv, y.astype(float)) > 0
    return up, ps, py


# ------------------------------------------------------------------------------------------------------------ train
def train_one(model, k, XG, y, pat, fo):
    from lcrp.models import build_model
    d = OUT / "runs" / safe(model)
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"fold{k}.json").exists():
        print("skip", model, k, flush=True)
        return
    pre, lr = MODELS[model]
    seed = k
    torch.manual_seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    rng = np.random.default_rng(seed)
    te, va = np.nonzero(fo == k)[0], np.nonzero(fo == (k + 1) % NF)[0]
    tr = np.nonzero((fo != k) & (fo != (k + 1) % NF))[0]
    # sampling weights: each class half, each patient equally likely within its class
    up, inv, cnt = np.unique(pat[tr], return_inverse=True, return_counts=True)
    npat = {c: len(set(pat[tr][y[tr] == c])) for c in (False, True)}
    wts = 1.0 / cnt[inv] / np.array([npat[c] for c in y[tr]])
    wts /= wts.sum()
    net = build_model(model, 2, pre).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=WD)
    spe = PER_EPOCH // BATCH
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * spe)
    scaler = torch.amp.GradScaler("cuda")
    Y = torch.from_numpy(y.astype(np.int64)).cuda()
    hist, best, t0 = [], (-1.0, -1), time.time()
    for ep in range(EPOCHS):
        net.train()
        ix = rng.choice(tr, spe * BATCH, p=wts)
        tl = 0.0
        for b in range(spe):
            bi = torch.from_numpy(ix[b * BATCH:(b + 1) * BATCH]).cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(net(to_input(XG[bi], True, g)).float(), Y[bi])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        sv = predict(net, XG, va)
        _, ps, py = patient_scores(sv, y[va], pat[va])
        va_auc = auc(py, ps)
        hist.append({"epoch": ep + 1, "train_loss": tl / spe, "val_patient_auc": va_auc, "val_slice_auc": auc(y[va], sv),
                     "time_s": time.time() - t0})
        if va_auc >= best[0]:
            best = (va_auc, ep + 1)
            torch.save({kk: x.half() if x.is_floating_point() else x for kk, x in net.state_dict().items()}, d / f"fold{k}.pt")
        print(f"{model} fold{k} ep{ep + 1} loss {tl / spe:.3f} val patient AUC {va_auc:.4f} ({time.time() - t0:.0f} s)", flush=True)
    sd = torch.load(d / f"fold{k}.pt", map_location="cuda")
    net.load_state_dict({kk: x.float() if x.is_floating_point() else x for kk, x in sd.items()})
    st = predict(net, XG, te)
    XK = torch.from_numpy(np.load(OUT / "kaggle256.npy")).cuda()
    sk = predict(net, XK, np.arange(len(XK)))
    (d / f"fold{k}.json").write_text(json.dumps({
        "model": model, "fold": k, "selected_epoch": best[1], "history": hist, "train_time_s": time.time() - t0,
        "test_idx": te.tolist(), "test_scores": st.tolist(), "kaggle_scores": sk.tolist()}))
    del net, opt, XK
    torch.cuda.empty_cache()


def cmd_train(a):
    X, y, pat, fo = load()
    XG = torch.from_numpy(X).cuda()
    del X
    torch.backends.cudnn.benchmark = True
    for m in a.models.split(","):
        for k in map(int, a.folds.split(",")):
            train_one(m, k, XG, y, pat, fo)
    print("LPCD TRAIN DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def cost(model):
    from lcrp.models import build_model
    from torch.utils.flop_counter import FlopCounterMode
    net = build_model(model, 2, False).eval()
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        net(torch.rand(1, 3, 224, 224))
    return sum(p.numel() for p in net.parameters()), fc.get_total_flops() / 2


def cmd_report(a):
    rows = manifest()
    y = np.array([r["label"] == "G" for r in rows])
    pat = np.array([r["patient"] for r in rows])
    fold = {r["patient"]: int(r["fold"]) for r in csv.DictReader(open(OUT / "folds_v1.csv", newline=""))}
    meta = json.loads((OUT / "cache_meta.json").read_text())
    yk_all = np.array([c == "squamous_cell" for _, c in meta["kaggle"]])
    drop = set(json.loads((OUT / "kaggle_overlap.json").read_text())["kaggle_images_dropped"])
    keepk = np.array([i not in drop for i in range(len(yk_all))])
    yk = yk_all[keepk]
    up = np.unique(pat)
    pf = np.array([fold[p_] for p_ in up])
    S, SL, K, R = {}, {}, {}, {"models": {}, "paired": {}}
    for m in MODELS:
        try:
            rs = [json.loads((OUT / "runs" / safe(m) / f"fold{k}.json").read_text()) for k in range(NF)]
        except FileNotFoundError:
            continue
        s = np.full(len(y), np.nan)
        for r in rs:
            s[r["test_idx"]] = r["test_scores"]
        assert not np.isnan(s).any()
        u, ps, py = patient_scores(s, y, pat)
        assert (u == up).all()
        S[m], SL[m] = ps, s
        K[m] = np.mean([r["kaggle_scores"] for r in rs], 0)[keepk]
        R["models"][m] = {"selected_epochs": [r["selected_epoch"] for r in rs], "train_min": sum(r["train_time_s"] for r in rs) / 60}
    py = np.array([y[pat == p_].any() for p_ in up])

    def fold_avg(ps, ix):
        return np.mean([auc(py[ix][pf[ix] == k], ps[ix][pf[ix] == k]) for k in range(NF)])

    def pboot(fn):
        rng, out = np.random.default_rng(0), []
        strata = [np.nonzero((pf == k) & (py == c))[0] for k in range(NF) for c in (False, True)]
        for _ in range(N_BOOT):
            out.append(fn(np.concatenate([s_[rng.integers(0, len(s_), len(s_))] for s_ in strata])))
        p0 = fn(np.arange(len(up)))
        lo, hi = np.percentile(np.array(out), (2.5, 97.5), axis=0)
        return [[float(x), float(l), float(h)] for x, l, h in zip(np.atleast_1d(p0), np.atleast_1d(lo), np.atleast_1d(hi))]

    def kboot(fn):
        rng, out = np.random.default_rng(0), []
        strata = [np.nonzero(yk)[0], np.nonzero(~yk)[0]]
        for _ in range(N_BOOT):
            out.append(fn(np.concatenate([s_[rng.integers(0, len(s_), len(s_))] for s_ in strata])))
        p0 = fn(np.arange(len(yk)))
        lo, hi = np.percentile(np.array(out), (2.5, 97.5), axis=0)
        return [[float(x), float(l), float(h)] for x, l, h in zip(np.atleast_1d(p0), np.atleast_1d(lo), np.atleast_1d(hi))]

    for m in S:
        ps, s = S[m], SL[m]
        pred = ps >= 0.5
        R["models"][m].update({
            "patient_auc_foldavg": pboot(lambda i: [fold_avg(ps, i)])[0],
            "patient_auc_pooled": pboot(lambda i: [auc(py[i], ps[i])])[0],
            "slice_auc_pooled": auc(y, s),
            "patient_sens_spec_at_0.5": [float(pred[py].mean()), float((~pred[~py]).mean())],
            "kaggle_auc": kboot(lambda i: [auc(yk[i], K[m][i])])[0],
            "params_macs": cost(m)})
        print(m, flush=True)
    pairs = [("wav:ghm-ghm_full:cnns", "wav:resize-56:cnns"), ("wav:ghm-ghm_full:cnns", "resnet50"),
             ("mobilenet_v3_small", "resnet50"), ("wav:resize-56:cnns", "resnet50")]
    for a_, b_ in pairs:
        if a_ in S and b_ in S:
            R["paired"][f"{a_} minus {b_}"] = {
                "patient_auc_foldavg": pboot(lambda i: [fold_avg(S[a_], i) - fold_avg(S[b_], i)])[0],
                "kaggle_auc": kboot(lambda i: [auc(yk[i], K[a_][i]) - auc(yk[i], K[b_][i])])[0]}
    q, P, M = {}, R["paired"], R["models"]
    if "resnet50" in M:
        q["Q1"] = "above chance" if M["resnet50"]["patient_auc_foldavg"][1] > 0.5 else "not above chance"
        q["Q4"] = "transfers" if M["resnet50"]["kaggle_auc"][1] > 0.5 else "does not transfer"
    x = P.get("wav:ghm-ghm_full:cnns minus wav:resize-56:cnns")
    if x:
        x = x["patient_auc_foldavg"]
        q["Q2"] = "helps" if x[1] > 0 else "hurts" if x[2] < 0 else "no clear effect"
    x = P.get("wav:ghm-ghm_full:cnns minus resnet50")
    if x:
        q["Q3"] = "matches" if x["patient_auc_foldavg"][1] > -0.03 else "does not match"
    R["primary"] = q
    R["counts"] = {"patients_A": int((~py).sum()), "patients_G": int(py.sum()), "slices_A": int((~y).sum()),
                   "slices_G": int(y.sum()), "kaggle_A": int((~yk).sum()), "kaggle_G": int(yk.sum()), "kaggle_dropped": len(drop)}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"lpcd_train_{stamp}.json").write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    dd = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    C = R["counts"]
    L = ["# CT: Lung-PET-CT-Dx training with a patient-level split, adenocarcinoma vs squamous (D-077)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/lpcd_train.py report`. Rules: the script's docstring, "
         f"fixed before training. {C['patients_A']} adenocarcinoma / {C['patients_G']} squamous patients ({C['slices_A']} / "
         f"{C['slices_G']} lung-window slices); 5 patient folds (test k, validation k+1, training the rest). Patient score = mean "
         "slice p(squamous). 95% CIs: 2,000 patient bootstrap resamples within folds, stratified by class. External: Kaggle "
         f"Chest CT adenocarcinoma / squamous images {C['kaggle_A']} / {C['kaggle_G']} after dropping {C['kaggle_dropped']} that "
         "near-match a Lung-PET-CT-Dx slice; image bootstrap (Kaggle has no patient IDs and near-duplicate slices, so these "
         "CIs are too narrow).", "", "## Primary", "", "| Question | Result | Verdict |", "| --- | --- | --- |"]
    if "Q1" in q:
        L.append(f"| Q1 ResNet-50 patient AUC, fold-averaged | {c(M['resnet50']['patient_auc_foldavg'])} | **{q['Q1']}** |")
    if "Q2" in q:
        L.append(f"| Q2 wavelet minus resize control | {dd(P['wav:ghm-ghm_full:cnns minus wav:resize-56:cnns']['patient_auc_foldavg'])} | **{q['Q2']}** |")
    if "Q3" in q:
        L.append(f"| Q3 wavelet minus ResNet-50 | {dd(P['wav:ghm-ghm_full:cnns minus resnet50']['patient_auc_foldavg'])} | **{q['Q3']}** |")
    if "Q4" in q:
        L.append(f"| Q4 ResNet-50 5-fold ensemble on Kaggle | {c(M['resnet50']['kaggle_auc'])} | **{q['Q4']}** |")
    L += ["", "## All models", "",
          "| Model | Parameters | MACs (224) | Patient AUC, fold-averaged | Patient AUC, pooled | Slice AUC, pooled | Sens / spec at 0.5 | Kaggle AUC (ensemble) | Selected epochs |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m, r in M.items():
        pm, mac = r["params_macs"]
        L.append(f"| {m} | {pm / 1e6:.2f}M | {mac / 1e9:.3f}G | {c(r['patient_auc_foldavg'])} | {c(r['patient_auc_pooled'])} | "
                 f"{100 * r['slice_auc_pooled']:.1f} | {100 * r['patient_sens_spec_at_0.5'][0]:.1f} / {100 * r['patient_sens_spec_at_0.5'][1]:.1f} | "
                 f"{c(r['kaggle_auc'])} | {', '.join(map(str, r['selected_epochs']))} |")
    L += ["", "## Paired differences", "", "| Comparison | Patient AUC, fold-averaged | Kaggle AUC |", "| --- | --- | --- |"]
    for k_, x in P.items():
        L.append(f"| {k_} | {dd(x['patient_auc_foldavg'])} | {dd(x['kaggle_auc'])} |")
    out = ROOT / "reports" / f"lpcd_train_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["folds", "cache", "overlap", "train", "report"])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--folds", default=",".join(map(str, range(NF))))
    a = ap.parse_args()
    {"folds": cmd_folds, "cache": cmd_cache, "overlap": cmd_overlap, "train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

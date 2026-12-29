"""Pediatric pneumonia trained on three chest X-ray datasets: Kermany + VinDr-PCXR + NIH ChestX-ray14 (D-076).
Owner's go-ahead 2026-12-22 ("go ahead with both after article h"). Rules fixed here before any model was trained.

Question  Does adding NIH ChestX-ray14 to the two-hospital training (D-058/D-059) help children, and do NIH adults help
          or hurt compared with NIH children only?
Split     One CSV, no copied images: runs/cxr3/split_v1.csv (git-ignored; VinDr-PCXR and NIH rows are restricted data).
  Kermany     the clean split v2 unchanged (train 4,181 / val 572 / test 618, patient-grouped, D-038).
  VinDr-PCXR  runs/pcxr/twosite/split_v2.csv unchanged (train / val / dropped; official test primary set 170 / 907).
  NIH         pneumonia = 'Pneumonia' among the labels, normal = 'No Finding'; other images are not used. Official
              test_list.txt = test; train_val_list.txt = train. Both lists are patient-disjoint. Child = patient age
              < 18 at that image. No NIH validation set: epoch selection uses Kermany and VinDr-PCXR only (below).
  Counts (NIH): train children 63 pneumonia / 2,755 normal; train adults 813 / 47,745; test children 49 / 389
              (21 / 122 patients with pneumonia / in total); test adults 506 / 9,472.
Images    Kermany and VinDr-PCXR: the 448 x 448 caches of D-058 (VinDr-PCXR training images from the identical D-062
          cache, same order and same 13 polarity flips). NIH: the 224 x 224 cache of D-070 (same stretch and polarity
          rule), bilinearly upsampled to 448 on the GPU, so every model sees one input format.
Arms      peds  Kermany + VinDr-PCXR + NIH training images of children.
          all   Kermany + VinDr-PCXR + every NIH training image (children and adults). Each epoch uses every NIH
                pneumonia image and a fresh random 5,000 NIH normal images (seeded), so an epoch stays near the size
                of the other arms (D-059 epochs: 9.3k images; peds 12.1k; all about 14.4k).
          Reference arm: the D-059 two-site models (Kermany + VinDr-PCXR), unchanged; their saved weights are
          re-scored on the NIH test images through the same input path.
Loss      The D-058 three-class head and loss (NIH and VinDr-PCXR pneumonia scored by p_bacterial + p_viral). Each site
          contributes a third of the loss: Kermany normal 1/6, bacterial 1/12, viral 1/12; VinDr-PCXR and NIH normal
          1/6, pneumonia 1/6 (per-image weights proportional to these shares, recomputed per epoch).
Recipe    As D-059 (D-040 recipe: AdamW 3e-4 / head 1e-3, wd 1e-4, cosine with 1 warm-up epoch, 20 epochs, batch 32,
          GPU augmentation, ImageNet start, fp16). Epoch selection: highest mean of the Kermany and VinDr-PCXR
          validation pneumonia-vs-normal AUCs (the D-059 rule). Test sets are scored once, from the selected weights.
Models    ConvNeXt-Tiny 224, ResNet-50 224, ResNet-18 112, MobileNetV3-Small 224; seeds 0-2 (as D-059).
Primary   ConvNeXt-Tiny, 3-seed ensembles, pneumonia-vs-normal AUC; paired bootstrap, 2,000 resamples (Kermany and
          VinDr-PCXR: images, stratified by label, as D-059; NIH: patients, stratified by any pneumonia image).
  Q1  NIH children test: peds minus two-site. "Improves" if the CI lower bound > 0.
  Q2  VinDr-PCXR test: peds minus two-site. "Holds" if the lower bound > -1.0 point.
  Q3  Kermany test: peds minus two-site. "Holds" if the lower bound > -1.0 point.
  Q4  all minus peds, on the NIH children test and on the VinDr-PCXR test: "adults help" if the lower bound > 0,
      "adults hurt" if the upper bound < 0, otherwise "no clear effect" (one verdict per test set).
Secondary  NIH adult test AUC; the other three models; one pooled 99%-sensitivity threshold from the Kermany + VinDr-PCXR
          validation sets, sensitivity / specificity at each test site; Kermany bacterial-vs-viral AUC.
Caveats   The VinDr-PCXR test set was scored several times before (D-056 onward), so it is an internal test. NIH labels
          are text-mined from reports (noisy). The NIH children test set is small (21 patients with pneumonia), so its
          intervals are wide. RAD-DINO is not used here (pretrained on ChestX-ray14).

    python scripts/cxr_threesite.py split           # write runs/cxr3/split_v1.csv (refuses to overwrite)
    python scripts/cxr_threesite.py train [--arms peds,all] [--exps ...] [--seeds 0,1,2]
    python scripts/cxr_threesite.py score-twosite   # D-059 two-site weights on the NIH test images
    python scripts/cxr_threesite.py report          # reports/cxr_threesite_<stamp>.md (+ .json), aggregates only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_external_vindr as v  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import pcxr_twosite as t2  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = f.ROOT
OUT = ROOT / "runs" / "cxr3"
NIH = ROOT / "datasets" / "ChestX-ray14"
NIH_CACHE = ROOT / "runs" / "nih" / "cache_stretch224.npy"
VCACHE = ROOT / "runs" / "pcxr" / "vindr_probe" / "cache_train_stretch448.npy"
SPLIT = "split_v1.csv"
EXPS = t2.EXPS
ARMS, SEEDS, HEAD, N_NORMAL_ALL, N_BOOT = ("peds", "all"), (0, 1, 2), "convnext_tiny-img224", 5000, 2000
SHARE = {0: 1 / 6, 1: 1 / 12, 2: 1 / 12, 3: 1 / 6, 4: 1 / 6, 5: 1 / 6, 6: 1 / 6}  # K n/b/v; V n/p; NIH n/p


# ------------------------------------------------------------------------------------------------------------ split
def cmd_split(a):
    p = OUT / SPLIT
    if p.exists():
        sys.exit(f"{p} exists; the split is fixed")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(NIH / "Data_Entry_2017_v2020.csv", newline="")))
    te = set((NIH / "test_list.txt").read_text().split())
    trv = set((NIH / "train_val_list.txt").read_text().split())
    two = list(csv.DictReader(open(t2.OUT / t2.SPLIT, newline="")))
    cnt = {}
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "key", "label", "split", "nih_row", "patient", "age"])
        for r in two:
            w.writerow([r["site"], r["key"], r["label"], r["split"], "", "", ""])
        for i, r in enumerate(rows):
            labs = r["Finding Labels"].split("|")
            lab = "pneumonia" if "Pneumonia" in labs else "normal" if labs == ["No Finding"] else None
            if lab is None:
                continue
            n = r["Image Index"]
            s = "test" if n in te else "train" if n in trv else None
            assert s is not None, n
            age = int(r["Patient Age"])
            w.writerow(["nih", n, lab, s, i, r["Patient ID"], age])
            k = (s, "child" if age < 18 else "adult", lab)
            cnt[k] = cnt.get(k, 0) + 1
    for k in sorted(cnt):
        print(k, cnt[k])
    print("written", p)


# ------------------------------------------------------------------------------------------------------------ data
def load():
    rows = list(csv.DictReader(open(OUT / SPLIT, newline="")))
    K = [r for r in rows if r["site"] == "kermany"]
    krows, ky, ksplit, _ = f.load_split()
    assert [r["key"] for r in K] == [r["path"] for r in krows]
    XK = f.get_cache(krows)
    M = json.loads((t2.OUT / "meta_train.json").read_text())["images"]
    vt = [r for r in rows if r["site"] == "vindr_train"]
    assert [r["key"] for r in vt] == [m["image_id"] for m in M]
    pm = json.loads((VCACHE.parent / "meta.json").read_text())
    assert [m["image_id"] for m in pm] == [m["image_id"] for m in M]
    XV = np.load(VCACHE)
    tmeta, _ = v.load_meta()
    XT = np.load(v.OUT / "cache_stretch448.npy")
    tix = {m["image_id"]: i for i, m in enumerate(tmeta)}
    te = [r for r in rows if r["site"] == "vindr_test"]
    XG = np.concatenate([XK, XV, XT[[tix[r["key"]] for r in te]]])
    nr = [r for r in rows if r["site"] == "nih"]
    XN = np.load(NIH_CACHE, mmap_mode="r")[np.array([int(r["nih_row"]) for r in nr])]
    nK, nV, nT, nN = len(K), len(vt), len(te), len(nr)
    tgt = np.r_[ky, [3 if r["label"] == "pneumonia" else 0 for r in vt + te + nr]]
    site = np.r_[np.zeros(nK, int), np.ones(nV + nT, int), np.full(nN, 2)]
    split = np.r_[ksplit, [r["split"] for r in vt], ["test"] * nT, [r["split"] for r in nr]].astype(object)
    child = np.r_[np.zeros(nK + nV + nT, bool), [int(r["age"]) < 18 for r in nr]]
    pid = np.r_[[""] * (nK + nV + nT), [r["patient"] for r in nr]].astype(object)
    return XG, XN, tgt, site, split, child, pid


class Fetch:
    """Index space: [0, nG) = the 448 GPU tensor (Kermany, VinDr-PCXR); [nG, nG + nN) = NIH 224 images in CPU RAM."""

    def __init__(self, XG, XN):
        self.G = torch.from_numpy(XG).unsqueeze(1).cuda()
        self.N = torch.from_numpy(np.ascontiguousarray(XN)).unsqueeze(1)  # unpinned: pinning 5.6 GB failed (CUDA host OOM); each batch is pinned instead
        self.nG = len(XG)

    def __call__(self, ix):
        ix = np.asarray(ix)
        out = torch.empty((len(ix), 1, 448, 448), device="cuda")
        g = ix < self.nG
        if g.any():
            out[torch.from_numpy(np.nonzero(g)[0]).cuda()] = self.G[torch.from_numpy(ix[g]).cuda()].float().div_(255)
        if (~g).any():
            xn = self.N[torch.from_numpy(ix[~g] - self.nG)].pin_memory().cuda(non_blocking=True).float().div_(255)
            out[torch.from_numpy(np.nonzero(~g)[0]).cuda()] = F.interpolate(xn, size=(448, 448), mode="bilinear", align_corners=False)
        return out


@torch.no_grad()
def predict(net, fetch, ix, bs=64):
    net.eval()
    out = []
    for i in range(0, len(ix), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(net(fetch(ix[i:i + bs])).float().softmax(1))
    return torch.cat(out).cpu().numpy()


def site_auc(P, tgt, site, ix, s):
    k = site[ix] == s
    return f.auc(tgt[ix][k] != 0, 1 - P[k][:, 0])


# ------------------------------------------------------------------------------------------------------------ train
def epoch_indices(arm, rng, tgt, site, split, child):
    base = np.nonzero((split == "train") & (site < 2))[0]
    nih = np.nonzero((split == "train") & (site == 2))[0]
    if arm == "peds":
        nih = nih[child[nih]]
    else:
        pos, neg = nih[tgt[nih] != 0], nih[tgt[nih] == 0]
        nih = np.r_[pos, rng.choice(neg, N_NORMAL_ALL, replace=False)]
    return np.sort(np.r_[base, nih])


def weights(tgt, site, idx):
    cell = np.where(site[idx] == 0, tgt[idx], np.where(site[idx] == 1, 3 + (tgt[idx] != 0), 5 + (tgt[idx] != 0)))
    n = np.bincount(cell, minlength=7)
    w = np.array([SHARE[c] / n[c] for c in cell])
    return w / w.mean()


def train_one(arm, exp, seed, fetch, tgt, site, split, child):
    d = OUT / arm / exp
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"s{seed}.json").exists():
        print("skip", arm, exp, seed, flush=True)
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    rng = np.random.default_rng(seed)
    va = np.nonzero((split == "val") & (site < 2))[0]
    te = np.nonzero(split == "test")[0]
    net, head = f.build(exp)
    net.cuda()
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in hid], "lr": f.LR},
                             {"params": head, "lr": f.LR_HEAD}], weight_decay=f.WD)
    T = torch.tensor(tgt, device="cuda")
    spe = len(epoch_indices(arm, np.random.default_rng(0), tgt, site, split, child)) // f.BATCH
    total, warm = f.EPOCHS * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / (total - warm)))))
    scaler = torch.amp.GradScaler("cuda")
    hist, best, t0 = [], (-1.0, -1), time.time()
    for ep in range(f.EPOCHS):
        net.train()
        tr = epoch_indices(arm, rng, tgt, site, split, child)
        w = torch.tensor(weights(tgt, site, tr), dtype=torch.float32, device="cuda")
        order = rng.permutation(len(tr))
        tl = 0.0
        for b in range(spe):
            o = order[b * f.BATCH:(b + 1) * f.BATCH]
            ix = tr[o]
            xb = f.augment(fetch(ix), g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = t2.loss_fn(net(xb), T[torch.from_numpy(ix).cuda()], w[torch.from_numpy(o).cuda()])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        Pv = predict(net, fetch, va)
        va_auc = {int(s): site_auc(Pv, tgt, site, va, s) for s in (0, 1)}
        score = float(np.mean(list(va_auc.values())))
        hist.append({"epoch": ep + 1, "train_loss": tl / spe, "n_train": int(len(tr)), "val_auc": va_auc, "time_s": time.time() - t0})
        if score >= best[0]:
            best = (score, ep + 1)
            best_pv = Pv
            torch.save({k: x.half() if x.is_floating_point() else x for k, x in net.state_dict().items()}, d / f"s{seed}.pt")
        print(f"{arm} {exp} s{seed} ep{ep + 1} n {len(tr)} loss {tl / spe:.3f} val AUC {va_auc} ({time.time() - t0:.0f} s)", flush=True)
    sd = torch.load(d / f"s{seed}.pt", map_location="cuda")
    net.load_state_dict({k: x.float() if x.is_floating_point() else x for k, x in sd.items()})
    Pt = predict(net, fetch, te)
    (d / f"s{seed}.json").write_text(json.dumps({
        "arm": arm, "exp": exp, "seed": seed, "selected_epoch": best[1], "history": hist, "train_time_s": time.time() - t0,
        "val_idx": va.tolist(), "test_idx": te.tolist(), "val_probs": best_pv.tolist(), "test_probs": Pt.tolist()}))
    del net, opt
    torch.cuda.empty_cache()


def cmd_train(a):
    XG, XN, tgt, site, split, child, _ = load()
    fetch = Fetch(XG, XN)
    del XG, XN
    torch.backends.cudnn.benchmark = True
    for arm in a.arms.split(","):
        for exp in a.exps.split(","):
            for s in map(int, a.seeds.split(",")):
                train_one(arm, exp, s, fetch, tgt, site, split, child)
    print("TRAIN DONE", flush=True)


def cmd_score_twosite(a):
    XG, XN, tgt, site, split, child, _ = load()
    fetch = Fetch(XG, XN)
    te = np.nonzero(split == "test")[0]
    nte = te[site[te] == 2]
    for exp in EXPS:
        for s in SEEDS:
            o = OUT / "twosite_nih" / exp / f"s{s}.npy"
            if o.exists():
                continue
            o.parent.mkdir(parents=True, exist_ok=True)
            net, _ = f.build(exp)
            sd = torch.load(t2.OUT / "twosite" / exp / f"s{s}.pt", map_location="cpu")
            net.load_state_dict({k: x.float() if x.is_floating_point() else x for k, x in sd.items()})
            net.cuda()
            np.save(o, predict(net, fetch, nte))
            print("scored", exp, s, flush=True)
            del net
            torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------------------ report
def cmd_report(a):
    _, _, tgt, site, split, child, pid = load_light()
    te = np.nonzero(split == "test")[0]
    va = np.nonzero((split == "val") & (site < 2))[0]
    ts, y = site[te], tgt[te] != 0
    groups = {"kermany": ts == 0, "vindr": ts == 1, "nih_child": (ts == 2) & child[te], "nih_adult": (ts == 2) & ~child[te]}
    rows, ky, ksplit, _ = f.load_split()

    def ens(arm, exp):
        if arm == "twosite":
            rs = [json.loads((t2.OUT / "twosite" / exp / f"s{s}.json").read_text()) for s in SEEDS]
            # D-059 index space = Kermany, VinDr train, VinDr test: identical to the first part of this one (NIH comes last)
            assert all(r["test_idx"] == te[ts < 2].tolist() and r["val_idx"] == va.tolist() for r in rs)
            Pkv = np.mean([r["test_probs"] for r in rs], 0)
            Pn = np.mean([np.load(OUT / "twosite_nih" / exp / f"s{s}.npy") for s in SEEDS], 0)
            Pv = np.mean([r["val_probs"] for r in rs], 0)
            return np.concatenate([Pkv, Pn]), Pv, [r["selected_epoch"] for r in rs]
        rs = [json.loads((OUT / arm / exp / f"s{s}.json").read_text()) for s in SEEDS]
        assert all(r["test_idx"] == te.tolist() for r in rs)
        return np.mean([r["test_probs"] for r in rs], 0), np.mean([r["val_probs"] for r in rs], 0), [r["selected_epoch"] for r in rs]

    def boot(fn, k, n=N_BOOT):
        """k: boolean mask over te. NIH: patient bootstrap stratified by any pneumonia; else images stratified by label."""
        ix = np.nonzero(k)[0]
        rng, out = np.random.default_rng(0), []
        if (ts[ix] == 2).all():
            p = pid[te][ix]
            up, inv = np.unique(p, return_inverse=True)
            mem = [ix[inv == i] for i in range(len(up))]
            anyp = np.array([y[m].any() for m in mem])
            strata = [np.nonzero(anyp)[0], np.nonzero(~anyp)[0]]
            draw = lambda: np.concatenate([mem[j] for s_ in strata for j in s_[rng.integers(0, len(s_), len(s_))]])
        else:
            strata = [ix[y[ix]], ix[~y[ix]]]
            draw = lambda: np.concatenate([s_[rng.integers(0, len(s_), len(s_))] for s_ in strata])
        for _ in range(n):
            out.append(fn(draw()))
        p0 = fn(ix)
        lo, hi = np.percentile(np.array(out), (2.5, 97.5), axis=0)
        return [[float(x), float(l), float(h)] for x, l, h in zip(np.atleast_1d(p0), np.atleast_1d(lo), np.atleast_1d(hi))]

    R, S = {"models": {}, "paired": {}, "counts": {}}, {}
    for gname, k in groups.items():
        R["counts"][gname] = [int(y[k].sum()), int((~y[k]).sum()), int(len(set(pid[te][k]))) if gname.startswith("nih") else None]
    for exp in EXPS:
        for arm in ("twosite",) + ARMS:
            try:
                Pt, Pv, ep = ens(arm, exp)
            except FileNotFoundError:
                continue
            sc = 1 - Pt[:, 0]
            thr = op.thr_for_sens(1 - Pv[:, 0], tgt[va] != 0, 0.99)
            res = {"selected_epochs": ep, "t_pool": float(thr)}
            for gname, k in groups.items():
                res[gname] = boot(lambda i: [f.auc(y[i], sc[i]), (sc[i][y[i]] >= thr).mean(), (sc[i][~y[i]] < thr).mean()], k)
            kk = groups["kermany"]
            pk = Pt[kk]
            yk = ky[ksplit == "test"]
            bv = yk != 0
            res["bact_vs_viral_auc"] = f.auc(yk[bv] == 1, pk[bv][:, 1] / np.clip(pk[bv][:, 1] + pk[bv][:, 2], 1e-12, None))
            R["models"][f"{arm}/{exp}"] = res
            S[(arm, exp)] = sc
        for a_, b_ in (("peds", "twosite"), ("all", "twosite"), ("all", "peds")):
            if (a_, exp) in S and (b_, exp) in S:
                sa, sb = S[(a_, exp)], S[(b_, exp)]
                for gname, k in groups.items():
                    R["paired"][f"{a_}-{b_}/{exp}/{gname}"] = boot(lambda i: [f.auc(y[i], sa[i]) - f.auc(y[i], sb[i])], k)[0]
        print(exp, flush=True)
    P = R["paired"]
    q = {}
    H = HEAD
    if f"peds-twosite/{H}/nih_child" in P:
        q["Q1"] = "improves" if P[f"peds-twosite/{H}/nih_child"][1] > 0 else "does not improve"
        q["Q2"] = "holds" if P[f"peds-twosite/{H}/vindr"][1] > -0.01 else "does not hold"
        q["Q3"] = "holds" if P[f"peds-twosite/{H}/kermany"][1] > -0.01 else "does not hold"
    for gname in ("nih_child", "vindr"):
        x = P.get(f"all-peds/{H}/{gname}")
        if x:
            q[f"Q4 {gname}"] = "adults help" if x[1] > 0 else "adults hurt" if x[2] < 0 else "no clear effect"
    R["primary"] = q
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"cxr_threesite_{stamp}.json").write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    dd = lambda x: "-" if x is None else f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    C = R["counts"]
    L = ["# Pediatric pneumonia: training on Kermany + VinDr-PCXR + NIH ChestX-ray14 (D-076)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr_threesite.py report`. Rules: the script's docstring, "
         "fixed before training. Arms: twosite = D-059 (Kermany + VinDr-PCXR); peds = + NIH children; all = + every NIH image "
         "(children and adults). 3-seed ensembles. 95% bootstrap CIs (Kermany, VinDr-PCXR: images, stratified by label; NIH: "
         "patients, stratified by any pneumonia image). The VinDr-PCXR test set was used before (internal test); NIH labels are "
         "text-mined.", "",
         f"Test sets (pneumonia / normal images; NIH patients): Kermany {C['kermany'][0]} / {C['kermany'][1]}; VinDr-PCXR "
         f"{C['vindr'][0]} / {C['vindr'][1]}; NIH children {C['nih_child'][0]} / {C['nih_child'][1]} ({C['nih_child'][2]} patients); "
         f"NIH adults {C['nih_adult'][0]} / {C['nih_adult'][1]} ({C['nih_adult'][2]} patients).", "",
         "## Primary (ConvNeXt-Tiny)", "", "| Question | Result | Verdict |", "| --- | --- | --- |"]
    lab = {"Q1": ("NIH children test AUC, peds minus two-site", f"peds-twosite/{H}/nih_child"),
           "Q2": ("VinDr-PCXR test AUC, peds minus two-site", f"peds-twosite/{H}/vindr"),
           "Q3": ("Kermany test AUC, peds minus two-site", f"peds-twosite/{H}/kermany"),
           "Q4 nih_child": ("NIH children test AUC, all minus peds", f"all-peds/{H}/nih_child"),
           "Q4 vindr": ("VinDr-PCXR test AUC, all minus peds", f"all-peds/{H}/vindr")}
    for k_, verdict in q.items():
        L.append(f"| {k_.split()[0]} {lab[k_][0]} | {dd(P.get(lab[k_][1]))} | **{verdict}** |")
    L += ["", "## All models: test AUC", "",
          "| Arm | Model | Kermany | VinDr-PCXR | NIH children | NIH adults | Kermany bacterial-vs-viral | Selected epochs |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, r in R["models"].items():
        arm, exp = key.split("/")
        L.append(f"| {arm} | {exp} | {c(r['kermany'][0])} | {c(r['vindr'][0])} | {c(r['nih_child'][0])} | {c(r['nih_adult'][0])} | "
                 f"{100 * r['bact_vs_viral_auc']:.1f} | {', '.join(map(str, r['selected_epochs']))} |")
    L += ["", "## One pooled threshold (99% sensitivity on Kermany + VinDr-PCXR validation): sensitivity / specificity", "",
          "| Arm | Model | Kermany | VinDr-PCXR | NIH children | NIH adults |", "| --- | --- | --- | --- | --- | --- |"]
    for key, r in R["models"].items():
        arm, exp = key.split("/")
        ss = lambda gname: f"{100 * r[gname][1][0]:.1f} / {100 * r[gname][2][0]:.1f}"
        L.append(f"| {arm} | {exp} | {ss('kermany')} | {ss('vindr')} | {ss('nih_child')} | {ss('nih_adult')} |")
    L += ["", "## Paired differences in AUC", "", "| Comparison | Model | Kermany | VinDr-PCXR | NIH children | NIH adults |",
          "| --- | --- | --- | --- | --- | --- |"]
    for exp in EXPS:
        for a_, b_ in (("peds", "twosite"), ("all", "twosite"), ("all", "peds")):
            if f"{a_}-{b_}/{exp}/vindr" in P:
                L.append(f"| {a_} minus {b_} | {exp} | " + " | ".join(dd(P[f'{a_}-{b_}/{exp}/{gn}']) for gn in groups) + " |")
    out = ROOT / "reports" / f"cxr_threesite_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)


def load_light():
    """Labels and split only (no images)."""
    rows = list(csv.DictReader(open(OUT / SPLIT, newline="")))
    krows, ky, ksplit, _ = f.load_split()
    K = [r for r in rows if r["site"] == "kermany"]
    vt = [r for r in rows if r["site"] == "vindr_train"]
    te = [r for r in rows if r["site"] == "vindr_test"]
    nr = [r for r in rows if r["site"] == "nih"]
    nK, nV, nT, nN = len(K), len(vt), len(te), len(nr)
    tgt = np.r_[ky, [3 if r["label"] == "pneumonia" else 0 for r in vt + te + nr]]
    site = np.r_[np.zeros(nK, int), np.ones(nV + nT, int), np.full(nN, 2)]
    split = np.r_[ksplit, [r["split"] for r in vt], ["test"] * nT, [r["split"] for r in nr]].astype(object)
    child = np.r_[np.zeros(nK + nV + nT, bool), [int(r["age"]) < 18 for r in nr]]
    pid = np.r_[[""] * (nK + nV + nT), [r["patient"] for r in nr]].astype(object)
    return None, None, tgt, site, split, child, pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "train", "score-twosite", "report"])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--exps", default=",".join(EXPS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    a = ap.parse_args()
    {"split": cmd_split, "train": cmd_train, "score-twosite": cmd_score_twosite, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

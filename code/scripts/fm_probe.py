"""Frozen foundation-model features (EmbeddingGemma for Biomedicine, RAD-DINO) + linear probes on Kermany, the VinDr-PCXR
test set and Lung-PET-CT-Dx (D-084). Owner's go-ahead 2026-12-22: "go ahead with the Kermany, VinDr test and CT runs".
Rules fixed here before any feature was extracted or any probe scored. NIH ChestX-ray14 is not used: EmbeddingGemma was
trained on it (D-083), as was RAD-DINO.

Features (frozen, one forward pass; nothing fine-tuned)
  gemma    google/embeddinggemma-biomed, 768-d L2-normalised image embedding, bfloat16, default 280 image tokens; images
           go in as PIL RGB of the cached uint8 grey image (as D-068). Extracted by scripts/fm_gemma_feats.py in the
           AI-ML-gemma environment.
  raddino  microsoft/rad-dino, [CLS, mean patch] 1,536-d, 518 px (as D-063), by `python scripts/fm_probe.py raddino`.
  Inputs (written by `prep`, all uint8 grey): Kermany clean split v2, all 5,371 images (the D-040 448 px cache);
  VinDr-PCXR official test primary set, 1,077 images (the D-056 448 px cache, owner's polarity fix, split_v2 order);
  Lung-PET-CT-Dx 27,126 lung-window slices and the 590 Kaggle adenocarcinoma / squamous images (the D-077 256 px caches,
  3 x 3 mean filter, no crop). VinDr-PCXR training features already exist (D-063 RAD-DINO, D-072 EmbeddingGemma).
Probe     StandardScaler + logistic regression (max_iter 5000); C from (0.001, 0.01, 0.1, 1) as below.

A  VinDr-PCXR test (internal: scored before).  Probe C = 0.001 (the value chosen in all five D-063 / D-072 folds), fitted
   on all 6,058 VinDr-PCXR training images; test AUC, 95% CI from 2,000 image bootstrap resamples stratified by label.
   Threshold: 99% sensitivity on that extractor's pooled out-of-fold training scores (D-062 folds); sensitivity /
   specificity there. Q1: EmbeddingGemma minus RAD-DINO probe test AUC (paired bootstrap): better / worse / no clear
   difference by whether the CI excludes 0. Also each probe minus the D-059 two-site ConvNeXt-Tiny ensemble.
B  Kermany (pneumonia vs normal, task A; clean split v2). C chosen by validation AUC; probe fitted on the training split
   (4,181); test (618) AUC with 95% CIs from 2,000 patient-group bootstrap resamples stratified by whether the group
   has pneumonia. Q2: EmbeddingGemma minus RAD-DINO; each probe minus the D-040 Kermany fine-tuned ConvNeXt-Tiny 3-seed
   ensemble (p_bacterial + p_viral). Secondary: bacterial vs viral (task B, pneumonia images only), same procedure.
C  Cross-hospital, no retraining (secondary). The A probe (VinDr-PCXR-trained) scored on the Kermany test; the B probe
   (Kermany-trained) scored on the VinDr-PCXR test. AUCs with the bootstraps of A and B.
D  Lung-PET-CT-Dx, adenocarcinoma vs squamous (D-077 folds, labels, patients). For held-out fold k: validation fold
   (k + 1) mod 5, training the other three. Each slice weighted 1 / (slices of its patient), then rescaled so the two
   classes carry equal total weight (the D-077 patient- and class-balanced sampling, as weights). C chosen by validation
   patient AUC (patient score = mean slice decision value); probe fitted on the training folds only; test-fold patient
   scores. Primary: fold-averaged patient AUC with the D-077 patient bootstrap (2,000, within folds, by class).
   Q3: probe above chance (lower bound > 0.5); Q4: each probe minus ResNet-50 (D-080) and minus the wavelet model;
   better / worse / no clear difference. Kaggle (secondary): mean over the five fold probes of sigmoid(decision) on the
   590 Kaggle images, image bootstrap by class (too narrow: no patient IDs).
Caveats  EmbeddingGemma's card names only some of its training sources (D-083); Kermany, VinDr-PCXR and Lung-PET-CT-Dx
   are not named, which is not proof they were not used. The VinDr-PCXR test set is an internal test. Probes on frozen
   features measure content, not the best achievable fine-tuned performance.

    python scripts/fm_probe.py prep
    python scripts/fm_probe.py raddino
    conda activate AI-ML-gemma && python scripts/fm_gemma_feats.py
    python scripts/fm_probe.py report
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lpcd_train as lc  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import pcxr_vindr_ft as ft  # noqa: E402
import pcxr_vindr_next as vn  # noqa: E402
import pcxr_vindr_probe as pr  # noqa: E402

ROOT = f.ROOT
OUT = ROOT / "runs" / "fmprobe"
FE = OUT / "feats"
CS = (0.001, 0.01, 0.1, 1.0)
NB = 2000
INPUTS = {"kermany": str(f.CACHE), "vindr_test": str(OUT / "in_vindr_test448.npy"),
          "lpcd": str(lc.OUT / "cache_lung256.npy"), "kaggle": str(lc.OUT / "kaggle256.npy")}
EXT = ("gemma", "raddino")
NAME = {"gemma": "EmbeddingGemma for Biomedicine", "raddino": "RAD-DINO"}


def lr(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def fit(Z, y, C, w=None):
    return lr(C).fit(Z, y, logisticregression__sample_weight=w)


def feats(ext, name):
    if name == "vindr_train":
        return np.load(pr.OUT / "feats" / ("embeddinggemma-biomed.npy" if ext == "gemma" else "raddino.npy"))
    if name == "vindr_test" and ext == "raddino":
        return np.load(vn.OUT / "raddino_test_feats.npy")
    return np.load(FE / f"{ext}_{name}.npy")


# ------------------------------------------------------------------------------------------------------------ prep / raddino
def cmd_prep(a):
    OUT.mkdir(parents=True, exist_ok=True)
    p = Path(INPUTS["vindr_test"])
    if not p.exists():
        XT, yt = vn.test_set()
        assert len(XT) == 1077 and yt.sum() == 170
        np.save(p, XT)
    (OUT / "inputs.json").write_text(json.dumps(INPUTS, indent=1))
    for k, v in INPUTS.items():
        print(k, np.load(v, mmap_mode="r").shape)


def cmd_raddino(a):
    FE.mkdir(parents=True, exist_ok=True)
    for name in ("kermany", "lpcd", "kaggle"):
        p = FE / f"raddino_{name}.npy"
        if p.exists():
            print("exists", p)
            continue
        X = np.load(INPUTS[name], mmap_mode="r")
        t0 = time.time()
        Z, _ = pr.extract("raddino", X)
        assert len(Z) == len(X) and np.isfinite(Z).all()
        np.save(p, Z)
        print(f"raddino {name} {Z.shape} in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------------------ bootstraps
def ci(vals, x0):
    lo, hi = np.percentile(vals, (2.5, 97.5))
    return [float(x0), float(lo), float(hi)]


def boot_img(y, rng):
    P, N = np.nonzero(y)[0], np.nonzero(~y)[0]
    return [np.concatenate([rng.choice(P, len(P)), rng.choice(N, len(N))]) for _ in range(NB)]


def boot_group(y, g, rng):
    ug = np.unique(g)
    members = {u: np.nonzero(g == u)[0] for u in ug}
    gp = np.array([y[members[u]].any() for u in ug])
    out = []
    for _ in range(NB):
        pick = np.concatenate([rng.choice(ug[gp], gp.sum()), rng.choice(ug[~gp], (~gp).sum())])
        out.append(np.concatenate([members[u] for u in pick]))
    return out


def verdict(x):
    return "better" if x[1] > 0 else "worse" if x[2] < 0 else "no clear difference"


# ------------------------------------------------------------------------------------------------------------ report
def part_a(R, L):
    pos, fold, groups = ft.load()
    _, yt = vn.test_set()
    B = boot_img(yt, np.random.default_rng(0))
    S = {}
    for e in EXT:
        Z, ZT = feats(e, "vindr_train"), feats(e, "vindr_test")
        oof, chosen = pr.probe(Z, pos, fold, groups)
        thr = op.thr_for_sens(oof, pos, 0.99)
        m = fit(Z, pos, 0.001)
        s = m.decision_function(ZT)
        S[e] = s
        a = vn.at_thr(s, yt, thr)
        R["A"][e] = {"oof_auc": f.auc(pos, oof), "chosen_C_cv": chosen, "auc": ci([f.auc(yt[b], s[b]) for b in B], f.auc(yt, s)),
                     "at_thr": a, "sens": ci([vn.at_thr(s[b], yt[b], thr)["sens"] for b in B], a["sens"]),
                     "spec": ci([vn.at_thr(s[b], yt[b], thr)["spec"] for b in B], a["spec"])}
        R["models"][f"vindr_probe_{e}"] = m
    ts = vn.d059_vindr_test("twosite")
    R["A"]["twosite_convnext_auc"] = f.auc(yt, ts)
    d = lambda s1, s2: ci([f.auc(yt[b], s1[b]) - f.auc(yt[b], s2[b]) for b in B], f.auc(yt, s1) - f.auc(yt, s2))
    R["A"]["gemma_minus_raddino"] = d(S["gemma"], S["raddino"])
    for e in EXT:
        R["A"][f"{e}_minus_twosite"] = d(S[e], ts)
    R["_vindr"] = (yt, B, S)


def part_b(R):
    rows, y3, split, grp = f.load_split()
    te = split == "test"
    ft_ens = np.zeros((te.sum(), 3))
    for s in (0, 1, 2):
        j = json.loads((f.RUNS / "convnext_tiny-img224" / f"s{s}.json").read_text())
        assert j["test_idx"] == np.nonzero(te)[0].tolist()
        ft_ens += np.array(j["test_probs"]) / 3
    for task in ("A", "B"):
        if task == "A":
            yy, keep = y3 != 0, np.ones(len(y3), bool)
        else:
            yy, keep = y3 == 1, y3 != 0
        tr, va, tt = (split == "train") & keep, (split == "val") & keep, te & keep
        B = boot_group(yy[tt], grp[tt], np.random.default_rng(1 if task == "A" else 2))
        S = {}
        for e in EXT:
            Z = feats(e, "kermany")
            vauc = {C: f.auc(yy[va], fit(Z[tr], yy[tr], C).decision_function(Z[va])) for C in CS}
            C = max(vauc, key=vauc.get)
            m = fit(Z[tr], yy[tr], C)
            s = m.decision_function(Z[tt])
            S[e] = s
            R["B"][f"{task}/{e}"] = {"C": C, "val_auc": vauc[C], "auc": ci([f.auc(yy[tt][b], s[b]) for b in B], f.auc(yy[tt], s))}
            if task == "A":
                R["models"][f"kermany_probe_{e}"] = m
        if task == "A":
            ref = ft_ens[:, 1] + ft_ens[:, 2]
        else:
            ref = ft_ens[keep[te]][:, 1] / (ft_ens[keep[te]][:, 1] + ft_ens[keep[te]][:, 2])
        yt = yy[tt]
        d = lambda s1, s2: ci([f.auc(yt[b], s1[b]) - f.auc(yt[b], s2[b]) for b in B], f.auc(yt, s1) - f.auc(yt, s2))
        R["B"][f"{task}/finetuned_convnext_auc"] = ci([f.auc(yt[b], ref[b]) for b in B], f.auc(yt, ref))
        R["B"][f"{task}/gemma_minus_raddino"] = d(S["gemma"], S["raddino"])
        for e in EXT:
            R["B"][f"{task}/{e}_minus_finetuned"] = d(S[e], ref)
        if task == "A":
            R["_kermany"] = (yt, B, te, grp)


def part_c(R):
    yk, Bk, te, _ = R["_kermany"]
    yv, Bv, _ = R["_vindr"]
    for e in EXT:
        s = R["models"][f"vindr_probe_{e}"].decision_function(feats(e, "kermany")[te])
        R["C"][f"vindr_probe_on_kermany/{e}"] = ci([f.auc(yk[b], s[b]) for b in Bk], f.auc(yk, s))
        s = R["models"][f"kermany_probe_{e}"].decision_function(feats(e, "vindr_test"))
        R["C"][f"kermany_probe_on_vindr/{e}"] = ci([f.auc(yv[b], s[b]) for b in Bv], f.auc(yv, s))


def part_d(R):
    rows = lc.manifest()
    y = np.array([r["label"] == "G" for r in rows])
    pat = np.array([r["patient"] for r in rows])
    fmap = {r["patient"]: int(r["fold"]) for r in csv.DictReader(open(lc.OUT / "folds_v1.csv", newline=""))}
    fo = np.array([fmap[p] for p in pat])
    up, inv, cnt = np.unique(pat, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    for c in (False, True):
        w[y == c] *= 0.5 / w[y == c].sum()
    w *= len(w)
    pf = np.array([fmap[p] for p in up])
    py = np.array([y[pat == p].any() for p in up])
    meta = json.loads((lc.OUT / "cache_meta.json").read_text())
    yk_all = np.array([c == "squamous_cell" for _, c in meta["kaggle"]])
    drop = set(json.loads((lc.OUT / "kaggle_overlap.json").read_text())["kaggle_images_dropped"])
    keepk = np.array([i not in drop for i in range(len(yk_all))])
    yk = yk_all[keepk]

    def pscore(s, ix):
        u, i2 = np.unique(pat[ix], return_inverse=True)
        return u, np.bincount(i2, s) / np.bincount(i2)

    PS, KS = {}, {}
    for e in EXT:
        Z, ZK = feats(e, "lpcd"), feats(e, "kaggle")[keepk]
        assert len(Z) == len(y)
        ps, ks, chosen = np.full(len(up), np.nan), [], []
        for k in range(lc.NF):
            vk = (k + 1) % lc.NF
            tr, va, tt = (fo != k) & (fo != vk), fo == vk, fo == k
            best = (-1, None)
            for C in CS:
                m = fit(Z[tr], y[tr], C, w[tr])
                u, s = pscore(m.decision_function(Z[va]), va)
                a_ = f.auc(np.array([y[pat == p_].any() for p_ in u]), s)
                if a_ > best[0]:
                    best = (a_, C)
            chosen.append(best[1])
            m = fit(Z[tr], y[tr], best[1], w[tr])
            u, s = pscore(m.decision_function(Z[tt]), tt)
            ps[np.searchsorted(up, u)] = s
            ks.append(1 / (1 + np.exp(-m.decision_function(ZK))))
        assert not np.isnan(ps).any()
        PS[e], KS[e] = ps, np.mean(ks, 0)
        R["D"][e] = {"chosen_C": chosen}
    for m_ in ("resnet50", "wav:ghm-ghm_full:cnns"):
        rs = [json.loads((lc.OUT / "runs" / lc.safe(m_) / f"fold{k}.json").read_text()) for k in range(lc.NF)]
        s = np.full(len(y), np.nan)
        for r in rs:
            s[r["test_idx"]] = r["test_scores"]
        u, ps_, _ = lc.patient_scores(s, y, pat)
        assert (u == up).all()
        PS[m_], KS[m_] = ps_, np.mean([r["kaggle_scores"] for r in rs], 0)[keepk]

    def fold_avg(ps, ix):
        return np.mean([f.auc(py[ix][pf[ix] == k], ps[ix][pf[ix] == k]) for k in range(lc.NF)])

    rng = np.random.default_rng(0)
    strata = [np.nonzero((pf == k) & (py == c))[0] for k in range(lc.NF) for c in (False, True)]
    BP = [np.concatenate([s_[rng.integers(0, len(s_), len(s_))] for s_ in strata]) for _ in range(NB)]
    rng = np.random.default_rng(0)
    BK = [np.concatenate([s_[rng.integers(0, len(s_), len(s_))] for s_ in (np.nonzero(yk)[0], np.nonzero(~yk)[0])]) for _ in range(NB)]
    al = np.arange(len(up))
    for e in list(EXT) + ["resnet50", "wav:ghm-ghm_full:cnns"]:
        R["D"].setdefault(e, {})
        R["D"][e]["patient_auc_foldavg"] = ci([fold_avg(PS[e], b) for b in BP], fold_avg(PS[e], al))
        R["D"][e]["kaggle_auc"] = ci([f.auc(yk[b], KS[e][b]) for b in BK], f.auc(yk, KS[e]))
    for e in EXT:
        for m_ in ("resnet50", "wav:ghm-ghm_full:cnns"):
            R["D"][f"{e}_minus_{m_}"] = ci([fold_avg(PS[e], b) - fold_avg(PS[m_], b) for b in BP], fold_avg(PS[e], al) - fold_avg(PS[m_], al))
    R["D"]["gemma_minus_raddino"] = ci([fold_avg(PS["gemma"], b) - fold_avg(PS["raddino"], b) for b in BP],
                                       fold_avg(PS["gemma"], al) - fold_avg(PS["raddino"], al))
    R["D"]["n"] = {"patients": [int((~py).sum()), int(py.sum())], "slices": len(y), "kaggle": [int((~yk).sum()), int(yk.sum())]}


def cmd_report(a):
    R = {"A": {}, "B": {}, "C": {}, "D": {}, "models": {}}
    t0 = time.time()
    part_a(R, None)
    part_b(R)
    part_c(R)
    part_d(R)
    for k in ("models", "_vindr", "_kermany"):
        R.pop(k)
    R["primary"] = {"Q1 VinDr test, Gemma minus RAD-DINO": verdict(R["A"]["gemma_minus_raddino"]),
                    "Q2 Kermany A, Gemma minus RAD-DINO": verdict(R["B"]["A/gemma_minus_raddino"]),
                    "Q2 Kermany A, Gemma minus fine-tuned ConvNeXt-Tiny": verdict(R["B"]["A/gemma_minus_finetuned"]),
                    "Q2 Kermany A, RAD-DINO minus fine-tuned ConvNeXt-Tiny": verdict(R["B"]["A/raddino_minus_finetuned"])}
    for e in EXT:
        R["primary"][f"Q3 CT {e} above chance"] = "yes" if R["D"][e]["patient_auc_foldavg"][1] > 0.5 else "no"
        R["primary"][f"Q4 CT {e} minus ResNet-50"] = verdict(R["D"][f"{e}_minus_resnet50"])
        R["primary"][f"Q4 CT {e} minus wavelet"] = verdict(R["D"][f"{e}_minus_wav:ghm-ghm_full:cnns"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = ROOT / "reports" / f"fm_probe_{stamp}.json"
    js.write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    d = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    A, Bk, C_, D = R["A"], R["B"], R["C"], R["D"]
    L = ["# Frozen foundation-model features on Kermany, the VinDr-PCXR test set and Lung-PET-CT-Dx (D-084)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/fm_probe.py report` ({time.time() - t0:.0f} s). Rules: the "
         "script's docstring, fixed before extraction. Linear probes (StandardScaler + logistic regression) on frozen "
         "EmbeddingGemma for Biomedicine and RAD-DINO features. 95% CIs from 2,000 bootstrap resamples. NIH ChestX-ray14 "
         "is not used (both models were trained on it, D-083). EmbeddingGemma's card names only some of its training sources.", "",
         "## Primary", "", "| Question | Result | Verdict |", "| --- | --- | --- |",
         f"| Q1 VinDr-PCXR test AUC, EmbeddingGemma minus RAD-DINO | {d(A['gemma_minus_raddino'])} | **{R['primary']['Q1 VinDr test, Gemma minus RAD-DINO']}** |",
         f"| Q2 Kermany pneumonia vs normal AUC, EmbeddingGemma minus RAD-DINO | {d(Bk['A/gemma_minus_raddino'])} | **{R['primary']['Q2 Kermany A, Gemma minus RAD-DINO']}** |",
         f"| Q2 Kermany, EmbeddingGemma minus fine-tuned ConvNeXt-Tiny | {d(Bk['A/gemma_minus_finetuned'])} | **{R['primary']['Q2 Kermany A, Gemma minus fine-tuned ConvNeXt-Tiny']}** |",
         f"| Q2 Kermany, RAD-DINO minus fine-tuned ConvNeXt-Tiny | {d(Bk['A/raddino_minus_finetuned'])} | **{R['primary']['Q2 Kermany A, RAD-DINO minus fine-tuned ConvNeXt-Tiny']}** |"]
    for e in EXT:
        L += [f"| Q3 CT patient AUC, {NAME[e]} | {c(D[e]['patient_auc_foldavg'])} | **above chance: {R['primary'][f'Q3 CT {e} above chance']}** |",
              f"| Q4 CT, {NAME[e]} minus ResNet-50 | {d(D[f'{e}_minus_resnet50'])} | **{R['primary'][f'Q4 CT {e} minus ResNet-50']}** |",
              f"| Q4 CT, {NAME[e]} minus wavelet model | {d(D[f'{e}_minus_wav:ghm-ghm_full:cnns'])} | **{R['primary'][f'Q4 CT {e} minus wavelet']}** |"]
    L += ["", "## A. VinDr-PCXR test set (170 pneumonia / 907 normal; internal test)", "",
          "| Probe | Training CV AUC (out-of-fold) | Test AUC | Sensitivity / specificity at the 99%-sensitivity threshold | Minus two-site ConvNeXt-Tiny |",
          "| --- | --- | --- | --- | --- |"]
    L += [f"| {NAME[e]} | {100 * A[e]['oof_auc']:.1f} | {c(A[e]['auc'])} | {c(A[e]['sens'])} / {c(A[e]['spec'])} | {d(A[f'{e}_minus_twosite'])} |" for e in EXT]
    L += [f"| Two-site ConvNeXt-Tiny (D-059), for reference | - | {100 * A['twosite_convnext_auc']:.1f} | - | - |", "",
          "## B. Kermany test set (patient-group bootstrap)", "",
          "| Task | Model | Test AUC | C (by validation AUC) |", "| --- | --- | --- | --- |"]
    for t, tn in (("A", "pneumonia vs normal"), ("B", "bacterial vs viral")):
        L += [f"| {tn} | {NAME[e]} probe | {c(Bk[f'{t}/{e}']['auc'])} | {Bk[f'{t}/{e}']['C']} |" for e in EXT]
        L += [f"| {tn} | fine-tuned ConvNeXt-Tiny (D-040, 3 seeds) | {c(Bk[f'{t}/finetuned_convnext_auc'])} | - |"]
    L += ["", "| Task | Comparison | AUC difference |", "| --- | --- | --- |"]
    for t in ("A", "B"):
        L += [f"| {t} | EmbeddingGemma minus RAD-DINO | {d(Bk[f'{t}/gemma_minus_raddino'])} |"]
        L += [f"| {t} | {NAME[e]} minus fine-tuned ConvNeXt-Tiny | {d(Bk[f'{t}/{e}_minus_finetuned'])} |" for e in EXT]
    L += ["", "## C. Across hospitals, no retraining (secondary)", "", "| Probe trained on | Tested on | EmbeddingGemma | RAD-DINO |",
          "| --- | --- | --- | --- |",
          f"| VinDr-PCXR training set | Kermany test | {c(C_['vindr_probe_on_kermany/gemma'])} | {c(C_['vindr_probe_on_kermany/raddino'])} |",
          f"| Kermany training split | VinDr-PCXR test | {c(C_['kermany_probe_on_vindr/gemma'])} | {c(C_['kermany_probe_on_vindr/raddino'])} |", "",
          f"## D. Lung-PET-CT-Dx, adenocarcinoma vs squamous ({D['n']['patients'][0]} / {D['n']['patients'][1]} patients, {D['n']['slices']:,} slices)", "",
          "| Model | Patient AUC, fold-averaged | Kaggle AUC (ensemble; CI too narrow) | C chosen per fold |", "| --- | --- | --- | --- |"]
    lab = {"gemma": "EmbeddingGemma probe", "raddino": "RAD-DINO probe", "resnet50": "ResNet-50 fine-tuned (D-080)",
           "wav:ghm-ghm_full:cnns": "Wavelet small CNN (D-080)"}
    L += [f"| {lab[e]} | {c(D[e]['patient_auc_foldavg'])} | {c(D[e]['kaggle_auc'])} | {', '.join(map(str, D[e].get('chosen_C', ['-'])))} |" for e in lab]
    L += ["", f"EmbeddingGemma minus RAD-DINO on CT: {d(D['gemma_minus_raddino'])}."]
    md = js.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "raddino", "report"])
    a = ap.parse_args()
    {"prep": cmd_prep, "raddino": cmd_raddino, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Report for the D-129 test of Google HAI-DEF models: frozen-feature probes and zero-shot scores. Runs in AI-ML.

Rules (D-129), fixed before any HAI-DEF image score was computed:
Probes    Extractors: RAD-DINO and EmbeddingGemma (existing D-084 / D-094 features, for comparison), MedSigLIP
          (medsiglip_*), CXR Foundation ELIXR-C pooled (cxrfc_*) and ELIXR-B contrastive 32x128 flattened (cxrfb_*).
          Each fitted exactly as the D-085 teacher: StandardScaler + logistic regression on the three-site training set
          (Kermany train, VinDr-PCXR train, NIH train) with the D-076 site-share weights; C from (0.001, 0.01, 0.1, 1)
          by the mean of the Kermany and VinDr-PCXR validation AUCs.
Zero-shot EmbeddingGemma, MedSigLIP: mean cosine to the 3 pneumonia prompts minus mean cosine to the 3 normal prompts.
          CXR Foundation: per prompt, max cosine over the 32 contrastive image vectors (Google's rule), then the same
          mean difference. MedGemma 1.5 / MedGemma 2 (280 and 1,120 image tokens): yes-minus-no next-token score
          (scripts/fm_medgemma_zs.py). MedGemma 2 at 1,120 tokens: Kermany and VinDr-PCXR only (owner 2026-12-27).
Anchor    The D-085 distilled ResNet-18 3-seed ensemble (runs/cxr3/kd/resnet18-img224).
Tests     Kermany test, VinDr-PCXR test, NIH children, NIH adults; AUC with 95% CIs from 2,000 bootstrap resamples
          (images by label; NIH by patient, stratified by any pneumonia image), as D-076.
Questions Q1 each HAI-DEF probe minus the RAD-DINO probe, VinDr-PCXR test (Kermany secondary).
          Q2 each zero-shot score minus the RAD-DINO probe, VinDr-PCXR and Kermany tests.
          Q3 the HAI-DEF probe with the best validation mean minus the distilled ResNet-18 ensemble, VinDr-PCXR test.
          Verdicts: better / worse / no clear difference by whether the 95% CI of the paired difference excludes 0.
Q4        EXPLORATORY, added 2026-12-28 by the owner's request after the results above were seen: every HAI-DEF
          probe and zero-shot score (and the RAD-DINO probe, for reference) minus each of the best distilled models,
          paired bootstrap on the VinDr-PCXR and Kermany tests: ConvNeXt-Tiny and ResNet-18 distilled 9-seed
          ensembles (D-099, seeds 0-8), MobileNetV3-Small (1.5 M) and MobileNetV3-Small blocks 0-11 (0.87 M) distilled
          3-seed ensembles (D-126). Unadjusted 95% CIs; many comparisons, so read as descriptive.
NIH       Secondary and not independent for RAD-DINO, EmbeddingGemma (D-083) and MedGemma (its cards list
          ChestX-ray14); MedSigLIP's card mentions NIH data. Models whose outputs are missing are reported as not run.

    python scripts/fm_google_report.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cxr3_distill as kd  # noqa: E402
import cxr_threesite as c3  # noqa: E402
import fm_probe as fm  # noqa: E402
import pcxr_finetune as f  # noqa: E402

ROOT = f.ROOT
MG = fm.OUT / "medgemma"
PROBES = {"raddino": "RAD-DINO", "gemma": "EmbeddingGemma for Biomedicine", "medsiglip": "MedSigLIP-448",
          "cxrfc": "CXR Foundation ELIXR-C", "cxrfb": "CXR Foundation ELIXR-B"}
NEW = ("medsiglip", "cxrfc", "cxrfb")
ZS = {"gemma": "EmbeddingGemma for Biomedicine", "medsiglip": "MedSigLIP-448", "cxrf": "CXR Foundation (ELIXR-B text)",
      "mg15_default": "MedGemma 1.5 4B (4-bit)", "mg2_280": "MedGemma 2 4B, 280 tokens (4-bit)",
      "mg2_1120": "MedGemma 2 4B, 1,120 tokens (4-bit)"}
NAMES = ("kermany", "vindr_train", "vindr_test", "nih_train", "nih_test")


def load(e, name):
    if e in ("raddino", "gemma"):
        return fm.feats(e, name)
    p = fm.FE / f"{e}_{name}.npy"
    if not p.exists():
        return None
    Z = np.load(p).astype(np.float32)
    return Z.reshape(len(Z), -1)


def global_feats(e, site, split):
    Zs = [load(e, n) for n in NAMES]
    if any(z is None for z in Zs):
        return None
    Zk, Zv, Zvt, Zn, Znt = Zs
    nK, nV = int((site == 0).sum()), len(Zv)
    vt = np.nonzero((site == 1) & (split == "test"))[0]
    te = np.nonzero(split == "test")[0]
    gi, gt = kd.nih_train_idx(site, split), te[site[te] == 2]
    assert len(Zk) == nK and len(Zvt) == len(vt) and len(Zn) == len(gi) and len(Znt) == len(gt), e
    Z = np.zeros((len(site), Zk.shape[1]), np.float32)
    Z[:nK], Z[nK:nK + nV], Z[vt], Z[gi], Z[gt] = Zk, Zv, Zvt, Zn, Znt
    return Z


def zero_shot(key, site, split):
    """Scores in test-set order (te), or None if missing."""
    te = np.nonzero(split == "test")[0]
    if key.startswith("mg"):
        ps = [MG / f"{key}_{n}.npy" for n in ("kermany_test", "vindr_test", "nih_test")]
        if not all(p.exists() for p in ps[:2]):
            return None
        nih = np.load(ps[2]) if ps[2].exists() else np.full(int((site[te] == 2).sum()), np.nan)  # NaN: not run on NIH
        z = np.concatenate([np.load(ps[0]), np.load(ps[1]), nih])
        assert len(z) == len(te)
        return z.astype(np.float64)
    ext = {"gemma": "gemma", "medsiglip": "medsiglip", "cxrf": "cxrfb"}[key]
    tp = fm.FE / f"{'cxrf' if key == 'cxrf' else ext}_text_prompts.npy"
    if not tp.exists():
        return None
    T = np.load(tp).astype(np.float64)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    parts = [load(ext, n) for n in ("kermany", "vindr_test", "nih_test")]
    if any(p is None for p in parts):
        return None
    K = parts[0][np.nonzero(split[site == 0] == "test")[0]]
    I = np.concatenate([K, parts[1], parts[2]]).astype(np.float64)
    assert len(I) == len(te)
    if key == "cxrf":
        I = I.reshape(len(I), 32, 128)
        I /= np.linalg.norm(I, axis=2, keepdims=True)
        sim = np.einsum("nkd,pd->npk", I, T).max(2)                 # (n, 6): max over the 32 vectors
    else:
        I /= np.linalg.norm(I, axis=1, keepdims=True)
        sim = I @ T.T
    return sim[:, :3].mean(1) - sim[:, 3:].mean(1)


def main():
    _, _, tgt, site, split, child, pid = c3.load_light()
    y_all = tgt != 0
    te = np.nonzero(split == "test")[0]
    tr = np.nonzero(split == "train")[0]
    va = np.nonzero((split == "val") & (site < 2))[0]
    ts, y = site[te], y_all[te]
    groups = {"kermany": ts == 0, "vindr": ts == 1, "nih_child": (ts == 2) & child[te], "nih_adult": (ts == 2) & ~child[te]}
    w = c3.weights(tgt, site, tr)

    def boot(fn, k):
        ix = np.nonzero(k)[0]
        rng, out = np.random.default_rng(0), []
        if (ts[ix] == 2).all():
            up, inv = np.unique(pid[te][ix], return_inverse=True)
            mem = [ix[inv == i] for i in range(len(up))]
            anyp = np.array([y[m_].any() for m_ in mem])
            strata = [np.nonzero(anyp)[0], np.nonzero(~anyp)[0]]
            draw = lambda: np.concatenate([mem[j] for s_ in strata for j in s_[rng.integers(0, len(s_), len(s_))]])
        else:
            strata = [ix[y[ix]], ix[~y[ix]]]
            draw = lambda: np.concatenate([s_[rng.integers(0, len(s_), len(s_))] for s_ in strata])
        out = [fn(draw()) for _ in range(c3.N_BOOT)]
        lo, hi = np.percentile(np.array(out), (2.5, 97.5))
        return [float(fn(ix)), float(lo), float(hi)]

    S, R = {}, {"probes": {}, "zero_shot": {}, "anchor": {}, "paired": {}, "primary": {}, "not_run": []}
    for e, nm in PROBES.items():
        Z = global_feats(e, site, split)
        if Z is None:
            R["not_run"].append(f"probe {nm}")
            continue
        cand = {}
        for C in fm.CS:
            m = fm.fit(Z[tr], y_all[tr], C, w)
            s = m.decision_function(Z[va])
            cand[C] = (float(np.mean([f.auc(y_all[va][site[va] == k], s[site[va] == k]) for k in (0, 1)])), m)
            print(nm, C, round(cand[C][0], 4), flush=True)
        C = max(cand, key=lambda c: cand[c][0])
        S[f"probe/{e}"] = cand[C][1].decision_function(Z[te])
        R["probes"][e] = {"name": nm, "C": C, "val_mean_auc": cand[C][0], "dim": int(Z.shape[1]),
                          **{g: boot(lambda i: f.auc(y[i], S[f"probe/{e}"][i]), k) for g, k in groups.items()}}
    for key, nm in ZS.items():
        z = zero_shot(key, site, split)
        if z is None:
            R["not_run"].append(f"zero-shot {nm}")
            continue
        S[f"zs/{key}"] = z
        R["zero_shot"][key] = {"name": nm, **{g: boot(lambda i: f.auc(y[i], z[i]), k) if np.isfinite(z[k]).all()
                                              else None for g, k in groups.items()}}
    rs = [json.loads((kd.OUT / "resnet18-img224" / f"s{s}.json").read_text()) for s in c3.SEEDS]
    assert all(r["test_idx"] == te.tolist() for r in rs)
    S["anchor"] = 1 - np.mean([r["test_probs"] for r in rs], 0)[:, 0]
    R["anchor"] = {"name": "distilled ResNet-18, 3-seed ensemble (D-085)",
                   **{g: boot(lambda i: f.auc(y[i], S["anchor"][i]), k) for g, k in groups.items()}}

    DIST = {"kd/convnext9": ("distilled ConvNeXt-Tiny, 9 seeds", 27.8, kd.OUT / "convnext_tiny-img224", range(9)),
            "kd/resnet18_9": ("distilled ResNet-18, 9 seeds", 11.2, kd.OUT / "resnet18-img224", range(9)),
            "kd/mnv3s": ("distilled MobileNetV3-Small, 3 seeds", 1.52, c3.OUT.parent / "cxr3_size" / "kd" / "mnv3s-r224",
                         c3.SEEDS),
            "kd/mnv3s_b12": ("distilled MobileNetV3-Small blocks 0-11, 3 seeds", 0.871,
                             c3.OUT.parent / "cxr3_size" / "kd" / "mnv3s_b12-r224", c3.SEEDS)}
    R["distilled"] = {}
    for k, (nm, mp, d, seeds) in DIST.items():
        rs = [json.loads((d / f"s{s_}.json").read_text()) for s_ in seeds]
        assert all(r["test_idx"] == te.tolist() for r in rs), k
        S[k] = 1 - np.mean([r["test_probs"] for r in rs], 0)[:, 0]
        R["distilled"][k] = {"name": nm, "params_M": mp,
                             **{g: boot(lambda i: f.auc(y[i], S[k][i]), kk) for g, kk in groups.items()}}

    def pdiff(a_, b_, g):
        return boot(lambda i: f.auc(y[i], S[a_][i]) - f.auc(y[i], S[b_][i]), groups[g])

    v = lambda x: "better" if x[1] > 0 else "worse" if x[2] < 0 else "no clear difference"
    ref = "probe/raddino"
    for e in NEW:
        if f"probe/{e}" in S:
            for g in ("vindr", "kermany"):
                R["paired"][f"Q1 {e} {g}"] = d = pdiff(f"probe/{e}", ref, g)
                R["primary"][f"Q1 {PROBES[e]} probe minus RAD-DINO probe, {g}"] = v(d)
    for key in ZS:
        if f"zs/{key}" in S:
            for g in ("vindr", "kermany"):
                R["paired"][f"Q2 {key} {g}"] = d = pdiff(f"zs/{key}", ref, g)
                R["primary"][f"Q2 {ZS[key]} zero-shot minus RAD-DINO probe, {g}"] = v(d)
    done = [e for e in NEW if e in R["probes"]]
    if done:
        b = max(done, key=lambda e: R["probes"][e]["val_mean_auc"])
        R["paired"]["Q3"] = d = pdiff(f"probe/{b}", "anchor", "vindr")
        R["primary"][f"Q3 best HAI-DEF probe ({PROBES[b]}, by validation) minus distilled ResNet-18, vindr"] = v(d)

    R["q4"] = {}
    rows = [("probe/raddino", "RAD-DINO probe (reference)")] + \
           [(f"probe/{e}", f"{PROBES[e]} probe") for e in ("gemma",) + NEW if f"probe/{e}" in S] + \
           [(f"zs/{k}", f"{ZS[k]} zero-shot") for k in ZS if f"zs/{k}" in S]
    for a_, an in rows:
        for b_ in DIST:
            for g in ("vindr", "kermany"):
                R["q4"][f"{a_}|{b_}|{g}"] = {"model": an, "minus": DIST[b_][0], "set": g, "diff": pdiff(a_, b_, g)}

    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"fm_google_{stamp}.json").write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    dd = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    G = ("kermany", "vindr", "nih_child", "nih_adult")
    L = ["# Google HAI-DEF models on pediatric pneumonia: frozen-feature probes and zero-shot (D-129)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/fm_google_report.py`. Rules in D-129 and the "
         "script docstring, fixed before any image was scored. Test AUC with 95% CIs (2,000 bootstrap resamples; NIH by "
         "patient). \\* NIH is not independent for RAD-DINO, EmbeddingGemma and MedGemma (trained on ChestX-ray14) and "
         "possibly MedSigLIP.", "", "## Primary", "", "| Question | Difference [95% CI] | Verdict |", "| --- | --- | --- |"]
    for (k, verdict), (pk, dv) in zip(R["primary"].items(), R["paired"].items()):
        L.append(f"| {k} | {dd(dv)} | **{verdict}** |")
    L += ["", "## Frozen-feature probes (three-site training set, D-085 rule)", "",
          "| Features | Dim | C | Validation mean | Kermany | VinDr-PCXR | NIH children * | NIH adults * |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for e, r in R["probes"].items():
        L.append(f"| {r['name']} | {r['dim']} | {r['C']} | {100 * r['val_mean_auc']:.1f} | " + " | ".join(c(r[g]) for g in G) + " |")
    L += ["", "## Zero-shot (no labels used)", "", "| Model | Kermany | VinDr-PCXR | NIH children * | NIH adults * |",
          "| --- | --- | --- | --- | --- |"]
    for key, r in R["zero_shot"].items():
        L.append(f"| {r['name']} | " + " | ".join(c(r[g]) if r[g] else "not run" for g in G) + " |")
    L += ["", "## Anchor", "", f"| {R['anchor']['name']} | " + " | ".join(c(R['anchor'][g]) for g in G) + " |"]
    L += ["", "## Distilled models (our students; RAD-DINO teacher)", "",
          "| Model | Parameters | Kermany | VinDr-PCXR | NIH children * | NIH adults * |", "| --- | --- | --- | --- | --- | --- |"]
    for k, r in R["distilled"].items():
        L.append(f"| {r['name']} | {r['params_M']} M | " + " | ".join(c(r[g]) for g in G) + " |")
    L += ["", "## Q4 (exploratory, added 2026-12-28 after the results were seen): HAI-DEF model minus distilled model",
          "", "Paired bootstrap difference in test AUC, points [95% CI, unadjusted]; verdict by whether the CI excludes 0. "
          "Negative = the HAI-DEF model is worse than the distilled model.", ""]
    for g, gn in (("vindr", "VinDr-PCXR test"), ("kermany", "Kermany test")):
        L += [f"### {gn}", "", "| Model | " + " | ".join(f"minus {DIST[b_][0]}" for b_ in DIST) + " |",
              "| --- |" + " --- |" * len(DIST)]
        for a_, an in rows:
            cells = []
            for b_ in DIST:
                x = R["q4"][f"{a_}|{b_}|{g}"]["diff"]
                cells.append(f"{dd(x)} {v(x)}")
            L.append(f"| {an} | " + " | ".join(cells) + " |")
        L.append("")
    if R["not_run"]:
        L += ["", "Not run (outputs missing): " + "; ".join(R["not_run"]) + "."]
    L += ["", "Licence: HAI-DEF models are under the Health AI Developer Foundations terms (not Apache 2.0); models distilled "
          "from them would be Model Derivatives (D-129)."]
    md = ROOT / "reports" / f"fm_google_{stamp}.md"
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", md)


if __name__ == "__main__":
    main()

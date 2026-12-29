"""Sensitivity and specificity of the foundation-model probes; adult cut-offs on NIH ChestX-ray14 (D-092).

Owner's request 2026-12-23 ("go ahead with both"). Rules fixed here before scoring. Descriptive: no verdicts.

Targets   Sensitivity 0.99, 0.97, 0.95, 0.90; threshold = op.thr_for_sens (flag if score >= threshold).
Part 1    Probes on frozen EmbeddingGemma for Biomedicine and RAD-DINO features, refitted exactly as D-084.
          VinDr-PCXR test (1,077): probe on all 6,058 training images, C = 0.001; threshold from its out-of-fold
          scores on the training set (pr.probe folds, as D-084 A). Kermany test (pneumonia vs normal): probe on the clean
          training split, C by validation AUC (as D-084 B); threshold from the validation split. Test sensitivity /
          specificity with 95% CIs from 2,000 bootstrap resamples (images by label for VinDr-PCXR, patient groups for
          Kermany). NIH not used (both models were trained on it, D-083).
Part 2    Adult cut-offs on NIH. NIH has no validation split (every non-test NIH image was used for training), so the
          official test adults (age >= 18) are split by patient into two halves (seed 0; patients with and without a
          pneumonia image dealt alternately after a random shuffle). A threshold set on one half (image-level
          sensitivity) is applied to the other half and vice versa; the decisions are pooled over all adult test images.
          Models (3-seed ensembles of the pneumonia probability): two-hospital models (D-059, never saw NIH), the 'all'
          arm without a teacher (D-076: ConvNeXt-Tiny, ResNet-50, ResNet-18 112, MobileNetV3-Small; D-085: ResNet-34 224,
          ResNet-18 224) and the distilled students (D-087; not independent of the teacher). 95% CIs from 2,000 patient
          bootstrap resamples (stratified by any pneumonia image) of the pooled decisions. Shown next to the results with
          the children's threshold (pooled Kermany + VinDr-PCXR validation, 99% target) from D-081 / D-087.

    python scripts/cxr_sens_spec.py     # reports/cxr_sens_spec_<stamp>.md (+ .json)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cxr_threesite as c3  # noqa: E402
import fm_probe as fm  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import pcxr_twosite as t2  # noqa: E402

TARGETS = (0.99, 0.97, 0.95, 0.90)
ROOT = f.ROOT


def ss(s, y, thr, B):
    """Sensitivity and specificity at a threshold, with bootstrap CIs over the index lists in B."""
    se = lambda i: float((s[i][y[i]] >= thr).mean())
    sp = lambda i: float((s[i][~y[i]] < thr).mean())
    a = np.arange(len(y))
    return {"sens": fm.ci([se(b) for b in B], se(a)), "spec": fm.ci([sp(b) for b in B], sp(a)),
            "missed": int((s[y] < thr).sum()), "n_pos": int(y.sum()), "flagged": int((s[~y] >= thr).sum()), "n_neg": int((~y).sum())}


def part1(R):
    # VinDr-PCXR
    pos, fold, groups = fm.ft.load()
    _, yt = fm.vn.test_set()
    yt = np.asarray(yt, bool)
    Bv = fm.boot_img(yt, np.random.default_rng(0))
    for e in fm.EXT:
        Z, ZT = fm.feats(e, "vindr_train"), fm.feats(e, "vindr_test")
        oof, _ = fm.pr.probe(Z, pos, fold, groups)
        s = fm.fit(Z, pos, 0.001).decision_function(ZT)
        R["probes"][f"vindr/{e}"] = {"auc": f.auc(yt, s), "n": [int(yt.sum()), int((~yt).sum())],
                                     **{str(t): ss(s, yt, op.thr_for_sens(oof, pos, t), Bv) for t in TARGETS}}
    # Kermany, pneumonia vs normal
    rows, y3, split, grp = f.load_split()
    yy = y3 != 0
    tr, va, tt = split == "train", split == "val", split == "test"
    Bk = fm.boot_group(yy[tt], grp[tt], np.random.default_rng(1))
    for e in fm.EXT:
        Z = fm.feats(e, "kermany")
        vauc = {C: f.auc(yy[va], fm.fit(Z[tr], yy[tr], C).decision_function(Z[va])) for C in fm.CS}
        C = max(vauc, key=vauc.get)
        m = fm.fit(Z[tr], yy[tr], C)
        sv, st = m.decision_function(Z[va]), m.decision_function(Z[tt])
        R["probes"][f"kermany/{e}"] = {"C": C, "auc": f.auc(yy[tt], st), "n": [int(yy[tt].sum()), int((~yy[tt]).sum())],
                                       **{str(t): ss(st, yy[tt], op.thr_for_sens(sv, yy[va], t), Bk) for t in TARGETS}}


NIH_MODELS = [("twosite", e) for e in ("convnext_tiny-img224", "resnet50-img224", "resnet18-img112", "mobilenet_v3_small-img224")] + \
             [("all", e) for e in ("convnext_tiny-img224", "resnet50-img224", "resnet34-img224", "resnet18-img224", "resnet18-img112",
                                   "mobilenet_v3_small-img224")] + \
             [("kd", e) for e in ("convnext_tiny-img224", "resnet50-img224", "resnet34-img224", "resnet18-img224")]


def nih_scores(arm, exp, nte):
    if arm == "twosite":
        return np.mean([1 - np.load(c3.OUT / "twosite_nih" / exp / f"s{s}.npy")[:, 0] for s in c3.SEEDS], 0)
    d = c3.OUT / ("kd" if arm == "kd" else "all") / exp
    out = []
    for s in c3.SEEDS:
        r = json.loads((d / f"s{s}.json").read_text())
        pos = {g: i for i, g in enumerate(r["test_idx"])}
        out.append(1 - np.array(r["test_probs"])[[pos[g] for g in nte]][:, 0])
    return np.mean(out, 0)


def child_thr_result(arm, exp):
    """Adult sensitivity / specificity at the children's pooled 99% threshold, from the D-081 / D-087 reports."""
    C3 = json.loads(sorted((ROOT / "reports").glob("cxr_threesite_2*.json"))[-1].read_text())
    K3 = json.loads(sorted((ROOT / "reports").glob("cxr3_distill_2*.json"))[-1].read_text())
    key = f"{arm}/{exp}"
    if arm == "kd" or (arm == "all" and exp in ("resnet34-img224", "resnet18-img224")):
        m = K3["models"][f"{'kd' if arm == 'kd' else 'plain'}/{exp}"]["nih_adult"]
    else:
        m = C3["models"][key]["nih_adult"]
    return {"auc": m[0], "sens": m[1], "spec": m[2]}


def part2(R):
    _, _, tgt, site, split, child, pid = c3.load_light()
    te = np.nonzero(split == "test")[0]
    nte = te[site[te] == 2]
    adult = ~child[nte]
    y = (tgt[nte] != 0)[adult]
    pa = pid[nte][adult]
    up = np.unique(pa)
    anyp = np.array([y[pa == u].any() for u in up])
    rng = np.random.default_rng(0)
    half_of = {}
    for stratum in (np.nonzero(anyp)[0], np.nonzero(~anyp)[0]):
        perm = rng.permutation(stratum)
        for j, u in enumerate(perm):
            half_of[up[u]] = j % 2
    h = np.array([half_of[p] for p in pa])
    B = fm.boot_group(y, pa, np.random.default_rng(3))
    R["nih_split"] = {"patients": [int((np.array(list(half_of.values())) == k).sum()) for k in (0, 1)],
                      "images": [int((h == k).sum()) for k in (0, 1)], "pneumonia": [int(y[h == k].sum()) for k in (0, 1)]}
    for arm, exp in NIH_MODELS:
        s = nih_scores(arm, exp, nte)[adult]
        rec = {"auc": fm.ci([f.auc(y[b], s[b]) for b in B], f.auc(y, s)), "child_thr": child_thr_result(arm, exp)}
        for t in TARGETS:
            flag = np.zeros(len(y), bool)
            for k in (0, 1):
                thr = op.thr_for_sens(s[h == k], y[h == k], t)
                flag[h != k] = s[h != k] >= thr
            se = lambda i: float(flag[i][y[i]].mean())
            sp = lambda i: float((~flag[i][~y[i]]).mean())
            a = np.arange(len(y))
            rec[str(t)] = {"sens": fm.ci([se(b) for b in B], se(a)), "spec": fm.ci([sp(b) for b in B], sp(a)),
                           "missed": int((~flag[y]).sum()), "n_pos": int(y.sum()), "flagged": int(flag[~y].sum()),
                           "n_neg": int((~y).sum())}
        R["nih_adult"][f"{arm}/{exp}"] = rec
        print("nih", arm, exp, flush=True)


NM = {"convnext_tiny-img224": "ConvNeXt-Tiny", "resnet50-img224": "ResNet-50", "resnet34-img224": "ResNet-34",
      "resnet18-img224": "ResNet-18", "resnet18-img112": "ResNet-18, 112 px", "mobilenet_v3_small-img224": "MobileNetV3-Small"}
ARMN = {"twosite": "Kermany + VinDr-PCXR", "all": "+ all NIH", "kd": "+ all NIH, distilled *"}


def main():
    t0 = time.time()
    R = {"probes": {}, "nih_adult": {}}
    part1(R)
    part2(R)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = ROOT / "reports" / f"cxr_sens_spec_{stamp}.json"
    js.write_text(json.dumps(R, indent=1))
    p = lambda x: f"{100 * x[0]:.1f}"
    pc_ = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    L = ["# Sensitivity and specificity: foundation-model probes; adult cut-offs on NIH ChestX-ray14 (D-092)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr_sens_spec.py` ({time.time() - t0:.0f} s). Rules: "
         "the script's docstring, fixed before scoring. Sensitivity = share of pneumonia images flagged; specificity = share of "
         "normal images cleared. 95% CIs from 2,000 bootstrap resamples.", "",
         "## 1. Frozen-feature probes (no fine-tuning)", "",
         "VinDr-PCXR: threshold from out-of-fold scores on the 6,058 training images. Kermany: threshold from the validation split.", ""]
    for site, sn in (("kermany", "Kermany test"), ("vindr", "VinDr-PCXR test")):
        n = R["probes"][f"{site}/gemma"]["n"]
        L += [f"### {sn} ({n[0]} pneumonia / {n[1]} normal)", "",
              "| Probe | AUC | Target | Sensitivity | Specificity | Missed | Normal flagged |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for e in fm.EXT:
            r = R["probes"][f"{site}/{e}"]
            for t in TARGETS:
                x = r[str(t)]
                L.append(f"| {fm.NAME[e]} | {100 * r['auc']:.1f} | {int(round(100 * t))}% | {pc_(x['sens'])} | {pc_(x['spec'])} | "
                         f"{x['missed']}/{x['n_pos']} | {x['flagged']}/{x['n_neg']} |")
        L.append("")
    sp = R["nih_split"]
    L += ["## 2. NIH adults: cut-offs set on adults (patient split of the official test set)", "",
          f"Halves: {sp['patients'][0]} / {sp['patients'][1]} patients, {sp['images'][0]} / {sp['images'][1]} images, "
          f"{sp['pneumonia'][0]} / {sp['pneumonia'][1]} pneumonia images. A threshold set on one half is applied to the other; "
          "decisions pooled. Children's threshold = pooled Kermany + VinDr-PCXR validation, 99% target (D-081, D-087). "
          "\\* not independent (the teacher's foundation model was trained on NIH).", "",
          "| Training data | Model | Adult AUC | Children's threshold: sens / spec | Adult 99%: sens / spec | Adult 97% | Adult 95% | Adult 90% |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for arm, exp in NIH_MODELS:
        r = R["nih_adult"][f"{arm}/{exp}"]
        ct = r["child_thr"]
        L.append(f"| {ARMN[arm]} | {NM[exp]} | {pc_(r['auc'])} | {p(ct['sens'])} / {p(ct['spec'])} | " +
                 " | ".join(f"{p(r[str(t)]['sens'])} / {p(r[str(t)]['spec'])}" for t in TARGETS) + " |")
    L += ["", "Specificity with 95% CI at the adult 90% target:", "", "| Training data | Model | Sensitivity | Specificity | Missed | Normal flagged |",
          "| --- | --- | --- | --- | --- | --- |"]
    for arm, exp in NIH_MODELS:
        x = R["nih_adult"][f"{arm}/{exp}"]["0.9"]
        L.append(f"| {ARMN[arm]} | {NM[exp]} | {pc_(x['sens'])} | {pc_(x['spec'])} | {x['missed']}/{x['n_pos']} | {x['flagged']}/{x['n_neg']} |")
    md = js.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

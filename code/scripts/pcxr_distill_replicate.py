"""Replication of the transformer-teacher distillation gains (D-048). Rules fixed before any replication run:

  Question  D-046 found that distilling from the three-transformer teacher raised balanced accuracy by +3.6
            (MobileNetV3-Small, image 224) and +5.4 (ResNet-18, image 112) on seeds 0-2, while the CNN teacher (D-043)
            gave non-significant gains. Are these gains real, and is the transformer teacher better than the CNN teacher?
  Students  mobilenet_v3_small-img224 and resnet18-img112 (DeiT-Tiny not repeated: its D-046 gain was +0.5, n.s.).
  Arms      plain (D-040 recipe), vit (D-046 teacher logits, runs/pcxr/distill_vit/teacher_logits.npy), cnn (D-043
            teacher logits, runs/pcxr/distill/teacher_logits.npy). Loss, temperature, recipe exactly as D-043.
  Seeds     new seeds 3-8 for every arm and student. Seeds 0-2 are read from the existing runs (plain:
            runs/pcxr/finetune, vit: runs/pcxr/distill_vit, cnn MobileNetV3: runs/pcxr/distill); cnn ResNet-18 112
            seeds 0-2 never ran and are trained here. All new runs go to runs/pcxr/distill_rep/<arm>/<exp>/s<seed>.*
            so no earlier report changes.
  Primary   two independent replications, R1 = seeds 3,4,5 and R2 = seeds 6,7,8. In each, 3-seed ensembles (as D-046),
            paired patient-group bootstrap (2,000 resamples) of balanced accuracy, vit minus plain.
            Verdict per student: "replicated" if the 95% CI lower bound is > 0 in both R1 and R2; "partly" if both
            point estimates are > 0 but at least one CI includes 0; "not replicated" otherwise.
  Secondary (descriptive, no verdict) single-model balanced accuracy over seeds 0-8 per arm (mean, SD, Welch 95% CI
            of the difference); 9-seed ensembles (paired differences for balanced accuracy, pneumonia-vs-normal AUC,
            macro AUC); vit minus cnn; two-tier triage of the 9-seed ensembles (thresholds from validation, D-041);
            INT8 (D-043 static recipe, CPU) of plain and vit ResNet-18 112 for all 9 seeds.

    python scripts/pcxr_distill_replicate.py train     # trains the missing runs (skips finished)
    python scripts/pcxr_distill_replicate.py int8      # CPU INT8 of ResNet-18 112, plain and vit, seeds 0-8
    python scripts/pcxr_distill_replicate.py report    # reports/pcxr_distill_replicate_<stamp>.md (+ .json)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_distill as d  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import torch  # noqa: E402

ROOT = f.ROOT
REP = ROOT / "runs" / "pcxr" / "distill_rep"
STUD = ("mobilenet_v3_small-img224", "resnet18-img112")
NEW, OLD = (3, 4, 5, 6, 7, 8), (0, 1, 2)
R1, R2, ALL = (3, 4, 5), (6, 7, 8), tuple(range(9))
TEACH = {"vit": ROOT / "runs" / "pcxr" / "distill_vit", "cnn": ROOT / "runs" / "pcxr" / "distill"}
INT8_EXP = "resnet18-img112"


def path(arm, exp, s):
    if s in OLD:
        if arm == "plain":
            return f.RUNS / exp / f"s{s}.json"
        if (TEACH[arm] / exp / f"s{s}.json").exists():
            return TEACH[arm] / exp / f"s{s}.json"
    return REP / arm / exp / f"s{s}.json"


def cmd_train(a):
    # plain runs with the D-040 trainer, redirected so runs/pcxr/finetune keeps its three seeds
    f.RUNS = REP / "plain"
    rows, y, split, _ = f.load_split()
    X = torch.from_numpy(f.get_cache(rows)).unsqueeze(1).cuda()
    torch.backends.cudnn.benchmark = True
    for exp in STUD:
        (f.RUNS / exp).mkdir(parents=True, exist_ok=True)
        for s in NEW:
            f.train_one(exp, s, X, y, split)
    f.RUNS = ROOT / "runs" / "pcxr" / "finetune"
    _, y, split, _, X = d.get_X()
    X = X.cuda()
    for arm in ("vit", "cnn"):
        TL = np.load(TEACH[arm] / "teacher_logits.npy")
        d.OUT = REP / arm
        for exp in STUD:
            for s in ALL:
                if path(arm, exp, s).exists():
                    continue
                d.train_student(exp, s, X, y, split, TL)


def ckpt(arm, exp, s):
    return path(arm, exp, s).with_suffix(".pt")


def cmd_int8(a):
    torch.set_num_threads(8)
    out = REP / "int8"
    out.mkdir(parents=True, exist_ok=True)
    _, y, split, _, X = d.get_X()
    tr, va, te = (np.nonzero(split == s)[0] for s in ("train", "val", "test"))
    Xcal = X[np.random.default_rng(0).choice(tr, d.N_CALIB, replace=False)]
    for arm in ("plain", "vit"):
        for s in ALL:
            o = out / f"{arm}-{INT8_EXP}-s{s}.json"
            if o.exists():
                continue
            fp = d.load(INT8_EXP, ckpt(arm, INT8_EXP, s), device="cpu")
            q = d.quantize(fp, Xcal)
            Pv, Pt, Pf = d.cpu_probs(q, X, va), d.cpu_probs(q, X, te), d.cpu_probs(fp, X, te)
            o.write_text(json.dumps({"arm": arm, "seed": s, "val_probs": Pv.tolist(), "test_probs": Pt.tolist(),
                                     "agreement": float((Pt.argmax(1) == Pf.argmax(1)).mean())}))
            print(o.name, round(float((Pt.argmax(1) == Pf.argmax(1)).mean()), 3), flush=True)


def cmd_report(a):
    from scipy import stats
    _, y, split, g = f.load_split()
    va, te = np.nonzero(split == "val")[0], np.nonzero(split == "test")[0]
    P = {(arm, e, s): json.loads(path(arm, e, s).read_text()) for arm in ("plain", "vit", "cnn") for e in STUD for s in ALL}
    ens = lambda arm, e, seeds, k="test_probs": np.mean([P[(arm, e, s)][k] for s in seeds], 0)
    R = {"primary": {}, "secondary": {}}
    for e in STUD:
        reps = {}
        for name, seeds in (("R1", R1), ("R2", R2)):
            reps[name] = d.paired(ens("vit", e, seeds), ens("plain", e, seeds), y[te], g[te])["bacc"]
        lo_ok = all(reps[r][1] > 0 for r in reps)
        pt_ok = all(reps[r][0] > 0 for r in reps)
        R["primary"][e] = {**reps, "verdict": "replicated" if lo_ok else "partly" if pt_ok else "not replicated"}
        sec = {}
        single = {arm: [f.metrics3(np.array(P[(arm, e, s)]["test_probs"]), y[te])["balanced_accuracy"] for s in ALL]
                  for arm in ("plain", "vit", "cnn")}
        sec["single"] = {arm: {"values": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for arm, v in single.items()}
        for a_, b_ in (("vit", "plain"), ("cnn", "plain"), ("vit", "cnn")):
            A, B = np.array(single[a_]), np.array(single[b_])
            diff = A.mean() - B.mean()
            va_, vb_ = A.var(ddof=1) / len(A), B.var(ddof=1) / len(B)
            se = np.sqrt(va_ + vb_)
            dof = (va_ + vb_) ** 2 / (va_ ** 2 / (len(A) - 1) + vb_ ** 2 / (len(B) - 1))
            t = stats.t.ppf(0.975, dof)
            sec[f"single_{a_}_minus_{b_}"] = [float(diff), float(diff - t * se), float(diff + t * se),
                                               float(stats.ttest_ind(A, B, equal_var=False).pvalue)]
            sec[f"ens9_{a_}_minus_{b_}"] = d.paired(ens(a_, e, ALL), ens(b_, e, ALL), y[te], g[te])
        for arm in ("plain", "vit", "cnn"):
            Pv, Pt = ens(arm, e, ALL, "val_probs"), ens(arm, e, ALL)
            sec[f"ens9_{arm}"] = {"test": f.metrics3(Pt, y[te]), "ci": f.ci3(Pt, y[te], g[te]),
                                  "two_tier": d.two_tier(Pv, Pt, y, va, te, g)}
        R["secondary"][e] = sec
    q = REP / "int8"
    if all((q / f"{arm}-{INT8_EXP}-s{s}.json").exists() for arm in ("plain", "vit") for s in ALL):
        Q = {(arm, s): json.loads((q / f"{arm}-{INT8_EXP}-s{s}.json").read_text()) for arm in ("plain", "vit") for s in ALL}
        R["int8"] = {}
        for arm in ("plain", "vit"):
            Pv = np.mean([Q[(arm, s)]["val_probs"] for s in ALL], 0)
            Pt = np.mean([Q[(arm, s)]["test_probs"] for s in ALL], 0)
            sb = [f.metrics3(np.array(Q[(arm, s)]["test_probs"]), y[te])["balanced_accuracy"] for s in ALL]
            R["int8"][arm] = {"single_bacc_mean": float(np.mean(sb)), "single_bacc_sd": float(np.std(sb, ddof=1)),
                              "agreement_mean": float(np.mean([Q[(arm, s)]["agreement"] for s in ALL])),
                              "agreement_min": float(np.min([Q[(arm, s)]["agreement"] for s in ALL])),
                              "test": f.metrics3(Pt, y[te]), "ci": f.ci3(Pt, y[te], g[te]),
                              "two_tier": d.two_tier(Pv, Pt, y, va, te, g)}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"pcxr_distill_replicate_{stamp}.json").write_text(json.dumps(R, indent=1))
    pc = lambda x: f"{100 * x:.1f}"
    ci = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
    L = ["# Pediatric CXR: replication of the transformer-teacher distillation gains (D-048)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_distill_replicate.py report`. Rules: "
         "the script's docstring (fixed before any replication run). Test n = 618; values in %.", "",
         "## Primary: transformer-distilled minus plain, balanced accuracy, independent new seeds", "",
         "| Student | R1 (seeds 3-5) | R2 (seeds 6-8) | Verdict |", "| --- | --- | --- | --- |"]
    for e in STUD:
        p = R["primary"][e]
        L.append(f"| {e} | {ci(p['R1'])} | {ci(p['R2'])} | **{p['verdict']}** |")
    L += ["", "## Secondary (descriptive)", "", "Single models, seeds 0-8 (n = 9 per arm): balanced accuracy mean +/- SD; "
          "differences of means with Welch 95% CI and p.", "",
          "| Student | Plain | Transformer teacher | CNN teacher | vit - plain | cnn - plain | vit - cnn |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for e in STUD:
        s = R["secondary"][e]
        m = lambda arm: f"{pc(s['single'][arm]['mean'])} +/- {pc(s['single'][arm]['sd'])}"
        w = lambda k: f"{ci(s[k][:3])}, p = {s[k][3]:.3f}"
        L.append(f"| {e} | {m('plain')} | {m('vit')} | {m('cnn')} | {w('single_vit_minus_plain')} | "
                 f"{w('single_cnn_minus_plain')} | {w('single_vit_minus_cnn')} |")
    L += ["", "9-seed ensembles (paired patient-group bootstrap): balanced accuracy / pneumonia-vs-normal AUC / macro AUC.", "",
          "| Student | Comparison | Balanced accuracy | A AUC | Macro AUC |", "| --- | --- | --- | --- | --- |"]
    for e in STUD:
        for k in ("vit_minus_plain", "cnn_minus_plain", "vit_minus_cnn"):
            v = R["secondary"][e][f"ens9_{k}"]
            L.append(f"| {e} | {k.replace('_', ' ')} | {ci(v['bacc'])} | {ci(v['A_auc'])} | {ci(v['macro'])} |")
    L += ["", "9-seed ensembles: test metrics and two-tier triage (thresholds re-chosen on validation).", "",
          "| Student | Arm | Balanced accuracy (95% CI) | A AUC | Macro AUC | Pneumonia missed / 387 | Bacterial not urgent / 240 | Normal flagged / 231 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for e in STUD:
        for arm in ("plain", "vit", "cnn"):
            v = R["secondary"][e][f"ens9_{arm}"]
            t = v["two_tier"]
            L.append(f"| {e} | {arm} | {pc(v['test']['balanced_accuracy'])} ({pc(v['ci']['balanced_accuracy'][0])}-"
                     f"{pc(v['ci']['balanced_accuracy'][1])}) | {pc(v['test']['A_auc'])} | {pc(v['test']['macro_auc'])} | "
                     f"{t['flagged_any']['missed']} | {t['by_class_tier'][1][1] + t['by_class_tier'][1][2]} | "
                     f"{t['by_class_tier'][0][0] + t['by_class_tier'][0][1]} |")
    if "int8" in R:
        L += ["", f"INT8 (static, CPU) of {INT8_EXP}, 9-seed ensembles.", "",
              "| Arm | Agreement mean (min) | Single INT8 models: balanced accuracy mean +/- SD | 9-seed INT8 ensemble: balanced accuracy (95% CI) | A AUC | Missed / not urgent / normal flagged |",
              "| --- | --- | --- | --- | --- | --- |"]
        for arm, v in R["int8"].items():
            t = v["two_tier"]
            L.append(f"| {arm} | {pc(v['agreement_mean'])} ({pc(v['agreement_min'])}) | {pc(v['single_bacc_mean'])} +/- "
                     f"{pc(v['single_bacc_sd'])} | {pc(v['test']['balanced_accuracy'])} "
                     f"({pc(v['ci']['balanced_accuracy'][0])}-{pc(v['ci']['balanced_accuracy'][1])}) | {pc(v['test']['A_auc'])} | "
                     f"{t['flagged_any']['missed']} / {t['by_class_tier'][1][1] + t['by_class_tier'][1][2]} / "
                     f"{t['by_class_tier'][0][0] + t['by_class_tier'][0][1]} |")
    out = ROOT / "reports" / f"pcxr_distill_replicate_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "int8", "report"])
    a = ap.parse_args()
    {"train": cmd_train, "int8": cmd_int8, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

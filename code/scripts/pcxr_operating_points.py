"""Operating points for the D-040 pediatric CXR models, set on validation for high sensitivity (D-041).

Owner's goal (2026-11-26): do not miss children who need attention; false positives are acceptable. Two screening
questions, both read off the 3-class softmax of the 3-seed ensemble (scripts/pcxr_finetune.py runs, selected epochs):
  pneumonia   flag = P(bacterial) + P(viral) >= t      positives: bacterial + viral; negatives: normal
  bacterial   flag = P(bacterial) >= t, over ALL images positives: bacterial;         negatives: normal + viral
Rules (fixed before the test set was looked at):
  current     argmax of the softmax (what D-040 reports): pneumonia flagged when argmax != normal; bacterial when
              argmax == bacterial
  sens>=X     t = the highest threshold whose validation sensitivity is >= X (X = 95, 98, 99, 100%), i.e. the best
              validation specificity that keeps the target; then applied unchanged to test
  youden      t maximising validation sensitivity + specificity
Test: counts of missed positives and false alarms, sensitivity / specificity with 95% patient-group bootstrap CIs.

Adopted screen (owner 2026-11-26, "go with the two-tier screen"; D-041). Thresholds from validation only:
  t1 = pneumonia threshold of rule sens>=99, t2 = bacterial threshold of rule sens>=95
  urgent     P(bacterial) >= t2                        (likely bacterial: immediate attention)
  attention  not urgent and P(bacterial) + P(viral) >= t1   (pneumonia suspected)
  clear      otherwise
Reported per model: test children by true class x tier, pneumonia children left "clear" (missed by the screen),
bacterial children not "urgent", normal children flagged (urgent or attention), with patient-group bootstrap CIs.

    python scripts/pcxr_operating_points.py   # writes reports/pcxr_operating_points_<stamp>.md (+ .json)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_finetune as f  # noqa: E402

ROOT = f.ROOT
TARGETS = (0.95, 0.98, 0.99, 1.0)


def ens(exp):
    runs = [json.loads(p.read_text()) for p in sorted((f.RUNS / exp).glob("s*.json"))]
    if len(runs) < 3:
        return None
    return np.mean([r["val_probs"] for r in runs], 0), np.mean([r["test_probs"] for r in runs], 0)


def scores(P, q):
    return P[:, 1] + P[:, 2] if q == "pneumonia" else P[:, 1]


def positives(y, q):
    return y != 0 if q == "pneumonia" else y == 1


def argmax_flag(P, q):
    a = P.argmax(1)
    return a != 0 if q == "pneumonia" else a == 1


def thr_for_sens(s, pos, target):
    # flag = s >= t; the largest t with sensitivity >= target is the k-th largest positive score, k = ceil(target*n)
    sp = np.sort(s[pos])[::-1]
    k = int(np.ceil(target * len(sp) - 1e-9))
    return float(sp[k - 1])


def youden(s, pos):
    best, bt = -1, 0.5
    for t in np.unique(s):
        fl = s >= t
        j = fl[pos].mean() + (~fl[~pos]).mean()
        if j > best:
            best, bt = j, float(t)
    return bt


def summarise(fl, pos, groups, n=2000):
    rng = np.random.default_rng(0)
    ug, inv = np.unique(groups, return_inverse=True)
    mem = [np.nonzero(inv == i)[0] for i in range(len(ug))]
    se, sp = [], []
    for _ in range(n):
        idx = np.concatenate([mem[i] for i in rng.integers(0, len(ug), len(ug))])
        se.append(fl[idx][pos[idx]].mean())
        sp.append((~fl[idx][~pos[idx]]).mean())
    return {"missed": int((~fl[pos]).sum()), "n_pos": int(pos.sum()), "false_alarms": int(fl[~pos].sum()),
            "n_neg": int((~pos).sum()), "sensitivity": float(fl[pos].mean()), "specificity": float((~fl[~pos]).mean()),
            "sens_ci": [float(np.percentile(se, 2.5)), float(np.percentile(se, 97.5))],
            "spec_ci": [float(np.percentile(sp, 2.5)), float(np.percentile(sp, 97.5))],
            "flagged_fraction": float(fl.mean())}


def main():
    _, y, split, g = f.load_split()
    va, te = np.nonzero(split == "val")[0], np.nonzero(split == "test")[0]
    R = {}
    for exp in f.EXPS:
        e = ens(exp)
        if e is None:
            continue
        Pv, Pt = e
        R[exp] = {}
        for q in ("pneumonia", "bacterial"):
            sv, st = scores(Pv, q), scores(Pt, q)
            pv, pt = positives(y[va], q), positives(y[te], q)
            rules = {"current": (None, argmax_flag(Pv, q), argmax_flag(Pt, q))}
            for tg in TARGETS:
                t = thr_for_sens(sv, pv, tg)
                rules[f"sens>={int(tg * 100)}"] = (t, sv >= t, st >= t)
            t = youden(sv, pv)
            rules["youden"] = (t, sv >= t, st >= t)
            R[exp][q] = {r: {"threshold": t, "val_sensitivity": float(fv[pv].mean()),
                             "val_specificity": float((~fv[~pv]).mean()), "test": summarise(ft, pt, g[te])}
                         for r, (t, fv, ft) in rules.items()}
    T = {}
    for exp in R:
        Pv, Pt = ens(exp)
        t1, t2 = R[exp]["pneumonia"]["sens>=99"]["threshold"], R[exp]["bacterial"]["sens>=95"]["threshold"]
        yt = y[te]
        urgent = Pt[:, 1] >= t2
        attn = ~urgent & (Pt[:, 1] + Pt[:, 2] >= t1)
        tier = np.where(urgent, 2, np.where(attn, 1, 0))  # 0 clear, 1 attention, 2 urgent
        T[exp] = {"t1": t1, "t2": t2,
                  "by_class_tier": [[int(((yt == c) & (tier == k)).sum()) for k in (2, 1, 0)] for c in range(3)],
                  "flagged_any": summarise(tier > 0, yt != 0, g[te]), "urgent": summarise(tier == 2, yt == 1, g[te])}
    R["_two_tier"] = T
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"pcxr_operating_points_{stamp}.json").write_text(json.dumps(R, indent=1))
    pc = lambda x: f"{100 * x:.1f}"
    L = ["# Pediatric CXR: high-sensitivity operating points (D-041)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_operating_points.py`. Rules: the script's "
         "docstring. Thresholds set on validation (572 images) and applied unchanged to test (618 images: 387 "
         "pneumonia of which 240 bacterial, 231 normal). 3-seed ensembles of the D-040 models; 95% patient-group "
         "bootstrap CIs.", ""]
    qn = {"pneumonia": "Any pneumonia vs normal (positives 387, negatives 231)",
          "bacterial": "Bacterial pneumonia vs everything else (positives 240, negatives 378)"}
    for q in ("pneumonia", "bacterial"):
        L += [f"## {qn[q]}", "", "| Model | Rule | Threshold | Val sens / spec | Test missed | Test false alarms | "
              "Test sensitivity | Test specificity |", "| " + " | ".join(["---"] * 8) + " |"]
        for exp, v in R.items():
            if exp.startswith("_"):
                continue
            for r, m in v[q].items():
                t = m["test"]
                L.append(f"| {exp} | {r} | {'' if m['threshold'] is None else format(m['threshold'], '.4f')} | "
                         f"{pc(m['val_sensitivity'])} / {pc(m['val_specificity'])} | {t['missed']} / {t['n_pos']} | "
                         f"{t['false_alarms']} / {t['n_neg']} | {pc(t['sensitivity'])} ({pc(t['sens_ci'][0])}-"
                         f"{pc(t['sens_ci'][1])}) | {pc(t['specificity'])} ({pc(t['spec_ci'][0])}-{pc(t['spec_ci'][1])}) |")
        L.append("")
    L += ["## Adopted two-tier screen (D-041)", "",
          "Rows per model: test children by true class; columns: urgent / attention / clear. Missed = pneumonia "
          "children left clear; bacterial not urgent = bacterial children in attention or clear.", "",
          "| Model | t1 / t2 | Normal (231): U / A / C | Bacterial (240): U / A / C | Viral (147): U / A / C | "
          "Pneumonia missed (sens) | Bacterial not urgent (sens) | Normal flagged (spec) |", "| " + " | ".join(["---"] * 8) + " |"]
    for exp, v in T.items():
        n_, b_, v_ = v["by_class_tier"]
        fa, ur = v["flagged_any"], v["urgent"]
        L.append(f"| {exp} | {v['t1']:.3f} / {v['t2']:.3f} | {' / '.join(map(str, n_))} | {' / '.join(map(str, b_))} | "
                 f"{' / '.join(map(str, v_))} | {fa['missed']} ({pc(fa['sensitivity'])}, {pc(fa['sens_ci'][0])}-"
                 f"{pc(fa['sens_ci'][1])}) | {b_[1] + b_[2]} ({pc(b_[0] / 240)}) | {n_[0] + n_[1]} "
                 f"({pc(fa['specificity'])}) |")
    L.append("")
    out = ROOT / "reports" / f"pcxr_operating_points_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

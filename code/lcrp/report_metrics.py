"""Reporting-standard metrics (D-018) from a predictions CSV.

    python -m lcrp.report_metrics runs/cv/<run>/oof_predictions.csv
    python -m lcrp.report_metrics runs/2c-conv/<run>/test_predictions.csv --no-normal

Input: the CSV written by lcrp.train (test_predictions.csv) or lcrp.cv (oof_predictions.csv), with columns
path, true, pred, p_<class>... . Prints a Markdown table and, with --out, writes it to a file (refuses to overwrite).

Per class (one-vs-rest) and macro-averaged:
- AUC with a 95% bootstrap CI (resampling images, --boot repeats, seed 0);
- sensitivity and specificity of the predicted class (argmax) with 95% Clopper-Pearson CIs;
- sensitivity at 90% specificity (threshold on the class probability, from the ROC curve).
Overall: accuracy (Clopper-Pearson CI), macro F1, and the paper-style mean one-vs-rest accuracy (labelled as such).
--no-normal drops images whose true class is normal and renormalises probabilities over the remaining classes.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def sens_at_spec(y_bin, score, spec=0.90):
    fpr, tpr, _ = roc_curve(y_bin, score)
    ok = fpr <= 1 - spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def load(path: Path, drop_normal: bool):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    classes = [c[2:] for c in rows[0] if c.startswith("p_")]
    if drop_normal and "normal" in classes:
        rows = [r for r in rows if r["true"] != "normal"]
        classes = [c for c in classes if c != "normal"]
    P = np.array([[float(r[f"p_{c}"]) for c in classes] for r in rows])
    P = P / P.sum(1, keepdims=True)
    y = np.array([classes.index(r["true"]) for r in rows])
    pred = P.argmax(1)
    return classes, y, pred, P


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--no-normal", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    classes, y, pred, P = load(args.predictions, args.no_normal)
    n, C = len(y), len(classes)
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, n, n) for _ in range(args.boot)]

    lines = [f"Predictions: `{args.predictions.as_posix()}`" + ("  (normal excluded)" if args.no_normal else ""),
             f"Images: {n}. Classes: {', '.join(classes)}. Bootstrap repeats: {args.boot}.", "",
             "| Class | n | AUC (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | Sens. at 90% spec. |",
             "| --- | --- | --- | --- | --- | --- |"]
    aucs, sens, specs, s90 = [], [], [], []
    boot_auc = np.full((args.boot, C), np.nan)
    for c in range(C):
        yb = (y == c).astype(int)
        auc = roc_auc_score(yb, P[:, c]) if 0 < yb.sum() < n else float("nan")
        for b, ii in enumerate(idx):
            if 0 < yb[ii].sum() < n:
                boot_auc[b, c] = roc_auc_score(yb[ii], P[ii, c])
        lo, hi = np.nanpercentile(boot_auc[:, c], [2.5, 97.5])
        tp = int(((pred == c) & (y == c)).sum()); pos = int(yb.sum())
        tn = int(((pred != c) & (y != c)).sum()); neg = n - pos
        se, sp = tp / pos if pos else float("nan"), tn / neg if neg else float("nan")
        se_ci, sp_ci = clopper_pearson(tp, pos), clopper_pearson(tn, neg)
        s = sens_at_spec(yb, P[:, c])
        aucs.append(auc); sens.append(se); specs.append(sp); s90.append(s)
        lines.append(f"| {classes[c]} | {pos} | {auc:.3f} ({lo:.3f}-{hi:.3f}) | {se*100:.1f} ({se_ci[0]*100:.1f}-{se_ci[1]*100:.1f}) "
                     f"| {sp*100:.1f} ({sp_ci[0]*100:.1f}-{sp_ci[1]*100:.1f}) | {s*100:.1f} |")
    mlo, mhi = np.nanpercentile(np.nanmean(boot_auc, 1), [2.5, 97.5])
    lines.append(f"| **macro** | {n} | {np.nanmean(aucs):.3f} ({mlo:.3f}-{mhi:.3f}) | {np.nanmean(sens)*100:.1f} | "
                 f"{np.nanmean(specs)*100:.1f} | {np.nanmean(s90)*100:.1f} |")
    k = int((pred == y).sum()); acc_ci = clopper_pearson(k, n)
    ovr = np.mean([((pred == c) == (y == c)).mean() for c in range(C)])
    lines += ["", f"Accuracy: {k/n*100:.1f}% (95% CI {acc_ci[0]*100:.1f}-{acc_ci[1]*100:.1f}). "
              f"Macro F1: {f1_score(y, pred, average='macro')*100:.1f}. "
              f"Mean one-vs-rest accuracy (paper-style, not plain accuracy): {ovr*100:.1f}.", ""]
    text = "\n".join(lines)
    print(text)
    if args.out:
        if args.out.exists():
            raise SystemExit(f"{args.out} exists; not overwriting.")
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

"""Score predictions (lcrp.predict output) under the fixed protocol docs/external_eval_protocol.md (D-028).

    python -m lcrp.evaluate --pred <dir>/pred_ensemble.csv --seed-preds <dir>/pred_<run>.csv ... \
        --task kaggle4 --prior-from runs/final/<run> [--compare <other dir>/pred_ensemble.csv] --out <file stem>

Tasks:
  kaggle4           4-class metrics and cancer-only 3-class metrics (labels are the model's class names).
  cancer3           3-class cancer metrics only; --label-map maps dataset labels to cancer classes or 'exclude'.
  normal_vs_cancer  score s = 1 - p(normal); --label-map maps dataset labels to 'positive', 'negative' or 'report'
                    (reported separately, e.g. benign).
Decision rules: tau = 0 (argmax, primary) and tau = 1 (logit adjustment by the training prior, secondary).
CIs: percentile bootstrap over --group-col (2,000 resamples). --compare gives paired differences (this model minus the
other) with group-bootstrap CIs. Writes <out>.md and <out>.json; refuses to overwrite.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CLASSES = ["adenocarcinoma", "large_cell", "normal", "squamous_cell"]
CANCER = ["adenocarcinoma", "large_cell", "squamous_cell"]


def ece(y, P, bins=10):
    conf, pred = P.max(1), P.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def multiclass(y, P, names):
    """y: int labels into names; P: probabilities over names (rows sum to 1)."""
    K = len(names)
    pred = P.argmax(1)
    out = {"n": int(len(y)), "accuracy": float((pred == y).mean())}
    sens, spec, f1 = [], [], []
    for k, c in enumerate(names):
        tp = ((pred == k) & (y == k)).sum(); fn = ((pred != k) & (y == k)).sum()
        fp = ((pred == k) & (y != k)).sum(); tn = ((pred != k) & (y != k)).sum()
        se = tp / (tp + fn) if tp + fn else np.nan; sp = tn / (tn + fp) if tn + fp else np.nan
        pr = tp / (tp + fp) if tp + fp else 0.0
        f = 2 * pr * se / (pr + se) if (pr + se) and not np.isnan(se) else 0.0
        out[f"sens_{c}"], out[f"spec_{c}"] = float(se), float(sp)
        try:
            out[f"auc_{c}"] = float(roc_auc_score(y == k, P[:, k]))
        except ValueError:
            out[f"auc_{c}"] = np.nan
        sens.append(se); spec.append(sp); f1.append(f)
    out["balanced_accuracy"] = float(np.nanmean(sens))
    out["macro_f1"] = float(np.mean(f1))
    out["macro_auc"] = float(np.nanmean([out[f"auc_{c}"] for c in names]))
    Pc = np.clip(P, 1e-12, 1)
    out["log_loss"] = float(-np.log(Pc[np.arange(len(y)), y]).mean())
    out["brier"] = float(((P - np.eye(K)[y]) ** 2).sum(1).mean())
    out["ece"] = float(ece(y, P))
    return out


def adjust(P, prior, tau):
    if tau == 0:
        return P
    Q = P / np.asarray(prior) ** tau
    return Q / Q.sum(1, keepdims=True)


def score(df, task, prior, tau, label_map):
    P4 = df[[f"p_{c}" for c in CLASSES]].to_numpy(float)
    res = {}
    if task in ("kaggle4", "cancer3"):
        lab = df["label"].map(label_map) if label_map else df["label"]
        keep = lab.isin(CLASSES).to_numpy()
        if task == "kaggle4":
            y4 = lab[keep].map(CLASSES.index).to_numpy()
            res["all4"] = multiclass(y4, adjust(P4[keep], prior, tau), CLASSES)
        canc = keep & lab.isin(CANCER).to_numpy()
        idx = [CLASSES.index(c) for c in CANCER]
        P3 = adjust(P4[canc], prior, tau)[:, idx]
        z = P3.sum(1, keepdims=True)
        # a slice called normal with certainty can have all three cancer probabilities rounded to 0 in the CSV
        # (0/0); such rows get the uniform 1/3, the limit of the renormalised cancer distribution (fix 2026-11-25)
        P3 = np.where(z > 0, P3 / np.where(z > 0, z, 1), 1 / len(CANCER))
        y3 = lab[canc].map(CANCER.index).to_numpy()
        res["cancer3"] = multiclass(y3, P3, CANCER)
        res["cancer3"]["called_normal"] = float((adjust(P4[canc], prior, tau).argmax(1) == CLASSES.index("normal")).mean())
    else:
        lab = df["label"].map(label_map)
        Pa = adjust(P4, prior, tau)
        s = 1 - Pa[:, CLASSES.index("normal")]
        called = Pa.argmax(1) != CLASSES.index("normal")
        m = lab.isin(["positive", "negative"]).to_numpy()
        yb = (lab[m] == "positive").to_numpy()
        tp = (called[m] & yb).sum(); fn = (~called[m] & yb).sum(); tn = (~called[m] & ~yb).sum(); fp = (called[m] & ~yb).sum()
        r = {"n": int(m.sum()), "n_pos": int(yb.sum()), "n_neg": int((~yb).sum()),
             "auc": float(roc_auc_score(yb, s[m])) if 0 < yb.sum() < m.sum() else np.nan,
             "sensitivity": float(tp / (tp + fn)) if tp + fn else np.nan,
             "specificity": float(tn / (tn + fp)) if tn + fp else np.nan}
        r["balanced_accuracy"] = float(np.nanmean([r["sensitivity"], r["specificity"]]))
        sc = np.clip(s[m], 1e-12, 1 - 1e-12)
        r["log_loss"] = float(-(yb * np.log(sc) + (~yb) * np.log(1 - sc)).mean())
        r["brier"] = float(((sc - yb) ** 2).mean())
        rep = (lab == "report").to_numpy()
        if rep.any():
            r["report_n"] = int(rep.sum()); r["report_called_cancer"] = float(called[rep].mean())
        res["normal_vs_cancer"] = r
    return res


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def patient_level(df, col):
    pc = [f"p_{c}" for c in CLASSES]
    g = df.groupby(col)
    out = g[pc].mean().reset_index()
    out["label"] = g["label"].agg(lambda s: s.mode().iloc[0]).values
    return out


def bootstrap(df, group, fn, B, rng):
    gids = df[group].unique()
    by = {k: v for k, v in df.groupby(group)}
    vals = []
    for _ in range(B):
        pick = rng.choice(gids, len(gids), replace=True)
        d = pd.concat([by[k] for k in pick], ignore_index=True)
        try:
            vals.append(flat(fn(d)))
        except ValueError:
            continue
    return pd.DataFrame(vals)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--seed-preds", type=Path, nargs="*", default=[])
    ap.add_argument("--task", choices=["kaggle4", "cancer3", "normal_vs_cancer"], required=True)
    ap.add_argument("--label-map", default="", help="comma list dataset_label=target, e.g. A=adenocarcinoma,B=exclude")
    ap.add_argument("--group-col", default="group")
    ap.add_argument("--patient-col", default="", help="also report patient-level results (mean probabilities)")
    ap.add_argument("--prior-from", type=Path, required=True, help="an lcrp.final run (training class prior)")
    ap.add_argument("--compare", type=Path, default=None, help="another model's pred_ensemble.csv (same images)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--title", default="")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    for suf in (".md", ".json"):
        if args.out.with_suffix(suf).exists():
            raise SystemExit(f"{args.out.with_suffix(suf)} exists; not overwriting")
    cfg = json.loads((args.prior_from / "config.json").read_text(encoding="utf-8"))
    prior = [cfg["prior"][c] for c in CLASSES]
    lmap = dict(kv.split("=") for kv in args.label_map.split(",")) if args.label_map else None
    df = pd.read_csv(args.pred)
    rng = np.random.default_rng(args.seed)
    result = {"pred": str(args.pred), "task": args.task, "prior": prior, "label_map": lmap, "levels": {}}
    lines = [f"# {args.title or 'Evaluation'}", "",
             f"Protocol `docs/external_eval_protocol.md`. Predictions `{args.pred}`. Task `{args.task}`. "
             f"95% CIs: bootstrap over `{args.group_col}` ({args.boot} resamples). Primary rule tau = 0 (argmax); "
             "secondary tau = 1 (logit adjustment by the training prior).", ""]
    levels = [("slice", df, args.group_col)]
    if args.patient_col:
        pdf = patient_level(df, args.patient_col)
        levels.append(("patient", pdf, args.patient_col))
    other = pd.read_csv(args.compare) if args.compare is not None else None
    for level, d, grp in levels:
        for tau in (0, 1):
            fn = lambda x, t=tau: score(x, args.task, prior, t, lmap)
            point = flat(fn(d))
            bs = bootstrap(d, grp, fn, args.boot, rng)
            ci = {k: (float(bs[k].quantile(0.025)), float(bs[k].quantile(0.975))) for k in point if k in bs}
            seeds = [flat(score(pd.read_csv(p) if level == "slice" else patient_level(pd.read_csv(p), args.patient_col),
                                args.task, prior, tau, lmap)) for p in args.seed_preds]
            key = f"{level}_tau{tau}"
            result["levels"][key] = {"point": point, "ci": ci,
                                     "seed_mean": {k: float(np.nanmean([s[k] for s in seeds])) for k in point} if seeds else {},
                                     "seed_sd": {k: float(np.nanstd([s[k] for s in seeds], ddof=1)) for k in point} if len(seeds) > 1 else {}}
            lines += [f"## {level} level, tau = {tau}", "",
                      "| Metric | Ensemble | 95% CI | Single seeds (mean ± SD) |", "| --- | --- | --- | --- |"]
            for k, v in point.items():
                c = ci.get(k, (np.nan, np.nan))
                sm = result["levels"][key]["seed_mean"].get(k, np.nan); sd = result["levels"][key]["seed_sd"].get(k, np.nan)
                lines.append(f"| {k} | {v:.3f} | {c[0]:.3f}-{c[1]:.3f} | {sm:.3f} ± {sd:.3f} |")
            lines.append("")
            if other is not None and level == "slice":
                assert list(other["path"]) == list(df["path"]), "compare: image lists differ"
                both = df.copy()
                for c in CLASSES:
                    both[f"q_{c}"] = other[f"p_{c}"].values

                def diff(x, t=tau):
                    a = flat(score(x, args.task, prior, t, lmap))
                    y = x.copy()
                    for c in CLASSES:
                        y[f"p_{c}"] = y[f"q_{c}"]
                    b = flat(score(y, args.task, prior, t, lmap))
                    return {k: a[k] - b[k] for k in a}
                dpt = diff(both)
                dbs = bootstrap(both, grp, diff, args.boot, rng)
                result["levels"][key]["compare"] = {"other": str(args.compare), "diff": dpt,
                                                    "ci": {k: (float(dbs[k].quantile(0.025)), float(dbs[k].quantile(0.975))) for k in dpt}}
                lines += [f"Paired difference vs `{args.compare}` (this minus other), tau = {tau}:", "",
                          "| Metric | Difference | 95% CI |", "| --- | --- | --- |"]
                for k in dpt:
                    c = result["levels"][key]["compare"]["ci"][k]
                    lines.append(f"| {k} | {dpt[k]:+.3f} | {c[0]:+.3f} to {c[1]:+.3f} |")
                lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))
    print("wrote", args.out.with_suffix(".md"))


if __name__ == "__main__":
    main()

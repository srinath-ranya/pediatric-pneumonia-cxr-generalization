"""Full analysis of the grouped-CV runs (D-015, D-018): curves, convergence, metrics, calibration, cost.

    python -m lcrp.cv_report                          # all D-013 / s6 runs in runs/cv
    python -m lcrp.cv_report --cost reports/model_cost_<stamp>.csv --boot 2000

Runs are grouped by (model, recipe, epochs) from each run's config.json. Recipes:
  D-013: adam_then_sgd, constant lr, no weight decay, no label smoothing, no class weights;
  s6:    adam only, cosine, weight decay 5e-4, no label smoothing, no class weights.
Runs with other settings (the ResNet50 search s1-s5) and incomplete runs (no summary.json) are skipped and listed.
If a (model, recipe, epochs, seed) appears twice, the later run is used and the earlier one listed.

Per group (normally 3 seeds x 5 folds = 15 fold-runs):
- curves vs epoch: training loss (running, train mode, with augmentation), held-out loss, training accuracy,
  held-out accuracy, held-out macro F1, learning rate; mean +- sd over fold-runs and every fold-run drawn thin;
- convergence: final and minimum held-out loss (and epoch of the minimum), rise of held-out loss after its minimum,
  train-held-out accuracy gap, last-5-epoch held-out accuracy mean, sd and slope, epoch reaching 95% of the final
  accuracy, collapses (final held-out accuracy >= 10 points below the fold-run's best);
- performance per seed, then mean +- sd over seeds: accuracy (fold mean), worst fold, pooled out-of-fold accuracy with
  Clopper-Pearson CI, macro F1, cancer-only accuracy (normal images excluded, renormalised), macro one-vs-rest AUC with
  bootstrap CI, per-class AUC / sensitivity / specificity (Clopper-Pearson) / sensitivity at 90% specificity,
  log loss, Brier score, expected calibration error (10 bins);
- confusion matrix summed over seeds; paired D-013 vs s6 per seed; training seconds per epoch (GPU);
- with --cost: parameters, GFLOPs, CPU latency next to accuracy, plus an accuracy-vs-GFLOPs plot.
Writes reports/cv_full_<stamp>.md, reports/cv_full_<stamp>_metrics.csv, reports/cv_full_<stamp>_curves.csv
(epoch-wise means) and figures in reports/figures/cv_full_<stamp>_*.png. Never overwrites.
"""

from __future__ import annotations

import argparse
import re
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve

CURVE_COLS = ["train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1", "lr"]
NAMES = {"alexnet": "AlexNet", "resnet50": "ResNet-50", "vgg16": "VGG16", "resnet18": "ResNet-18",
         "densenet121": "DenseNet-121", "efficientnet_b0": "EfficientNet-B0", "mobilenet_v3_large": "MobileNetV3-L",
         "mobilenet_v3_small": "MobileNetV3-S", "squeezenet1_1": "SqueezeNet 1.1", "vit_tiny": "ViT-Tiny",
         "deit_small": "DeiT-Small"}
PAPER = ("alexnet", "resnet50", "vgg16")


def name(model: str) -> str:
    return NAMES.get(model, model)


def recipe_of(c: dict) -> str | None:
    """'D-013' or 's6' for the two named recipes, otherwise a descriptive label such as 'adam-lr0.001-cosine-wd0.0005'.
    None for debugging runs (subset of folds)."""
    wd, ls, cw = float(c.get("weight_decay", 0)), float(c.get("label_smoothing", 0)), bool(c.get("class_weights"))
    if c.get("only_folds"):
        return None
    lr = float(c.get("adam_lr", 1e-4))
    if not ls and not cw:
        if (c["optimizer"] == "adam_then_sgd" and c["schedule"] == "constant" and wd == 0
                and c.get("switch_epoch") in (None, "None") and abs(lr - 1e-4) < 1e-12):
            return "D-013"
        if c["optimizer"] == "adam" and c["schedule"] == "cosine" and abs(wd - 5e-4) < 1e-12 and abs(lr - 1e-4) < 1e-12:
            return "s6"
    lr_txt = f"lr{lr:g}" if c["optimizer"] != "sgd" else f"sgdlr{float(c.get('sgd_lr', 1e-3)):g}"
    lab = f"{c['optimizer']}-{lr_txt}-{c['schedule']}-wd{wd:g}"
    return lab + (f"-ls{ls:g}" if ls else "") + ("-cw" if cw else "")


def clopper(k, n, a=0.05):
    if n == 0:
        return float("nan"), float("nan")
    return (0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1)),
            1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k)))


def load_oof(run: Path):
    rows = list(csv.DictReader(open(run / "oof_predictions.csv", encoding="utf-8")))
    classes = [c[2:] for c in rows[0] if c.startswith("p_")]
    P = np.array([[float(r[f"p_{c}"]) for c in classes] for r in rows])
    P = P / P.sum(1, keepdims=True)
    y = np.array([classes.index(r["true"]) for r in rows])
    return classes, y, P


def ece(y, P, bins=10):
    conf, pred = P.max(1), P.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def seed_metrics(run: Path, boot: int, rng):
    classes, y, P = load_oof(run)
    n, C = len(y), len(classes)
    pred = P.argmax(1)
    out = {"n": n}
    k = int((pred == y).sum())
    out["pooled_acc"], (out["pooled_acc_lo"], out["pooled_acc_hi"]) = k / n, clopper(k, n)
    out["macro_f1"] = float(f1_score(y, pred, average="macro"))
    out["log_loss"] = float(-np.log(np.clip(P[np.arange(n), y], 1e-12, 1)).mean())
    out["brier"] = float(((P - np.eye(C)[y]) ** 2).sum(1).mean())
    out["ece"] = ece(y, P)
    idx = [rng.integers(0, n, n) for _ in range(boot)]
    boot_macro = np.full((boot, C), np.nan)
    for c, name in enumerate(classes):
        yb = (y == c).astype(int)
        out[f"auc_{name}"] = float(roc_auc_score(yb, P[:, c]))
        for b, ii in enumerate(idx):
            if 0 < yb[ii].sum() < n:
                boot_macro[b, c] = roc_auc_score(yb[ii], P[ii, c])
        tp, pos = int(((pred == c) & (y == c)).sum()), int(yb.sum())
        tn, neg = int(((pred != c) & (y != c)).sum()), n - int(yb.sum())
        out[f"sens_{name}"], out[f"spec_{name}"] = tp / pos, tn / neg
        out[f"sens_{name}_lo"], out[f"sens_{name}_hi"] = clopper(tp, pos)
        out[f"spec_{name}_lo"], out[f"spec_{name}_hi"] = clopper(tn, neg)
        fpr, tpr, _ = roc_curve(yb, P[:, c])
        out[f"s90_{name}"] = float(tpr[fpr <= 0.10].max())
    out["macro_auc"] = float(np.mean([out[f"auc_{c}"] for c in classes]))
    out["macro_auc_lo"], out["macro_auc_hi"] = (float(v) for v in np.nanpercentile(np.nanmean(boot_macro, 1), [2.5, 97.5]))
    for key in ("sens", "spec", "s90"):
        out[f"macro_{key}"] = float(np.mean([out[f"{key}_{c}"] for c in classes]))
    if "normal" in classes:  # cancer-only, renormalised over the three cancer classes
        keep = y != classes.index("normal")
        cc = [i for i, c in enumerate(classes) if c != "normal"]
        Pc = P[keep][:, cc]
        out["cancer_acc"] = float((Pc.argmax(1) == np.array([cc.index(t) for t in y[keep]])).mean())
    out["cm"] = confusion_matrix(y, pred, labels=list(range(C)))
    return classes, out


def fold_histories(run: Path):
    hs = []
    for f in sorted(run.glob("fold*_history.csv")):
        rows = list(csv.DictReader(open(f, encoding="utf-8")))
        hs.append({c: np.array([float(r[c]) for r in rows]) for c in CURVE_COLS + ["seconds"]})
    return hs


def convergence(hs):
    rows = []
    for h in hs:
        vl, va, ta = h["val_loss"], h["val_acc"], h["train_acc"]
        E = len(va)
        i_min = int(vl.argmin())
        last5 = va[-5:]
        reach = int(np.argmax(va >= 0.95 * va[-1])) + 1
        rows.append({"final_train_loss": h["train_loss"][-1], "final_val_loss": vl[-1], "min_val_loss": vl[i_min],
                     "min_val_epoch": i_min + 1, "val_loss_rise": vl[-1] - vl[i_min],
                     "gap": ta[-1] - va[-1], "final_train_acc": ta[-1], "last5_mean": last5.mean(),
                     "last5_sd": last5.std(), "last5_slope": np.polyfit(np.arange(5), last5, 1)[0],
                     "epoch95": reach, "best_val_acc": va.max(), "collapse": va.max() - va[-1] >= 0.10,
                     "sec_per_epoch": float(np.median(h["seconds"])), "epochs": E})
    return rows


def band(A, q):
    """Centre line and band: mean +- sd; for losses the geometric mean and geometric sd (drawn on a log axis)."""
    if "loss" in q:
        L = np.log(np.clip(A, 1e-6, None))
        m, s = L.mean(0), L.std(0)
        return np.exp(m), np.exp(m - s), np.exp(m + s)
    return A.mean(0), A.mean(0) - A.std(0), A.mean(0) + A.std(0)


def verdict(hs, last=10):
    """Slopes over the last `last` epochs of the mean held-out accuracy (points/epoch) and log geometric-mean loss."""
    E = min(len(h["val_acc"]) for h in hs)
    va = np.stack([h["val_acc"][:E] for h in hs]).mean(0)[-last:] * 100
    lv = np.log(np.clip(np.stack([h["val_loss"][:E] for h in hs]), 1e-6, None)).mean(0)[-last:]
    slope = float(np.polyfit(np.arange(last), va, 1)[0])
    lslope = float(np.polyfit(np.arange(last), lv, 1)[0])
    if slope > 0.2:
        v = "NOT converged (held-out accuracy still rising)"
    elif slope < -0.2:
        v = "degrading late (held-out accuracy falling)"
    else:
        v = "plateaued"
    return slope, lslope, v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/cv"))
    ap.add_argument("--cost", type=Path, help="model_cost_*.csv from lcrp.measure")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out-dir", type=Path, default=Path("reports"))
    ap.add_argument("--model-regex", default=".*", help="only models whose name matches (re.search)")
    ap.add_argument("--recipe-regex", default=r"^(D-013|s6)$", help="only recipes whose label matches (re.fullmatch)")
    ap.add_argument("--run-regex", default=".*", help="only run folders whose name matches (re.search)")
    ap.add_argument("--name", default="cv_full", help="output file prefix")
    ap.add_argument("--title", default="Grouped-CV results: full analysis")
    args = ap.parse_args()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    base = f"{args.name}_{stamp}"

    groups, skipped, replaced = defaultdict(dict), [], []
    for run in sorted(p for p in args.runs_dir.iterdir() if p.is_dir() and (p / "config.json").exists()):
        c = json.load(open(run / "config.json", encoding="utf-8"))
        if not (run / "summary.json").exists():
            skipped.append((run.name, "incomplete (no summary.json)"))
            continue
        if not re.search(args.model_regex, c["model"]) or not re.search(args.run_regex, run.name):
            continue
        r = recipe_of(c)
        if r is None or not re.fullmatch(args.recipe_regex, r):
            skipped.append((run.name, f"recipe {r} not selected"))
            continue
        if c["model"] == "alexnet" and int(c["epochs"]) != 100:
            skipped.append((run.name, "AlexNet at 30 epochs (not converged; 100-epoch runs used)"))
            continue
        key = (c["model"], r, int(c["epochs"]), bool(c["pretrained"]))
        sd = int(c["seed"])
        if sd in groups[key]:
            replaced.append((groups[key][sd].name, run.name))
        groups[key][sd] = run
    frozen = sorted(p for p in args.runs_dir.iterdir() if p.is_dir() and "_frozen-" in p.name and (p / "summary.json").exists())

    cost = {}
    if args.cost:
        for r in csv.DictReader(open(args.cost, encoding="utf-8")):
            cost[r.get("model") or r.get("Model")] = r

    rng = np.random.default_rng(0)
    order = sorted(groups, key=lambda k: (k[0] not in PAPER, k[0], k[1]))
    res, curves_out = {}, []
    for key in order:
        seeds = groups[key]
        runs = [seeds[s] for s in sorted(seeds)]
        per_seed, hs_all, fold_accs, conv = [], [], [], []
        for run in runs:
            classes, m = seed_metrics(run, args.boot, rng)
            s = json.load(open(run / "summary.json", encoding="utf-8"))
            m["acc"] = float(np.mean([f["acc"] for f in s["folds"]]))
            m["fold_sd"] = float(np.std([f["acc"] for f in s["folds"]], ddof=1))
            fold_accs += [f["acc"] for f in s["folds"]]
            per_seed.append(m)
            hs = fold_histories(run)
            hs_all += hs
            conv += convergence(hs)
        res[key] = {"runs": runs, "seeds": sorted(seeds), "classes": classes, "per_seed": per_seed, "hs": hs_all,
                    "conv": conv, "worst_fold": min(fold_accs), "cm": sum(m["cm"] for m in per_seed)}
        E = min(len(h["val_acc"]) for h in hs_all)
        for col in CURVE_COLS:
            A = np.stack([h[col][:E] for h in hs_all])
            for e in range(E):
                curves_out.append([name(key[0]), key[1], e + 1, col, A[:, e].mean(), A[:, e].std()])

    # ---- metrics CSV
    scalar = ["acc", "fold_sd", "pooled_acc", "macro_f1", "cancer_acc", "macro_auc", "macro_auc_lo", "macro_auc_hi",
              "macro_sens", "macro_spec", "macro_s90", "log_loss", "brier", "ece"]
    with open(args.out_dir / f"{base}_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        cls_cols = [f"{k}_{c}" for c in res[order[0]]["classes"] for k in ("auc", "sens", "spec", "s90")]
        w.writerow(["model", "recipe", "epochs", "seed", "run"] + scalar + cls_cols)
        for key in order:
            for sd, run, m in zip(res[key]["seeds"], res[key]["runs"], res[key]["per_seed"]):
                w.writerow([key[0], key[1], key[2], sd, run.name] + [f"{m.get(k, float('nan')):.4f}" for k in scalar]
                           + [f"{m[k]:.4f}" for k in cls_cols])
    with open(args.out_dir / f"{base}_curves.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "recipe", "epoch", "quantity", "mean", "sd"])
        w.writerows([r[:4] + [f"{r[4]:.5f}", f"{r[5]:.5f}"] for r in curves_out])

    def ms(key, k, pct=True):
        v = np.array([m[k] for m in res[key]["per_seed"]])
        f = 100 if pct else 1
        return f"{v.mean()*f:.1f} ± {v.std(ddof=1)*f:.1f}" if pct else f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"

    def label(key):
        return (f"{name(key[0])}" + (" (scratch)" if not key[3] else "") + (f", {key[2]} ep" if key[2] != 30 else ""))

    # ---- figures: curves per recipe (small multiples), with every fold-run thin
    figs = []
    recipes_present = sorted({k[1] for k in order}, key=lambda r: (r not in ("D-013", "s6"), r))
    for recipe, chunk_i, keys in [(r, i, ks[i:i + 16]) for r in recipes_present
                                  for ks in [[k for k in order if k[1] == r]] for i in range(0, len(ks), 16)]:
        if not keys:
            continue
        for qty_pair, tag in ((("train_loss", "val_loss"), "loss"), (("train_acc", "val_acc"), "acc")):
            ncol = 4
            nrow = int(np.ceil(len(keys) / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.2 * nrow), squeeze=False)
            for ax, key in zip(axes.flat, keys):
                for q, colr in zip(qty_pair, ("#1f77b4", "#d62728")):
                    E = min(len(h[q]) for h in res[key]["hs"])
                    A = np.stack([h[q][:E] for h in res[key]["hs"]])
                    x = np.arange(1, E + 1)
                    for row in A:
                        ax.plot(x, row, color=colr, alpha=0.12, lw=0.7)
                    c_, lo_, hi_ = band(A, q)
                    ax.plot(x, c_, color=colr, lw=2, label=("training" if q.startswith("train") else "held-out fold"))
                    ax.fill_between(x, lo_, hi_, color=colr, alpha=0.18)
                if tag == "loss":
                    ax.set_yscale("log")
                else:
                    ax.set_ylim(0.2, 1.01)
                sw = res[key]["hs"][0]["lr"]
                ch = np.where(np.diff(sw) != 0)[0]
                if recipe == "D-013" and len(ch):
                    ax.axvline(ch[0] + 1.5, color="grey", ls=":", lw=1)
                ax.set_title(f"{label(key)} ({len(res[key]['hs'])} fold-runs)", fontsize=9)
                ax.set_xlabel("epoch", fontsize=8)
                ax.tick_params(labelsize=7)
            for ax in list(axes.flat)[len(keys):]:
                ax.axis("off")
            axes.flat[0].legend(fontsize=7)
            fig.suptitle(f"Recipe {recipe}: {'cross-entropy loss (log scale)' if tag == 'loss' else 'accuracy'} vs epoch; "
                         "mean ± sd (loss: geometric) over seeds x folds, thin lines = individual fold-runs"
                         + ("; dotted = Adam->SGD switch" if recipe == "D-013" else ""), fontsize=10)
            fig.tight_layout()
            p = fig_dir / f"{base}_{re.sub(r'[^A-Za-z0-9.]+', '', recipe)}{'_' + str(chunk_i // 16 + 1) if chunk_i else ''}_{tag}.png"
            fig.savefig(p, dpi=130)
            plt.close(fig)
            figs.append(p)

    # recipe comparison of held-out loss and accuracy per model
    def find(mdl, recipe, ep):
        return next((k for k in order if k[0] == mdl and k[1] == recipe and k[2] == ep), None)
    both = [(k[0], k[2]) for k in order if k[1] == "D-013" and find(k[0], "s6", k[2])]  # same model, same epochs
    if both:
        fig, axes = plt.subplots(2, len(both), figsize=(3.3 * len(both), 6), squeeze=False)
        for j, (mdl, ep) in enumerate(both):
            for recipe, colr in (("D-013", "#7f7f7f"), ("s6", "#2ca02c")):
                key = find(mdl, recipe, ep)
                for i, q in enumerate(("val_loss", "val_acc")):
                    E = min(len(h[q]) for h in res[key]["hs"])
                    A = np.stack([h[q][:E] for h in res[key]["hs"]])
                    x = np.arange(1, E + 1)
                    c_, lo_, hi_ = band(A, q)
                    axes[i, j].plot(x, c_, color=colr, lw=1.8, label=recipe)
                    axes[i, j].fill_between(x, lo_, hi_, color=colr, alpha=0.2)
            axes[0, j].set_title(label(find(mdl, "s6", ep)), fontsize=9)
            axes[0, j].set_yscale("log")
            axes[1, j].set_ylim(0.2, 1.0)
            for i in range(2):
                axes[i, j].tick_params(labelsize=7)
        axes[0, 0].set_ylabel("held-out loss (log)")
        axes[1, 0].set_ylabel("held-out accuracy")
        axes[0, 0].legend(fontsize=7)
        fig.suptitle("D-013 vs s6: held-out loss (geometric mean ± sd) and accuracy (mean ± sd) vs epoch, 15 fold-runs", fontsize=10)
        fig.tight_layout()
        p = fig_dir / f"{base}_recipe_compare.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        figs.append(p)

    # confusion matrices
    fig, axes = plt.subplots(int(np.ceil(len(order) / 6)), 6, figsize=(17, 3 * int(np.ceil(len(order) / 6))), squeeze=False)
    cls = res[order[0]]["classes"]
    short = [c[:5] for c in cls]
    for ax, key in zip(axes.flat, order):
        cm = res[key]["cm"].astype(float)
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
        for i in range(len(cls)):
            for j in range(len(cls)):
                ax.text(j, i, f"{cmn[i, j]*100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(cls)), short, fontsize=6, rotation=45)
        ax.set_yticks(range(len(cls)), short, fontsize=6)
        ax.set_title(f"{name(key[0])} {key[1]}", fontsize=8)
    for ax in list(axes.flat)[len(order):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices (row-normalised %, true = rows), out-of-fold, summed over seeds", fontsize=10)
    fig.tight_layout()
    p = fig_dir / f"{base}_confusion.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    figs.append(p)

    # accuracy vs cost
    if cost:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for key in order:
            cr = cost.get(key[0])
            if not cr:
                continue
            g = float(cr.get("gflops") or cr.get("GFLOPs"))
            v = np.array([m["acc"] for m in res[key]["per_seed"]]) * 100
            ax.errorbar(g, v.mean(), yerr=v.std(ddof=1), fmt="o" if key[1] == "D-013" else "s",
                        color="#7f7f7f" if key[1] == "D-013" else "#2ca02c", capsize=3)
            ax.annotate(name(key[0]), (g, v.mean()), fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("GFLOPs per image (log)")
        ax.set_ylabel("CV accuracy % (mean ± sd over seeds)")
        ax.set_title("Accuracy vs compute (grey circles D-013, green squares s6)", fontsize=10)
        fig.tight_layout()
        p = fig_dir / f"{base}_acc_vs_gflops.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        figs.append(p)

    # ---- markdown
    L = [f"# {args.title} ({stamp})", "",
         f"Generated by `python -m lcrp.cv_report` from `{args.runs_dir.as_posix()}`. Protocol D-015 (573 images, 5 folds, "
         "final-epoch scores). Metrics D-018. Each seed's out-of-fold predictions pool the 5 held-out folds (573 images); "
         "values are mean ± sd over seeds unless stated. Bootstrap CIs: "
         f"{args.boot} resamples of images, per seed, bounds averaged over seeds.", "",
         "Limitation: the logged training loss/accuracy is the running value during each training epoch (train mode, "
         "with augmentation and dropout), not a separate evaluation pass over the training images; it is slightly "
         "pessimistic early in training compared with a clean pass.", "",
         "## 1. Headline performance", "",
         "| Model | Recipe | Seeds | Accuracy (fold mean) | Fold sd | Worst fold | Macro F1 | Cancer-only acc | Macro AUC | AUC 95% CI |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key in order:
        r = res[key]
        lo = np.mean([m["macro_auc_lo"] for m in r["per_seed"]])
        hi = np.mean([m["macro_auc_hi"] for m in r["per_seed"]])
        L.append(f"| {label(key)} | {key[1]} | {len(r['seeds'])} | {ms(key, 'acc')} | {np.mean([m['fold_sd'] for m in r['per_seed']])*100:.1f} "
                 f"| {r['worst_fold']*100:.1f} | {ms(key, 'macro_f1')} | {ms(key, 'cancer_acc')} | {ms(key, 'macro_auc', False)} "
                 f"| {lo:.3f}-{hi:.3f} |")
    if frozen:
        L += ["", "Frozen ImageNet features + logistic regression (deterministic, one run each):", "",
              "| Backbone | Accuracy (fold mean ± sd) | Pooled OOF accuracy |", "| --- | --- | --- |"]
        for f in frozen:
            s = json.load(open(f / "summary.json", encoding="utf-8"))
            L.append(f"| {f.name.split('_frozen-')[1]} | {s['acc_mean']*100:.1f} ± {s['acc_sd']*100:.1f} | {s['pooled_oof']['accuracy']*100:.1f} |")

    L += ["", "## 2. Per-class results (mean over seeds)", "",
          "Sensitivity/specificity of the argmax prediction; Sens@90 = sensitivity at 90% specificity from the class "
          "probability. Clopper-Pearson CIs per seed are in the metrics CSV.", "",
          "| Model | Recipe | " + " | ".join(f"{c} AUC / sens / spec / sens@90" for c in cls) + " |",
          "| --- | --- | " + " | ".join("---" for _ in cls) + " |"]
    for key in order:
        ps = res[key]["per_seed"]
        cells = [f"{np.mean([m[f'auc_{c}'] for m in ps]):.3f} / {np.mean([m[f'sens_{c}'] for m in ps])*100:.0f} / "
                 f"{np.mean([m[f'spec_{c}'] for m in ps])*100:.0f} / {np.mean([m[f's90_{c}'] for m in ps])*100:.0f}" for c in cls]
        L.append(f"| {label(key)} | {key[1]} | " + " | ".join(cells) + " |")

    L += ["", "## 3. Calibration and probabilistic scores", "",
          "| Model | Recipe | Log loss | Brier | ECE (10 bins) | Pooled OOF acc (Clopper-Pearson CI, seed mean) |",
          "| --- | --- | --- | --- | --- | --- |"]
    for key in order:
        ps = res[key]["per_seed"]
        L.append(f"| {label(key)} | {key[1]} | {ms(key, 'log_loss', False)} | {ms(key, 'brier', False)} | {ms(key, 'ece', False)} "
                 f"| {np.mean([m['pooled_acc'] for m in ps])*100:.1f} ({np.mean([m['pooled_acc_lo'] for m in ps])*100:.1f}-"
                 f"{np.mean([m['pooled_acc_hi'] for m in ps])*100:.1f}) |")

    L += ["", "## 4. Convergence diagnostics (over all fold-runs)", "",
          "Final = last epoch. Min val loss epoch = epoch of the lowest held-out loss; rise = final minus minimum held-out "
          "loss (overfitting signal). Gap = training minus held-out accuracy at the last epoch. Last-5 = held-out accuracy "
          "over the last 5 epochs (sd and slope per epoch, in points). Epoch95 = first epoch reaching 95% of the final "
          "held-out accuracy. Collapse = final held-out accuracy at least 10 points below that fold-run's best.", "",
          "| Model | Recipe | Final train loss | Final held-out loss | Min held-out loss (epoch) | Rise | Final train acc | Gap | "
          "Last-5 mean | Last-5 sd | Last-5 slope | Epoch95 | Collapses | s/epoch |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key in order:
        cv = res[key]["conv"]
        g = lambda k: np.array([c[k] for c in cv], dtype=float)
        L.append(f"| {label(key)} | {key[1]} | {np.median(g('final_train_loss')):.3f} | {g('final_val_loss').mean():.3f} ± {g('final_val_loss').std():.3f} "
                 f"| {g('min_val_loss').mean():.3f} ({np.median(g('min_val_epoch')):.0f}) | {g('val_loss_rise').mean():+.3f} "
                 f"| {g('final_train_acc').mean()*100:.1f} | {g('gap').mean()*100:.1f} | {g('last5_mean').mean()*100:.1f} "
                 f"| {g('last5_sd').mean()*100:.1f} | {g('last5_slope').mean()*100:+.2f} | {np.median(g('epoch95')):.0f} "
                 f"| {int(g('collapse').sum())}/{len(cv)} | {np.median(g('sec_per_epoch')):.1f} |")

    L += ["", "Convergence verdict from the mean curves over the last 10 epochs: slope of the mean held-out accuracy "
          "(points per epoch; above +0.2 = still rising, i.e. 2+ points left over 10 epochs) and slope of the log "
          "geometric-mean held-out loss per epoch (negative = still falling).", "",
          "| Model | Recipe | Epochs | Acc slope, last 10 (pts/epoch) | Log-loss slope, last 10 | Verdict |",
          "| --- | --- | --- | --- | --- | --- |"]
    for key in order:
        sl, ll, v = verdict(res[key]["hs"])
        L.append(f"| {label(key)} | {key[1]} | {key[2]} | {sl:+.2f} | {ll:+.3f} | {v} |")
    L += ["", "## 5. Paired comparison, D-013 vs s6 (same seeds and folds)", "",
          "| Model | Seeds | Accuracy D-013 | Accuracy s6 | Diff per seed (s6 - D-013) | Mean diff | Macro AUC D-013 → s6 |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for mdl, ep in both:
        a, b = find(mdl, "D-013", ep), find(mdl, "s6", ep)
        common = [s for s in res[a]["seeds"] if s in res[b]["seeds"]]
        va = {s: m["acc"] for s, m in zip(res[a]["seeds"], res[a]["per_seed"])}
        vb = {s: m["acc"] for s, m in zip(res[b]["seeds"], res[b]["per_seed"])}
        d = [(vb[s] - va[s]) * 100 for s in common]
        L.append(f"| {label(a)} | {','.join(map(str, common))} | {ms(a, 'acc')} | {ms(b, 'acc')} | "
                 f"{' / '.join(f'{x:+.1f}' for x in d)} | {np.mean(d):+.1f} | {np.mean([m['macro_auc'] for m in res[a]['per_seed']]):.3f} → "
                 f"{np.mean([m['macro_auc'] for m in res[b]['per_seed']]):.3f} |")

    longer = [(k[0], k[1]) for k in order if k[2] == 30 and find(k[0], k[1], 100)]
    if longer:
        L += ["", "### 5b. Effect of longer training (same recipe, 30 vs 100 epochs, same seeds and folds)", "",
              "| Model | Recipe | Accuracy 30 ep | Accuracy 100 ep | Diff per seed | Mean diff | Macro AUC 30 → 100 | Verdict at 100 ep |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for mdl, rc in longer:
            a, b = find(mdl, rc, 30), find(mdl, rc, 100)
            va = {s_: m["acc"] for s_, m in zip(res[a]["seeds"], res[a]["per_seed"])}
            vb = {s_: m["acc"] for s_, m in zip(res[b]["seeds"], res[b]["per_seed"])}
            d = [(vb[s_] - va[s_]) * 100 for s_ in va if s_ in vb]
            L.append(f"| {name(mdl)} | {rc} | {ms(a, 'acc')} | {ms(b, 'acc')} | {' / '.join(f'{x:+.1f}' for x in d)} | "
                     f"{np.mean(d):+.1f} | {np.mean([m['macro_auc'] for m in res[a]['per_seed']]):.3f} → "
                     f"{np.mean([m['macro_auc'] for m in res[b]['per_seed']]):.3f} | {verdict(res[b]['hs'])[2]} |")

    if cost:
        ref = float(cost["resnet50"]["GMACs"]) if "resnet50" in cost else float("nan")
        L += ["", "## 6. Cost vs accuracy", "",
              "Best configuration per model (highest mean CV accuracy over its recipes and epoch budgets). Compute ratio = "
              "ResNet-50 GMACs / model GMACs.", "",
              "| Model | Params (M) | GMACs | GFLOPs | Compute ratio vs ResNet-50 | CPU ms (median) | Best configuration | Accuracy | Macro AUC |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for mdl in sorted({k[0] for k in order}, key=lambda m: float((cost.get(m) or {}).get("GFLOPs", 1e9))):
            cr = cost.get(mdl)
            if not cr:
                continue
            ks = [k for k in order if k[0] == mdl]
            best = max(ks, key=lambda k: np.mean([m["acc"] for m in res[k]["per_seed"]]))
            L.append(f"| {name(mdl)} | {cr['params_M']} | {cr['GMACs']} | {cr['GFLOPs']} | {ref / float(cr['GMACs']):.1f}x | "
                     f"{cr['cpu_ms_median']} | {best[1]}, {best[2]} ep | {ms(best, 'acc')} | {ms(best, 'macro_auc', False)} |")

    L += ["", "## Figures", ""] + [f"- `{p.as_posix()}`" for p in figs]
    L += ["", "## Runs used", "", "| Model | Recipe | Epochs | Seed | Run |", "| --- | --- | --- | --- | --- |"]
    for key in order:
        for sd, run in zip(res[key]["seeds"], res[key]["runs"]):
            L.append(f"| {name(key[0])} | {key[1]} | {key[2]} | {sd} | `{run.name}` |")
    if replaced or skipped:
        L += ["", "Not used:", ""] + [f"- `{a}`: superseded by `{b}` (same model, recipe, seed)" for a, b in replaced] \
             + [f"- `{n}`: {why}" for n, why in skipped]
    md = args.out_dir / f"{base}.md"
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)
    for p in figs:
        print(p)


if __name__ == "__main__":
    main()

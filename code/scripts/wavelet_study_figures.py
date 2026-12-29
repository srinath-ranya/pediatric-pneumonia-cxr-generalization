"""Figures for the step 3 wavelet study report (reports/wavelet_study_20261124.docx).

    python scripts/wavelet_study_figures.py

Numbers are read from run folders (runs/cv) and from the CV analysis CSVs; nothing is typed in by hand except the
model-to-configuration map below, which mirrors D-022/D-023 (step 2) and D-027 (step 3). Writes new files only.
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("reports/figures")
STAMP = "wavelet_study_20261124"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#6b6a64", "#e6e5e0"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 200})

STEP2 = pd.read_csv("reports/cv_full_20261124-015521_metrics.csv")
COST = pd.read_csv("reports/model_cost_20261124-165639.csv")
COST_OLD = pd.read_csv("reports/model_cost_20261124-003120.csv")


def fold_acc(pred):
    """seed -> mean held-out fold accuracy (%), from runs/cv."""
    out = {}
    for r in glob.glob("runs/cv/*/config.json"):
        c, d = json.load(open(r)), os.path.dirname(r)
        if os.path.exists(d + "/summary.json") and pred(c, d):
            out[c["seed"]] = 100 * np.mean([f["acc"] for f in json.load(open(d + "/summary.json"))["folds"]])
    return out


def wav(model, epochs):
    return lambda c, d: (c["model"] == model and c["epochs"] == epochs and c.get("adam_lr") == 1e-3
                         and c.get("weight_decay") == 5e-4 and not c.get("label_smoothing") and not c.get("class_weights")
                         and any(t in d for t in ("_wA_e100", "_wB_e100", "_wC_e200", "_w0_lr1e-3_e100")))


def gmacs(model):
    for df in (COST, COST_OLD):
        s = df[df.model == model]
        if len(s):
            return float(s.GMACs.iloc[0])
    raise KeyError(model)


def fig_pareto():
    best = {"resnet50": ("s6", 30, "ResNet-50"), "mobilenet_v3_small": ("s6", 100, "MobileNetV3-S"),
            "deit_small": ("D-013", 30, "DeiT-S"), "vit_tiny": ("s6", 30, "ViT-Ti"), "resnet18": ("s6", 30, "ResNet-18"),
            "efficientnet_b0": ("s6", 30, "EfficientNet-B0"), "mobilenet_v3_large": ("s6", 100, "MobileNetV3-L"),
            "densenet121": ("s6", 30, "DenseNet-121"), "vgg16": ("s6", 30, "VGG16"),
            "squeezenet1_1": ("s6", 100, "SqueezeNet"), "alexnet": ("s6", 100, "AlexNet")}
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    for k, (r, e, lab) in best.items():
        s = STEP2[(STEP2.model == k) & (STEP2.recipe == r) & (STEP2.epochs == e)]["acc"] * 100
        g = gmacs(k)
        ax.errorbar(g, s.mean(), yerr=s.std(), fmt="o", color=ORANGE, ms=6, mec="white", mew=1, capsize=0, lw=1)
        off = {"MobileNetV3-L": (-4, -12), "ResNet-18": (5, -11), "EfficientNet-B0": (5, 2)}.get(lab, (5, -3))
        ax.annotate(lab, (g, s.mean()), xytext=off, textcoords="offset points", fontsize=7.5, color=INK,
                    ha="right" if lab == "MobileNetV3-L" else "left")
    wl = [("wav:ghm-ghm_full:cnns", 100, "GHM-56 + CNN-S"), ("wav:sym4-p2:cnns", 200, "sym4-56 + CNN-S (200 ep)"),
          ("wav:ghm-ghm2_full:cnn", 100, "GHM2-28 + CNN"), ("wav:ghm-ghm2_full:cnns", 100, "GHM2-28 + CNN-S")]
    ctl = [("wav:resize-56:cnns", 100, "resize-56 + CNN-S"), ("wav:resize-28:cnn", 100, "resize-28 + CNN"),
           ("wav:resize-28:cnns", 100, "resize-28 + CNN-S")]
    for group, col, mk in ((wl, BLUE, "s"), (ctl, AQUA, "^")):
        for m, e, lab in group:
            a = np.array(list(fold_acc(wav(m, e)).values()))
            g = gmacs(m)
            ax.errorbar(g, a.mean(), yerr=a.std(ddof=1), fmt=mk, color=col, ms=6.5, mec="white", mew=1, capsize=0, lw=1)
            off, ha = {"sym4-56 + CNN-S (200 ep)": ((-8, 6), "right"), "GHM-56 + CNN-S": ((-8, -4), "right"),
                       "GHM2-28 + CNN": ((8, -4), "left"), "GHM2-28 + CNN-S": ((-8, 2), "right"),
                       "resize-28 + CNN": ((0, 9), "center"), "resize-56 + CNN-S": ((7, -6), "left"),
                       "resize-28 + CNN-S": ((0, -14), "center")}[lab]
            ax.annotate(lab, (g, a.mean()), xytext=off, textcoords="offset points", fontsize=7.5, color=INK, ha=ha)
    ax.set_xscale("log")
    ax.set_xlabel("Compute per image (GMACs, log scale)")
    ax.set_ylabel("Grouped 5-fold CV accuracy (%)")
    ax.set_ylim(68, 88)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=ORANGE, label="Step 2: ImageNet CNNs / ViTs (LCRP models incl.)"),
         Line2D([], [], marker="s", ls="", color=BLUE, label="Step 3: wavelet input + small CNN (finalists)"),
         Line2D([], [], marker="^", ls="", color=AQUA, label="Step 3: resize control (same CNN, no wavelet)")]
    ax.legend(handles=h, loc="lower left", fontsize=7.5, frameon=False)
    ax.set_title("Accuracy vs compute (mean ± SD over 3 seeds)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / f"{STAMP}_pareto.png")


def fig_stageA():
    m = pd.read_csv("reports/wavelet_stageA_20261124-053548_metrics.csv")
    m = m[m.seed == 0]
    fams = ["haar", "db2", "db4", "sym4", "coif1", "bior2.2"]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    reps = [("ll2", "LL only (1 band)", BLUE, "o"), ("d2", "LL + level-2 details (4)", ORANGE, "s"),
            ("p2", "full packet (16, lossless)", AQUA, "^")]
    rows = fams + ["GHM", "DTCWT"]
    for j, (rep, lab, col, mk) in enumerate(reps):
        xs, ys = [], []
        for i, f in enumerate(fams):
            s = m[m.model == f"wav:{f}-{rep}:cnn"]
            xs.append(100 * s.acc.iloc[0]); ys.append(i)
        g = {"ll2": "ghm_l1l1", "d2": "ghm_ll", "p2": "ghm_full"}[rep]
        xs.append(100 * m[m.model == f"wav:ghm-{g}:cnn"].acc.iloc[0]); ys.append(6)
        ax.scatter(xs, np.array(ys) + (j - 1) * 0.22, color=col, marker=mk, s=28, edgecolor="white", lw=0.8, label=lab, zorder=3)
    ax.scatter([100 * m[m.model == "wav:dtcwt-dtcwt2:cnn"].acc.iloc[0]], [7], color=MUTED, marker="D", s=26,
               edgecolor="white", lw=0.8, label="DTCWT magnitudes (13)", zorder=3)
    c = 100 * m[m.model == "wav:resize-56:cnn"].acc.iloc[0]
    ax.axvline(c, color=INK, lw=1, ls="--")
    ax.text(c + 0.1, -0.75, "resize-56 control", fontsize=7.5, color=INK, va="center")
    ax.set_yticks(range(len(rows)), ["Haar", "db2", "db4", "sym4", "coif1", "bior2.2", "GHM multiwavelet", "DTCWT"])
    ax.set_ylim(7.5, -1.1)
    ax.set_xlabel("CV accuracy (%), small CNN, seed 0")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    ax.set_title("Stage A: wavelet front-ends on one backbone (56 x 56 inputs)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / f"{STAMP}_stageA.png")


def fig_paired():
    pairs = [("GHM2-28\nCNN-S", "wav:ghm-ghm2_full:cnns", 100, "wav:resize-28:cnns"),
             ("GHM2-28\nCNN", "wav:ghm-ghm2_full:cnn", 100, "wav:resize-28:cnn"),
             ("GHM-56\nCNN-S", "wav:ghm-ghm_full:cnns", 100, "wav:resize-56:cnns"),
             ("sym4-56\nCNN-S 200 ep", "wav:sym4-p2:cnns", 200, "wav:resize-56:cnns"),
             ("GHM-56\nCNN", "wav:ghm-ghm_full:cnn", 100, "wav:resize-56:cnn")]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    x = np.arange(len(pairs))
    for i, (lab, m, e, c) in enumerate(pairs):
        a, b = fold_acc(wav(m, e)), fold_acc(wav(c, 100))
        A, B = np.array([a[s] for s in sorted(a)]), np.array([b[s] for s in sorted(b)])
        ax.bar(i - 0.19, A.mean(), 0.36, color=BLUE, label="wavelet input" if i == 0 else None, zorder=3)
        ax.bar(i + 0.19, B.mean(), 0.36, color=AQUA, label="resize control" if i == 0 else None, zorder=3)
        ax.scatter(np.full(3, i - 0.19), A, s=9, color=INK, zorder=4)
        ax.scatter(np.full(3, i + 0.19), B, s=9, color=INK, zorder=4)
        ax.text(i, max(A.max(), B.max()) + 0.8, f"{A.mean() - B.mean():+.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [p[0] for p in pairs], fontsize=7.5)
    ax.set_ylim(65, 90)
    ax.set_ylabel("CV accuracy (%)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
    ax.set_title("Stage D: wavelet input vs resize control, same backbone (bars = mean, dots = seeds)", fontsize=10,
                 color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / f"{STAMP}_paired.png")


def fig_curves():
    runs = [os.path.dirname(r) for r in glob.glob("runs/cv/*/config.json")
            if wav("wav:ghm-ghm_full:cnns", 100)(json.load(open(r)), os.path.dirname(r))]
    H = [pd.read_csv(f) for d in runs for f in sorted(glob.glob(d + "/fold*_history.csv"))]
    E = H[0].epoch.to_numpy()
    q = {k: np.stack([h[k].to_numpy() for h in H]) for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for k, col, lab in (("train_loss", ORANGE, "training (running, augmented)"), ("val_loss", BLUE, "held-out fold")):
        g = np.exp(np.log(q[k]).mean(0)); s = np.log(q[k]).std(0)
        a1.plot(E, g, color=col, lw=2, label=lab)
        a1.fill_between(E, g * np.exp(-s), g * np.exp(s), color=col, alpha=0.15, lw=0)
    a1.set_yscale("log"); a1.set_xlabel("epoch"); a1.set_ylabel("cross-entropy loss")
    a1.legend(fontsize=7, frameon=False)
    for k, col in (("train_acc", ORANGE), ("val_acc", BLUE)):
        m, s = 100 * q[k].mean(0), 100 * q[k].std(0)
        a2.plot(E, m, color=col, lw=2); a2.fill_between(E, m - s, m + s, color=col, alpha=0.15, lw=0)
    a2.set_xlabel("epoch"); a2.set_ylabel("accuracy (%)"); a2.set_ylim(40, 101)
    fig.suptitle(f"GHM-56 + CNN-S: learning curves over {len(H)} fold-runs (3 seeds x 5 folds; band = 1 SD)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / f"{STAMP}_curves.png")


if __name__ == "__main__":
    for f in (fig_pareto, fig_stageA, fig_paired, fig_curves):
        p = OUT / f"{STAMP}_{f.__name__[4:]}.png"
        if p.exists():
            raise SystemExit(f"{p} exists; not overwriting")
        f()
        print("wrote", p)

"""Figures for the pediatric CXR article (reports/pcxr_article_<date>.docx). Reads the latest
reports/pcxr_finetune_*.json and reports/pcxr_operating_points_*.json, the D-039 reproduction JSON, the D-038 manifest and
the D-040 run files; writes PNGs (300 dpi) to reports/figures/pcxr_article_<date>/.

    python scripts/pcxr_report_figures.py
"""
import glob
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402

ROOT = f.ROOT
OUT = ROOT / "reports" / "figures" / f"pcxr_article_{time.strftime('%Y%m%d')}b"  # version b (D-047)
OUT.mkdir(parents=True, exist_ok=True)
# reference categorical palette (dataviz skill, light mode), slots 1-3; grey for the reference model
BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e"
VIOLET = "#6250d6"  # slot 7 of the reference palette; transformers also get a diamond marker (not colour alone)
CLS_COL = {"normal": BLUE, "bacterial": ORANGE, "viral": AQUA}
plt.rcParams.update({"font.family": "Calibri", "font.size": 9, "axes.edgecolor": "#b5b4ad", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})

FT = json.loads(Path(sorted(glob.glob(str(ROOT / "reports" / "pcxr_finetune_*.json")))[-1]).read_text())
OP = json.loads(Path(sorted(glob.glob(str(ROOT / "reports" / "pcxr_operating_points_*.json")))[-1]).read_text())
REP = json.loads((ROOT / "reports" / "pcxr_reproduction_20261125-193513.json").read_text())
rows, y, split, groups = f.load_split()
te, va = np.nonzero(split == "test")[0], np.nonzero(split == "val")[0]
NICE = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "efficientnet_b0": "EfficientNet-B0",
        "inception_v3": "Inception-v3", "resnet18": "ResNet-18", "mobilenet_v3_small": "MobileNetV3-S",
        "convnext_tiny": "ConvNeXt-T", "swin_tiny": "Swin-T", "deit_small": "DeiT-S", "dinov2_small": "DINOv2-S",
        "deit_tiny": "DeiT-Ti", "tinyvit_5m": "TinyViT-5M", "mobilevit_xs": "MobileViT-XS"}
FE = {"img224": "image 224", "img299": "image 299", "img112": "image 112", "img448": "image 448",
      "haar1": "Haar-1", "haar2": "Haar-2", "twobranch": "two-branch"}


def nice(exp):
    bb, fe = f.EXPS[exp]
    return f"{NICE[bb]} {FE[fe]}"


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print(OUT / name)


# 1 ---------------------------------------------------------------------------------------------- data flow
def fig_flow():
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.axis("off")
    ax.grid(False)
    box = dict(boxstyle="round,pad=0.45", fc="#f3f2ee", ec="#b5b4ad", lw=0.8)
    drop = dict(boxstyle="round,pad=0.4", fc="#fbeee8", ec="#e0a58c", lw=0.8)
    T = lambda x, yy, s, b=box, **k: ax.text(x, yy, s, ha="center", va="center", bbox=b, fontsize=8.5, color=INK, **k)
    T(0.35, 0.93, "Distributed dataset (Kermany et al. 2018)\n5,856 images: train 5,216 / val 16 / test 624")
    T(0.35, 0.70, "Exact duplicates removed (identical decoded pixels)\n5,824 images")
    T(0.84, 0.70, "32 redundant copies\ndropped", drop)
    T(0.35, 0.47, "Patient groups from file names; test split kept;\ntrain/val images whose group is in test removed")
    T(0.84, 0.47, "453 train/val images\ndropped (patient overlap)", drop)
    T(0.35, 0.24, "Clean dataset v2: 5,371 images, 3,117 patient groups\nno near-duplicates at pHash <= 10 and r >= 0.98")
    T(0.12, 0.03, "Train 4,181\nN 1,184 / B 1,931 / V 1,066")
    T(0.42, 0.03, "Validation 572 (12% of groups)\nN 164 / B 237 / V 171")
    T(0.75, 0.03, "Test 618\nN 231 / B 240 / V 147")
    arrow = dict(arrowstyle="-|>", color=MUTED, lw=0.8)
    for y0, y1 in ((0.86, 0.77), (0.63, 0.54), (0.40, 0.31)):
        ax.annotate("", (0.35, y1), (0.35, y0), arrowprops=arrow)
    for yy in (0.70, 0.47):
        ax.annotate("", (0.70, yy), (0.62, yy), arrowprops=arrow)
    for x in (0.12, 0.42, 0.75):
        ax.annotate("", (x, 0.10), (0.35, 0.17), arrowprops=arrow)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.0)
    save(fig, "fig1_data_flow.png")


# 2 ------------------------------------------------------------------------------------- examples and Haar
def fig_examples():
    pick = {}
    for r in rows:
        if r["split"] == "train" and r["label"] not in pick:
            pick[r["label"]] = r["path"]
    fig, axs = plt.subplots(2, 4, figsize=(6.6, 3.6))
    for ax in axs.flat:
        ax.axis("off")
    for i, c in enumerate(("normal", "bacterial", "viral")):
        im = Image.open(ROOT / pick[c]).convert("L")
        axs[0, i].imshow(im, cmap="gray")
        axs[0, i].set_title(f"{c.capitalize()} ({im.width} x {im.height})", fontsize=8.5, color=INK)
    x = np.asarray(Image.open(ROOT / pick["bacterial"]).convert("L").resize((448, 448), Image.BILINEAR), float) / 255
    import torch
    H = f.haar(torch.tensor(x)[None, None].float())[0].numpy()
    axs[0, 3].imshow(x, cmap="gray")
    axs[0, 3].set_title("Bacterial, 448 x 448 input", fontsize=8.5, color=INK)
    for k, name in enumerate(("LL (= image at 224)", "LH (horizontal edges)", "HL (vertical edges)", "HH (diagonal)")):
        b = H[k]
        if k:
            lim = np.percentile(np.abs(b), 99)
            axs[1, k].imshow(b, cmap="gray", vmin=-lim, vmax=lim)
        else:
            axs[1, k].imshow(b, cmap="gray")
        axs[1, k].set_title(name, fontsize=8.5, color=INK)
    save(fig, "fig2_examples_haar.png")


# 3 -------------------------------------------------------------------------------------- size shortcut
def fig_sizes():
    with open(ROOT / "splits" / "pcxr_manifest_v2.csv", newline="") as fh:
        import csv
        man = [r for r in csv.DictReader(fh) if r["status"] == "keep"]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for c in ("normal", "bacterial", "viral"):
        w = np.array([float(r["w"]) for r in man if r["label"] == c])
        h = np.array([float(r["h"]) for r in man if r["label"] == c])
        axs[0].scatter(w, h, s=3, alpha=0.35, color=CLS_COL[c], label=f"{c} (n = {len(w)})", lw=0)
        axs[1].hist(w / h, bins=np.linspace(0.6, 2.4, 50), histtype="step", color=CLS_COL[c], lw=1.6, density=True,
                    label=c)
    axs[0].set_xlabel("Width (pixels)")
    axs[0].set_ylabel("Height (pixels)")
    axs[0].legend(markerscale=4, fontsize=8)
    axs[1].set_xlabel("Aspect ratio (width / height)")
    axs[1].set_ylabel("Density")
    axs[1].legend(fontsize=8)
    save(fig, "fig3_image_size_by_class.png")


# 4 ----------------------------------------------------------------------------- reproduction curves
def fig_repro():
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=False)
    steps = np.arange(200) * 50 + 1
    c = REP["paper:A"]["curves_seed0_every50"]["test"]
    axs[0].plot(steps, np.array(c) * 100, color=BLUE, lw=1.4, label="Test accuracy (paper protocol)")
    s = REP["paper:A"]["rules"]["test-selected"]["selected_steps"][0]
    axs[0].axvline(s, color=ORANGE, lw=1, ls="--")
    axs[0].text(s + 150, 70, f"best on test\n(step {s})", color=INK, fontsize=8)
    axs[0].set_title("A  Pneumonia vs normal, shipped split, seed 0", fontsize=9, loc="left", color=INK)
    cc = REP["clean:A"]["curves_seed0_every50"]
    axs[1].plot(steps, np.array(cc["val"]) * 100, color=AQUA, lw=1.4, label="Validation")
    axs[1].plot(steps, np.array(cc["test"]) * 100, color=BLUE, lw=1.4, label="Test")
    axs[1].set_title("B  Same, clean split v2, seed 0", fontsize=9, loc="left", color=INK)
    for ax in axs:
        ax.set_xlabel("Training step (batch 1,000)")
        ax.set_ylabel("Accuracy (%)")
        ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig4_reproduction_curves.png")


# 5 ------------------------------------------------------------------------------- compute vs performance
def fig_compute():
    col = lambda e: (VIOLET if f.is_vit(e) else ORANGE if f.EXPS[e][1].startswith("haar")
                     else AQUA if f.EXPS[e][1] == "twobranch" else BLUE)
    ex = sorted([e for e in FT if not e.startswith("reference")], key=lambda e: FT[e]["macs"])
    ex = ["reference-frozen-inception_v3"] + ex
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 0.26 * len(ex) + 1.1), sharey=True)
    yy = np.arange(len(ex))[::-1]
    for i, e in enumerate(ex):
        v = FT[e]
        c = GREY if e.startswith("reference") else col(e)
        mk = "s" if e.startswith("reference") else "D" if f.is_vit(e) else "o"
        for ax, k in zip(axs, ("balanced_accuracy", "A_auc")):
            m, ci = v["ensemble"][k] * 100, np.array(v["ensemble_ci"][k]) * 100
            ax.plot(ci, [yy[i]] * 2, color=c, lw=1.6)
            ax.plot(m, yy[i], mk, color=c, ms=5, mec="white", mew=0.8)
    lab = ["Frozen Inception-v3, paper method (5,711 M)"] + [f"{nice(e)} ({FT[e]['macs'] / 1e6:,.0f} M)" for e in ex[1:]]
    axs[0].set_yticks(yy, lab, fontsize=7.5)
    axs[0].set_xlabel("Three-class balanced accuracy (%)")
    axs[1].set_xlabel("Pneumonia vs normal AUC (%)")
    for ax in axs:
        ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", color=BLUE, label="Image input"),
         Line2D([], [], marker="o", color=ORANGE, label="Haar wavelet input"),
         Line2D([], [], marker="o", color=AQUA, label="Image + wavelet (two-branch)"),
         Line2D([], [], marker="D", color=VIOLET, label="Vision transformer"),
         Line2D([], [], marker="s", color=GREY, label="Frozen reference")]
    fig.subplots_adjust(top=0.97)
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.55, 0.975), ncol=3, fontsize=7.5)  # above panels, clear of data
    save(fig, "fig5_compute_vs_performance.png")


# 6 ------------------------------------------------------------------------------------- paired forest
def fig_forest(pairs_txt):
    lines = [l for l in pairs_txt.read_text().splitlines() if l.split(" - ")[0] in f.EXPS]
    lab, d, lo, hi = [], [], [], []
    for l in lines:
        name, rest = l.split(": ", 1)
        a, b = name.split(" - ")
        nums = rest.replace("[", " ").replace("]", " ").replace(",", " ").split()
        lab.append(f"{nice(a)}  minus  {nice(b)}")
        d.append(float(nums[0]))
        lo.append(float(nums[1]))
        hi.append(float(nums[2]))
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(lab) + 0.8))
    yy = np.arange(len(lab))[::-1]
    for i in range(len(lab)):
        c = ORANGE if lo[i] > 0 or hi[i] < 0 else BLUE
        ax.plot([lo[i], hi[i]], [yy[i]] * 2, color=c, lw=1.6)
        ax.plot(d[i], yy[i], "o", color=c, ms=5, mec="white", mew=0.8)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(yy, lab, fontsize=7.5)
    ax.set_xlabel("Difference in three-class balanced accuracy (percentage points), 95% patient-group bootstrap CI")
    ax.grid(axis="y", visible=False)
    save(fig, "fig6_paired_differences.png")


# 7 ------------------------------------------------------------------------------------------- ROC
def fig_roc(Pref):
    from sklearn.metrics import roc_curve
    yt = y[te]
    show = [("convnext_tiny-img224", BLUE), ("resnet18-img224", ORANGE), ("mobilenet_v3_small-img224", AQUA)]
    show = [(e, c) for e, c in show if e in FT]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for qi, (q, pos) in enumerate((("pneumonia", yt != 0), ("bacterial", yt == 1))):
        ax = axs[qi]
        fpr, tpr, _ = roc_curve(pos, op.scores(Pref, q))
        ax.plot(fpr * 100, tpr * 100, color=GREY, lw=1.2, ls="--", label="Frozen Inception-v3 (paper method)")
        for exp, c in show:
            Pv, Pt = op.ens(exp)
            fpr, tpr, _ = roc_curve(pos, op.scores(Pt, q))
            ax.plot(fpr * 100, tpr * 100, color=c, lw=1.4, label=nice(exp))
            tt = OP["_two_tier"][exp]
            m = tt["flagged_any"] if q == "pneumonia" else tt["urgent"]
            ax.plot((1 - m["specificity"]) * 100, m["sensitivity"] * 100, "o", color=c, ms=6, mec=INK, mew=0.8)
        ax.set_xlim(0, 60)
        ax.set_ylim(80, 100.5)
        ax.set_xlabel("False-positive rate (%)")
        ax.set_ylabel("Sensitivity (%)")
        ax.set_title(("A  Any pneumonia vs normal" if q == "pneumonia" else "B  Bacterial vs normal + viral"),
                     fontsize=9, loc="left", color=INK)
    axs[1].legend(fontsize=7, loc="lower right")
    save(fig, "fig7_roc_operating_points.png")


# 8 -------------------------------------------------------------------------------------- two-tier bars
def fig_tier():
    T = OP["_two_tier"]
    ex = sorted(T, key=lambda e: FT[e]["macs"] if e in FT else 0)
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 0.27 * len(ex) + 1.0), sharey=True)
    yy = np.arange(len(ex))
    vals = [[T[e]["flagged_any"]["missed"] for e in ex],
            [T[e]["by_class_tier"][1][1] + T[e]["by_class_tier"][1][2] for e in ex],
            [T[e]["by_class_tier"][0][0] + T[e]["by_class_tier"][0][1] for e in ex]]
    titles = ["Pneumonia children\nmissed (of 387)", "Bacterial children\nnot urgent (of 240)",
              "Normal children\nflagged (of 231)"]
    for ax, v, t, c in zip(axs, vals, titles, (ORANGE, ORANGE, BLUE)):
        ax.barh(yy, v, color=c, height=0.62)
        for i, x in enumerate(v):
            ax.text(x + max(v) * 0.02, i, str(x), va="center", fontsize=7, color=INK)
        ax.set_title(t, fontsize=8.5, color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(max(v) * 1.25, 1))
    axs[0].set_yticks(yy, [f"{nice(e)} ({FT[e]['macs'] / 1e6:.0f} M)" for e in ex], fontsize=7.5)
    save(fig, "fig8_two_tier_counts.png")


# 9 --------------------------------------------------------------------------------------- training curves
def fig_train():
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for exp, c in (("resnet50-img224", BLUE), ("mobilenet_v3_small-img224", AQUA), ("mobilenet_v3_small-haar2", ORANGE)):
        for s in (0, 1, 2):
            h = json.loads((f.RUNS / exp / f"s{s}.json").read_text())["history"]
            ax.plot([r["epoch"] for r in h], [100 * r["val"]["macro_auc"] for r in h], color=c, lw=1.1, alpha=0.85,
                    label=nice(exp) if s == 0 else None)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro AUC (%)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig9_training_curves.png")


# 10 ------------------------------------------------------------------------------------- failure cases
def fig_misses():
    import collections
    import csv
    T = OP["_two_tier"]
    cnt = collections.Counter()
    for e, v in T.items():
        Pv, Pt = op.ens(e)
        fl = (Pt[:, 1] >= v["t2"]) | (Pt[:, 1] + Pt[:, 2] >= v["t1"])
        for i in np.nonzero(~fl & (y[te] != 0))[0]:
            cnt[te[i]] += 1
    top = [i for i, _ in cnt.most_common(2)]
    with open(ROOT / "splits" / "pcxr_manifest_v2.csv", newline="") as fh:
        man = [r for r in csv.DictReader(fh) if r["status"] == "keep"]
    ar = {c: np.array([float(r["w"]) / float(r["h"]) for r in man if r["label"] == c]) for c in CLS_COL}
    wd = {c: np.array([float(r["w"]) for r in man if r["label"] == c]) for c in CLS_COL}
    fig, axs = plt.subplots(1, len(top), figsize=(6.0, 2.9))
    info = []
    for ax, i in zip(np.atleast_1d(axs), top):
        r = rows[i]
        im = Image.open(ROOT / r["path"]).convert("L")
        a = im.width / im.height
        pct = lambda c, v, arr: 100 * (arr[c] < v).mean()
        info.append({"path": r["path"], "label": r["label"], "missed_by": cnt[i], "n_models": len(T), "w": im.width,
                     "h": im.height, "aspect": a, "width_pct_in_own_class": pct(r["label"], im.width, wd),
                     "width_pct_in_normal": pct("normal", im.width, wd), "aspect_pct_in_own_class": pct(r["label"], a, ar),
                     "aspect_pct_in_normal": pct("normal", a, ar)})
        ax.imshow(im, cmap="gray")
        ax.axis("off")
        ax.set_title(f"{r['label'].capitalize()}, {im.width} x {im.height}" + chr(10)
                     + f"left clear by {cnt[i]} of {len(T)} models",
                     fontsize=8.5, color=INK)
    (OUT / "fig10_missed_cases.json").write_text(json.dumps(info, indent=1))
    save(fig, "fig10_missed_cases.png")


def ref_probs():
    cache = ROOT / "runs" / "pcxr" / "reference_frozen_test_probs.npy"
    if cache.exists():
        return np.load(cache)
    P = f.reference_frozen(y, split, groups)
    np.save(cache, P)
    return P


if __name__ == "__main__":
    fig_flow()
    fig_examples()
    fig_sizes()
    fig_repro()
    fig_compute()
    pairs = sorted((f.RUNS).glob("paired_compare_*.txt"))[-1]
    fig_forest(pairs)
    fig_roc(ref_probs())
    fig_tier()
    fig_train()
    fig_misses()

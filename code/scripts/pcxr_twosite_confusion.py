"""Confusion matrices for the two-hospital experiment (D-058, D-059), from the saved per-image test scores.

Owner's request 2026-12-21 (article version f): "In the different cases, clearly show the confusion matrix".
Nothing is retrained and no image is loaded: labels come from the split CSVs, scores from the saved run files. The
thresholds are recomputed exactly as in `pcxr_twosite.py report` (99% sensitivity on the arm's own validation set), so
the sensitivities and specificities match reports/pcxr_twosite_20261221-134756.md.

Cases, for every model and arm (kermany = existing Kermany-only models, twosite, vindr = VinDr-PCXR only):
  pooled   one threshold: 99% sensitivity on the arm's pooled validation set (the attention tier, Q4)
  site     a separate 99%-sensitivity threshold per hospital, from that hospital's validation images (kermany arm:
           Kermany only; vindr arm: VinDr-PCXR only)
  argmax   pneumonia if the most probable class is bacterial or viral (no threshold tuning)
  3-class  normal / bacterial / viral, argmax, Kermany test only (VinDr-PCXR has no bacterial/viral labels)

Outputs (aggregate counts only, no image IDs): reports/pcxr_twosite_confusion_<stamp>.md/.json and figure
reports/figures/pcxr_twosite_confusion_{pooled,argmax}_<stamp>.png (ConvNeXt-Tiny).

    python scripts/pcxr_twosite_confusion.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_external_vindr as v  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import pcxr_twosite as t2  # noqa: E402

ARMS = ("kermany", "twosite", "vindr")
ARM_NAME = {"kermany": "Kermany only", "twosite": "Both hospitals", "vindr": "VinDr-PCXR only"}
SITE_NAME = {0: "Kermany test", 1: "VinDr-PCXR test"}


def labels():
    """Same ordering as pcxr_twosite.load_twosite, without the images."""
    rows = list(csv.DictReader(open(t2.OUT / t2.SPLIT, newline="")))
    krows, ky, ksplit, _ = f.load_split()
    K = [r for r in rows if r["site"] == "kermany"]
    assert [r["key"] for r in K] == [r["path"] for r in krows]
    vt = [r for r in rows if r["site"] == "vindr_train"]
    te = [r for r in rows if r["site"] == "vindr_test"]
    tgt = np.r_[ky, [3 if r["label"] == "pneumonia" else 0 for r in vt], [3 if r["label"] == "pneumonia" else 0 for r in te]]
    site = np.r_[np.zeros(len(K), int), np.ones(len(vt) + len(te), int)]
    split = np.r_[ksplit, [r["split"] for r in vt], ["test"] * len(te)]
    tmeta, _ = v.load_meta()
    tix = {m["image_id"]: i for i, m in enumerate(tmeta)}
    return tgt, site, split, ky, ksplit, [tix[r["key"]] for r in te]


def probs(arm, exp, te, kva, tmeta_idx):
    if arm == "kermany":
        rs = [json.loads((f.RUNS / exp / f"s{s}.json").read_text()) for s in t2.SEEDS]
        PV = np.mean([np.load(v.OUT / "scores" / "ft" / exp / f"s{s}.npy") for s in t2.SEEDS], 0)[tmeta_idx]
        return np.mean([r["val_probs"] for r in rs], 0), kva, np.concatenate([np.mean([r["test_probs"] for r in rs], 0), PV])
    rs = [json.loads((t2.OUT / arm / exp / f"s{s}.json").read_text()) for s in t2.SEEDS]
    assert all(r["test_idx"] == te.tolist() for r in rs)
    return np.mean([r["val_probs"] for r in rs], 0), np.array(rs[0]["val_idx"]), np.mean([r["test_probs"] for r in rs], 0)


def cm2(y, flag):
    return {"TP": int((y & flag).sum()), "FN": int((y & ~flag).sum()), "FP": int((~y & flag).sum()), "TN": int((~y & ~flag).sum())}


def main():
    tgt, site, split, ky, ksplit, tmeta_idx = labels()
    te = np.nonzero(split == "test")[0]
    kva = np.nonzero(ksplit == "val")[0]
    tsite, ypos = site[te], tgt[te] != 0
    R = {"source": "reports/pcxr_twosite_20261221-134756.md", "models": {}}
    for exp in t2.EXPS:
        for arm in ARMS:
            Pv, va, Pt = probs(arm, exp, te, kva, tmeta_idx)
            sv, yv = 1 - Pv[:, 0], tgt[va] != 0
            t_pool = op.thr_for_sens(sv, yv, 0.99)
            res = {"t_pool": t_pool}
            for s in (0, 1):
                k = tsite == s
                y, sc = ypos[k], 1 - Pt[k][:, 0]
                vk = site[va] == s
                d = {"pooled": cm2(y, sc >= t_pool), "argmax": cm2(y, Pt[k].argmax(1) != 0)}
                if vk.any():
                    ts = op.thr_for_sens(sv[vk], yv[vk], 0.99)
                    d["site"], d["t_site"] = cm2(y, sc >= ts), ts
                if s == 0:
                    yt = ky[ksplit == "test"]
                    pr = Pt[k].argmax(1)
                    d["3class"] = [[int(((yt == i) & (pr == j)).sum()) for j in range(3)] for i in range(3)]
                res[SITE_NAME[s]] = d
            R["models"][f"{arm}/{exp}"] = res
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (v.REPORTS / f"pcxr_twosite_confusion_{stamp}.json").write_text(json.dumps(R, indent=1))

    pct = lambda a, b: f"{100 * a / b:.1f}" if b else "-"
    L = ["# Pediatric CXR two-hospital experiment: confusion matrices (D-058, D-059)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_twosite_confusion.py` from the saved test scores "
         "(3-seed ensembles). Rows = true class, columns = model decision. Thresholds: 99% sensitivity on the arm's own "
         "validation set (pooled = one threshold for both hospitals; site = one per hospital). Kermany test: 387 pneumonia / "
         "231 normal. VinDr-PCXR test: 170 / 907.", ""]
    for exp in t2.EXPS:
        L += [f"## {exp}", "", "| Arm | Test set | Rule | TP | FN | FP | TN | Sensitivity | Specificity | PPV | Flagged |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for arm in ARMS:
            r = R["models"][f"{arm}/{exp}"]
            for s in (0, 1):
                d = r[SITE_NAME[s]]
                for rule in ("pooled", "site", "argmax"):
                    if rule not in d:
                        continue
                    c = d[rule]
                    L.append(f"| {ARM_NAME[arm]} | {SITE_NAME[s]} | {rule} | {c['TP']} | {c['FN']} | {c['FP']} | {c['TN']} | "
                             f"{pct(c['TP'], c['TP'] + c['FN'])} | {pct(c['TN'], c['TN'] + c['FP'])} | "
                             f"{pct(c['TP'], c['TP'] + c['FP'])} | {c['TP'] + c['FP']} |")
        L += ["", "Three-class (Kermany test, argmax; rows true normal / bacterial / viral, columns predicted):", ""]
        for arm in ARMS:
            m = R["models"][f"{arm}/{exp}"]["Kermany test"]["3class"]
            L.append(f"- {ARM_NAME[arm]}: " + "; ".join(f"{n} -> " + "/".join(map(str, row)) for n, row in zip(("normal", "bacterial", "viral"), m))
                     + (" (never trained on bacterial/viral labels)" if arm == "vindr" else ""))
        L.append("")
    (v.REPORTS / f"pcxr_twosite_confusion_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    figure(R, stamp, "pooled")
    figure(R, stamp, "argmax")
    print(v.REPORTS / f"pcxr_twosite_confusion_{stamp}.md")


def figure(R, stamp, rule):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#F4F7FB", "#2A5C9A"])  # one hue, light -> dark
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), constrained_layout=True)
    for j, arm in enumerate(ARMS):
        r = R["models"][f"{arm}/{t2.HEAD}"]
        for i, s in enumerate((0, 1)):
            c = r[SITE_NAME[s]][rule]
            M = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
            row = M / M.sum(1, keepdims=True)
            ax = axes[i, j]
            ax.imshow(row, cmap=cmap, vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{M[a, b]}\n{100 * row[a, b]:.1f}%", ha="center", va="center", fontsize=11,
                            color="white" if row[a, b] > 0.55 else "#1F2937")
            ax.set_xticks([0, 1], ["Normal", "Pneumonia"], fontsize=9)
            ax.set_yticks([0, 1], ["Normal", "Pneumonia"], fontsize=9)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.tick_params(length=0)
            if i == 1:
                ax.set_xlabel("Model decision", fontsize=9, color="#4B5563")
            if j == 0:
                ax.set_ylabel(f"{SITE_NAME[s]}\nTrue class", fontsize=10, color="#1F2937")
            if i == 0:
                ax.set_title(f"Trained on: {ARM_NAME[arm]}", fontsize=11, color="#1F2937")
            sens, spec = c["TP"] / (c["TP"] + c["FN"]), c["TN"] / (c["TN"] + c["FP"])
            ax.set_title((ax.get_title() + "\n" if i == 0 else "") + f"sens {100 * sens:.1f}%, spec {100 * spec:.1f}%",
                         fontsize=9.5 if i else 11, color="#1F2937")
    fig.suptitle({"pooled": "ConvNeXt-Tiny, one threshold per model (99% sensitivity on its own validation set)",
                  "argmax": "ConvNeXt-Tiny, default decision (most probable class; no threshold tuning)"}[rule], fontsize=11, color="#1F2937")
    out = v.REPORTS / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"pcxr_twosite_confusion_{rule}_{stamp}.png", dpi=200)


if __name__ == "__main__":
    main()

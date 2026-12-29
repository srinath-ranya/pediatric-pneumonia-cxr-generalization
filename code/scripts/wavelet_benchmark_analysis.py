"""Extra analyses of the finished D-033 / D-034 benchmark runs for the wavelet-effect report.

No training. Reads the saved outputs in runs/bench/20261124 (E1 final models, LR grid, low-data runs) and
runs/bench/20261125_noise (D-034, weights saved), and computes what the generated reports do not:

  A. per-class ensemble accuracy and paired per-class differences vs pixels (bootstrap over test images)
  B. calibration of the 3-seed ensembles: ECE (15 bins), NLL, Brier
  C. train accuracy at the last epoch (augmented / dropout on) vs test accuracy, and the loss change over the last
     20% of epochs (convergence)
  D. learning-rate sensitivity: validation accuracy at every grid rate
  E. coefficient statistics of each front-end on 10,000 training images: energy share of the low-pass band(s) and
     the noise-to-signal ratio each band sees after the model's own standardisation (analytic, clipping ignored)
  F. MNIST mechanism probe with the saved D-034 weights (lr 0.1): Gaussian noise SD 0.1 added everywhere, only on
     background pixels (clean value 0) or only on stroke pixels; same draws for every model
  G. figures (accuracy vs MACs, paired differences, noise curves, per-class deltas)

    python scripts/wavelet_benchmark_analysis.py            # writes reports/benchmark_wavelet_analysis_<stamp>.json
                                                            # and reports/figures/benchmark_wavelet_<stamp>/*.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.data import STATS, load  # noqa: E402
from bench.models import FrontEnd, build  # noqa: E402

RUNS = ROOT / "runs" / "bench" / "20261124"
NOISE_RUNS = ROOT / "runs" / "bench" / "20261125_noise"
SEEDS = (0, 100, 200)
CLASSES = {"mnist": [str(i) for i in range(10)],
           "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]}
FRONTENDS = ["pix", "resize16", "resize8", "haar-p1", "sym4-p1", "haar-p2", "sym4-p2", "ghm", "ghm2", "scat"]
R18_FE = ["pix", "haar-p1", "sym4-p1", "haar-p2", "sym4-p2", "ghm", "scat"]
BACKBONES = ["lin", "mlp", "cnn", "resnet18"]
# validated categorical palette (dataviz default, light): wavelet, resize, scattering, pixels
COL = {"wavelet": "#2a78d6", "resize": "#eb6834", "scat": "#1baf7a", "pix": "#555550"}


def kind(fe):
    return "pix" if fe in ("pix", "pixn") else "resize" if fe.startswith("resize") else "scat" if fe == "scat" else "wavelet"


def models_for(bb):
    return [f"{fe}:{bb}" for fe in (R18_FE if bb == "resnet18" else FRONTENDS)]


def run_dir(ds, model, seed, sub="final"):
    return RUNS / sub / f"{ds}_{model.replace(':', '_')}_s{seed}"


def ens_probs(ds, model):
    return np.mean([np.load(run_dir(ds, model, s) / "probs.npy").astype(np.float64) for s in SEEDS], axis=0)


def calib(P, y, bins=15):
    conf, pred = P.max(1), P.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    nll = -np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1)))
    onehot = np.eye(P.shape[1])[y]
    brier = np.mean(np.sum((P - onehot) ** 2, 1))
    return {"ece": ece, "nll": nll, "brier": brier, "mean_conf": conf.mean(), "acc": acc.mean()}


def per_class(ds, y, rng):
    out = {}
    for bb in ("cnn", "resnet18"):
        base = ens_probs(ds, f"pix:{bb}").argmax(1) == y
        for m in models_for(bb):
            ok = ens_probs(ds, m).argmax(1) == y
            rows = []
            for c in range(10):
                idx = np.nonzero(y == c)[0]
                d = ok[idx].astype(float) - base[idx].astype(float)
                bs = rng.integers(0, len(idx), (2000, len(idx)))
                boot = d[bs].mean(1)
                rows.append({"acc": ok[idx].mean(), "diff_vs_pix": d.mean(),
                             "ci": [np.percentile(boot, 2.5), np.percentile(boot, 97.5)]})
            out[m] = rows
    return out


def history_stats(ds):
    out = {}
    for bb in BACKBONES:
        for m in models_for(bb) + (["lenet5"] if bb == "lin" else []):
            tr, te, dl = [], [], []
            for s in SEEDS:
                d = run_dir(ds, m, s)
                met = json.loads((d / "metrics.json").read_text())
                h = np.genfromtxt(d / "history.csv", delimiter=",", names=True)
                n = len(h)
                k = max(1, int(round(0.8 * n)))
                tr.append(met["train_acc_last"]); te.append(met["eval_acc"])
                dl.append((h["loss"][-1] - h["loss"][k - 1]) / h["loss"][k - 1])
            out[m] = {"train_acc_last": float(np.mean(tr)), "test_acc": float(np.mean(te)),
                      "gap": float(np.mean(tr) - np.mean(te)), "loss_rel_change_last20pct": float(np.mean(dl)),
                      "epochs": int(n)}
    return out


def lr_grid(ds):
    out = {}
    for d in sorted((RUNS / "grid").glob(f"{ds}_*_s0")):
        cfg = json.loads((d / "config.json").read_text())
        met = json.loads((d / "metrics.json").read_text())
        out.setdefault(cfg["model"], {})[str(cfg["lr"])] = met["eval_acc"]
    return out


@torch.no_grad()
def band_stats(ds, n_img=10000):
    x, _, _, _ = load(ds, "test")  # training images (load returns train first); seed-0 permutation
    x = x[:n_img].float() / 255
    m_, s_ = STATS[ds]
    mean = torch.tensor(m_).view(1, -1, 1, 1); std = torch.tensor(s_).view(1, -1, 1, 1)
    z0 = (x - mean) / std
    cin = x.shape[1]
    out = {}
    for fe_name in FRONTENDS:
        fe = FrontEnd(fe_name, cin)
        z = fe(z0)  # (N, C', S, S), before the model's standardisation
        band_sd = z.std(dim=(0, 2, 3))  # what BatchNorm(affine=False) divides by (running stats ~ train stats)
        band_energy = (z ** 2).mean(dim=(0, 2, 3))
        pos_sd = z.std(dim=0)  # per band and position
        # white noise of SD sigma in [0,1] units = sigma/std_c per coefficient after an orthogonal transform; for
        # resize (antialiased average of f*f... pixels) its SD shrinks; measure it empirically instead of assuming
        g = torch.Generator().manual_seed(0)
        nz = fe(torch.randn((512,) + tuple(x.shape[1:]), generator=g) * 0.1 / std).std(dim=(0, 2, 3))
        if fe_name == "pix":  # pixel models have no per-band standardisation; inputs are channel-standardised only
            ratio = nz  # noise SD in the units the backbone sees (clean channel SD = 1)
            per_coef_ratio = (nz.view(-1, 1, 1) / pos_sd.clamp_min(1e-6))
        else:
            ratio = nz / band_sd
            per_coef_ratio = (nz.view(-1, 1, 1) / pos_sd.clamp_min(1e-6))
        # low-pass share: bands 0 of each channel group for DWT/GHM/resize; for scat order-0 paths
        C_out = z.shape[1]
        g_per_ch = C_out // cin
        lowpass = band_energy.view(cin, g_per_ch)[:, 0].sum() / band_energy.sum()
        out[fe_name] = {
            "shape": list(z.shape[1:]), "lowpass_energy_share": float(lowpass),
            "noise_to_signal_band_median": float(ratio.median()), "noise_to_signal_band_max": float(ratio.max()),
            "noise_to_signal_band_min": float(ratio.min()),
            "frac_coefs_noise_gt_signal": float((per_coef_ratio > 1).float().mean()),
            "frac_coefs_zero_var": float((pos_sd < 1e-6).float().mean()),
        }
    return out


@torch.no_grad()
def mnist_mask_probe(sigma=0.1):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, xe, ye = load("mnist", "test")
    xe = xe.float().to(dev) / 255; ye = ye.to(dev)
    m_, s_ = STATS["mnist"]
    mean = torch.tensor(m_, device=dev).view(1, -1, 1, 1); std = torch.tensor(s_, device=dev).view(1, -1, 1, 1)
    g = torch.Generator(device=dev).manual_seed(4321)
    noise = sigma * torch.randn(xe.shape, device=dev, generator=g)
    bg = (xe == 0).float()
    variants = {"clean": torch.zeros_like(xe), "everywhere": noise, "background_only": noise * bg,
                "strokes_only": noise * (1 - bg)}
    out = {"background_pixel_share": float(bg.mean())}
    for fe in ["pix", "pixn", "resize16", "resize8", "haar-p1", "sym4-p1", "haar-p2", "sym4-p2", "ghm", "ghm2", "scat"]:
        res = {k: [] for k in variants}
        for s in SEEDS:
            d = NOISE_RUNS / f"mnist_{fe}_cnn_lr0.1_s{s}"
            model = build(f"{fe}:cnn", 1)
            model.load_state_dict(torch.load(d / "model.pt", map_location=dev))
            model.to(dev).eval()
            for k, nv in variants.items():
                xb = (xe + nv).clamp(0, 1)
                pred = torch.cat([model((xb[i:i + 1000] - mean) / std).argmax(1) for i in range(0, len(xb), 1000)])
                res[k].append((pred == ye).float().mean().item())
        out[fe] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in res.items()}
    return out


def figures(res, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
    marker = {"pix": "s", "resize": "v", "wavelet": "o", "scat": "D"}
    outdir.mkdir(parents=True, exist_ok=True)
    for ds in ("mnist", "cifar10"):
        E1 = res[ds]["E1"]
        # 1. accuracy vs MACs, one panel per conv backbone
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, bb in zip(axs, ("cnn", "resnet18")):
            for m in models_for(bb):
                fe = m.split(":")[0]; k = kind(fe); r = E1[m]
                ax.scatter(r["MACs"] / 1e6, 100 * r["ens"], s=46, c=COL[k], marker=marker[k], edgecolors="#fcfcfb",
                           linewidths=1.5, zorder=3)
                ax.annotate(fe, (r["MACs"] / 1e6, 100 * r["ens"]), xytext=(4, 3), textcoords="offset points",
                            fontsize=7.5, color="#3d3d3a")
            ax.set_xscale("log"); ax.set_xlabel("MACs (millions, log scale)"); ax.set_ylabel("test accuracy, 3-seed ensemble (%)")
            ax.set_title(f"{ds.upper()} - {bb}", loc="left", fontsize=10)
        h = [plt.Line2D([], [], ls="", marker=marker[k], color=COL[k], label=l, markersize=7)
             for k, l in (("pix", "pixels"), ("resize", "resize control"), ("wavelet", "lossless wavelet"), ("scat", "scattering"))]
        fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(outdir / f"{ds}_acc_vs_macs.png", dpi=160); plt.close(fig)

        # 2. paired differences vs pixels, all backbones
        pairs = [p for p in res[ds]["pairs"] if p["b"].startswith("pix:")]
        fig, ax = plt.subplots(figsize=(7, 0.22 * len(pairs) + 1))
        for i, p in enumerate(pairs[::-1]):
            fe = p["a"].split(":")[0]; c = COL[kind(fe)]
            ax.plot([100 * p["ci"][0], 100 * p["ci"][1]], [i, i], color=c, lw=2, solid_capstyle="round")
            ax.scatter(100 * p["diff"], i, s=30, color=c, marker=marker[kind(fe)], zorder=3, edgecolors="#fcfcfb")
        ax.axvline(0, color="#8a8a85", lw=1)
        ax.set_yticks(range(len(pairs))); ax.set_yticklabels([p["a"] for p in pairs[::-1]], fontsize=7.5)
        ax.set_xlabel("ensemble accuracy minus the pixel model on the same backbone (points, 95% CI)")
        ax.set_title(f"{ds.upper()}: front-end vs pixels", loc="left", fontsize=10)
        fig.tight_layout(); fig.savefig(outdir / f"{ds}_paired_vs_pix.png", dpi=160); plt.close(fig)

        # 3. noise curves
        fig, axs = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
        for ax, bb in zip(axs, BACKBONES):
            for m in models_for(bb):
                fe = m.split(":")[0]; k = kind(fe); r = E1[m]
                ys = [100 * r["seed_mean"]] + [100 * r["noise"][s] for s in ("0.05", "0.1", "0.2")]
                ax.plot([0, 0.05, 0.1, 0.2], ys, color=COL[k], marker=marker[k], lw=1.6 if k != "wavelet" else 1.1,
                        markersize=4, alpha=1 if k != "wavelet" else 0.75)
            ax.set_title(bb, loc="left", fontsize=10); ax.set_xlabel("noise SD")
        axs[0].set_ylabel("test accuracy (%)")
        fig.suptitle(f"{ds.upper()}: test-time Gaussian noise (mean of 3 seeds)", x=0.01, ha="left", fontsize=10)
        fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
        fig.tight_layout(rect=(0, 0.08, 1, 0.95)); fig.savefig(outdir / f"{ds}_noise.png", dpi=160); plt.close(fig)

        # 4. per-class difference heatmap (cnn + resnet18), diverging blue-gray-red
        rows = [m for bb in ("cnn", "resnet18") for m in models_for(bb) if not m.startswith("pix:")]
        M = np.array([[100 * r["diff_vs_pix"] for r in res[ds]["per_class"][m]] for m in rows])
        lim = np.abs(M).max()
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f0efec", "#2a78d6"])
        fig, ax = plt.subplots(figsize=(8, 0.3 * len(rows) + 1.2))
        im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES[ds], rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=7.5); ax.grid(False)
        for i in range(M.shape[0]):
            for j in range(10):
                ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=6.5, color="#1f1f1d")
        fig.colorbar(im, ax=ax, label="per-class accuracy minus pixels (points)", shrink=0.8)
        ax.set_title(f"{ds.upper()}: per-class change vs the pixel model of the same backbone", loc="left", fontsize=10)
        fig.tight_layout(); fig.savefig(outdir / f"{ds}_per_class_delta.png", dpi=160); plt.close(fig)


def main():
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rng = np.random.default_rng(0)
    res = {}
    src = {"mnist": "benchmark_mnist_20261125-144839.json", "cifar10": "benchmark_cifar10_20261125-144937.json"}
    for ds in ("mnist", "cifar10"):
        rep = json.loads((ROOT / "reports" / src[ds]).read_text())
        _, _, _, ye = load(ds, "test")
        y = ye.numpy()
        r = {"E1": rep["E1"], "pairs": rep["pairs"], "E2": rep["E2"]}
        r["calibration"] = {m: calib(ens_probs(ds, m), y) for bb in BACKBONES for m in models_for(bb)}
        r["per_class"] = per_class(ds, y, rng)
        r["history"] = history_stats(ds)
        r["lr_grid"] = lr_grid(ds)
        r["band_stats"] = band_stats(ds)
        res[ds] = r
        print(ds, "done", flush=True)
    res["mnist_mask_probe"] = mnist_mask_probe()
    print("probe done", flush=True)
    figdir = ROOT / "reports" / "figures" / f"benchmark_wavelet_{stamp}"
    figures(res, figdir)
    keep = {ds: {k: v for k, v in res[ds].items() if k not in ("E1", "pairs", "E2")} for ds in ("mnist", "cifar10")}
    keep["mnist_mask_probe"] = res["mnist_mask_probe"]
    keep["figures"] = str(figdir.relative_to(ROOT))
    out = ROOT / "reports" / f"benchmark_wavelet_analysis_{stamp}.json"
    out.write_text(json.dumps(keep, indent=1, default=float))
    print(out)


if __name__ == "__main__":
    main()

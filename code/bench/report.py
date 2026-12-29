"""Benchmark report (D-033, docs/benchmark_plan.md) for one dataset, from the finished runs in --root.

    python -m bench.report --root runs/bench/20261124 --dataset mnist [--latency]

Writes reports/benchmark_<dataset>_<stamp>.md and .json (new names every time; nothing is overwritten).

Contents, as fixed in the plan before any run:
  E1  per model: test accuracy mean +/- SD over the 3 seeds; ensemble (mean softmax) accuracy with a 95% bootstrap
      CI over test images (2,000 resamples); parameters; MACs (front-end analytic + backbone fvcore).
      Paired comparisons on the same backbone: each wavelet front-end vs pix and vs its size-matched resize control,
      difference of ensemble accuracy with a paired bootstrap CI and McNemar's exact test.
  E2  low-data ensembles (1%, 10%), paired vs pix:cnn and resize8:cnn (pix:lin for scat:lin).
  E3  noise robustness: mean accuracy over seeds at noise SD 0.05, 0.1, 0.2.
  Latency (--latency): CPU, batch 1, 1 thread, median of 200 runs after 20 warm-up runs, random weights (latency
      does not depend on the weights). Run it only when the machine is otherwise idle.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

from bench.run import LOW_MODELS, SEEDS, models, tag

B = 2000
WAVELETS = ["haar-p1", "sym4-p1", "haar-p2", "sym4-p2", "ghm", "ghm2", "scat"]
CONTROL = {"haar-p1": "resize16", "sym4-p1": "resize16", "haar-p2": "resize8", "sym4-p2": "resize8",
           "ghm": "resize8", "ghm2": "resize8", "scat": "resize8"}

LIT = {
    "mnist": [
        ("Best when the dataset appeared", "LeNet-5 (LeCun et al. 1998)", "99.05 (0.95% error); 99.2 with distortions",
         "no augmentation for the 0.95% figure"),
        ("Wavelet milestone", "Scattering + Gaussian SVM (Bruna & Mallat 2013)", "99.57 (0.43% error)",
         "fixed scattering, no learned features"),
        ("Best today", "Homogeneous vector capsules, ensemble (Byerly et al. 2021)", "99.87",
         "ensemble, augmentation"),
    ],
    "cifar10": [
        ("When the dataset appeared", "Krizhevsky 2009 tech report, two-layer DBN + logistic regression", "65",
         "as cited in Krizhevsky 2010, section 3"),
        ("Best published before it (2010)", "Sparse coding (as cited in Krizhevsky 2010)", "74.5",
         "cited as the best published result at the time"),
        ("Soon after", "Krizhevsky 2010, convolutional DBN", "78.90",
         "Table 2 of the paper (checked 2026-11-25); pre-trained on 1.6M unlabelled tiny images"),
        ("Best before dropout (no augmentation)", "Hinton et al. 2012", "81.5 (18.5% error)", ""),
        ("Dropout", "Hinton et al. 2012", "83.4 (16.6% error)", ""),
        ("Wavelet milestone", "Scattering + ResNet hybrid (Oyallon et al. 2017)", "93.1",
         "augmentation; scattering + linear/FC much lower (84.7)"),
        ("Best today", "ViT-H/14 pretrained on JFT-300M (Dosovitskiy et al. 2020)", "about 99.5",
         "300M extra images; not from scratch"),
    ],
}


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def mcnemar(ca, cb):
    b = int(np.sum(ca & ~cb)); c = int(np.sum(~ca & cb)); n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p), b, c


def load_group(root, sub, stem, ye):
    accs, P, met = [], None, []
    for s in SEEDS:
        d = root / sub / f"{stem}_s{s}"
        if not (d / "metrics.json").exists():
            return None
        m = json.loads((d / "metrics.json").read_text()); met.append(m)
        p = np.load(d / "probs.npy").astype(np.float32)
        accs.append(float((p.argmax(1) == ye).mean()))
        P = p if P is None else P + p
    correct = (P / len(SEEDS)).argmax(1) == ye
    return {"seed_acc": accs, "correct": correct, "metrics": met}


def latency_ms(name, cin, runs=200, warmup=20):
    import torch
    from bench.models import build
    torch.set_num_threads(1)
    m = build(name, cin).eval()
    x = torch.randn(1, cin, 32, 32)
    with torch.inference_mode():
        for _ in range(warmup):
            m(x)
        t = []
        for _ in range(runs):
            t0 = time.perf_counter(); m(x); t.append((time.perf_counter() - t0) * 1000)
    return statistics.median(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--dataset", choices=["mnist", "cifar10"], required=True)
    ap.add_argument("--latency", action="store_true")
    a = ap.parse_args()
    from bench.data import load
    ye = load(a.dataset, "test", 1.0)[3].numpy()
    cin = 1 if a.dataset == "mnist" else 3
    n = len(ye)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(B, n))

    def ens_ci(c):
        return ci(c[idx].mean(1))

    def paired(ca, cb):
        d = ca.astype(np.float32) - cb.astype(np.float32)
        lo, hi = ci(d[idx].mean(1))
        p, b, c = mcnemar(ca, cb)
        return {"diff": float(d.mean()), "ci": [lo, hi], "mcnemar_p": p, "only_a": b, "only_b": c,
                "excludes_0": bool(lo > 0 or hi < 0)}

    E1 = {}
    for m in models():
        g = load_group(a.root, "final", f"{a.dataset}_{tag(m)}", ye)
        if g is None:
            continue
        met = g["metrics"][0]
        r = {"seed_mean": statistics.mean(g["seed_acc"]), "seed_sd": statistics.stdev(g["seed_acc"]),
             "ens": float(g["correct"].mean()), "ens_ci": ens_ci(g["correct"]), "params": met["params"],
             "MACs": met["MACs"], "frontend_MACs": met["frontend_MACs"], "lr": None,
             "noise": {s: statistics.mean(x[f"noise_{s}_acc"] for x in g["metrics"]) for s in ("0.05", "0.1", "0.2")}}
        cfg = json.loads((a.root / "final" / f"{a.dataset}_{tag(m)}_s0" / "config.json").read_text())
        r["lr"] = cfg["lr"]
        if a.latency:
            r["cpu_ms"] = latency_ms(m, cin)
        r["_c"] = g["correct"]
        E1[m] = r

    PAIRS = []
    for bb in ("lin", "mlp", "cnn", "resnet18"):
        for w in WAVELETS:
            A = f"{w}:{bb}"
            if A not in E1:
                continue
            for ref in ("pix", CONTROL[w]):
                Bm = f"{ref}:{bb}"
                if Bm in E1:
                    PAIRS.append({"a": A, "b": Bm, **paired(E1[A]["_c"], E1[Bm]["_c"])})

    E2 = {}
    for frac in (0.01, 0.1):
        for m in LOW_MODELS:
            g = load_group(a.root, "low", f"{a.dataset}_f{frac}_{tag(m)}", ye)
            if g is None:
                continue
            E2[(frac, m)] = {"seed_mean": statistics.mean(g["seed_acc"]), "seed_sd": statistics.stdev(g["seed_acc"]),
                             "ens": float(g["correct"].mean()), "ens_ci": ens_ci(g["correct"]), "_c": g["correct"],
                             "n_train": json.loads((a.root / "low" / f"{a.dataset}_f{frac}_{tag(m)}_s0" /
                                                    "config.json").read_text())["n_train"]}
    LOWPAIRS = []
    for frac in (0.01, 0.1):
        for m in LOW_MODELS:
            if (frac, m) not in E2 or m.startswith(("pix", "resize")):
                continue
            refs = ["pix:lin"] if m.endswith(":lin") else ["pix:cnn", "resize8:cnn"]
            for ref in refs:
                if (frac, ref) in E2:
                    LOWPAIRS.append({"frac": frac, "a": m, "b": ref, **paired(E2[(frac, m)]["_c"], E2[(frac, ref)]["_c"])})

    # ---------------- markdown
    pct = lambda x: f"{100 * x:.2f}"
    L = [f"# Benchmark: wavelet-input models on {a.dataset.upper()} (D-033)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m bench.report` from `{a.root.as_posix()}`. Protocol "
         "fixed before any run: `docs/benchmark_plan.md`. Test set: official 10,000 images, scored once per final model.",
         "", "## E1. Full training set", "",
         "Accuracy in %. Ensemble = mean softmax of seeds 0, 100, 200; CI = 95% bootstrap over test images. "
         "MACs = front-end (analytic) + backbone (fvcore)." + (" CPU latency: batch 1, 1 thread, median of 200." if a.latency else
                                                               " CPU latency: not measured in this report (machine busy)."), "",
         "| Model | LR | Seeds mean +/- SD | Ensemble | 95% CI | Error (ens.) | Params (k) | MACs (M) | front-end MACs (M) |"
         + (" CPU ms |" if a.latency else ""),
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |" + (" --- |" if a.latency else "")]
    for m, r in E1.items():
        L.append(f"| `{m}` | {r['lr']} | {pct(r['seed_mean'])} +/- {pct(r['seed_sd'])} | {pct(r['ens'])} | "
                 f"{pct(r['ens_ci'][0])}-{pct(r['ens_ci'][1])} | {pct(1 - r['ens'])} | {r['params'] / 1e3:.1f} | "
                 f"{r['MACs'] / 1e6:.2f} | {r['frontend_MACs'] / 1e6:.3f} |" + (f" {r['cpu_ms']:.2f} |" if a.latency else ""))
    L += ["", "### Paired comparisons (ensemble accuracy, A - B, percentage points)", "",
          "A difference counts only if its CI excludes 0; with 13 comparisons per backbone, read the pattern.", "",
          "| A | B | A - B | 95% CI | CI excludes 0 | McNemar p | only A right | only B right |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for p in PAIRS:
        L.append(f"| `{p['a']}` | `{p['b']}` | {100 * p['diff']:+.2f} | {100 * p['ci'][0]:+.2f} to {100 * p['ci'][1]:+.2f} | "
                 f"{'yes' if p['excludes_0'] else 'no'} | {p['mcnemar_p']:.3g} | {p['only_a']} | {p['only_b']} |")
    L += ["", "## E2. Low data (class-balanced subsets)", "",
          "| Fraction | Train images | Model | Seeds mean +/- SD | Ensemble | 95% CI |", "| --- | --- | --- | --- | --- | --- |"]
    for (frac, m), r in E2.items():
        L.append(f"| {frac:g} | {r['n_train']} | `{m}` | {pct(r['seed_mean'])} +/- {pct(r['seed_sd'])} | {pct(r['ens'])} | "
                 f"{pct(r['ens_ci'][0])}-{pct(r['ens_ci'][1])} |")
    L += ["", "| Fraction | A | B | A - B | 95% CI | CI excludes 0 | McNemar p |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for p in LOWPAIRS:
        L.append(f"| {p['frac']:g} | `{p['a']}` | `{p['b']}` | {100 * p['diff']:+.2f} | {100 * p['ci'][0]:+.2f} to "
                 f"{100 * p['ci'][1]:+.2f} | {'yes' if p['excludes_0'] else 'no'} | {p['mcnemar_p']:.3g} |")
    L += ["", "## E3. Gaussian noise at test time (mean accuracy over seeds, %)", "",
          "Noise SD in [0, 1] pixel units, clipped; identical draws for every model; no retraining. Drop = clean - noisy.", "",
          "| Model | Clean | SD 0.05 | SD 0.1 | SD 0.2 | Drop at 0.2 |", "| --- | --- | --- | --- | --- | --- |"]
    for m, r in E1.items():
        nz = r["noise"]
        L.append(f"| `{m}` | {pct(r['seed_mean'])} | {pct(nz['0.05'])} | {pct(nz['0.1'])} | {pct(nz['0.2'])} | "
                 f"{pct(r['seed_mean'] - nz['0.2'])} |")
    L += ["", "## Against the published state of the art", "",
          "Literature values come with their own training conditions (augmentation, ensembles, extra data); they are "
          "context, not paired comparisons.", "", "| Reference point | Method | Accuracy (%) | Conditions |",
          "| --- | --- | --- | --- |"]
    for row in LIT[a.dataset]:
        L.append("| " + " | ".join(row) + " |")
    best = max(E1.items(), key=lambda kv: kv[1]["ens"]) if E1 else None
    if best:
        L.append(f"| This benchmark, best ensemble | `{best[0]}` | {pct(best[1]['ens'])} | 3-seed ensemble, recipe above |")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path("reports") / f"benchmark_{a.dataset}_{stamp}"
    assert not out.with_suffix(".md").exists()
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    strip = lambda d: {k: v for k, v in d.items() if k != "_c"}
    out.with_suffix(".json").write_text(json.dumps(
        {"E1": {m: strip(r) for m, r in E1.items()}, "pairs": PAIRS,
         "E2": {f"{f}|{m}": strip(r) for (f, m), r in E2.items()}, "low_pairs": LOWPAIRS}, indent=1), encoding="utf-8")
    print(out.with_suffix(".md"))


if __name__ == "__main__":
    main()

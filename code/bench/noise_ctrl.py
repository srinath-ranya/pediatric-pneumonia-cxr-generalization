"""Controlled noise follow-up (D-034, docs/benchmark_plan.md, addendum 2026-11-25).

In E3 the pixel-input CNN collapsed under test-time Gaussian noise while wavelet-input CNNs did not, but the selected
learning rate (0.01 vs 0.1) and the input standardisation layer differed between them. Here every front-end is trained
with the small CNN at BOTH learning rates, and `pixn` (pixels + the same standardisation layer) is added, so the
front-end, the learning rate and the standardisation layer can be separated. MNIST, full training set, 15 epochs,
seeds 0/100/200, official test set, noise SD 0.05/0.1/0.2 (identical draws). Weights are saved.

    python -m bench.noise_ctrl --root runs/bench/20261125_noise          # train (resumable)
    python -m bench.noise_ctrl --root runs/bench/20261125_noise --report # write reports/benchmark_noise_<stamp>.md
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from bench.run import FES, SEEDS, run

FRONTENDS = ["pix", "pixn"] + FES[1:]
LRS = [0.01, 0.1]
NOISE = ("0.05", "0.1", "0.2")


def report(root: Path):
    rows = []
    for fe in FRONTENDS:
        for lr in LRS:
            ms = []
            for s in SEEDS:
                p = root / f"mnist_{fe}_cnn_lr{lr}_s{s}" / "metrics.json"
                if p.exists():
                    ms.append(json.loads(p.read_text()))
            if len(ms) < 2:
                continue
            r = {"fe": fe, "lr": lr, "n": len(ms)}
            for k in ["eval_acc"] + [f"noise_{s}_acc" for s in NOISE]:
                v = [m[k] for m in ms]
                r[k] = (statistics.mean(v), statistics.stdev(v))
            rows.append(r)
    f = lambda t: f"{100 * t[0]:.2f} +/- {100 * t[1]:.2f}"
    L = ["# Controlled noise test: MNIST, small CNN, two fixed learning rates (D-034)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} from `{root.as_posix()}`. Test accuracy in %, mean +/- SD over "
         "seeds 0, 100, 200. Noise: Gaussian, SD in [0, 1] pixel units, clipped, identical draws for every model. "
         "`pixn` = pixels with the same input standardisation layer as the other front-ends.", "",
         "| Front-end | LR | Clean | SD 0.05 | SD 0.1 | SD 0.2 |", "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        L.append(f"| `{r['fe']}` | {r['lr']} | {f(r['eval_acc'])} | " + " | ".join(f(r[f'noise_{s}_acc']) for s in NOISE) + " |")
    out = Path("reports") / f"benchmark_noise_{time.strftime('%Y%m%d-%H%M%S')}"
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(out.with_suffix(".md"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        return report(a.root)
    a.root.mkdir(parents=True, exist_ok=True)
    log = open(a.root / "run.log", "a", encoding="utf-8")
    for s in SEEDS:  # seed-major, so a usable 1-seed picture exists early
        for lr in LRS:
            for fe in FRONTENDS:
                run(["--dataset", "mnist", "--model", f"{fe}:cnn", "--lr", lr, "--epochs", 15, "--seed", s,
                     "--split", "test", "--save-weights"], a.root / f"mnist_{fe}_cnn_lr{lr}_s{s}", log)
    print(time.strftime("%H:%M"), "DONE", file=log, flush=True)


if __name__ == "__main__":
    main()

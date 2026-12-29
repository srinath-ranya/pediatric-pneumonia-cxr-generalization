"""Plot training curves (loss and accuracy per epoch) for one or more runs, to judge convergence.

    python -m lcrp.plot_curves runs/2c-conv/<run1> runs/2c-conv/<run2> ... --out reports/figures/convergence.png

Each run becomes one row of two panels:
- Loss: training loss as logged during training (train mode, with augmentation and dropout), training loss in
  eval mode (no augmentation), validation loss and, if logged with --monitor-test, test loss.
- Accuracy: training (eval mode), validation and test accuracy.
Dotted vertical line: Adam -> SGD switch. Dashed vertical line: epoch picked by validation accuracy.
Also prints a convergence table: mean of each curve over the last 5 epochs, and its change from the 5 epochs before.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLS = ["train_loss", "train_eval_loss", "val_loss", "test_loss", "train_eval_acc", "val_acc", "test_acc"]


def load(run: Path):
    rows = list(csv.DictReader(open(run / "history.csv", encoding="utf-8")))
    h = {k: [float(r[k]) for r in rows] for k in rows[0] if k != "optimizer"}
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    met = json.loads((run / "test_metrics.json").read_text(encoding="utf-8"))
    return h, cfg, met


def window(xs, a, b):
    seg = xs[a:b]
    return sum(seg) / len(seg) if seg else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; not overwriting.")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(args.runs), 2, figsize=(12, 3.2 * len(args.runs)), squeeze=False)
    print("| Run | Epochs | Curve | Mean, last 5 epochs | Change vs previous 5 |")
    print("| --- | --- | --- | --- | --- |")
    for i, run in enumerate(args.runs):
        h, cfg, met = load(run)
        ep = h["epoch"]
        label = f"{cfg['model']}{' (pretrained)' if cfg['pretrained'] else ''}, {cfg['epochs']} epochs"
        ax_l, ax_a = axes[i]
        for k, style in (("train_loss", ":"), ("train_eval_loss", "-"), ("val_loss", "-"), ("test_loss", "-")):
            if k in h:
                ax_l.plot(ep, h[k], style, label=k)
        for k in ("train_eval_acc", "val_acc", "test_acc"):
            if k in h:
                ax_a.plot(ep, h[k], label=k)
        for ax in (ax_l, ax_a):
            if cfg.get("switch_epoch_effective"):
                ax.axvline(cfg["switch_epoch_effective"] + 0.5, color="grey", ls=":", lw=1)
            ax.axvline(met["best_epoch"], color="black", ls="--", lw=1)
            ax.set_xlabel("epoch")
            ax.grid(alpha=0.3)
        ax_l.set_yscale("log")
        ax_l.set_ylabel("cross-entropy (log)")
        ax_a.set_ylabel("accuracy")
        ax_a.set_ylim(0, 1.02)
        ax_l.set_title(f"{label}: loss")
        ax_a.set_title(f"{label}: accuracy (best epoch {met['best_epoch']}, test {met['accuracy']:.3f})")
        ax_l.legend(fontsize=7)
        ax_a.legend(fontsize=7, loc="lower right")
        n = len(ep)
        for k in COLS:
            if k in h:
                last, prev = window(h[k], n - 5, n), window(h[k], n - 10, n - 5)
                print(f"| {run.name} | {n} | {k} | {last:.4f} | {last - prev:+.4f} |")
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()

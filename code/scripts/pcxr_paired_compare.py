"""Paired comparisons between D-040 models (scripts/pcxr_finetune.py runs): difference of the 3-seed ensembles on the same
618 test images, 95% CI by bootstrapping patient groups (2,000 resamples, the same resamples for both models).

    python scripts/pcxr_paired_compare.py      # prints; the D-040 report quotes the output
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_finetune as f  # noqa: E402

PAIRS = [("mobilenet_v3_small-haar1", "mobilenet_v3_small-img224"), ("resnet18-haar1", "resnet18-img224"),
         ("mobilenet_v3_small-haar2", "mobilenet_v3_small-img112"), ("resnet18-haar2", "resnet18-img112"),
         ("mobilenet_v3_small-twobranch", "mobilenet_v3_small-img224"),
         ("mobilenet_v3_small-twobranch", "mobilenet_v3_small-haar1"),
         ("mobilenet_v3_small-haar2", "mobilenet_v3_small-img224"),
         ("mobilenet_v3_small-img224", "resnet50-img224"), ("mobilenet_v3_small-img448", "mobilenet_v3_small-img224"),
         ("convnext_tiny-haar1", "convnext_tiny-img224"), ("convnext_tiny-haar2", "convnext_tiny-img112"),
         ("convnext_tiny-img224", "resnet50-img224"), ("convnext_tiny-img112", "mobilenet_v3_small-img224"),
         # vision transformers (D-044)
         ("swin_tiny-img224", "convnext_tiny-img224"), ("deit_small-img224", "resnet50-img224"),
         ("dinov2_small-img224", "deit_small-img224"), ("tinyvit_5m-img224", "mobilenet_v3_small-img224"),
         ("mobilevit_xs-img224", "mobilenet_v3_small-img224"), ("deit_tiny-img224", "mobilenet_v3_small-img224")]


def main():
    _, y, split, g = f.load_split()
    te = np.nonzero(split == "test")[0]
    y, g = y[te], g[te]
    P = lambda e: np.mean([np.array(json.loads(p.read_text())["test_probs"]) for p in sorted((f.RUNS / e).glob("s*.json"))], 0)
    ug, inv = np.unique(g, return_inverse=True)
    mem = [np.nonzero(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(0)
    B = [np.concatenate([mem[i] for i in rng.integers(0, len(ug), len(ug))]) for _ in range(2000)]

    def m(Pp, idx):
        return np.array([balanced_accuracy_score(y[idx], Pp[idx].argmax(1)),
                         roc_auc_score(y[idx] != 0, Pp[idx, 1] + Pp[idx, 2]),
                         np.mean([roc_auc_score(y[idx] == c, Pp[idx, c]) for c in range(3)])])

    print("difference a - b, ensemble; [95% patient-group bootstrap CI]; columns: 3-class balanced accuracy, "
          "pneumonia-vs-normal AUC, macro AUC")
    for a, b in PAIRS:
        Pa, Pb = P(a), P(b)
        d0 = m(Pa, np.arange(len(y))) - m(Pb, np.arange(len(y)))
        d = np.array([m(Pa, i) - m(Pb, i) for i in B])
        lo, hi = np.percentile(d, 2.5, 0), np.percentile(d, 97.5, 0)
        print(f"{a} - {b}: " + "  ".join(f"{100 * d0[k]:+.1f} [{100 * lo[k]:+.1f}, {100 * hi[k]:+.1f}]" for k in range(3)))


if __name__ == "__main__":
    main()

"""Metrics as defined in the paper (Eqs. 1-5), per class and macro-averaged.

The paper's Table 3 (accuracy 98.5% with ~89% sensitivity/specificity) is impossible for a single binary
problem, so we also report `ovr_accuracy`: the mean one-vs-rest accuracy over classes, which is one
reading under which those numbers fit together (docs/lcrp_paper_notes.md, gap 3).
"""

from __future__ import annotations

import numpy as np


def confusion(y_true, y_pred, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def _div(a, b):
    return float(a) / float(b) if b else 0.0


def compute_metrics(y_true, y_pred, classes) -> dict:
    n = len(classes)
    cm = confusion(y_true, y_pred, n)
    total = cm.sum()
    per_class = {}
    for k, name in enumerate(classes):
        tp = cm[k, k]
        fn = cm[k].sum() - tp
        fp = cm[:, k].sum() - tp
        tn = total - tp - fn - fp
        sens = _div(tp, tp + fn)
        prec = _div(tp, tp + fp)
        per_class[name] = {
            "support": int(cm[k].sum()),
            "sensitivity": sens,
            "specificity": _div(tn, tn + fp),
            "precision": prec,
            "f1": _div(2 * sens * prec, sens + prec),
            "ovr_accuracy": _div(tp + tn, total),
        }

    def macro(key):
        return float(np.mean([v[key] for v in per_class.values()]))

    return {
        "n": int(total),
        "accuracy": _div(np.trace(cm), total),
        "macro_sensitivity": macro("sensitivity"),
        "macro_specificity": macro("specificity"),
        "macro_precision": macro("precision"),
        "macro_f1": macro("f1"),
        "ovr_accuracy": macro("ovr_accuracy"),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classes": list(classes),
    }

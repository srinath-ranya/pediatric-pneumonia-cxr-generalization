"""Frozen-feature baseline (D-020): ImageNet backbone as a fixed feature extractor + logistic regression, same CV folds.

    python -m lcrp.frozen --backbone resnet50
    python -m lcrp.frozen --backbone densenet121 --C 0.1

Features are the global-average-pooled activations before the classifier, computed once per image with the evaluation
transform (mean filter, resize 256, centre crop 224; no augmentation). For each fold, a standardiser and a multinomial
logistic regression are fitted on the training folds only and applied to the held-out fold. Writes
runs/cv/<timestamp>_frozen-<backbone>/ with oof_predictions.csv (same format as lcrp.cv, so lcrp.report_metrics works),
summary.json and summary.md, and appends a line to runs/cv/results.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from lcrp.data import CLASSES_4, CTList, split_transforms
from lcrp.metrics import compute_metrics
from lcrp.models import INPUT_SIZE, build_model


def feature_extractor(name: str) -> nn.Module:
    m = build_model(name, 4, pretrained=True)
    if hasattr(m, "fc"):
        m.fc = nn.Identity()
    elif name == "densenet121":
        m.classifier = nn.Identity()
    elif name in ("efficientnet_b0", "mobilenet_v3_large", "mobilenet_v3_small"):
        m.classifier = nn.Identity()
    elif hasattr(m, "reset_classifier"):  # timm
        m.reset_classifier(0)
    else:
        raise ValueError(f"No frozen-feature head rule for {name}")
    return m.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="resnet50", choices=sorted(k for k in INPUT_SIZE if k != "alexnet"))
    ap.add_argument("--data", type=Path, default=Path("datasets/Kaggle-orig-clean"))
    ap.add_argument("--folds", type=Path, default=Path("splits/kaggle_orig_clean_cv5.csv"))
    ap.add_argument("--C", type=float, default=1.0, help="inverse L2 strength of the logistic regression")
    ap.add_argument("--mean-filter", type=int, default=3)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/cv"))
    args = ap.parse_args()
    os.environ.setdefault("TORCH_HOME", str(Path("models/torch").resolve()))
    os.environ.setdefault("HF_HOME", str(Path("models/hf").resolve()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = list(csv.DictReader(open(args.folds, encoding="utf-8")))
    items = [(args.data / r["path"], r["label"]) for r in rows]
    fold = np.array([int(r["fold"]) for r in rows])
    pre, tf = split_transforms(INPUT_SIZE[args.backbone], False, args.mean_filter)
    ds = CTList(items, transform=tf, pre=pre)
    y = np.array([t for _, t in ds.samples])

    model = feature_extractor(args.backbone).to(device)
    feats = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=64, shuffle=False):
            feats.append(model(x.to(device)).float().flatten(1).cpu().numpy())
    X = np.concatenate(feats)

    classes = list(CLASSES_4)
    probs = np.zeros((len(y), len(classes)))
    summaries = []
    for k in sorted(set(fold)):
        tr, va = fold != k, fold == k
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=5000))
        clf.fit(X[tr], y[tr])
        probs[va] = clf.predict_proba(X[va])
        m = compute_metrics(list(y[va]), list(probs[va].argmax(1)), classes)
        summaries.append({"fold": int(k), "acc": m["accuracy"], "macro_f1": m["macro_f1"]})
    pred = probs.argmax(1)
    pooled = compute_metrics(list(y), list(pred), classes)
    accs = np.array([s["acc"] for s in summaries])

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.runs_dir / f"{stamp}_frozen-{args.backbone}_C{args.C:g}"
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "oof_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "true", "pred", *[f"p_{c}" for c in classes]])
        for (path, _), t, p, pr in zip(ds.samples, y, pred, probs):
            w.writerow([Path(path).as_posix(), classes[t], classes[p], *[f"{v:.4f}" for v in pr]])
    summary = {"config": {k: str(v) for k, v in vars(args).items()}, "feature_dim": int(X.shape[1]),
               "folds": summaries, "acc_mean": float(accs.mean()), "acc_sd": float(accs.std(ddof=1)), "pooled_oof": pooled}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = [f"# Frozen-feature run {run_dir.name}", "", f"Backbone {args.backbone} (ImageNet, frozen), {X.shape[1]}-d features, "
          f"logistic regression C={args.C}.", "", "| Fold | Acc | Macro F1 |", "| --- | --- | --- |"]
    md += [f"| {s['fold']} | {s['acc']*100:.1f} | {s['macro_f1']*100:.1f} |" for s in summaries]
    md += [f"| **mean ± sd** | {accs.mean()*100:.1f} ± {accs.std(ddof=1)*100:.1f} | |", "",
           f"Pooled out-of-fold accuracy {pooled['accuracy']*100:.1f}, macro F1 {pooled['macro_f1']*100:.1f}.", ""]
    (run_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    results = args.runs_dir / "results.csv"
    with open(results, "a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow([run_dir.name, f"frozen-{args.backbone}", True, 0, "logreg", "", "", f"C={args.C:g}", "",
                                 False, 0.0, len(summaries), f"{accs.mean():.4f}", f"{accs.std(ddof=1):.4f}",
                                 f"{np.mean([s['macro_f1'] for s in summaries]):.4f}", "", "", "", f"{pooled['accuracy']:.4f}"])


if __name__ == "__main__":
    main()

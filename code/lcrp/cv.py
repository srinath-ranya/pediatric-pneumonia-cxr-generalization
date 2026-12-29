"""k-fold cross-validation of one training configuration (D-015). Run from the repo root in the AI-ML env:

    python -m lcrp.cv --model resnet50 --pretrained                       # D-013 settings, 30 epochs
    python -m lcrp.cv --model alexnet --epochs 100 --schedule cosine --weight-decay 5e-4 --tag try1

For each fold k, the model is trained on the other folds and scored on fold k. There is no epoch selection: the score
is the held-out fold at the final epoch (plus, for stability, the mean over the last 5 epochs), so the configuration,
not a lucky epoch, is what gets measured. The test split is never loaded.

Each run writes runs/cv/<timestamp>_<model>_<tag>/ (never overwritten) with config.json, fold<k>_history.csv,
oof_predictions.csv (out-of-fold, final epoch), summary.json and summary.md, and appends one line to
runs/cv/results.csv so configurations can be compared.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lcrp.data import CLASSES_4, CTList, split_transforms
from lcrp.metrics import compute_metrics
from lcrp.models import build_model, check_model_name, input_size, safe_name
from lcrp.train import make_optimizer, predict, seed_everything


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=check_model_name, required=True,
                    help="lcrp model name or a wavelet model wav:<frontend>:<backbone> (see wavescreen.models)")
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("datasets/Kaggle-orig-clean"))
    ap.add_argument("--folds", type=Path, default=Path("splits/kaggle_orig_clean_cv5.csv"))
    ap.add_argument("--only-folds", type=int, nargs="*", default=None, help="run a subset of folds (debugging)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--optimizer", choices=["adam_then_sgd", "adam", "sgd"], default="adam_then_sgd")
    ap.add_argument("--switch-epoch", type=int, default=None, help="Adam->SGD epoch (default: half)")
    ap.add_argument("--adam-lr", type=float, default=1e-4)
    ap.add_argument("--sgd-lr", type=float, default=1e-3)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--schedule", choices=["constant", "cosine"], default="constant",
                    help="cosine: LR decays to 0 within each optimizer phase")
    ap.add_argument("--class-weights", action="store_true", help="inverse-frequency class weights in the loss")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--mean-filter", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/cv"))
    ap.add_argument("--tag", default="")
    return ap.parse_args(argv)


def cancer_only_acc(y, p, classes):
    keep = [i for i, t in enumerate(y) if classes[t] != "normal"]
    return float(np.mean([y[i] == p[i] for i in keep])) if keep else float("nan")


def run_fold(args, k, items_tr, items_va, run_dir, device):
    seed_everything(args.seed + k)
    crop = input_size(args.model)
    pre_tr, tf_tr = split_transforms(crop, True, args.mean_filter)
    pre_va, tf_va = split_transforms(crop, False, args.mean_filter)
    ds_tr = CTList(items_tr, transform=tf_tr, pre=pre_tr)
    ds_va = CTList(items_va, transform=tf_va, pre=pre_va)
    classes = ds_tr.classes
    pin = False  # pinned host memory off: it enlarges each run's commit charge and runs crashed under memory pressure (2026-11-23)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, pin_memory=pin)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, pin_memory=pin)

    model = build_model(args.model, len(classes), args.pretrained).to(device)
    weight = None
    if args.class_weights:
        c = np.array([ds_tr.counts()[x] for x in classes], dtype=np.float64)
        weight = torch.tensor(c.sum() / (len(c) * c), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)

    switch = args.switch_epoch if args.switch_epoch is not None else args.epochs // 2
    phases = ([("adam", 1, switch), ("sgd", switch + 1, args.epochs)] if args.optimizer == "adam_then_sgd"
              else [(args.optimizer, 1, args.epochs)])
    history = []
    for kind, start, end in phases:
        opt = make_optimizer(kind, model.parameters(), args)
        sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=end - start + 1)
                 if args.schedule == "cosine" else None)
        for epoch in range(start, end + 1):
            t0 = time.time()
            model.train()
            loss_sum, correct, seen = 0.0, 0, 0
            lr = opt.param_groups[0]["lr"]
            for x, y in dl_tr:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(y)
                correct += (out.argmax(1) == y).sum().item()
                seen += len(y)
            if sched is not None:
                sched.step()
            yv, pv, probs, val_loss = predict(model, dl_va, device, with_loss=True)
            m = compute_metrics(yv, pv, classes)
            history.append({
                "epoch": epoch, "optimizer": kind, "lr": lr, "train_loss": loss_sum / seen,
                "train_acc": correct / seen, "val_loss": val_loss, "val_acc": m["accuracy"],
                "val_macro_f1": m["macro_f1"], "val_cancer_acc": cancer_only_acc(yv, pv, classes),
                "seconds": round(time.time() - t0, 1),
            })
    with open(run_dir / f"fold{k}_history.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    last5 = history[-5:]
    fold_summary = {
        "fold": k, "n_train": len(ds_tr), "n_val": len(ds_va),
        "acc": history[-1]["val_acc"], "macro_f1": history[-1]["val_macro_f1"],
        "cancer_acc": history[-1]["val_cancer_acc"], "val_loss": history[-1]["val_loss"],
        "train_loss": history[-1]["train_loss"], "train_acc": history[-1]["train_acc"],
        "acc_last5": float(np.mean([h["val_acc"] for h in last5])),
        "val_loss_last5": float(np.mean([h["val_loss"] for h in last5])),
    }
    oof = [(str(items_va[i][0]), classes[t], classes[p], probs[i]) for i, (t, p) in enumerate(zip(yv, pv))]
    print(f"fold {k}: acc {fold_summary['acc']:.3f} f1 {fold_summary['macro_f1']:.3f} "
          f"cancer {fold_summary['cancer_acc']:.3f} val_loss {fold_summary['val_loss']:.3f} "
          f"train_acc {fold_summary['train_acc']:.3f} ({sum(h['seconds'] for h in history):.0f}s)", flush=True)
    return fold_summary, oof, (yv, pv)


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("TORCH_HOME", str(Path("models/torch").resolve()))
    os.environ.setdefault("HF_HOME", str(Path("models/hf").resolve()))
    device = torch.device(args.device)

    rows = list(csv.DictReader(open(args.folds, encoding="utf-8")))
    folds = sorted({int(r["fold"]) for r in rows})
    todo = folds if args.only_folds is None else args.only_folds

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_{safe_name(args.model)}{'-pt' if args.pretrained else ''}" + (f"_{args.tag}" if args.tag else "")
    run_dir = args.runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Run: {run_dir}", flush=True)

    summaries, oof_all, y_all, p_all = [], [], [], []
    for k in todo:
        tr = [(args.data / r["path"], r["label"]) for r in rows if int(r["fold"]) != k]
        va = [(args.data / r["path"], r["label"]) for r in rows if int(r["fold"]) == k]
        s, oof, (yv, pv) = run_fold(args, k, tr, va, run_dir, device)
        summaries.append(s)
        oof_all += oof
        y_all += yv
        p_all += pv

    classes = list(CLASSES_4)
    pooled = compute_metrics(y_all, p_all, classes)
    agg = {}
    for key in ("acc", "macro_f1", "cancer_acc", "acc_last5", "val_loss", "train_acc"):
        v = np.array([s[key] for s in summaries])
        agg[key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
    summary = {"folds": summaries, "mean_sd": agg, "pooled_oof": pooled,
               "pooled_cancer_acc": cancer_only_acc(y_all, p_all, classes)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(run_dir / "oof_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "true", "pred", *[f"p_{c}" for c in classes]])
        for path, t, p, pr in oof_all:
            w.writerow([Path(path).as_posix(), t, p, *[f"{v:.4f}" for v in pr]])

    def ms(key):
        return f"{agg[key]['mean'] * 100:.1f} ± {agg[key]['sd'] * 100:.1f}"

    md = [f"# CV run {name}", "", "```", json.dumps(config, indent=1), "```", "",
          "| Fold | Acc | Macro F1 | Cancer acc | Acc, last 5 ep | Val loss | Train acc |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {s['fold']} | {s['acc']*100:.1f} | {s['macro_f1']*100:.1f} | {s['cancer_acc']*100:.1f} | "
           f"{s['acc_last5']*100:.1f} | {s['val_loss']:.3f} | {s['train_acc']*100:.1f} |" for s in summaries]
    md += [f"| **mean ± sd** | {ms('acc')} | {ms('macro_f1')} | {ms('cancer_acc')} | {ms('acc_last5')} | "
           f"{agg['val_loss']['mean']:.3f} | {ms('train_acc')} |", "",
           f"Pooled out-of-fold ({len(y_all)} images): accuracy {pooled['accuracy']*100:.1f}, macro F1 "
           f"{pooled['macro_f1']*100:.1f}, cancer-only {summary['pooled_cancer_acc']*100:.1f}.",
           f"Confusion matrix (rows true; {', '.join(classes)}): {pooled['confusion_matrix']}", ""]
    (run_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[-8:]))

    results = args.runs_dir / "results.csv"
    new = not results.exists()
    with open(results, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["run", "model", "pretrained", "epochs", "optimizer", "adam_lr", "sgd_lr", "weight_decay",
                        "schedule", "class_weights", "label_smoothing", "folds", "acc_mean", "acc_sd", "f1_mean",
                        "cancer_acc_mean", "acc_last5_mean", "val_loss_mean", "pooled_acc"])
        w.writerow([name, args.model, args.pretrained, args.epochs, args.optimizer, args.adam_lr, args.sgd_lr,
                    args.weight_decay, args.schedule, args.class_weights, args.label_smoothing, len(summaries),
                    f"{agg['acc']['mean']:.4f}", f"{agg['acc']['sd']:.4f}", f"{agg['macro_f1']['mean']:.4f}",
                    f"{agg['cancer_acc']['mean']:.4f}", f"{agg['acc_last5']['mean']:.4f}",
                    f"{agg['val_loss']['mean']:.4f}", f"{pooled['accuracy']:.4f}"])
    return run_dir


if __name__ == "__main__":
    main()

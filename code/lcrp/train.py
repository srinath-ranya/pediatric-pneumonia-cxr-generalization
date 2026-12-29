"""Train and test one LCRP model (Step 2b). Run from the repo root in the AI-ML env:

    python -m lcrp.train --model alexnet
    python -m lcrp.train --model resnet50 --pretrained
    python -m lcrp.train --model vgg16 --pretrained --task binary

Defaults reproduce the paper's setup as far as it is specified (docs/lcrp_paper_notes.md): Kaggle's shipped
train/valid/test split, 3x3 mean filter, random crop + flip, Adam then SGD. The best epoch by validation
accuracy is evaluated once on the test split.

Each run writes a new folder runs/2b/<timestamp>_<model>_<task>/ (never overwritten) with config.json,
history.csv, best.pt, test_metrics.json and test_predictions.csv. Pretrained weights go to models/torch/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lcrp.data import CTFolder, build_transforms
from lcrp.metrics import compute_metrics
from lcrp.models import build_model, check_model_name, count_params, input_size, safe_name


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=check_model_name, required=True)
    ap.add_argument("--pretrained", action="store_true", help="ImageNet weights (resnet50, vgg16 only)")
    ap.add_argument("--data", type=Path, default=Path("datasets/Kaggle-data"))
    ap.add_argument("--task", choices=["multiclass", "binary"], default="multiclass")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--optimizer", choices=["adam_then_sgd", "adam", "sgd"], default="adam_then_sgd")
    ap.add_argument("--switch-epoch", type=int, default=None, help="epoch to switch Adam->SGD (default: half)")
    ap.add_argument("--adam-lr", type=float, default=1e-4)
    ap.add_argument("--sgd-lr", type=float, default=1e-3)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--mean-filter", type=int, default=3, help="mean filter size; 1 disables it")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/2b"))
    ap.add_argument("--tag", default="", help="optional suffix for the run folder name")
    ap.add_argument("--monitor-test", action="store_true",
                    help="also log test loss/accuracy every epoch (diagnostics only; never used to pick the epoch)")
    return ap.parse_args(argv)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(kind: str, params, args):
    if kind == "adam":
        return torch.optim.Adam(params, lr=args.adam_lr, weight_decay=args.weight_decay)
    return torch.optim.SGD(params, lr=args.sgd_lr, momentum=args.momentum, weight_decay=args.weight_decay)


@torch.no_grad()
def predict(model, loader, device, with_loss=False):
    """Eval-mode predictions. With with_loss=True also returns the mean cross-entropy."""
    model.eval()
    ys, ps, probs, loss_sum = [], [], [], 0.0
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True)).float()
        loss_sum += nn.functional.cross_entropy(logits, y.to(logits.device), reduction="sum").item()
        out = logits.softmax(1).cpu()
        ys += y.tolist()
        ps += out.argmax(1).tolist()
        probs += out.tolist()
    if with_loss:
        return ys, ps, probs, loss_sum / max(len(ys), 1)
    return ys, ps, probs


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("TORCH_HOME", str(Path("models/torch").resolve()))
    os.environ.setdefault("HF_HOME", str(Path("models/hf").resolve()))
    seed_everything(args.seed)
    device = torch.device(args.device)

    crop = input_size(args.model)
    ds = {
        s: CTFolder(args.data, s, args.task, build_transforms(crop, s == "train", args.mean_filter))
        for s in ("train", "valid", "test")
    }
    classes = ds["train"].classes
    loaders = {
        s: DataLoader(d, batch_size=args.batch_size, shuffle=(s == "train"), num_workers=args.workers,
                      pin_memory=device.type == "cuda")
        for s, d in ds.items()
    }
    # Training images with eval transforms (no augmentation), for an eval-mode training loss comparable to val/test.
    train_eval_loader = DataLoader(
        CTFolder(args.data, "train", args.task, build_transforms(crop, False, args.mean_filter)),
        batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    model = build_model(args.model, len(classes), args.pretrained).to(device)
    n_params = count_params(model)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_{safe_name(args.model)}{'-pt' if args.pretrained else ''}_{args.task}" + (f"_{args.tag}" if args.tag else "")
    run_dir = args.runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=False)

    switch = args.switch_epoch if args.switch_epoch is not None else args.epochs // 2
    config = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "switch_epoch_effective": switch if args.optimizer == "adam_then_sgd" else None,
        "input_size": crop,
        "classes": list(classes),
        "counts": {s: d.counts() for s, d in ds.items()},
        "params": n_params,
        "torch": torch.__version__,
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Run: {run_dir}\nParams: {n_params:,}\nCounts: {config['counts']}")

    criterion = nn.CrossEntropyLoss()
    phase = "sgd" if args.optimizer == "sgd" else "adam"
    opt = make_optimizer(phase, model.parameters(), args)
    best_acc, best_epoch = -1.0, -1
    history = []

    for epoch in range(1, args.epochs + 1):
        if args.optimizer == "adam_then_sgd" and epoch == switch + 1 and phase == "adam":
            phase = "sgd"
            opt = make_optimizer("sgd", model.parameters(), args)
        model.train()
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        ye, pe, _, train_eval_loss = predict(model, train_eval_loader, device, with_loss=True)
        yv, pv, _, val_loss = predict(model, loaders["valid"], device, with_loss=True)
        val = compute_metrics(yv, pv, classes)
        row = {
            "epoch": epoch, "optimizer": phase, "train_loss": loss_sum / seen, "train_acc": correct / seen,
            "train_eval_loss": train_eval_loss, "train_eval_acc": float(np.mean(np.array(ye) == np.array(pe))),
            "val_loss": val_loss, "val_acc": val["accuracy"], "val_macro_f1": val["macro_f1"],
        }
        if args.monitor_test:
            yt_, pt_, _, test_loss = predict(model, loaders["test"], device, with_loss=True)
            row["test_loss"] = test_loss
            row["test_acc"] = float(np.mean(np.array(yt_) == np.array(pt_)))
        row["seconds"] = round(time.time() - t0, 1)
        history.append(row)
        if val["accuracy"] > best_acc:
            best_acc, best_epoch = val["accuracy"], epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
        print(f"epoch {epoch:3d} [{phase}] loss {row['train_loss']:.4f} train_acc {row['train_acc']:.3f} "
              f"train_eval_loss {train_eval_loss:.4f} val_loss {val_loss:.4f} val_acc {row['val_acc']:.3f} "
              f"val_f1 {row['val_macro_f1']:.3f}"
              + (f" test_loss {row['test_loss']:.4f} test_acc {row['test_acc']:.3f}" if args.monitor_test else "")
              + f" ({row['seconds']}s)")
    torch.save(model.state_dict(), run_dir / "last.pt")

    with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    yt, pt, probs = predict(model, loaders["test"], device)
    test = compute_metrics(yt, pt, classes)
    test["best_epoch"] = best_epoch
    test["best_val_acc"] = best_acc
    # Same metrics for the final epoch, to show whether best-by-validation and end-of-training differ.
    model.load_state_dict(torch.load(run_dir / "last.pt", map_location=device, weights_only=True))
    yl, pl, _ = predict(model, loaders["test"], device)
    last = compute_metrics(yl, pl, classes)
    test["last_epoch"] = {k: last[k] for k in ("accuracy", "macro_f1", "ovr_accuracy", "confusion_matrix")}
    (run_dir / "test_metrics.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    with open(run_dir / "test_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "true", "pred", *[f"p_{c}" for c in classes]])
        for (path, _), t, p, pr in zip(ds["test"].samples, yt, pt, probs):
            w.writerow([path.as_posix(), classes[t], classes[p], *[f"{v:.4f}" for v in pr]])

    print(f"\nBest epoch {best_epoch} (val acc {best_acc:.3f}). Test: acc {test['accuracy']:.4f}, "
          f"macro sens {test['macro_sensitivity']:.4f}, spec {test['macro_specificity']:.4f}, "
          f"prec {test['macro_precision']:.4f}, F1 {test['macro_f1']:.4f}, one-vs-rest acc {test['ovr_accuracy']:.4f}")
    return run_dir


if __name__ == "__main__":
    main()

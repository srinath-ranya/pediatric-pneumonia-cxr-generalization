"""Train one final (frozen) model on all train+valid images, with the recipe fixed by cross-validation (D-028).

    python -m lcrp.final --model wav:ghm-ghm_full:cnns --epochs 100 --optimizer adam --schedule cosine \
        --weight-decay 5e-4 --adam-lr 1e-3 --seed 0 --tag ghm56_cnns

The training loop is the one of lcrp.cv (same transforms, optimiser phases, cosine schedule, loss), applied to the 573
images listed in the CV fold file (every fold), with no held-out data and no epoch selection: the weights after the last
epoch are the model. Nothing is evaluated here; the test split is never loaded. Use lcrp.predict for predictions.

Each run writes runs/final/<timestamp>_<model>_<tag>/ (never overwritten): config.json (all arguments, classes, class
prior of the training set, preprocessing), history.csv (training loss/accuracy per epoch) and last.pt.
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

from lcrp.data import CTList, split_transforms
from lcrp.models import build_model, check_model_name, count_params, input_size, safe_name
from lcrp.train import make_optimizer, seed_everything


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=check_model_name, required=True)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("datasets/Kaggle-orig-clean"))
    ap.add_argument("--folds", type=Path, default=Path("splits/kaggle_orig_clean_cv5.csv"),
                    help="file listing the training images (all folds are used)")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--optimizer", choices=["adam_then_sgd", "adam", "sgd"], default="adam")
    ap.add_argument("--switch-epoch", type=int, default=None)
    ap.add_argument("--adam-lr", type=float, default=1e-4)
    ap.add_argument("--sgd-lr", type=float, default=1e-3)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--schedule", choices=["constant", "cosine"], default="cosine")
    ap.add_argument("--class-weights", action="store_true")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--mean-filter", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/final"))
    ap.add_argument("--tag", default="")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault("TORCH_HOME", str(Path("models/torch").resolve()))
    os.environ.setdefault("HF_HOME", str(Path("models/hf").resolve()))
    device = torch.device(args.device)
    seed_everything(args.seed)

    rows = list(csv.DictReader(open(args.folds, encoding="utf-8")))
    items = [(args.data / r["path"], r["label"]) for r in rows]
    crop = input_size(args.model)
    pre, tf = split_transforms(crop, True, args.mean_filter)
    ds = CTList(items, transform=tf, pre=pre)
    classes = list(ds.classes)
    counts = ds.counts()
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, pin_memory=False)

    model = build_model(args.model, len(classes), args.pretrained).to(device)
    weight = None
    if args.class_weights:
        c = np.array([counts[x] for x in classes], dtype=np.float64)
        weight = torch.tensor(c.sum() / (len(c) * c), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}_{safe_name(args.model)}{'-pt' if args.pretrained else ''}" + (f"_{args.tag}" if args.tag else "")
    run_dir = args.runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=False)
    n = sum(counts.values())
    config = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "classes": classes, "counts": counts, "prior": {c: counts[c] / n for c in classes},
              "n_train": n, "input_size": crop, "preprocessing": f"grayscale, {args.mean_filter}x{args.mean_filter} "
              "mean filter, resize 256, centre crop (eval) / random crop + flip (train), ImageNet normalisation",
              "params": count_params(model), "torch": torch.__version__}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Run: {run_dir}  ({n} training images, {config['params']:,} parameters)", flush=True)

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
            for x, y in dl:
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
            history.append({"epoch": epoch, "optimizer": kind, "lr": lr, "train_loss": loss_sum / seen,
                            "train_acc": correct / seen, "seconds": round(time.time() - t0, 1)})
            if epoch % 10 == 0 or epoch == args.epochs:
                print(f"epoch {epoch:3d} loss {loss_sum / seen:.4f} acc {correct / seen:.3f}", flush=True)
    torch.save(model.state_dict(), run_dir / "last.pt")
    with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    print(f"saved {run_dir / 'last.pt'}")
    return run_dir


if __name__ == "__main__":
    main()

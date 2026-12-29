"""Train and score one benchmark model (D-033, docs/benchmark_plan.md).

    python -m bench.train --dataset cifar10 --model haar-p2:cnn --lr 0.03 --epochs 50 --seed 0 --split val \
        --out runs/bench/<dir>

Recipe (fixed for every model): SGD with Nesterov momentum 0.9, batch 128, weight decay 5e-4, cosine schedule to 0
with one warm-up epoch, cross-entropy, mixed precision for the backbone (the front-end runs in float32). Augmentation:
CIFAR-10 random crop (4-pixel zero padding) and horizontal flip, applied to the pixels before the front-end; MNIST
none. The final epoch's model is scored (no early stopping, no checkpoint selection).

Outputs in --out (refuses to overwrite): config.json, history.csv (epoch, loss, train acc, eval acc), metrics.json
(eval accuracy, noise robustness on the test split, params, MACs) and probs.npy (eval-set softmax, float16).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bench.data import STATS, load
from bench.models import build, frontend_macs

NOISE = (0.05, 0.1, 0.2)  # test-time Gaussian noise SD, in [0, 1] pixel units (final models only)


def prep(xb, mean, std):
    return (xb.float() / 255 - mean) / std


def augment(xb, gen):
    B = xb.shape[0]
    p = F.pad(xb, (4, 4, 4, 4))
    ix = torch.randint(0, 9, (B,), device=xb.device, generator=gen)
    iy = torch.randint(0, 9, (B,), device=xb.device, generator=gen)
    ar = torch.arange(32, device=xb.device)
    rows = (iy[:, None] + ar)[:, None, :, None]
    cols = (ix[:, None] + ar)[:, None, None, :]
    ch = torch.arange(xb.shape[1], device=xb.device)[None, :, None, None]
    out = p[torch.arange(B, device=xb.device)[:, None, None, None], ch, rows, cols]
    flip = torch.rand(B, device=xb.device, generator=gen) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


@torch.no_grad()
def predict(model, x, mean, std, bs=1000, noise=0.0, gen=None):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].float() / 255
        if noise:
            xb = (xb + noise * torch.randn(xb.shape, device=xb.device, generator=gen)).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model((xb - mean) / std).float().softmax(1))
    return torch.cat(out)


def macs(model, cin):
    from fvcore.nn import FlopCountAnalysis
    fe = model.frontend
    with torch.no_grad():
        z = fe(torch.zeros(1, cin, 32, 32))

    class Back(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.norm, s.b = model.norm, model.backbone

        def forward(s, z):
            return s.b(s.norm(z))

    f = FlopCountAnalysis(Back().eval(), z)
    f.unsupported_ops_warnings(False); f.uncalled_modules_warnings(False)
    return frontend_macs(fe), float(f.total())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mnist", "cifar10"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of the training set (low-data experiment)")
    ap.add_argument("--min-steps", type=int, default=0, help="raise epochs so that at least this many steps are run")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save-weights", action="store_true", help="also save the final model state (model.pt)")
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    x, y, xe, ye = load(a.dataset, a.split, a.frac)
    x, y, xe, ye = x.to(dev), y.to(dev), xe.to(dev), ye.to(dev)
    cin = x.shape[1]
    m_, s_ = STATS[a.dataset]
    mean = torch.tensor(m_, device=dev).view(1, -1, 1, 1); std = torch.tensor(s_, device=dev).view(1, -1, 1, 1)
    model = build(a.model, cin)
    fe_macs, bb_macs = macs(model, cin)
    model = model.to(dev)
    params = sum(p.numel() for p in model.parameters())
    steps_ep = math.ceil(len(y) / a.bs)
    epochs = max(a.epochs, math.ceil(a.min_steps / steps_ep)) if a.min_steps else a.epochs
    total = epochs * steps_ep
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=a.wd)
    warm = steps_ep
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler()
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    a.out.mkdir(parents=True)
    cfg = vars(a) | {"out": str(a.out), "epochs_run": epochs, "n_train": int(len(y)), "n_eval": int(len(ye)),
                     "params": params, "frontend_MACs": fe_macs, "backbone_MACs": bb_macs,
                     "frontend_shape": [model.frontend.out_ch, model.frontend.out_size, model.frontend.out_size]}
    (a.out / "config.json").write_text(json.dumps(cfg, indent=1))
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(y), device=dev, generator=gen)
        tl, tc = 0.0, 0
        for i in range(0, len(y), a.bs):
            idx = perm[i:i + a.bs]
            xb = x[idx]
            if a.dataset == "cifar10":
                xb = augment(xb, gen)
            xb = prep(xb, mean, std)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(xb)
                loss = F.cross_entropy(out.float(), y[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(idx); tc += (out.argmax(1) == y[idx]).sum().item()
        if ep == epochs - 1 or ep % 5 == 4:
            acc = (predict(model, xe, mean, std).argmax(1) == ye).float().mean().item()
        else:
            acc = float("nan")
        hist.append({"epoch": ep + 1, "loss": tl / len(y), "train_acc": tc / len(y), "eval_acc": acc,
                     "seconds": round(time.time() - t0, 1)})
        if not math.isfinite(tl):
            break
    with open(a.out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0])); w.writeheader(); w.writerows(hist)
    P = predict(model, xe, mean, std)
    np.save(a.out / "probs.npy", P.cpu().numpy().astype(np.float16))
    if a.save_weights:
        torch.save(model.state_dict(), a.out / "model.pt")
    met = {"eval_acc": (P.argmax(1) == ye).float().mean().item(), "eval_split": a.split,
           "train_acc_last": hist[-1]["train_acc"], "loss_last": hist[-1]["loss"], "seconds": time.time() - t0,
           "params": params, "frontend_MACs": fe_macs, "backbone_MACs": bb_macs, "MACs": fe_macs + bb_macs}
    if a.split == "test" and a.frac == 1.0:
        ng = torch.Generator(device=dev).manual_seed(12345)  # same noise draws for every model
        for s in NOISE:
            ng.manual_seed(12345)
            met[f"noise_{s}_acc"] = (predict(model, xe, mean, std, noise=s, gen=ng).argmax(1) == ye).float().mean().item()
    (a.out / "metrics.json").write_text(json.dumps(met, indent=1))
    print(json.dumps({"model": a.model, "dataset": a.dataset, "split": a.split, "lr": a.lr, "seed": a.seed,
                      "frac": a.frac, "acc": round(met["eval_acc"], 4), "min": round(met["seconds"] / 60, 1)}))


if __name__ == "__main__":
    main()

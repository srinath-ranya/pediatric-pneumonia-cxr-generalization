"""Fine-tune RAD-DINO on the 5 grouped VinDr-PCXR training folds, against a fine-tuned ConvNeXt-Tiny control (D-064).

Owner's go-ahead 2026-12-21 ("go ahead with fine-tuning RAD-DINO on the 5 folds"). Rules fixed before any training run:

Data   VinDr-PCXR official TRAINING split, primary set (915 pneumonia / 5,143 normal), the decoded D-062 cache
       (runs/pcxr/vindr_probe/cache_train_stretch448.npy, 448 x 448, polarity fixed) and the D-062 folds (folds_v1.csv).
       The official TEST split is not touched in this step.
Folds  For held-out fold k: validation = fold (k + 1) mod 5 (epoch selection and thresholds only), training = the other
       three folds. Every image gets exactly one out-of-fold score; scores are pooled over the 5 held-out folds, so the
       result is directly comparable with the D-063 linear probes (same images, same folds; the probes trained on 4
       folds, these models on 3).
Models raddino   RAD-DINO ViT-B/14 (microsoft/rad-dino), fully fine-tuned; input 518 px (bicubic from the 448 cache,
                 exactly as the D-063 probe), grey replicated to 3 channels, RAD-DINO mean/std; head on [CLS, mean patch token] -> 3 logits.
       convnext  ImageNet ConvNeXt-Tiny, the D-059 VinDr-only recipe (pcxr_finetune 'convnext_tiny-img224': 224 px,
                 AdamW lr 3e-4 / head 1e-3, wd 1e-4, 20 epochs, batch 32).
       Both: the D-058 three-class head and loss (a VinDr pneumonia label is p_bacterial + p_viral), pneumonia and
       normal each carry half the loss; score = 1 - p_normal; same GPU augmentation as every earlier run; fp16 autocast;
       one seed (0) per fold; epoch chosen by validation-fold AUC.
       RAD-DINO recipe: AdamW, base lr 3e-5 with layer-wise decay 0.75 (embeddings smallest), head lr 1e-3, wd 0.05,
       10 epochs, 1 warm-up epoch then cosine, batch 16, gradient clipping at 1.0, gradient checkpointing (without it
       the model does not fit 8 GB: 19 s/step; with it 1.2 s/step, 2.9 GB peak).
Order  convnext folds 0-4 first (quick check of the shared code), then raddino folds 0-4.
Metrics Primary: pooled out-of-fold AUC, 95% bootstrap CI over near-duplicate groups (2,000 resamples, stratified by
       label; the D-063 resampler). Paired: raddino minus convnext (primary question); raddino fine-tuned minus the
       D-063 RAD-DINO linear probe; convnext minus the D-063 ImageNet ConvNeXt-Tiny probe. Secondary: per-fold AUC;
       sensitivity / specificity on the held-out fold at the threshold giving 99% sensitivity on its validation fold.
Verdict raddino better if the paired CI lies above 0, worse if below, otherwise no clear difference.

    python scripts/pcxr_vindr_ft.py bench               # time a few training steps (no training run)
    python scripts/pcxr_vindr_ft.py train --models raddino,convnext --folds 0,1,2,3,4
    python scripts/pcxr_vindr_ft.py report              # reports/pcxr_vindr_ft_<stamp>.md/.json (aggregates only)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_external_vindr as v  # noqa: E402
import pcxr_finetune as f  # noqa: E402  (sets TORCH_HOME / HF_HOME to models/)
import pcxr_twosite as t2  # noqa: E402
import pcxr_vindr_probe as pr  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

OUT = pr.OUT / "ft"
MODELS = ("raddino", "convnext")
RES = 518  # RAD-DINO input (its native size, as in the D-063 probe); fixed in D-064 after the step-time benchmark
RD = {"epochs": 10, "batch": 16, "lr": 3e-5, "decay": 0.75, "lr_head": 1e-3, "wd": 0.05, "clip": 1.0}


class RadDino(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(pr.RADDINO, cache_dir=str(pr.HF_DIR), use_safetensors=True,
                                           attn_implementation="sdpa")
        self.m.gradient_checkpointing_enable()  # needed to fit 8 GB (D-064 benchmark)
        _, cfg = pr.raddino()
        self.register_buffer("mean", torch.tensor(cfg["image_mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["image_std"]).view(1, 3, 1, 1))
        d = self.m.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 3))

    def forward(self, x):  # x: (B,1,448,448) in [0,1]
        if x.shape[-1] != RES:
            x = F.interpolate(x, size=(RES, RES), mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        hs = self.m(pixel_values=x).last_hidden_state
        return self.head(torch.cat([hs[:, 0], hs[:, 1:].mean(1)], 1))

    def param_groups(self):
        L = self.m.config.num_hidden_layers
        groups = {}
        for n, p in self.m.named_parameters():
            if n.startswith("embeddings."):
                depth = 0
            elif n.startswith("encoder.layer."):
                depth = int(n.split(".")[2]) + 1
            else:
                depth = L + 1  # final layernorm
            groups.setdefault(depth, []).append(p)
        out = [{"params": ps, "lr": RD["lr"] * RD["decay"] ** (L + 1 - d), "weight_decay": RD["wd"]} for d, ps in groups.items()]
        out.append({"params": list(self.head.parameters()), "lr": RD["lr_head"], "weight_decay": RD["wd"]})
        return out


def load():
    rows = list(csv.DictReader(open(pr.FOLDS, newline="")))
    meta = json.loads((pr.OUT / "meta.json").read_text())
    assert [r["image_id"] for r in rows] == [m["image_id"] for m in meta]
    pos = np.array([r["label"] == "pneumonia" for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])
    groups = np.array([int(r["group"]) for r in rows])
    return pos, fold, groups


def build(model):
    if model == "raddino":
        net = RadDino()
        return net, net.param_groups(), RD
    net, head = f.build("convnext_tiny-img224")
    hid = {id(p) for p in head}
    pg = [{"params": [p for p in net.parameters() if id(p) not in hid], "lr": f.LR, "weight_decay": f.WD},
          {"params": head, "lr": f.LR_HEAD, "weight_decay": f.WD}]
    return net, pg, {"epochs": f.EPOCHS, "batch": f.BATCH, "clip": None}


@torch.no_grad()
def predict(net, X, ix, bs=32):
    net.eval()
    out = []
    for i in range(0, len(ix), bs):
        b = torch.as_tensor(ix[i:i + bs], device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(net(X[b].float().div_(255)).float().softmax(1))
    return torch.cat(out).cpu().numpy()


def train_one(model, k, X, pos, fold, seed=0):
    d = OUT / model
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"fold{k}.json").exists():
        print("skip", model, k, flush=True)
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    kv = (k + 1) % 5
    te, va = np.nonzero(fold == k)[0], np.nonzero(fold == kv)[0]
    tr = np.nonzero((fold != k) & (fold != kv))[0]
    tgt = np.where(pos, 3, 0)
    site = np.ones(len(pos), int)
    w = torch.zeros(len(pos), device="cuda")
    w[torch.as_tensor(tr, device="cuda")] = torch.tensor(t2.weights(tgt, site, tr, "vindr"), dtype=torch.float32, device="cuda")
    T = torch.tensor(tgt, device="cuda")
    net, pg, H = build(model)
    net.cuda()
    for gr in pg:
        gr["base_lr"] = gr["lr"]
    opt = torch.optim.AdamW(pg)
    spe = len(tr) // H["batch"]
    total, warm = H["epochs"] * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(seed)
    hist, best, t0 = [], (-1.0, -1), time.time()
    for ep in range(H["epochs"]):
        net.train()
        perm = rng.permutation(tr)
        tl = 0.0
        for b in range(spe):
            ix = torch.as_tensor(perm[b * H["batch"]:(b + 1) * H["batch"]], device="cuda")
            xb = f.augment(X[ix].float().div_(255), g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = t2.loss_fn(net(xb), T[ix], w[ix])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if H["clip"]:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), H["clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        Pv = predict(net, X, va)
        va_auc = f.auc(pos[va], 1 - Pv[:, 0])
        hist.append({"epoch": ep + 1, "train_loss": tl / spe, "val_auc": va_auc, "time_s": time.time() - t0})
        if va_auc >= best[0]:
            best = (va_auc, ep + 1)
            torch.save({n: x.half() if x.is_floating_point() else x for n, x in net.state_dict().items()}, d / f"fold{k}.pt")
            Pv_sel = Pv
        print(f"{model} fold{k} ep{ep + 1} loss {tl / spe:.3f} val AUC {va_auc:.4f} ({time.time() - t0:.0f} s)", flush=True)
    # held-out fold is scored once, with the selected epoch's weights
    net.load_state_dict({n: x.float() if x.is_floating_point() else x for n, x in torch.load(d / f"fold{k}.pt", weights_only=True).items()})
    Pt = predict(net, X, te)
    (d / f"fold{k}.json").write_text(json.dumps({
        "model": model, "fold": k, "val_fold": kv, "seed": seed, "selected_epoch": best[1], "history": hist,
        "train_time_s": time.time() - t0, "val_idx": va.tolist(), "test_idx": te.tolist(),
        "val_probs": Pv_sel.tolist(), "test_probs": Pt.tolist(), "gpu": torch.cuda.get_device_name()}))
    print(f"{model} fold{k} done: selected epoch {best[1]}, held-out AUC {f.auc(pos[te], 1 - Pt[:, 0]):.4f}", flush=True)
    del net, opt
    torch.cuda.empty_cache()


def gpu_cache():
    X, _ = pr.load()
    return torch.from_numpy(np.ascontiguousarray(X)).unsqueeze(1).cuda()


def cmd_train(a):
    pos, fold, _ = load()
    X = gpu_cache()
    torch.backends.cudnn.benchmark = True
    for model in a.models.split(","):
        for k in map(int, a.folds.split(",")):
            train_one(model, k, X, pos, fold)


def cmd_bench(a):
    global RES
    torch.backends.cudnn.benchmark = True
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randint(0, 256, (64, 1, 448, 448), dtype=torch.uint8, device="cuda")
    t = torch.tensor([0, 3] * 32, device="cuda")
    for res in (448, 518):
        RES = res
        net, pg, H = build("raddino")
        net.cuda().train()
        opt = torch.optim.AdamW(pg)
        scaler = torch.amp.GradScaler("cuda")
        torch.cuda.reset_peak_memory_stats()
        for i in range(8):
            if i == 3:
                torch.cuda.synchronize()
                t0 = time.time()
            xb = f.augment(x[:16].float().div_(255), g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = t2.loss_fn(net(xb), t[:16], torch.ones(16, device="cuda"))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        st = (time.time() - t0) / 5
        n_tr = 6058 * 3 // 5
        print(f"raddino {res}px batch 16: {st:.2f} s/step, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB; "
              f"est. {st * n_tr / 16 * RD['epochs'] / 60:.0f} min/fold training + eval", flush=True)
        del net, opt
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------------------ report
def cmd_report(a):
    pos, fold, groups = load()
    R = {"n": [int(pos.sum()), int((~pos).sum())], "models": {}}
    S = {}
    for model in MODELS:
        rs = [json.loads((OUT / model / f"fold{k}.json").read_text()) for k in range(5) if (OUT / model / f"fold{k}.json").exists()]
        if len(rs) < 5:
            print(model, "incomplete:", len(rs), "folds")
            continue
        s = np.full(len(pos), np.nan)
        sens, spec = [], []
        for r in rs:
            te, va = np.array(r["test_idx"]), np.array(r["val_idx"])
            st, sv = 1 - np.array(r["test_probs"])[:, 0], 1 - np.array(r["val_probs"])[:, 0]
            s[te] = st
            thr = op.thr_for_sens(sv, pos[va], 0.99)
            sens.append(((st >= thr) & pos[te]).sum())
            spec.append(((st < thr) & ~pos[te]).sum())
        assert np.isfinite(s).all()
        S[model] = s
        R["models"][model] = {"fold_auc": [f.auc(pos[fold == k], s[fold == k]) for k in range(5)],
                              "selected_epochs": [r["selected_epoch"] for r in rs],
                              "train_time_min": [r["train_time_s"] / 60 for r in rs],
                              "sens_at_val99": float(sum(sens) / pos.sum()), "spec_at_val99": float(sum(spec) / (~pos).sum())}
    # D-063 linear probes on the same folds, for the paired comparisons
    for name, key in (("raddino", "probe-raddino"), ("imagenet-convnext_tiny", "probe-imagenet-convnext_tiny")):
        p = pr.OUT / "feats" / f"{name}.npy"
        if p.exists():
            S[key], _ = pr.probe(np.load(p), pos, fold, groups)
    ug, inv = np.unique(groups, return_inverse=True)
    glab = np.array([pos[np.nonzero(inv == i)[0][0]] for i in range(len(ug))])
    mem = [np.nonzero(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(0)
    B = []
    for _ in range(2000):
        gi = np.concatenate([rng.choice(np.nonzero(glab == c)[0], (glab == c).sum()) for c in (True, False)])
        B.append(np.concatenate([mem[i] for i in gi]))
    boot = {n: np.array([f.auc(pos[b], sc[b]) for b in B]) for n, sc in S.items()}
    R["auc"] = {n: [f.auc(pos, sc), *map(float, np.percentile(boot[n], (2.5, 97.5)))] for n, sc in S.items()}
    R["paired"] = {}
    for x, y in (("raddino", "convnext"), ("raddino", "probe-raddino"), ("convnext", "probe-imagenet-convnext_tiny")):
        if x in S and y in S:
            d = boot[x] - boot[y]
            R["paired"][f"{x} minus {y}"] = [f.auc(pos, S[x]) - f.auc(pos, S[y]), *map(float, np.percentile(d, (2.5, 97.5)))]
    pd = R["paired"].get("raddino minus convnext")
    R["verdict"] = None if pd is None else ("raddino better" if pd[1] > 0 else "raddino worse" if pd[2] < 0 else "no clear difference")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (v.REPORTS / f"pcxr_vindr_ft_{stamp}.json").write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    dd = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    names = {"raddino": "RAD-DINO ViT-B/14, fine-tuned", "convnext": "ImageNet ConvNeXt-Tiny, fine-tuned (D-059 recipe)",
             "probe-raddino": "RAD-DINO, frozen + linear probe (D-063)",
             "probe-imagenet-convnext_tiny": "ImageNet ConvNeXt-Tiny, frozen + linear probe (D-063)"}
    L = ["# VinDr-PCXR: fine-tuned RAD-DINO vs fine-tuned ConvNeXt-Tiny, 5 grouped folds (D-064)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_vindr_ft.py report`. Rules: the script's "
         f"docstring, fixed before training. Data: VinDr-PCXR official training split, primary set ({R['n'][0]} pneumonia / "
         f"{R['n'][1]} normal), D-062 folds; the official test split was not used. Each image is scored once, by the model "
         "whose held-out fold contains it; pooled out-of-fold AUC with 95% bootstrap CIs over near-duplicate groups.", "",
         "| Model | Pooled out-of-fold AUC (95% CI) | Per-fold AUC | Sens / spec at val-99% threshold | Selected epochs | Train min/fold |",
         "| --- | --- | --- | --- | --- | --- |"]
    for n in ("raddino", "convnext", "probe-raddino", "probe-imagenet-convnext_tiny"):
        if n not in R["auc"]:
            continue
        m = R["models"].get(n)
        L.append(f"| {names[n]} | {c(R['auc'][n])} | " + (
            f"{', '.join(f'{100 * x:.1f}' for x in m['fold_auc'])} | {100 * m['sens_at_val99']:.1f} / {100 * m['spec_at_val99']:.1f} | "
            f"{', '.join(map(str, m['selected_epochs']))} | {np.mean(m['train_time_min']):.0f} |" if m else "- | - | - | - |"))
    L += ["", "## Paired differences in pooled out-of-fold AUC", "", "| Comparison | Difference [95% CI] |", "| --- | --- |"]
    L += [f"| {k} | {dd(x)} |" for k, x in R["paired"].items()]
    if R["verdict"]:
        L += ["", f"**Primary question (RAD-DINO minus ConvNeXt-Tiny, both fine-tuned): {R['verdict']}.**"]
    L += ["", "Fine-tuned models trained on 3 folds (one fold for epoch selection); the probes trained on 4. The sens/spec "
          "column uses, for each held-out fold, the threshold that gave 99% sensitivity on its validation fold."]
    (v.REPORTS / f"pcxr_vindr_ft_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(v.REPORTS / f"pcxr_vindr_ft_{stamp}.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench", "train", "report"])
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    {"bench": cmd_bench, "train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

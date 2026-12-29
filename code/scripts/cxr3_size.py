"""How small can a pediatric pneumonia classifier be? Model-size ladder on the three-dataset set (D-126).

Owner's request 2026-12-26: "Can we then ask the question about how smaller the model can be to predict pneumonia?"
then "yes, run the model-size experiment". Rules fixed here before any training.

Data      The D-085 setup exactly: split runs/cxr3/split_v1.csv; training = Kermany + VinDr-PCXR train + NIH (every NIH
          pneumonia image plus a fresh 5,000 NIH normals per epoch); site-share weights; 20 epochs; batch 32; AdamW with
          warm-up + cosine; the same GPU augmentation on the 448 px input; epoch chosen by the mean of the Kermany and
          VinDr-PCXR validation AUCs; seeds 0-2. Full image (lung crops did not help, D-108 / D-124).
Teacher   The D-085 RAD-DINO teacher logits (runs/cxr3/kd/teacher.npz), same loss: 0.7 * T^2 * KL (T = 4) + 0.3 * the
          D-076 loss. Plain arm = the D-076 loss alone (alpha 0), everything else identical.
Ladder    (parameters with the 3-way head; all take the 448 cache, average-pooled to the input size)
          mnv3s        MobileNetV3-Small, ImageNet                        1.52 M
          mnv3s_b12    MobileNetV3-Small features[:12] + GAP + linear     0.87 M  (ImageNet, truncated)
          r18_l2       ResNet-18 up to layer2 + GAP + linear              0.68 M  (ImageNet, truncated)
          tiny16       scratch CNN, 4 stages x 2 conv3x3-BN-ReLU, 16-128  0.29 M
          mnv3s_b9     MobileNetV3-Small features[:9]                     0.19 M  (ImageNet, truncated)
          tiny8        scratch CNN, widths 8-64                           0.074 M
          tiny4        scratch CNN, widths 4-32                           0.019 M
          mnv3s_b4     MobileNetV3-Small features[:4]                     0.011 M (ImageNet, truncated)
          Pretrained bodies: lr 3e-4, head 1e-3 (as D-085). Scratch nets: lr 1e-3 for all parameters; input
          standardised (x - 0.5) / 0.25, one channel.
          Anchors (existing, not retrained): distilled ResNet-18 224 (11.2 M) and distilled ConvNeXt-Tiny 224 (D-085
          seeds 0-2); plain MobileNetV3-Small 224 (D-076 'all' arm) serves as the plain mnv3s at 224.
Runs      Stage 1 (primary): every ladder model, distilled, 224 px.  Stage 2: every ladder model, plain, 224 px.
          Stage 3: mnv3s, mnv3s_b9 and tiny8, distilled, 112 and 64 px.  New files only, under runs/cxr3_size/.
Primary   3-seed ensembles, pneumonia-vs-normal test AUC; paired bootstrap as D-085 (2,000; by label; NIH by patient).
  P1  Each distilled 224 px ladder model minus the distilled ResNet-18 anchor, on the VinDr-PCXR test and the Kermany
      test. "Matches the anchor" = the 95% CI lower bound is above -2.0 AUC points on VinDr-PCXR AND above -1.0 on
      Kermany (non-inferiority margins fixed here). Answer = the smallest ladder model (by parameters) that matches.
Secondary Usual verdicts (better / worse / no clear difference) for the same differences; distilled minus plain per
          ladder model; 112 / 64 px minus 224 px; NIH children and adults (not independent of the teacher, D-083);
          mean single-seed AUC (a deployed model is one seed); parameters, MACs at the model's input size, and
          single-image CPU latency (1 thread and 4 threads, fp32; measured while other work may run: indicative).
          Kermany results carry the known image-size shortcut (D-038): VinDr-PCXR is the one to read.

    python scripts/cxr3_size.py train --stage 1      (then --stage 2, --stage 3)
    python scripts/cxr3_size.py cost
    python scripts/cxr3_size.py report
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cxr_threesite as c3  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_twosite as t2  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

OUT = c3.OUT.parent / "cxr3_size"
KD_DIR = c3.OUT / "kd"
ALPHA, TEMP = 0.7, 4.0
LADDER = ("mnv3s", "mnv3s_b12", "r18_l2", "tiny16", "mnv3s_b9", "tiny8", "tiny4", "mnv3s_b4")
NAME = {"mnv3s": "MobileNetV3-Small", "mnv3s_b12": "MobileNetV3-Small, blocks 0-11", "r18_l2": "ResNet-18 to layer2",
        "tiny16": "Tiny CNN w16 (scratch)", "mnv3s_b9": "MobileNetV3-Small, blocks 0-8", "tiny8": "Tiny CNN w8 (scratch)",
        "tiny4": "Tiny CNN w4 (scratch)", "mnv3s_b4": "MobileNetV3-Small, blocks 0-3"}
SCRATCH = {"tiny16": 16, "tiny8": 8, "tiny4": 4}
STAGES = {1: [("kd", m, 224) for m in LADDER],
          2: [("plain", m, 224) for m in LADDER if m != "mnv3s"],
          3: [("kd", m, r) for m in ("mnv3s", "mnv3s_b9", "tiny8") for r in (112, 64)]}


class SmallNet(nn.Module):
    def __init__(s, name, res):
        super().__init__()
        s.k = 448 // res
        assert 448 % res == 0
        s.scratch = name in SCRATCH
        s.register_buffer("m", torch.tensor(f.IMNET_M).view(1, 3, 1, 1))
        s.register_buffer("sd", torch.tensor(f.IMNET_S).view(1, 3, 1, 1))
        if s.scratch:
            w, L, cin = SCRATCH[name], [], 1
            for c in (w, 2 * w, 4 * w, 8 * w):
                L += [nn.Conv2d(cin, c, 3, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                      nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
                cin = c
            s.body, s.head = nn.Sequential(*L), nn.Linear(cin, 3)
        elif name == "mnv3s":
            m = f.tv_model("mobilenet_v3_small")
            m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 3)
            s.body, s.head = nn.Sequential(m.features), nn.Sequential(*m.classifier)
            s.head_params = list(m.classifier[-1].parameters())
        elif name.startswith("mnv3s_b"):
            m = f.tv_model("mobilenet_v3_small")
            s.body = m.features[:int(name[7:])]
            s.head = nn.Linear(s.body(torch.zeros(1, 3, 64, 64)).shape[1], 3)
        elif name == "r18_l2":
            r = f.tv_model("resnet18")
            s.body, s.head = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2), nn.Linear(128, 3)
        if not hasattr(s, "head_params"):
            s.head_params = list(s.head.parameters())

    def forward(s, x):
        x = F.avg_pool2d(x, s.k) if s.k > 1 else x
        x = (x - 0.5) / 0.25 if s.scratch else (x.expand(-1, 3, -1, -1) - s.m) / s.sd
        return s.head(F.adaptive_avg_pool2d(s.body(x), 1).flatten(1))


def tag(name, res):
    return f"{name}-r{res}"


# ------------------------------------------------------------------------------------------------------------ train
def train_one(arm, name, res, seed, fetch, tgt, site, split, child, z):
    d = OUT / arm / tag(name, res)
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"s{seed}.json").exists():
        print("skip", arm, name, res, seed, flush=True)
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    rng = np.random.default_rng(seed)
    va = np.nonzero((split == "val") & (site < 2))[0]
    te = np.nonzero(split == "test")[0]
    net = SmallNet(name, res).cuda()
    if net.scratch:
        opt = torch.optim.AdamW(net.parameters(), lr=f.LR_HEAD, weight_decay=f.WD)
    else:
        hid = {id(p) for p in net.head_params}
        opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in hid], "lr": f.LR},
                                 {"params": net.head_params, "lr": f.LR_HEAD}], weight_decay=f.WD)
    alpha = ALPHA if arm == "kd" else 0.0
    T = torch.tensor(tgt, device="cuda")
    Z = torch.tensor(np.nan_to_num(z), dtype=torch.float32, device="cuda")
    TP = F.softmax(torch.stack([torch.zeros_like(Z), Z], 1) / TEMP, 1)
    spe = len(c3.epoch_indices("all", np.random.default_rng(0), tgt, site, split, child)) // f.BATCH
    total, warm = f.EPOCHS * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / (total - warm)))))
    scaler = torch.amp.GradScaler("cuda")
    hist, best, t0 = [], (-1.0, -1), time.time()
    for ep in range(f.EPOCHS):
        net.train()
        tr = c3.epoch_indices("all", rng, tgt, site, split, child)
        w = torch.tensor(c3.weights(tgt, site, tr), dtype=torch.float32, device="cuda")
        order = rng.permutation(len(tr))
        tl = 0.0
        for b in range(spe):
            o = order[b * f.BATCH:(b + 1) * f.BATCH]
            ix = torch.from_numpy(tr[o]).cuda()
            wb = w[torch.from_numpy(o).cuda()]
            xb = f.augment(fetch(tr[o]), g)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = net(xb)
            lg = lg.float()
            loss = t2.loss_fn(lg, T[ix], wb)
            if alpha > 0:
                bl = torch.stack([lg[:, 0], torch.logsumexp(lg[:, 1:3], 1)], 1) / TEMP
                tp = TP[ix]
                kl = (tp * (tp.clamp_min(1e-12).log() - F.log_softmax(bl, 1))).sum(1)
                loss = alpha * TEMP ** 2 * (wb * kl).mean() + (1 - alpha) * loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        Pv = c3.predict(net, fetch, va)
        va_auc = {int(s): c3.site_auc(Pv, tgt, site, va, s) for s in (0, 1)}
        score = float(np.mean(list(va_auc.values())))
        hist.append({"epoch": ep + 1, "train_loss": tl / spe, "val_auc": va_auc, "time_s": time.time() - t0})
        if score >= best[0]:
            best, best_pv = (score, ep + 1), Pv
            torch.save(net.state_dict(), d / f"s{seed}.pt")
        print(f"{arm} {tag(name, res)} s{seed} ep{ep + 1} loss {tl / spe:.3f} val AUC {va_auc} ({time.time() - t0:.0f} s)", flush=True)
    net.load_state_dict(torch.load(d / f"s{seed}.pt", map_location="cuda", weights_only=True))
    Pt = c3.predict(net, fetch, te)
    (d / f"s{seed}.json").write_text(json.dumps({
        "arm": arm, "name": name, "res": res, "seed": seed, "selected_epoch": best[1], "history": hist,
        "train_time_s": time.time() - t0, "val_idx": va.tolist(), "test_idx": te.tolist(),
        "val_probs": best_pv.tolist(), "test_probs": Pt.tolist()}))
    del net, opt
    torch.cuda.empty_cache()


def cmd_train(a):
    z = np.load(KD_DIR / "teacher.npz")["z"]
    XG, XN, tgt, site, split, child, _ = c3.load()
    fetch = c3.Fetch(XG, XN)
    del XG, XN
    torch.backends.cudnn.benchmark = True
    for st in map(int, a.stage.split(",")):
        for arm, name, res in STAGES[st]:
            for s in c3.SEEDS:
                train_one(arm, name, res, s, fetch, tgt, site, split, child, z)
        print(f"STAGE {st} DONE", flush=True)
    print("SIZE TRAIN DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ cost
def cmd_cost(a):
    from torch.utils.flop_counter import FlopCounterMode
    R = {}
    items = sorted({(m, r) for st in STAGES.values() for _, m, r in st})
    for name, res in items:
        net = SmallNet(name, res).eval()
        x = torch.rand(1, 1, 448, 448)
        fc = FlopCounterMode(display=False)
        with fc, torch.no_grad():
            net(x)
        lat = {}
        for th in (1, 4):
            torch.set_num_threads(th)
            with torch.no_grad():
                for _ in range(5):
                    net(x)
                ts = []
                for _ in range(30):
                    t = time.perf_counter()
                    net(x)
                    ts.append(time.perf_counter() - t)
            lat[th] = float(np.median(ts) * 1000)
        R[tag(name, res)] = {"params": int(sum(p.numel() for p in net.parameters())), "macs": fc.get_total_flops() / 2,
                             "cpu_ms_1t": lat[1], "cpu_ms_4t": lat[4],
                             "fp32_mb": sum(p.numel() for p in net.parameters()) * 4 / 1e6}
        print(tag(name, res), R[tag(name, res)], flush=True)
    for exp in ("resnet18-img224", "convnext_tiny-img224"):
        net, _ = f.build(exp)
        net.eval()
        p, macs = f.cost(exp)
        lat = {}
        x = torch.rand(1, 1, 448, 448)
        for th in (1, 4):
            torch.set_num_threads(th)
            with torch.no_grad():
                for _ in range(3):
                    net(x)
                ts = []
                for _ in range(15):
                    t = time.perf_counter()
                    net(x)
                    ts.append(time.perf_counter() - t)
            lat[th] = float(np.median(ts) * 1000)
        R[exp] = {"params": int(p), "macs": macs, "cpu_ms_1t": lat[1], "cpu_ms_4t": lat[4], "fp32_mb": p * 4 / 1e6}
        print(exp, R[exp], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cost.json").write_text(json.dumps(R, indent=1))
    print("COST DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def cmd_report(a):
    _, _, tgt, site, split, child, pid = c3.load_light()
    te = np.nonzero(split == "test")[0]
    ts, y = site[te], tgt[te] != 0
    groups = {"kermany": ts == 0, "vindr": ts == 1, "nih_child": (ts == 2) & child[te], "nih_adult": (ts == 2) & ~child[te]}
    GN = {"kermany": "Kermany", "vindr": "VinDr-PCXR", "nih_child": "NIH children *", "nih_adult": "NIH adults *"}
    cost = json.loads((OUT / "cost.json").read_text()) if (OUT / "cost.json").exists() else {}

    def load(d):
        rs = [json.loads((d / f"s{s}.json").read_text()) for s in c3.SEEDS]
        assert all(r["test_idx"] == te.tolist() for r in rs)
        P = np.array([r["test_probs"] for r in rs])
        return 1 - P.mean(0)[:, 0], [1 - p[:, 0] for p in P], [r["selected_epoch"] for r in rs]

    def boot(fn, k):
        ix = np.nonzero(k)[0]
        rng, out = np.random.default_rng(0), []
        if (ts[ix] == 2).all():
            up, inv = np.unique(pid[te][ix], return_inverse=True)
            mem = [ix[inv == i] for i in range(len(up))]
            anyp = np.array([y[m_].any() for m_ in mem])
            strata = [np.nonzero(anyp)[0], np.nonzero(~anyp)[0]]
            draw = lambda: np.concatenate([mem[j] for s_ in strata for j in s_[rng.integers(0, len(s_), len(s_))]])
        else:
            strata = [ix[y[ix]], ix[~y[ix]]]
            draw = lambda: np.concatenate([s_[rng.integers(0, len(s_), len(s_))] for s_ in strata])
        out = [fn(draw()) for _ in range(c3.N_BOOT)]
        lo, hi = np.percentile(np.array(out), (2.5, 97.5))
        return [float(fn(ix)), float(lo), float(hi)]

    M = {}  # key -> (ensemble score, seed scores, epochs)
    M["kd/resnet18-r224"] = load(KD_DIR / "resnet18-img224")
    M["kd/convnext_tiny-r224"] = load(KD_DIR / "convnext_tiny-img224")
    M["plain/mnv3s-r224"] = load(c3.OUT / "all" / "mobilenet_v3_small-img224")
    for st in STAGES.values():
        for arm, name, res in st:
            d = OUT / arm / tag(name, res)
            if all((d / f"s{s}.json").exists() for s in c3.SEEDS):
                M[f"{arm}/{tag(name, res)}"] = load(d)
    R = {"models": {}, "paired": {}, "seed_mean": {}}
    for k, (sc, seeds, ep) in M.items():
        R["models"][k] = {g: boot(lambda i: f.auc(y[i], sc[i]), gk) for g, gk in groups.items()}
        R["models"][k]["epochs"] = ep
        R["seed_mean"][k] = {g: [float(np.mean([f.auc(y[gk], s_[gk]) for s_ in seeds])),
                                 float(np.std([f.auc(y[gk], s_[gk]) for s_ in seeds]))] for g, gk in groups.items()}

    def pd(a_, b_, g):
        A, B = M[a_][0], M[b_][0]
        return boot(lambda i: f.auc(y[i], A[i]) - f.auc(y[i], B[i]), groups[g])

    anchor = "kd/resnet18-r224"
    for k in M:
        if k != anchor:
            for g in groups:
                R["paired"][f"{k} - anchor/{g}"] = pd(k, anchor, g)
    for name in LADDER:
        if f"kd/{tag(name, 224)}" in M and f"plain/{tag(name, 224)}" in M:
            for g in groups:
                R["paired"][f"kd-plain/{name}/{g}"] = pd(f"kd/{tag(name, 224)}", f"plain/{tag(name, 224)}", g)
        for res in (112, 64):
            if f"kd/{tag(name, res)}" in M and f"kd/{tag(name, 224)}" in M:
                for g in groups:
                    R["paired"][f"res/{name}/{res}/{g}"] = pd(f"kd/{tag(name, res)}", f"kd/{tag(name, 224)}", g)
    verdict = lambda x: "better" if x[1] > 0 else "worse" if x[2] < 0 else "no clear difference"
    matches = {}
    for name in LADDER:
        k = f"kd/{tag(name, 224)}"
        if k in M:
            v, km = R["paired"][f"{k} - anchor/vindr"], R["paired"][f"{k} - anchor/kermany"]
            matches[name] = bool(v[1] > -0.02 and km[1] > -0.01)
    par = lambda n: cost.get(tag(n, 224), {}).get("params", 0)
    ok = [n for n in LADDER if matches.get(n)]
    R["P1_matches"] = matches
    R["P1_answer"] = min(ok, key=par) if ok and cost else (ok[-1] if ok else None)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = f.ROOT / "reports" / f"cxr3_size_{stamp}.json"
    js.write_text(json.dumps(R, indent=1))

    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    dd = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"

    def label(k):
        arm, t = k.split("/")
        base, res = t.rsplit("-r", 1)
        nm = {"resnet18": "ResNet-18 (anchor)", "convnext_tiny": "ConvNeXt-Tiny"}.get(base, NAME.get(base, base))
        return f"{nm}, {res} px, {'distilled' if arm == 'kd' else 'plain'}"

    def costcell(k):
        t = k.split("/")[1]
        key = {"resnet18-r224": "resnet18-img224", "convnext_tiny-r224": "convnext_tiny-img224"}.get(t, t)
        cc = cost.get(key)
        return (f"{cc['params'] / 1e6:.3f} M | {cc['macs'] / 1e6:.0f} M | {cc['cpu_ms_1t']:.1f} | {cc['fp32_mb']:.2f}"
                if cc else "– | – | – | –")

    L = ["# How small can a pediatric pneumonia classifier be? Model-size ladder (D-126)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr3_size.py report`. Rules: the script's docstring, "
         "fixed before training. Training: Kermany + VinDr-PCXR + NIH (D-085 setup), full image. 3-seed ensembles; "
         "pneumonia-vs-normal test AUC (%) with 95% CIs from 2,000 bootstrap resamples (NIH by patient). Anchor = distilled "
         "ResNet-18 at 224 px (D-085). Kermany carries the image-size shortcut (D-038); read VinDr-PCXR first. "
         "\\* NIH results of distilled models are not independent of the teacher (D-083). CPU latency: one image, fp32, "
         "measured while other work may have been running (indicative).", "",
         "## Primary (P1): smallest distilled 224 px model that matches the anchor", "",
         "Match = CI lower bound of (model minus anchor) above -2.0 points on VinDr-PCXR and above -1.0 on Kermany.", "",
         "| Model | Parameters | VinDr-PCXR minus anchor | Kermany minus anchor | Matches |", "| --- | --- | --- | --- | --- |"]
    for name in LADDER:
        k = f"kd/{tag(name, 224)}"
        if k in M:
            L.append(f"| {NAME[name]} | {par(name) / 1e6:.3f} M | {dd(R['paired'][f'{k} - anchor/vindr'])} | "
                     f"{dd(R['paired'][f'{k} - anchor/kermany'])} | **{'yes' if matches[name] else 'no'}** |")
    L += ["", f"**Answer:** {NAME.get(R['P1_answer'], 'none of the ladder models') if R['P1_answer'] else 'none of the ladder models'}"
          + (f" ({par(R['P1_answer']) / 1e6:.3f} M parameters)" if R["P1_answer"] and cost else "") + ".", "",
          "## Test AUC, all models", "",
          "| Model | Parameters | MACs | CPU ms (1 thread) | fp32 MB | " + " | ".join(GN.values()) + " | VinDr-PCXR, single seed mean ± sd |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    order = sorted(M, key=lambda k: (-(cost.get({"resnet18-r224": "resnet18-img224", "convnext_tiny-r224": "convnext_tiny-img224"}
                                                 .get(k.split('/')[1], k.split('/')[1]), {}).get("params", 0)), k))
    for k in order:
        sm = R["seed_mean"][k]["vindr"]
        L.append(f"| {label(k)} | {costcell(k)} | " + " | ".join(c(R['models'][k][g]) for g in groups) +
                 f" | {100 * sm[0]:.1f} ± {100 * sm[1]:.1f} |")
    L += ["", "## Every model minus the anchor (verdicts by whether the 95% CI excludes 0)", "",
          "| Model | " + " | ".join(GN.values()) + " |", "| --- | --- | --- | --- | --- |"]
    for k in order:
        if k != anchor:
            L.append(f"| {label(k)} | " + " | ".join(f"{dd(R['paired'][f'{k} - anchor/{g}'])} {verdict(R['paired'][f'{k} - anchor/{g}'])}"
                                                    for g in groups) + " |")
    L += ["", "## Distilled minus plain, 224 px", "", "| Model | " + " | ".join(GN.values()) + " |", "| --- | --- | --- | --- | --- |"]
    for name in LADDER:
        if f"kd-plain/{name}/vindr" in R["paired"]:
            L.append(f"| {NAME[name]} | " + " | ".join(f"{dd(R['paired'][f'kd-plain/{name}/{g}'])} {verdict(R['paired'][f'kd-plain/{name}/{g}'])}"
                                                      for g in groups) + " |")
    L += ["", "## Input size: 112 or 64 px minus 224 px (distilled)", "", "| Model | Input | " + " | ".join(GN.values()) + " |",
          "| --- | --- | --- | --- | --- | --- |"]
    for name in LADDER:
        for res in (112, 64):
            if f"res/{name}/{res}/vindr" in R["paired"]:
                L.append(f"| {NAME[name]} | {res} | " + " | ".join(f"{dd(R['paired'][f'res/{name}/{res}/{g}'])} {verdict(R['paired'][f'res/{name}/{res}/{g}'])}"
                                                               for g in groups) + " |")
    md = js.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "cost", "report"])
    ap.add_argument("--stage", default="1,2,3")
    a = ap.parse_args()
    {"train": cmd_train, "cost": cmd_cost, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

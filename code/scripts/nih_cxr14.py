"""NIH ChestX-ray14 studies (D-070). Owner's go-ahead 2026-12-22: "go ahead with the tests you recommended ... 1, 3, 4,
5, and also 6 ... You have all approvals for this job from me." Rules fixed here before anything ran.

Data    datasets/ChestX-ray14 (junction to E:, verified by scripts/nih_verify.py, D-069): 112,120 frontal PNGs, 30,805
        patients, 14 text-mined labels. Preparation as for VinDr-PCXR (D-056/D-058): 0.5-99.5 percentile stretch of the
        8-bit PNG, bilinear resize; polarity auto-fixed if the correlation with the mean Kermany training image is
        negative (count reported). Caches under runs/nih/: every image at 224 x 224 (all studies), children (< 18 y) also
        at 448 x 448 (study 1, which scores models that take 448 input). No image leaves the machine.
Split   Official test_list.txt = test (25,596 images, unchanged, for comparability with the literature). From
        train_val_list.txt, every patient with any image taken under 18 is EXCLUDED from training, so the NIH children
        stay unseen by every model trained here (studies 1, 5, 6). The remaining adult patients: 10% (seed 0) = val,
        the rest = train. Grouping is by patient throughout.

Study 4 (train14 / report14): 14-label benchmark, wavelet vs image input at equal backbone.
        Models (ImageNet init; input = the 224 cache): densenet121-224 (CheXNet-style reference), convnext_tiny-224,
        resnet18-224, resnet18-112 (2x2 average-pooled), resnet18-haar1 (one-level Haar: 4 bands at 112, lossless),
        and the same three for mobilenet_v3_small. Recipe: the project CNN recipe (AdamW 3e-4 / head 1e-3, wd 1e-4,
        cosine with 1 warm-up epoch, fp16, the usual GPU augmentation), batch 64, 8 epochs, multi-label BCE, epoch by
        validation mean AUC, one seed. Metric: official-test mean AUC over the 14 labels, per-label AUC, 95% CIs from
        1,000 patient bootstrap resamples. Paired: haar1 minus 112 (same backbone cost) and haar1 minus 224, per
        backbone. Cost: parameters and multiply-accumulates per 224 x 224 image.
Study 3 (in report14): nodules and masses. Per-label test AUC for Nodule and Mass with the same CIs and pairs, and
        localisation on BBox_List_2017 boxes of test images: Grad-CAM of the label's logit at the backbone's last
        feature map, upsampled to 224; a hit when its maximum lies inside the box (pointing game); also the share of
        CAM mass inside the box; chance = the box's share of the image. Primary: Nodule and Mass boxes; secondary: all
        8 box labels. 95% Wilson intervals.
Study 6 (pretrain-ft): adult pretraining, then fine-tuning on children. The study-4 backbones of resnet18-224,
        resnet18-haar1, mobilenet_v3_small-224, mobilenet_v3_small-haar1 and densenet121-224 initialise the matching
        448-input pediatric models (resnet18-img224, resnet18-haar1, mobilenet_v3_small-img224, mobilenet_v3_small-haar1,
        densenet121-img224; the head is new). (a) VinDr-PCXR: the D-064 folds and protocol with the D-059 CNN recipe
        and the D-058 loss; ImageNet-init counterparts = the D-067 C plain runs where they exist (resnet18-img224,
        mobilenet_v3_small-img224), otherwise new runs with the same recipe. Metric: fold-averaged AUC (D-067), paired
        NIH-init minus ImageNet-init. (b) Kermany: the D-040 recipe on the clean split v2, seeds 0-2; counterparts = the
        D-040 runs. Metric: pneumonia-vs-normal and macro AUC of the 3-seed ensembles on the Kermany test set, paired.
Study 5 (distill-nih): unlabelled NIH images as extra distillation data. As D-067 C (students resnet18-img224 and
        mobilenet_v3_small-img224, fold-wise frozen RAD-DINO probe teacher, alpha 0.7, T = 4, same recipe and folds),
        plus a transfer set of 20,000 adult NIH training images (seed 0, 224 cache upsampled to 448). Each step adds a
        batch of 32 NIH images with loss 0.7 * T^2 * KL(teacher || student); the teacher's NIH logits come from the
        same fold-wise probe on RAD-DINO features of those images. Metric: fold-averaged AUC, paired against the D-067 C
        distilled and plain students; VinDr-PCXR test as in D-067.
Study 1 (peds): NIH children as a third pediatric hospital. Images taken under 18: pneumonia = 'Pneumonia' among the
        labels, normal = 'No Finding', others left out. Scored (no training, 448 cache): Kermany-only, two-site and
        VinDr-only models of D-040/D-059 (3-seed ensembles), the D-064 fine-tuned RAD-DINO and ConvNeXt (fold
        ensembles), the frozen RAD-DINO probe (fitted on all VinDr training images), D-067 B and C, and the study 5 and 6
        models. Metric: AUC with 95% CIs from 2,000 patient bootstrap resamples (stratified by whether a patient has any
        pneumonia image). Each row is flagged when the model's pretraining used ChestX-ray14 (RAD-DINO and everything
        distilled from it), so its result is not independent. Paired: two-site and VinDr-only minus Kermany-only
        (ConvNeXt); frozen RAD-DINO minus VinDr-only ConvNeXt; distilled minus plain students; NIH-distilled minus
        D-067 C distilled; NIH-init minus ImageNet-init (study 6).

    python scripts/nih_cxr14.py cache | train14 | report14 | pretrain-ft | distill-nih | peds
    python scripts/nih_cxr14.py report56   # added 2026-12-22 after the runs: studies 5 and 6 on VinDr-PCXR and Kermany
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from multiprocessing import Pool
from pathlib import Path
from queue import Queue

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_external_vindr as v  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import pcxr_twosite as t2  # noqa: E402
import pcxr_vindr_ft as ft  # noqa: E402
import pcxr_vindr_next as nx  # noqa: E402
import pcxr_vindr_probe as pr  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = f.ROOT
NIH = ROOT / "datasets" / "ChestX-ray14"
OUT = ROOT / "runs" / "nih"
REP = ROOT / "reports"
LABELS = ("Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax",
          "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia")
M14 = {"densenet121-224": ("densenet121", "img448"), "convnext_tiny-224": ("convnext_tiny", "img448"),
       "resnet18-224": ("resnet18", "img448"), "resnet18-112": ("resnet18", "img224"), "resnet18-haar1": ("resnet18", "haar1"),
       "mobilenet_v3_small-224": ("mobilenet_v3_small", "img448"), "mobilenet_v3_small-112": ("mobilenet_v3_small", "img224"),
       "mobilenet_v3_small-haar1": ("mobilenet_v3_small", "haar1")}  # ImageFE kinds are named for a 448 input: on the
# 224 cache "img448" means no pooling (224) and "img224" means 2x2 pooling (112); haar1 gives 4 bands at 112
EP14, B14 = 8, 64
PAIRS14 = [("resnet18-haar1", "resnet18-112"), ("resnet18-haar1", "resnet18-224"),
           ("mobilenet_v3_small-haar1", "mobilenet_v3_small-112"), ("mobilenet_v3_small-haar1", "mobilenet_v3_small-224")]
SIX = {"resnet18-img224": "resnet18-224", "resnet18-haar1": "resnet18-haar1", "mobilenet_v3_small-img224": "mobilenet_v3_small-224",
       "mobilenet_v3_small-haar1": "mobilenet_v3_small-haar1", "densenet121-img224": "densenet121-224"}
N_TRANSFER = 20000
BOX_MAP = {"Infiltrate": "Infiltration"}


# ------------------------------------------------------------------------------------------------------------ data
def entry():
    rows = list(csv.DictReader(open(NIH / "Data_Entry_2017_v2020.csv", newline="")))
    names = [r["Image Index"] for r in rows]
    lab = [r["Finding Labels"].split("|") for r in rows]
    return {"names": names, "pid": np.array([int(r["Patient ID"]) for r in rows]),
            "age": np.array([int(r["Patient Age"]) for r in rows]),
            "Y": np.array([[l in ls for l in LABELS] for ls in lab]), "nofind": np.array([ls == ["No Finding"] for ls in lab]),
            "wh": np.array([[int(r["OriginalImage[Width"]), int(r["Height]"])] for r in rows])}


def split(E):
    te = set((NIH / "test_list.txt").read_text().split())
    is_te = np.array([n in te for n in E["names"]])
    peds_pat = set(E["pid"][E["age"] < 18].tolist())
    s = np.where(is_te, "test", "train").astype(object)
    excl = ~is_te & np.isin(E["pid"], list(peds_pat))
    s[excl] = "excluded_child"
    pats = np.unique(E["pid"][s == "train"])
    rng = np.random.default_rng(0)
    val_p = rng.choice(pats, round(0.1 * len(pats)), replace=False)
    s[(s == "train") & np.isin(E["pid"], val_p)] = "val"
    return s


def _dec(args):
    p, peds = args
    from PIL import Image
    a = np.asarray(Image.open(p))
    if a.ndim == 3:
        a = a[..., 0]
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, (0.5, 99.5))
    im = Image.fromarray(v.to8(a, lo, hi, False))
    x224 = np.asarray(im.resize((224, 224), Image.BILINEAR, reducing_gap=None))
    x448 = np.asarray(im.resize((448, 448), Image.BILINEAR, reducing_gap=None)) if peds else None
    return x224, x448


def cmd_cache(a):
    if (OUT / "meta.json").exists():
        print("cache exists")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    E = entry()
    where = {}
    for k in range(1, 13):
        d = NIH / "images" / f"images_{k:03d}" / "images"
        for fn in os.listdir(d):
            where[fn] = d / fn
    paths = [where[n] for n in E["names"]]
    peds = E["age"] < 18
    pidx = np.nonzero(peds)[0]
    X = np.lib.format.open_memmap(OUT / "cache_stretch224.npy", "w+", np.uint8, (len(paths), 224, 224))
    XP = np.zeros((len(pidx), 448, 448), np.uint8)
    pos = {i: j for j, i in enumerate(pidx)}
    tmpl = t2.kermany_template()
    flips, t0 = [], time.time()
    with Pool(8) as pool:
        for i, (x, xp) in enumerate(pool.imap(_dec, [(p, bool(q)) for p, q in zip(paths, peds)], chunksize=64)):
            if t2.corr(x, tmpl) < 0:
                flips.append(i)
                x = 255 - x
                xp = None if xp is None else 255 - xp
            X[i] = x
            if xp is not None:
                XP[pos[i]] = xp
            if (i + 1) % 10000 == 0:
                print(i + 1, "decoded", f"{time.time() - t0:.0f} s", flush=True)
    X.flush()
    np.save(OUT / "peds_stretch448.npy", XP)
    (OUT / "meta.json").write_text(json.dumps({"n": len(paths), "peds_idx": pidx.tolist(), "polarity_flipped": flips,
                                               "seconds": time.time() - t0}))
    print(f"cached {len(paths)} (children {len(pidx)}); polarity auto-flipped {len(flips)}; {time.time() - t0:.0f} s")
    if flips:  # contact sheet for the owner's eye check (opened locally, never uploaded)
        from PIL import Image
        tiles = [np.asarray(Image.fromarray(np.asarray(X[i])).resize((112, 112))) for i in flips[:64]]
        tiles += [np.zeros((112, 112), np.uint8)] * (-len(tiles) % 8)
        Image.fromarray(np.vstack([np.hstack(tiles[s:s + 8]) for s in range(0, len(tiles), 8)])).save(OUT / "sheet_polarity_flipped.png")


# ------------------------------------------------------------------------------------------------------------ study 4
def build14(name):
    bb, fe = M14[name]
    net = f.Net(bb, fe)
    head = f.set_head(net.m, bb, k=14)
    net.head_params = [p for h in head for p in h.parameters()]
    return net


def batches_from_ram(X, perm, bs, Y=None):
    q = Queue(maxsize=4)

    def work():
        for b in range(len(perm) // bs if Y is not None else math.ceil(len(perm) / bs)):
            ix = np.sort(perm[b * bs:(b + 1) * bs])
            xb = torch.from_numpy(X[ix]).pin_memory()
            q.put((ix, xb))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        yield item


@torch.no_grad()
def predict14(net, X, idx, bs=256):
    net.eval()
    out = np.zeros((len(idx), 14), np.float32)
    o = 0
    for ix, xb in batches_from_ram(X, idx, bs):
        with torch.autocast("cuda", dtype=torch.float16):
            out[o:o + len(ix)] = torch.sigmoid(net(xb.cuda(non_blocking=True).unsqueeze(1).float().div_(255)).float()).cpu().numpy()
        o += len(ix)
    return out


def mean_auc(Y, P):
    return float(np.nanmean([f.auc(Y[:, j], P[:, j]) for j in range(Y.shape[1])]))


def train14(name, X, E, s):
    d = OUT / "m14" / name
    d.mkdir(parents=True, exist_ok=True)
    if (d / "result.json").exists():
        print("skip", name, flush=True)
        return
    torch.manual_seed(0)
    g = torch.Generator(device="cuda").manual_seed(0)
    tr, va, te = (np.nonzero(s == k)[0] for k in ("train", "val", "test"))
    Yt = torch.tensor(E["Y"], dtype=torch.float32)
    net = build14(name).cuda()
    hid = {id(p) for p in net.head_params}
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in hid], "lr": f.LR},
                             {"params": net.head_params, "lr": f.LR_HEAD}], weight_decay=f.WD)
    spe = len(tr) // B14
    total, warm = EP14 * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else 0.5 * (1 + math.cos(math.pi * (st - warm) / (total - warm))))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(0)
    hist, best, t0 = [], (-1.0, -1), time.time()
    for ep in range(EP14):
        net.train()
        tl = 0.0
        for ix, xb in batches_from_ram(X, rng.permutation(tr), B14, Y=True):
            x = f.augment(xb.cuda(non_blocking=True).unsqueeze(1).float().div_(255), g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.binary_cross_entropy_with_logits(net(x).float(), Yt[ix].cuda())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        Pv = predict14(net, X, va)
        a_ = mean_auc(E["Y"][va], Pv)
        hist.append({"epoch": ep + 1, "train_loss": tl / spe, "val_mean_auc": a_, "time_s": time.time() - t0})
        if a_ >= best[0]:
            best = (a_, ep + 1)
            torch.save({n: x.half() if x.is_floating_point() else x for n, x in net.state_dict().items()}, d / "best.pt")
        print(f"{name} ep{ep + 1} loss {tl / spe:.4f} val mean AUC {a_:.4f} ({time.time() - t0:.0f} s)", flush=True)
    net.load_state_dict({n: x.float() if x.is_floating_point() else x for n, x in torch.load(d / "best.pt", weights_only=True).items()})
    np.save(d / "test_probs.npy", predict14(net, X, te))
    (d / "result.json").write_text(json.dumps({"model": name, "selected_epoch": best[1], "val_mean_auc": best[0], "history": hist,
                                               "train_time_s": time.time() - t0, "gpu": torch.cuda.get_device_name()}))
    print(f"{name} done: epoch {best[1]}, test mean AUC {mean_auc(E['Y'][te], np.load(d / 'test_probs.npy')):.4f}", flush=True)
    del net, opt
    torch.cuda.empty_cache()


def load_cache224():
    t0 = time.time()
    X = np.load(OUT / "cache_stretch224.npy")
    print(f"224 cache in RAM: {X.shape} ({time.time() - t0:.0f} s)", flush=True)
    return X


def cmd_train14(a):
    E = entry()
    s = split(E)
    print({k: int((s == k).sum()) for k in ("train", "val", "test", "excluded_child")}, flush=True)
    X = load_cache224()
    torch.backends.cudnn.benchmark = True
    for name in (a.only.split(",") if a.only else M14):
        train14(name, X, E, s)


def last_feature_module(net, name):
    bb = M14[name][0]
    return net.m.layer4 if bb.startswith("resnet") else net.m.features


def wilson(k, n):
    if n == 0:
        return [float("nan")] * 3
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [p, c - h, c + h]


def gradcam_boxes(name, X, E, idx_of):
    """Pointing game on BBox_List_2017 boxes of test images."""
    net = build14(name).cuda().eval()
    net.load_state_dict({n: x.float() if x.is_floating_point() else x for n, x in torch.load(OUT / "m14" / name / "best.pt", weights_only=True).items()})
    store = {}
    mod = last_feature_module(net, name)
    h1 = mod.register_forward_hook(lambda m, i, o: store.__setitem__("A", o))
    rows = list(csv.DictReader(open(NIH / "BBox_List_2017.csv", newline="")))
    out = []
    for r in rows:
        n_ = r["Image Index"]
        if n_ not in idx_of:
            continue
        i, lab = idx_of[n_], BOX_MAP.get(r["Finding Label"], r["Finding Label"])
        j = LABELS.index(lab)
        w0, h0 = 1024, 1024  # the released PNGs (and the box coordinates) are 1024 x 1024; Data_Entry's size is the original
        bx, by, bw, bh = (float(r[k]) for k in ("Bbox [x", "y", "w", "h]"))
        x0, x1, y0, y1 = bx * 224 / w0, (bx + bw) * 224 / w0, by * 224 / h0, (by + bh) * 224 / h0
        x = torch.from_numpy(np.array(X[i])).cuda()[None, None].float().div_(255)
        net.zero_grad(set_to_none=True)
        logit = net(x)[0, j]
        A = store["A"]
        gA = torch.autograd.grad(logit, A)[0]
        cam = F.relu((gA.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
        yy, xx = np.unravel_index(cam.argmax(), cam.shape)
        inside = np.zeros((224, 224), bool)
        inside[int(max(0, math.floor(y0))):int(min(224, math.ceil(y1))), int(max(0, math.floor(x0))):int(min(224, math.ceil(x1)))] = True
        out.append({"label": lab, "hit": bool(inside[yy, xx]), "mass_in": float(cam[inside].sum() / max(cam.sum(), 1e-12)),
                    "chance": float(inside.mean())})
    h1.remove()
    del net
    torch.cuda.empty_cache()
    return out


def cmd_report14(a):
    E = entry()
    s = split(E)
    te = np.nonzero(s == "test")[0]
    Y = E["Y"][te]
    P = {n: np.load(OUT / "m14" / n / "test_probs.npy") for n in M14 if (OUT / "m14" / n / "test_probs.npy").exists()}
    pid = E["pid"][te]
    up, inv = np.unique(pid, return_inverse=True)
    mem = [np.nonzero(inv == i)[0] for i in range(len(up))]
    rng = np.random.default_rng(0)
    B = [np.concatenate([mem[i] for i in rng.integers(0, len(up), len(up))]) for _ in range(1000)]
    per = {n: np.array([[f.auc(Y[b, j], p[b, j]) for j in range(14)] for b in B]) for n, p in P.items()}
    p0 = {n: np.array([f.auc(Y[:, j], p[:, j]) for j in range(14)]) for n, p in P.items()}
    q = lambda arr: [float(x) for x in np.nanpercentile(arr, (2.5, 97.5))]
    R = {"n_test": len(te), "models": {}, "paired": {}, "cost": {}, "boxes": {}}
    for n in P:
        res = json.loads((OUT / "m14" / n / "result.json").read_text())
        R["models"][n] = {"mean_auc": [float(np.nanmean(p0[n])), *q(np.nanmean(per[n], 1))],
                          "per_label": {l: [float(p0[n][j]), *q(per[n][:, j])] for j, l in enumerate(LABELS)},
                          "selected_epoch": res["selected_epoch"], "train_min": res["train_time_s"] / 60}
    for x, y in PAIRS14:
        if x in P and y in P:
            R["paired"][f"{x} minus {y}"] = {
                "mean": [float(np.nanmean(p0[x]) - np.nanmean(p0[y])), *q(np.nanmean(per[x], 1) - np.nanmean(per[y], 1))],
                **{l: [float(p0[x][j] - p0[y][j]), *q(per[x][:, j] - per[y][:, j])] for j, l in enumerate(LABELS) if l in ("Nodule", "Mass")}}
    from torch.utils.flop_counter import FlopCounterMode
    for n in P:
        net = build14(n).eval()
        fc = FlopCounterMode(display=False)
        with fc, torch.no_grad():
            net(torch.rand(1, 1, 224, 224))
        R["cost"][n] = {"params_M": sum(p.numel() for p in net.parameters()) / 1e6, "GMACs": fc.get_total_flops() / 2e9}
    X = np.load(OUT / "cache_stretch224.npy", mmap_mode="r")
    idx_of = {E["names"][i]: i for i in te}
    for n in P:
        hits = gradcam_boxes(n, X, E, idx_of)
        res = {}
        for lab in sorted({h["label"] for h in hits}) + ["Nodule+Mass", "all"]:
            hs = [h for h in hits if (h["label"] == lab or lab == "all" or (lab == "Nodule+Mass" and h["label"] in ("Nodule", "Mass")))]
            res[lab] = {"n": len(hs), "hit": wilson(sum(h["hit"] for h in hs), len(hs)),
                        "mass_in": float(np.mean([h["mass_in"] for h in hs])) if hs else None,
                        "chance": float(np.mean([h["chance"] for h in hs])) if hs else None}
        R["boxes"][n] = res
        print("boxes", n, res["Nodule+Mass"], flush=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (REP / f"nih_cxr14_{stamp}.json").write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    dd = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    L = ["# NIH ChestX-ray14: 14-label benchmark, wavelet vs image input, nodules and masses (D-070 studies 4 and 3)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/nih_cxr14.py report14`. Rules: the script's docstring, "
         f"fixed before training. Official test list ({len(te):,} images); training excludes every patient with an image "
         "under 18. 95% CIs: 1,000 patient bootstrap resamples. ImageNet initialisation, one seed, 8 epochs, 224 px cache.", "",
         "## Mean AUC over the 14 labels (official test list)", "",
         "| Model | Input to backbone | Mean AUC (95% CI) | Nodule AUC | Mass AUC | Pneumonia AUC | Params (M) | GMACs | Epoch | Train min |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    inp = {"img448": "image 224", "img224": "image 112 (pooled)", "haar1": "Haar, 4 bands at 112"}
    for n, m in R["models"].items():
        pl = m["per_label"]
        L.append(f"| {n} | {inp[M14[n][1]]} | {c(m['mean_auc'])} | {c(pl['Nodule'])} | {c(pl['Mass'])} | {c(pl['Pneumonia'])} | "
                 f"{R['cost'][n]['params_M']:.1f} | {R['cost'][n]['GMACs']:.2f} | {m['selected_epoch']} | {m['train_min']:.0f} |")
    L += ["", "## Paired differences (same test images)", "", "| Comparison | Mean AUC | Nodule AUC | Mass AUC |", "| --- | --- | --- | --- |"]
    L += [f"| {k} | {dd(x['mean'])} | {dd(x['Nodule'])} | {dd(x['Mass'])} |" for k, x in R["paired"].items()]
    L += ["", "## Per-label AUC", "", "| Label | " + " | ".join(R["models"]) + " |", "| --- |" + " --- |" * len(R["models"])]
    L += [f"| {l} | " + " | ".join(f"{100 * R['models'][n]['per_label'][l][0]:.1f}" for n in R["models"]) + " |" for l in LABELS]
    L += ["", "## Where the model looks: Grad-CAM pointing game on BBox_List_2017 boxes (test images)", "",
          "| Model | Nodule + Mass: hit rate (95% CI) | n | Chance | CAM mass in box | All 8 labels: hit rate | n |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for n, b in R["boxes"].items():
        nm, al = b["Nodule+Mass"], b["all"]
        L.append(f"| {n} | {c(nm['hit'])} | {nm['n']} | {100 * nm['chance']:.1f} | {100 * nm['mass_in']:.1f} | {c(al['hit'])} | {al['n']} |")
    L += ["", "Hit: the Grad-CAM maximum (label's logit, last feature map, upsampled to 224) lies inside the radiologist's box. "
          "Chance: the box's share of the image. Labels are text-mined from reports (Wang et al. 2017) and noisy."]
    (REP / f"nih_cxr14_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(REP / f"nih_cxr14_{stamp}.md")


# ------------------------------------------------------------------------------------------------------------ studies 5 and 6
def nih_init(net, exp):
    sd = torch.load(OUT / "m14" / SIX[exp] / "best.pt", weights_only=True)
    own = net.state_dict()
    keep = {k: v_.float() if v_.is_floating_point() else v_ for k, v_ in sd.items() if k in own and own[k].shape == v_.shape}
    skipped = [k for k in sd if k not in keep]
    net.load_state_dict(keep, strict=False)
    assert all(("fc." in k or "classifier" in k) for k in skipped), skipped
    return net


def vindr_run(exp, d, k, X, XT, pos, fold, init=None, TL=None, NX=None, NTL=None):
    """One VinDr-PCXR fold run (D-064 protocol, D-059 CNN recipe); optional NIH init, KD teacher and NIH transfer set."""
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"fold{k}.json").exists():
        print("skip", d.name, k, flush=True)
        return
    torch.manual_seed(0)
    g = torch.Generator(device="cuda").manual_seed(0)
    tr, va, te, kv = nx.split_k(fold, k)
    tgt = np.where(pos, 3, 0)
    T = torch.tensor(tgt, device="cuda")
    wts = torch.zeros(len(pos), device="cuda")
    wts[torch.as_tensor(tr, device="cuda")] = torch.tensor(t2.weights(tgt, np.ones(len(pos), int), tr, "vindr"), dtype=torch.float32, device="cuda")
    net, head = f.build(exp)
    if init == "nih":
        net = nih_init(net, exp)
    net.cuda()
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in hid], "lr": f.LR},
                             {"params": head, "lr": f.LR_HEAD}], weight_decay=f.WD)
    spe = len(tr) // f.BATCH
    total, warm = f.EPOCHS * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda st: (st + 1) / warm if st < warm else 0.5 * (1 + math.cos(math.pi * (st - warm) / (total - warm))))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(0)
    if TL is not None:
        z = torch.tensor(TL[k], dtype=torch.float32, device="cuda")
        tprob = F.softmax(torch.stack([torch.zeros_like(z), z], 1) / nx.TEMP, 1)
    if NX is not None:
        zn = torch.tensor(NTL[k], dtype=torch.float32, device="cuda")
        nprob = F.softmax(torch.stack([torch.zeros_like(zn), zn], 1) / nx.TEMP, 1)
    binlog = lambda lg: torch.stack([lg[:, 0], torch.logsumexp(lg[:, 1:3], 1)], 1) / nx.TEMP
    kl = lambda tp, lg: (tp * (tp.clamp_min(1e-12).log() - F.log_softmax(binlog(lg), 1))).sum(1)
    hist, best, t0 = [], (-1.0, -1), time.time()
    for ep in range(f.EPOCHS):
        net.train()
        perm = rng.permutation(tr)
        tl = 0.0
        for b in range(spe):
            ix = torch.as_tensor(perm[b * f.BATCH:(b + 1) * f.BATCH], device="cuda")
            xb = f.augment(X[ix].float().div_(255), g)
            if NX is not None:
                jx = torch.as_tensor(rng.integers(0, len(NX), f.BATCH), device="cuda")
                xn = F.interpolate(NX[jx].float().div_(255), size=(448, 448), mode="bilinear", align_corners=False)
                xb = torch.cat([xb, f.augment(xn, g)])
            with torch.autocast("cuda", dtype=torch.float16):
                lg = net(xb)
            lg = lg.float()
            lv = lg[:f.BATCH]
            loss = t2.loss_fn(lv, T[ix], wts[ix])
            if TL is not None:
                loss = nx.ALPHA * nx.TEMP ** 2 * (wts[ix] * kl(tprob[ix], lv)).mean() + (1 - nx.ALPHA) * loss
            if NX is not None:
                loss = loss + nx.ALPHA * nx.TEMP ** 2 * kl(nprob[jx], lg[f.BATCH:]).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        Pv = ft.predict(net, X, va)
        a_ = f.auc(pos[va], 1 - Pv[:, 0])
        hist.append({"epoch": ep + 1, "train_loss": tl / spe, "val_auc": a_, "time_s": time.time() - t0})
        if a_ >= best[0]:
            best = (a_, ep + 1)
            torch.save({n: x.half() if x.is_floating_point() else x for n, x in net.state_dict().items()}, d / f"fold{k}.pt")
    nx.finish(d, f"fold{k}", k, kv, net, X, XT, va, te, pos, best, hist, t0)
    del net, opt
    torch.cuda.empty_cache()


def vindr_data():
    pos, fold, _ = ft.load()
    XT, _ = nx.test_set()
    return pos, fold, nx.gpu(pr.load()[0]), nx.gpu(XT)


def cmd_pretrain_ft(a):
    pos, fold, X, XT = vindr_data()
    torch.backends.cudnn.benchmark = True
    for exp in SIX:
        for k in range(5):
            vindr_run(exp, OUT / "six_vindr" / f"{exp}-nihinit", k, X, XT, pos, fold, init="nih")
            if not (nx.OUT / "distill" / f"{exp}-plain").exists():
                vindr_run(exp, OUT / "six_vindr" / f"{exp}-imagenet", k, X, XT, pos, fold)
    del X, XT
    torch.cuda.empty_cache()
    # Kermany: the D-040 recipe, NIH init, seeds 0-2 (f.train_one with its output folder and build redirected)
    rows, y, ksplit, _ = f.load_split()
    XK = torch.from_numpy(f.get_cache(rows)).unsqueeze(1).cuda()
    orig_build, orig_runs = f.build, f.RUNS
    f.RUNS = OUT / "six_kermany"
    try:
        for exp in SIX:
            f.build = lambda e, _exp=exp: (lambda nh: (nih_init(nh[0], _exp), nh[1]))(orig_build(e))
            (f.RUNS / exp).mkdir(parents=True, exist_ok=True)
            for seed in (0, 1, 2):
                f.train_one(exp, seed, XK, y, ksplit)
    finally:
        f.build, f.RUNS = orig_build, orig_runs


def transfer_set():
    E = entry()
    s = split(E)
    tr = np.nonzero(s == "train")[0]
    return np.sort(np.random.default_rng(0).choice(tr, N_TRANSFER, replace=False))


def cmd_distill_nih(a):
    pos, fold, _ = ft.load()
    Z = np.load(pr.OUT / "feats" / "raddino.npy")
    TL = nx.teacher_logits(Z, pos, fold)
    ti = transfer_set()
    pz = OUT / "raddino_transfer_feats.npy"
    if not pz.exists():
        X224 = np.load(OUT / "cache_stretch224.npy", mmap_mode="r")
        Zn, _ = pr.extract("raddino", np.ascontiguousarray(X224[ti]))
        np.save(pz, Zn)
    Zn = np.load(pz)
    NTL = np.stack([nx.probe_fit(Z[fold != k], pos[fold != k]).decision_function(Zn) for k in range(5)])
    np.save(OUT / "transfer_teacher_logits.npy", NTL)
    X224 = np.load(OUT / "cache_stretch224.npy", mmap_mode="r")
    NX = nx.gpu(np.ascontiguousarray(X224[ti]))
    _, _, X, XT = vindr_data()
    torch.backends.cudnn.benchmark = True
    for exp in nx.STUDENTS:
        for k in range(5):
            vindr_run(exp, OUT / "distill_nih" / exp, k, X, XT, pos, fold, TL=TL, NX=NX, NTL=NTL)


# ------------------------------------------------------------------------------------------------------------ study 1
def fold_scores(d, model, XP):
    sc = []
    for k in range(5):
        if model == "raddino-ft":
            net = ft.RadDino()
        else:
            net, _ = f.build(model)
        net.load_state_dict({n: x.float() if x.is_floating_point() else x for n, x in torch.load(d / f"fold{k}.pt", weights_only=True).items()})
        net.cuda()
        sc.append(1 - ft.predict(net, XP, np.arange(len(XP)))[:, 0])
        del net
        torch.cuda.empty_cache()
    return np.mean(sc, 0)


def seed_scores(d, exp, XP, n=3):
    sc = []
    for s_ in range(n):
        net, _ = f.build(exp)
        net.load_state_dict({k: x.float() if x.is_floating_point() else x for k, x in torch.load(d / f"s{s_}.pt", weights_only=True).items()})
        net.cuda()
        sc.append(1 - ft.predict(net, XP, np.arange(len(XP)))[:, 0])
        del net
        torch.cuda.empty_cache()
    return np.mean(sc, 0)


def cmd_peds(a):
    E = entry()
    meta = json.loads((OUT / "meta.json").read_text())
    pidx = np.array(meta["peds_idx"])
    lab = E["Y"][pidx, LABELS.index("Pneumonia")]
    keep = lab | E["nofind"][pidx]
    y = lab[keep]
    sel = pidx[keep]
    XP = nx.gpu(np.load(OUT / "peds_stretch448.npy", mmap_mode="r")[np.nonzero(keep)[0]])
    pid, age = E["pid"][sel], E["age"][sel]
    rows = {}  # name: (scores, contaminated)

    def add(name, fn, contam=False):
        try:
            rows[name] = (fn(), contam)
            print(name, f"{f.auc(y, rows[name][0]):.4f}", flush=True)
        except FileNotFoundError as e:
            print("missing", name, e, flush=True)
    for exp in t2.EXPS:
        add(f"Kermany-only {exp} (D-040)", lambda e=exp: seed_scores(f.RUNS / e, e, XP))
        add(f"two-site {exp} (D-059)", lambda e=exp: seed_scores(t2.OUT / "twosite" / e, e, XP))
        add(f"VinDr-only {exp} (D-059)", lambda e=exp: seed_scores(t2.OUT / "vindr" / e, e, XP))
    add("VinDr folds: ConvNeXt-Tiny fine-tuned (D-064)", lambda: fold_scores(ft.OUT / "convnext", "convnext_tiny-img224", XP))
    add("VinDr folds: RAD-DINO fine-tuned (D-064)", lambda: fold_scores(ft.OUT / "raddino", "raddino-ft", XP), True)

    def probe():
        pos, _, _ = ft.load()
        Zp, _ = pr.extract("raddino", np.load(OUT / "peds_stretch448.npy", mmap_mode="r")[np.nonzero(keep)[0]])
        return nx.probe_fit(np.load(pr.OUT / "feats" / "raddino.npy"), pos).decision_function(Zp)
    add("RAD-DINO frozen + linear probe (D-067 A)", probe, True)
    add("VinDr folds: RAD-DINO linear probe then fine-tune (D-067 B)", lambda: fold_scores(nx.OUT / "lpft", "raddino-ft", XP), True)
    for exp in nx.STUDENTS:
        add(f"VinDr folds: {exp} distilled (D-067 C)", lambda e=exp: fold_scores(nx.OUT / "distill" / f"{e}-kd", e, XP), True)
        add(f"VinDr folds: {exp} plain (D-067 C)", lambda e=exp: fold_scores(nx.OUT / "distill" / f"{e}-plain", e, XP))
        add(f"VinDr folds: {exp} distilled + NIH transfer set (study 5)", lambda e=exp: fold_scores(OUT / "distill_nih" / e, e, XP), True)
    for exp in SIX:
        add(f"VinDr folds: {exp} NIH-init (study 6)", lambda e=exp: fold_scores(OUT / "six_vindr" / f"{e}-nihinit", e, XP))
        img = OUT / "six_vindr" / f"{exp}-imagenet"
        add(f"VinDr folds: {exp} ImageNet-init (study 6)",
            lambda e=exp, d=img: fold_scores(d if d.exists() else nx.OUT / "distill" / f"{e}-plain", e, XP))
        add(f"Kermany: {exp} NIH-init (study 6)", lambda e=exp: seed_scores(OUT / "six_kermany" / e, e, XP))
        add(f"Kermany: {exp} ImageNet-init (D-040)", lambda e=exp: seed_scores(f.RUNS / e, e, XP))
    contam_note = "per the RAD-DINO paper (pretraining included ChestX-ray14 images, without labels)"
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(pr.RADDINO, "training_images.csv", cache_dir=str(pr.HF_DIR))
        txt = Path(p).read_text(errors="ignore")
        hits = sum(1 for n in E["names"][:: 97] if n in txt)
        contam_note = f"checked in RAD-DINO's training_images.csv: {hits} of {len(E['names'][::97])} sampled ChestX-ray14 file names appear"
    except Exception as e:  # noqa: BLE001
        contam_note += f" (training_images.csv not checked: {type(e).__name__})"
    up, inv = np.unique(pid, return_inverse=True)
    gpos = np.array([y[inv == i].any() for i in range(len(up))])
    mem = [np.nonzero(inv == i)[0] for i in range(len(up))]
    rng = np.random.default_rng(0)
    B = []
    for _ in range(2000):
        gi = np.concatenate([rng.choice(np.nonzero(gpos == c)[0], (gpos == c).sum()) for c in (True, False)])
        B.append(np.concatenate([mem[i] for i in gi]))
    boot = {n: np.array([f.auc(y[b], sc[b]) for b in B]) for n, (sc, _) in rows.items()}
    R = {"n_images": [int(y.sum()), int((~y).sum())], "n_patients": [int(gpos.sum()), int((~gpos).sum())],
         "age_under_6": int((age < 6).sum()), "contamination_check": contam_note, "models": {}, "paired": {}}
    for n, (sc, cm) in rows.items():
        R["models"][n] = {"auc": nx.ci(boot[n], f.auc(y, sc)), "contaminated": cm}
    pairs = [("two-site convnext_tiny-img224 (D-059)", "Kermany-only convnext_tiny-img224 (D-040)"),
             ("VinDr-only convnext_tiny-img224 (D-059)", "Kermany-only convnext_tiny-img224 (D-040)"),
             ("RAD-DINO frozen + linear probe (D-067 A)", "VinDr-only convnext_tiny-img224 (D-059)")]
    for exp in nx.STUDENTS:
        pairs += [(f"VinDr folds: {exp} distilled (D-067 C)", f"VinDr folds: {exp} plain (D-067 C)"),
                  (f"VinDr folds: {exp} distilled + NIH transfer set (study 5)", f"VinDr folds: {exp} distilled (D-067 C)")]
    for exp in SIX:
        pairs += [(f"VinDr folds: {exp} NIH-init (study 6)", f"VinDr folds: {exp} ImageNet-init (study 6)"),
                  (f"Kermany: {exp} NIH-init (study 6)", f"Kermany: {exp} ImageNet-init (D-040)")]
    for x, z in pairs:
        if x in rows and z in rows:
            R["paired"][f"{x} minus {z}"] = nx.ci(boot[x] - boot[z], f.auc(y, rows[x][0]) - f.auc(y, rows[z][0]))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (REP / f"nih_peds_{stamp}.json").write_text(json.dumps(R, indent=1))
    L = ["# NIH ChestX-ray14 children as a third pediatric hospital (D-070 study 1)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/nih_cxr14.py peds`. Images taken under 18: "
         f"{R['n_images'][0]} pneumonia / {R['n_images'][1]} 'No Finding' ({R['n_patients'][0]} / {R['n_patients'][1]} patients; "
         f"{R['age_under_6']} images under 6 years). No model was trained or tuned on these images. Labels are text-mined "
         "from reports (Wang et al. 2017) and noisy for pneumonia. 95% CIs: 2,000 patient bootstrap resamples. "
         f"Contamination: models marked * build on RAD-DINO, whose pretraining used ChestX-ray14 images; {contam_note}.", "",
         "| Model | AUC (95% CI) |", "| --- | --- |"]
    L += [f"| {n}{' *' if m['contaminated'] else ''} | {nx.c_(m['auc'])} |" for n, m in R["models"].items()]
    L += ["", "## Paired differences in AUC", "", "| Comparison | Difference [95% CI] |", "| --- | --- |"]
    L += [f"| {k} | {nx.dd(x)} |" for k, x in R["paired"].items()]
    (REP / f"nih_peds_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(REP / f"nih_peds_{stamp}.md")


# ------------------------------------------------------------------------------------------------------------ studies 5 and 6, in-domain
def cmd_report56(a):
    """Studies 5 and 6 on their own data, with the metrics fixed in the docstring (added 2026-12-22 after the runs: the
    chain had no command for them; nothing here selects or changes a model)."""
    pos, fold, groups = ft.load()
    _, yt = nx.test_set()
    S, T = {}, {}

    def folds(name, d):
        rs = [json.loads((d / f"fold{k}.json").read_text()) for k in range(5)]
        s = np.full(len(pos), np.nan)
        for r in rs:
            s[r["test_idx"]] = 1 - np.array(r["test_probs"])[:, 0]
        S[name] = s
        T[name] = 1 - np.mean([np.array(r["vindr_test_probs"])[:, 0] for r in rs], 0)
    D = nx.OUT / "distill"
    for e in nx.STUDENTS:
        folds(f"{e} distilled (D-067 C)", D / f"{e}-kd")
        folds(f"{e} plain (D-067 C)", D / f"{e}-plain")
        folds(f"{e} distilled + NIH transfer set (study 5)", OUT / "distill_nih" / e)
    for e in SIX:
        folds(f"{e} NIH-init (study 6)", OUT / "six_vindr" / f"{e}-nihinit")
        img = OUT / "six_vindr" / f"{e}-imagenet"
        folds(f"{e} ImageNet-init (study 6)", img if img.exists() else D / f"{e}-plain")
    ug, inv = np.unique(groups, return_inverse=True)
    glab = np.array([pos[np.nonzero(inv == i)[0][0]] for i in range(len(ug))])
    mem = [np.nonzero(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(0)
    B = []
    for _ in range(2000):
        gi = np.concatenate([rng.choice(np.nonzero(glab == c)[0], (glab == c).sum()) for c in (True, False)])
        B.append(np.concatenate([mem[i] for i in gi]))
    favg = lambda sc, ix: float(np.mean([f.auc(pos[ix][fold[ix] == k], sc[ix][fold[ix] == k]) for k in range(5)]))
    allix = np.arange(len(pos))
    boot = {n: np.array([favg(sc, b) for b in B]) for n, sc in S.items()}
    TB = nx.img_boot(yt)
    tboot = {n: np.array([f.auc(yt[b], st[b]) for b in TB]) for n, st in T.items()}
    R = {"vindr_cv": {n: nx.ci(boot[n], favg(S[n], allix)) for n in S},
         "vindr_test": {n: nx.ci(tboot[n], f.auc(yt, T[n])) for n in T}, "paired_cv": {}, "paired_test": {}, "kermany": {}, "paired_kermany": {}}
    pairs = []
    for e in nx.STUDENTS:
        pairs += [(f"{e} distilled + NIH transfer set (study 5)", f"{e} distilled (D-067 C)"),
                  (f"{e} distilled + NIH transfer set (study 5)", f"{e} plain (D-067 C)")]
    pairs += [(f"{e} NIH-init (study 6)", f"{e} ImageNet-init (study 6)") for e in SIX]
    for x, y_ in pairs:
        R["paired_cv"][f"{x} minus {y_}"] = nx.ci(boot[x] - boot[y_], favg(S[x], allix) - favg(S[y_], allix))
        R["paired_test"][f"{x} minus {y_}"] = nx.ci(tboot[x] - tboot[y_], f.auc(yt, T[x]) - f.auc(yt, T[y_]))
    # Kermany: 3-seed ensembles on the clean split v2 test set, patient-group bootstrap
    rows, yk, split, gk = f.load_split()
    te = np.nonzero(split == "test")[0]
    yk, gk = yk[te], gk[te]

    def ens(d):
        rs = [json.loads(p_.read_text()) for p_ in sorted(d.glob("s*.json"))]
        assert len(rs) == 3 and all(r["test_idx"] == te.tolist() for r in rs)
        return np.mean([np.array(r["test_probs"]) for r in rs], 0)
    up, kinv = np.unique(gk, return_inverse=True)
    kmem = [np.nonzero(kinv == i)[0] for i in range(len(up))]
    krng = np.random.default_rng(0)
    KB = [np.concatenate([kmem[i] for i in krng.integers(0, len(up), len(up))]) for _ in range(2000)]
    km = lambda P, ix: (f.auc(yk[ix] != 0, P[ix, 1] + P[ix, 2]), float(np.nanmean([f.auc(yk[ix] == c, P[ix, c]) for c in range(3)])))
    for e in SIX:
        Pn, Pi = ens(OUT / "six_kermany" / e), ens(f.RUNS / e)
        bn, bi = np.array([km(Pn, b) for b in KB]), np.array([km(Pi, b) for b in KB])
        a0n, a0i = km(Pn, np.arange(len(yk))), km(Pi, np.arange(len(yk)))
        R["kermany"][f"{e} NIH-init (study 6)"] = {"A_auc": nx.ci(bn[:, 0], a0n[0]), "macro_auc": nx.ci(bn[:, 1], a0n[1])}
        R["kermany"][f"{e} ImageNet-init (D-040)"] = {"A_auc": nx.ci(bi[:, 0], a0i[0]), "macro_auc": nx.ci(bi[:, 1], a0i[1])}
        R["paired_kermany"][f"{e} NIH-init minus ImageNet-init"] = {"A_auc": nx.ci(bn[:, 0] - bi[:, 0], a0n[0] - a0i[0]),
                                                                     "macro_auc": nx.ci(bn[:, 1] - bi[:, 1], a0n[1] - a0i[1])}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (v.REPORTS / f"nih_studies56_{stamp}.json").write_text(json.dumps(R, indent=1))
    L = ["# NIH ChestX-ray14 studies 5 and 6 on their own data (D-070)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/nih_cxr14.py report56`. Study 6: backbones "
         "pretrained on NIH adults (study 4) vs ImageNet, then trained on children. Study 5: distillation from the "
         "RAD-DINO probe with 20,000 unlabelled NIH adult images added. VinDr-PCXR: 5 D-062 folds, fold-averaged AUC "
         "with 95% CIs over near-duplicate groups (2,000 resamples); VinDr-PCXR test = 5-fold ensemble on the official "
         "test split (170 / 907), image bootstrap. Kermany: 3-seed ensembles on the clean split v2 test set, patient bootstrap.", "",
         "## VinDr-PCXR", "", "| Model | Fold-averaged AUC (95% CI) | Test AUC (95% CI) |", "| --- | --- | --- |"]
    L += [f"| {n} | {nx.c_(R['vindr_cv'][n])} | {nx.c_(R['vindr_test'][n])} |" for n in S]
    L += ["", "| Comparison | Fold-averaged AUC difference | Test AUC difference |", "| --- | --- | --- |"]
    L += [f"| {k} | {nx.dd(R['paired_cv'][k])} | {nx.dd(R['paired_test'][k])} |" for k in R["paired_cv"]]
    L += ["", "## Kermany (pediatric, Guangzhou)", "", "| Model | Pneumonia vs normal AUC | Macro AUC (3 classes) |", "| --- | --- | --- |"]
    L += [f"| {n} | {nx.c_(x['A_auc'])} | {nx.c_(x['macro_auc'])} |" for n, x in R["kermany"].items()]
    L += ["", "| Comparison | Pneumonia vs normal AUC | Macro AUC |", "| --- | --- | --- |"]
    L += [f"| {k} | {nx.dd(x['A_auc'])} | {nx.dd(x['macro_auc'])} |" for k, x in R["paired_kermany"].items()]
    (v.REPORTS / f"nih_studies56_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(v.REPORTS / f"nih_studies56_{stamp}.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "train14", "report14", "pretrain-ft", "distill-nih", "peds", "report56"])
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    {"cache": cmd_cache, "train14": cmd_train14, "report14": cmd_report14, "pretrain-ft": cmd_pretrain_ft,
     "distill-nih": cmd_distill_nih, "peds": cmd_peds, "report56": cmd_report56}[a.cmd](a)


if __name__ == "__main__":
    main()

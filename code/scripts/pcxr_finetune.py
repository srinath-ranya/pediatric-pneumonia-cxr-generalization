"""Pediatric chest X-ray (D-038 clean split v2): transfer learning, wavelet-input small models, image + wavelet (D-040).

Follows the reproduction (D-039, scripts/pcxr_reproduce.py). Every model here solves the three-class task the project
cares about (normal / bacterial / viral) with one softmax; the paper's two binary tasks are read off the same output:
  pneumonia vs normal   score = P(bacterial) + P(viral); predicted pneumonia when argmax is not "normal"
  bacterial vs viral    on true pneumonia images only, score = P(bacterial) / (P(bacterial) + P(viral))

Data: splits/pcxr_clean_split_v2.csv (train 4,181 / val 572 / test 618, patient-grouped). Every image is read as
greyscale and resized once to 448 x 448 (bilinear, antialiased, aspect ratio not kept, as in the paper protocol), cached
as uint8 (runs/pcxr/cache_squash448.npy) and kept on the GPU. Train-time augmentation, on the 448 image before any
front-end: rotation +/-10 deg, scale 0.9-1.1, shift +/-5%, brightness and contrast +/-10%. No horizontal flips (chest
anatomy is not left-right symmetric).

Front-ends (the backbone sees the output):
  img224 / img112 / img448  the 448 image average-pooled by 2 / 4 / 1 (pooling by 2^J is exactly Haar LL_J / 2^J, so the
                            resize controls carry the same low-pass content as the wavelet models' LL band), grey copied
                            to 3 channels, ImageNet normalisation.
  img299                    bilinear resize to 299 for Inception-v3.
  haar1                     one-level 2-D Haar of the 448 image: LL, LH, HL, HH at 224 x 224 (4 channels).
  haar2                     two-level Haar packet: all 16 bands at 112 x 112 (an orthogonal 4 x 4 space-to-depth).
  Wavelet bands are standardised per band (BatchNorm without affine parameters, D-036 recipe). The pretrained first
  convolution is widened to the new channel count: the LL channel gets the sum of the RGB filters, every detail channel
  starts at zero, so at step 0 a wavelet model computes the same function as its resize control; the details are used
  only if training finds them useful.
  twobranch                 branch 1: MobileNetV3-Small on img224; branch 2: a second MobileNetV3-Small on the three
                            haar1 detail bands (standardised; pretrained RGB filters reused as is); pooled features
                            concatenated (576 + 576) -> dropout 0.2 -> linear. Late fusion; haar1 is the early-fusion
                            alternative.

Backbones: torchvision ImageNet weights in models/torch (ResNet-18/50, DenseNet-121, EfficientNet-B0,
Inception-v3, MobileNetV3-Small; ConvNeXt-Tiny added 2026-11-26); the classifier is replaced by a 3-way linear layer. All layers are fine-tuned.
Training (fixed before any run): AdamW lr 3e-4 (1e-3 for the new head), weight decay 1e-4, batch 32, 20 epochs, 1 epoch
linear warm-up then cosine decay, mixed precision, class-weighted cross-entropy (weights = inverse class frequency in
train, normalised to mean 1), seeds 0/1/2. Model selection: the epoch with the best validation macro one-vs-rest AUC
(ties: later epoch); the test set is scored every epoch but never used for selection. Headline = 3-seed ensemble (mean
softmax) with 95% patient-group bootstrap CI (2,000 resamples), as in D-039.

    python scripts/pcxr_finetune.py train --exps resnet50-img224,densenet121-img224 [--seeds 0,1,2]
    python scripts/pcxr_finetune.py report      # aggregates every finished run, CPU latency, writes reports/
Runs go to runs/pcxr/finetune/<exp>/s<seed>.json (+ .pt, fp16 weights of the selected epoch); a finished run is never
rerun or overwritten.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch"))
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pcxr_reproduce import group_ci  # noqa: E402

RUNS = ROOT / "runs" / "pcxr" / "finetune"
CACHE = ROOT / "runs" / "pcxr" / "cache_squash448.npy"
CLASSES = ("normal", "bacterial", "viral")
EPOCHS, BATCH, LR, LR_HEAD, WD = 20, 32, 3e-4, 1e-3, 1e-4
IMNET_M, IMNET_S = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

EXPS = {  # name: (backbone, front-end)
    "resnet50-img224": ("resnet50", "img224"),
    "densenet121-img224": ("densenet121", "img224"),
    "efficientnet_b0-img224": ("efficientnet_b0", "img224"),
    "inception_v3-img299": ("inception_v3", "img299"),
    "resnet18-img224": ("resnet18", "img224"),
    "mobilenet_v3_small-img224": ("mobilenet_v3_small", "img224"),
    "mobilenet_v3_small-haar1": ("mobilenet_v3_small", "haar1"),
    "resnet18-haar1": ("resnet18", "haar1"),
    "mobilenet_v3_small-img112": ("mobilenet_v3_small", "img112"),
    "mobilenet_v3_small-haar2": ("mobilenet_v3_small", "haar2"),
    "resnet18-img112": ("resnet18", "img112"),
    "resnet18-haar2": ("resnet18", "haar2"),
    "mobilenet_v3_small-img448": ("mobilenet_v3_small", "img448"),
    "mobilenet_v3_small-twobranch": ("mobilenet_v3_small", "twobranch"),
    # added 2026-11-26 (owner's go-ahead; weights downloaded then), same recipe as above
    "convnext_tiny-img224": ("convnext_tiny", "img224"),
    "convnext_tiny-haar1": ("convnext_tiny", "haar1"),
    "convnext_tiny-img112": ("convnext_tiny", "img112"),
    "convnext_tiny-haar2": ("convnext_tiny", "haar2"),
    # vision transformers, added 2026-11-26 (D-044; timm ImageNet weights, ViT recipe: see VIT_LR below)
    "swin_tiny-img224": ("swin_tiny", "img224"),
    "deit_small-img224": ("deit_small", "img224"),
    "dinov2_small-img224": ("dinov2_small", "img224"),
    "deit_tiny-img224": ("deit_tiny", "img224"),
    "tinyvit_5m-img224": ("tinyvit_5m", "img224"),
    "mobilevit_xs-img224": ("mobilevit_xs", "img224"),
    # added 2026-12-22 (D-073, owner's go-ahead "I also want to do distillation on ResNet34"; weights downloaded then)
    "resnet34-img224": ("resnet34", "img224"),
}
TIMM = {"swin_tiny": ("swin_tiny_patch4_window7_224.ms_in1k", {}),
        "deit_small": ("deit_small_patch16_224.fb_in1k", {}),
        "dinov2_small": ("vit_small_patch14_dinov2.lvd142m", {"img_size": 224}),
        "deit_tiny": ("deit_tiny_patch16_224.fb_in1k", {}),
        "tinyvit_5m": ("tiny_vit_5m_224.dist_in22k_ft_in1k", {}),
        "mobilevit_xs": ("mobilevit_xs.cvnets_in1k", {})}
# Transformer fine-tuning recipe (fixed before any ViT run, D-044): AdamW lr 1e-4 for pretrained layers, 1e-3 for the
# head, weight decay 0.05; everything else as the CNN recipe.
VIT_LR, VIT_WD = 1e-4, 0.05


def is_vit(exp):
    return EXPS[exp][0] in TIMM


# ----------------------------------------------------------------------------------------------------------- data
def load_split():
    with open(ROOT / "splits" / "pcxr_clean_split_v2.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    return rows, y, np.array([r["split"] for r in rows]), np.array([r["group"] for r in rows])


def _decode(p):
    from PIL import Image
    im = Image.open(ROOT / p).convert("L").resize((448, 448), Image.BILINEAR, reducing_gap=None)
    return np.asarray(im, dtype=np.uint8)


def get_cache(rows):
    idx = CACHE.with_suffix(".paths.txt")
    paths = [r["path"] for r in rows]
    if CACHE.exists():
        assert idx.read_text().split("\n") == paths, "cache order does not match the split file"
        return np.load(CACHE)
    t = time.time()
    with Pool(4) as pool:
        X = np.stack(pool.map(_decode, paths, chunksize=32))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(CACHE, X)
    idx.write_text("\n".join(paths))
    print(f"cache {X.shape} built in {time.time() - t:.0f} s", flush=True)
    return X


def augment(x, g):
    """x: (B,1,448,448) float in [0,1]. Random affine + brightness/contrast, on the GPU."""
    B = x.shape[0]
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(B, device=x.device, generator=g)
    a, s = r(-10, 10) * math.pi / 180, r(0.9, 1.1)
    tx, ty = r(-0.05, 0.05) * 2, r(-0.05, 0.05) * 2
    th = torch.stack([torch.stack([torch.cos(a) / s, -torch.sin(a) / s, tx], 1),
                      torch.stack([torch.sin(a) / s, torch.cos(a) / s, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False, padding_mode="zeros")
    m = x.mean((2, 3), keepdim=True)
    x = (x - m) * r(0.9, 1.1)[:, None, None, None] + m + r(-0.1, 0.1)[:, None, None, None]
    return x.clamp(0, 1)


# ------------------------------------------------------------------------------------------------------ front-ends
def haar(x):
    a, b, c, d = x[..., 0::2, 0::2], x[..., 0::2, 1::2], x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return torch.cat([(a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2], 1)


class ImageFE(nn.Module):
    def __init__(s, kind):
        super().__init__()
        s.kind = kind
        s.register_buffer("m", torch.tensor(IMNET_M).view(1, 3, 1, 1))
        s.register_buffer("s", torch.tensor(IMNET_S).view(1, 3, 1, 1))

    def forward(s, x):
        if s.kind == "img299":
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False, antialias=True)
        else:
            k = {"img448": 1, "img224": 2, "img112": 4}[s.kind]
            x = F.avg_pool2d(x, k) if k > 1 else x
        return (x.expand(-1, 3, -1, -1) - s.m) / s.s


class HaarFE(nn.Module):
    def __init__(s, levels, keep=None):
        super().__init__()
        s.levels, s.keep = levels, keep
        n = 4 ** levels if keep is None else len(keep)
        s.bn = nn.BatchNorm2d(n, affine=False)

    def forward(s, x):
        for _ in range(s.levels):
            x = haar(x)  # packet: every band split again
        if s.keep is not None:
            x = x[:, s.keep]
        return s.bn(x)


def tv_model(name):
    if name in TIMM:
        try:  # verify HTTPS against the Windows certificate store (the antivirus re-signs HTTPS traffic, which Python's
            import truststore  # own bundle rejects); verification stays on
            truststore.inject_into_ssl()
        except ImportError:
            pass
        import timm
        tname, kw = TIMM[name]
        return timm.create_model(tname, pretrained=True, num_classes=3, **kw)
    import torchvision.models as M
    w = {"resnet18": M.ResNet18_Weights.IMAGENET1K_V1, "resnet34": M.ResNet34_Weights.IMAGENET1K_V1, "resnet50": M.ResNet50_Weights.IMAGENET1K_V1,
         "densenet121": M.DenseNet121_Weights.IMAGENET1K_V1, "efficientnet_b0": M.EfficientNet_B0_Weights.IMAGENET1K_V1,
         "inception_v3": M.Inception_V3_Weights.IMAGENET1K_V1,
         "mobilenet_v3_small": M.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
         "convnext_tiny": M.ConvNeXt_Tiny_Weights.IMAGENET1K_V1}[name]
    m = getattr(M, name)(weights=w)
    if name == "inception_v3":
        m.aux_logits, m.AuxLogits = False, None
        m.transform_input = True  # maps ImageNet-normalised input to the [-1, 1] scaling the ported weights expect
    return m


def first_conv(m, name):
    if name.startswith("resnet"):
        return m, "conv1"
    if name == "densenet121":
        return m.features, "conv0"
    return m.features[0], "0"  # efficientnet / mobilenet / convnext: stem Sequential, conv at index 0


def widen(m, name, cin):
    parent, attr = first_conv(m, name)
    old = getattr(parent, attr)
    new = nn.Conv2d(cin, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, 0] = old.weight.sum(1)  # channel 0 = LL; details start at zero
        if old.bias is not None:
            new.bias.copy_(old.bias)
    setattr(parent, attr, new)


def set_head(m, name, k=3):
    if name in TIMM:  # timm builds the 3-way head itself
        return [m.get_classifier()]
    if name.startswith("resnet") or name == "inception_v3":
        m.fc = nn.Linear(m.fc.in_features, k)
        return [m.fc]
    if name == "densenet121":
        m.classifier = nn.Linear(m.classifier.in_features, k)
        return [m.classifier]
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, k)
    return [m.classifier[-1]]


class TwoBranch(nn.Module):
    def __init__(s):
        super().__init__()
        s.fe_img, s.fe_det = ImageFE("img224"), HaarFE(1, keep=[1, 2, 3])
        s.a, s.b = tv_model("mobilenet_v3_small"), tv_model("mobilenet_v3_small")
        s.a.classifier = s.b.classifier = None  # only the pooled features are used
        s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(576 * 2, 3))

    def forward(s, x):
        f = lambda m, z: F.adaptive_avg_pool2d(m.features(z), 1).flatten(1)
        return s.head(torch.cat([f(s.a, s.fe_img(x)), f(s.b, s.fe_det(x))], 1))


class Net(nn.Module):
    def __init__(s, backbone, fe):
        super().__init__()
        s.fe = HaarFE(1 if fe == "haar1" else 2) if fe.startswith("haar") else ImageFE(fe)
        s.m = tv_model(backbone)
        if backbone in TIMM:  # use the normalisation the pretrained weights expect (MobileViT: none)
            cfg = s.m.pretrained_cfg
            s.fe.m.copy_(torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
            s.fe.s.copy_(torch.tensor(cfg["std"]).view(1, 3, 1, 1))
        if fe.startswith("haar"):
            widen(s.m, backbone, 4 if fe == "haar1" else 16)
        s.head_params = [p for h in set_head(s.m, backbone) for p in h.parameters()]

    def forward(s, x):
        return s.m(s.fe(x))


def build(exp):
    bb, fe = EXPS[exp]
    if fe == "twobranch":
        net = TwoBranch()
        return net, list(net.head.parameters())
    net = Net(bb, fe)
    return net, net.head_params


def cost(exp):
    """Parameters and multiply-accumulates (FLOPs / 2) for one 448 x 448 grey input, front-end included."""
    from torch.utils.flop_counter import FlopCounterMode
    net, _ = build(exp)
    net.eval()
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        net(torch.rand(1, 1, 448, 448))
    return sum(p.numel() for p in net.parameters()), fc.get_total_flops() / 2


# ------------------------------------------------------------------------------------------------------- metrics
def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def metrics3(P, y):
    """Three-class metrics plus the paper's two binary tasks read off the same softmax."""
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    pred = P.argmax(1)
    pn_score, pn_true, pn_pred = P[:, 1] + P[:, 2], y != 0, pred != 0
    pos = y != 0
    bv_score = P[pos, 1] / np.clip(P[pos, 1] + P[pos, 2], 1e-12, None)
    bv_true, bv_pred = y[pos] == 1, P[pos, 1] >= P[pos, 2]
    return {"accuracy": float((pred == y).mean()), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_auc": float(np.nanmean([auc(y == c, P[:, c]) for c in range(3)])),
            "recall_per_class": [float((pred[y == c] == c).mean()) for c in range(3)],
            "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
            "A_auc": auc(pn_true, pn_score), "A_accuracy": float((pn_pred == pn_true).mean()),
            "A_sensitivity": float(pn_pred[pn_true].mean()), "A_specificity": float((~pn_pred[~pn_true]).mean()),
            "B_auc": auc(bv_true, bv_score), "B_accuracy": float((bv_pred == bv_true).mean()),
            "B_sensitivity": float(bv_pred[bv_true].mean()), "B_specificity": float((~bv_pred[~bv_true]).mean())}


def ci3(P, y, g):
    """Patient-group bootstrap CI for the headline metrics (reuses the D-039 resampler for the 3-class keys)."""
    out = group_ci(P, y, g, "C")
    rng = np.random.default_rng(0)
    ug, inv = np.unique(g, return_inverse=True)
    members = [np.nonzero(inv == i)[0] for i in range(len(ug))]
    va, vb = [], []
    for _ in range(2000):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])
        Pi, yi = P[idx], y[idx]
        va.append(auc(yi != 0, Pi[:, 1] + Pi[:, 2]))
        pos = yi != 0
        vb.append(auc(yi[pos] == 1, Pi[pos, 1] / np.clip(Pi[pos, 1] + Pi[pos, 2], 1e-12, None)))
    out["A_auc"] = [float(np.nanpercentile(va, 2.5)), float(np.nanpercentile(va, 97.5))]
    out["B_auc"] = [float(np.nanpercentile(vb, 2.5)), float(np.nanpercentile(vb, 97.5))]
    return out


# ------------------------------------------------------------------------------------------------------ training
@torch.no_grad()
def predict(net, X, ix):
    net.eval()
    out = []
    for i in range(0, len(ix), 64):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(net(X[ix[i:i + 64]].float().div_(255)).float().softmax(1))
    return torch.cat(out).cpu().numpy()


def train_one(exp, seed, X, y, split):
    out_json = RUNS / exp / f"s{seed}.json"
    if out_json.exists():
        print(f"skip {exp} s{seed} (done)", flush=True)
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    net, head = build(exp)
    net.cuda()
    hid = {id(p) for p in head}
    lr, wd = (VIT_LR, VIT_WD) if is_vit(exp) else (LR, WD)
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in hid], "lr": lr},
                             {"params": head, "lr": LR_HEAD}], weight_decay=wd)
    tr, va, te = (np.nonzero(split == s)[0] for s in ("train", "val", "test"))
    cnt = np.bincount(y[tr], minlength=3)
    cw = torch.tensor(cnt.sum() / (3 * cnt), dtype=torch.float32, device="cuda")
    cw = cw / cw.mean()
    yt = torch.tensor(y, device="cuda")
    steps_per_epoch = len(tr) // BATCH
    total, warm = EPOCHS * steps_per_epoch, steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler("cuda")
    hist, best, t0 = [], (-1.0, -1), time.time()
    rng = np.random.default_rng(seed)
    for ep in range(EPOCHS):
        net.train()
        perm = rng.permutation(tr)
        tl = 0.0
        for b in range(steps_per_epoch):
            ix = torch.tensor(perm[b * BATCH:(b + 1) * BATCH], device="cuda")
            xb = augment(X[ix].float().div_(255), g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(net(xb).float(), yt[ix], weight=cw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        Pv, Pt = predict(net, X, va), predict(net, X, te)
        mv, mt = metrics3(Pv, y[va]), metrics3(Pt, y[te])
        hist.append({"epoch": ep + 1, "train_loss": tl / steps_per_epoch, "val": mv, "test": mt,
                     "time_s": time.time() - t0})
        if mv["macro_auc"] >= best[0]:
            best = (mv["macro_auc"], ep + 1)
            sel = {"Pv": Pv, "Pt": Pt}
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()},
                       RUNS / exp / f"s{seed}.pt")
        print(f"{exp} s{seed} ep{ep + 1} loss {tl / steps_per_epoch:.3f} val bacc {mv['balanced_accuracy']:.3f} "
              f"mAUC {mv['macro_auc']:.3f} | test bacc {mt['balanced_accuracy']:.3f} ({time.time() - t0:.0f} s)",
              flush=True)
    res = {"exp": exp, "seed": seed, "selected_epoch": best[1], "history": hist, "train_time_s": time.time() - t0,
           "val_probs": sel["Pv"].tolist(), "test_probs": sel["Pt"].tolist(), "val_idx": va.tolist(),
           "test_idx": te.tolist(), "gpu": torch.cuda.get_device_name()}
    out_json.write_text(json.dumps(res))
    del net, opt
    torch.cuda.empty_cache()


def cmd_train(a):
    rows, y, split, _ = load_split()
    X = torch.from_numpy(get_cache(rows)).unsqueeze(1).cuda()
    torch.backends.cudnn.benchmark = True
    for exp in a.exps.split(","):
        (RUNS / exp).mkdir(parents=True, exist_ok=True)
        for seed in map(int, a.seeds.split(",")):
            train_one(exp, seed, X, y, split)


# -------------------------------------------------------------------------------------------------------- report
def cpu_latency(exp, threads=4, n=30):
    torch.set_num_threads(threads)
    net, _ = build(exp)
    net.eval()
    x = torch.rand(1, 1, 448, 448)
    with torch.no_grad():
        for _ in range(5):
            net(x)
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            net(x)
            ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000)


def reference_frozen(y, split, groups):
    """D-039 reference re-scored with the same derived metrics: frozen Inception-v3 + linear 3-class head, step chosen
    by validation accuracy (the D-039 rule), 3-seed ensemble. Features come from the D-039 cache."""
    from pcxr_reproduce import FEAT, SEEDS, STEPS, load_manifest, train_head
    man = load_manifest()
    Fq = np.load(FEAT["squash"]).astype(np.float32)
    pos = {r["path"]: i for i, r in enumerate(man)}
    rows, _, _, _ = load_split()
    fi = np.array([pos[r["source_path"]] for r in rows])
    tr, va, te = (np.nonzero(split == s)[0] for s in ("train", "val", "test"))
    Ps = []
    for seed in SEEDS:
        H = train_head(Fq[fi[tr]], y[tr], {"val": Fq[fi[va]], "test": Fq[fi[te]]}, 3, seed)
        st = int(np.argmax((H["val"].argmax(2) == y[va][None]).mean(1)))
        Ps.append(H["test"][st])
    del STEPS
    return np.mean(Ps, 0)


def cmd_report(a):
    rows, y, split, groups = load_split()
    te = np.nonzero(split == "test")[0]
    R = {}
    for exp in EXPS:
        js = sorted((RUNS / exp).glob("s*.json")) if (RUNS / exp).exists() else []
        if not js:
            continue
        runs = [json.loads(p.read_text()) for p in js]
        P = np.mean([np.array(r["test_probs"]) for r in runs], 0)
        assert all(r["test_idx"] == te.tolist() for r in runs)
        seeds = [metrics3(np.array(r["test_probs"]), y[te]) for r in runs]
        keys = [k for k in seeds[0] if not isinstance(seeds[0][k], list)]
        params, macs = cost(exp)
        R[exp] = {"n_seeds": len(runs), "selected_epochs": [r["selected_epoch"] for r in runs],
                  "train_time_s": [r["train_time_s"] for r in runs], "ensemble": metrics3(P, y[te]),
                  "ensemble_ci": ci3(P, y[te], groups[te]),
                  "seed_mean": {k: float(np.mean([s[k] for s in seeds])) for k in keys},
                  "seed_sd": {k: float(np.std([s[k] for s in seeds])) for k in keys},
                  "val_seed_mean_macro_auc": float(np.mean([r["history"][r["selected_epoch"] - 1]["val"]["macro_auc"]
                                                            for r in runs])),
                  "params": params, "macs": macs, "cpu_ms": cpu_latency(exp)}
        print(exp, json.dumps(R[exp]["ensemble"], default=float)[:200], flush=True)
    Pref = reference_frozen(y, split, groups)
    params_ref, macs_ref = None, None
    try:
        import torchvision.models as M
        from torch.utils.flop_counter import FlopCounterMode
        m = M.inception_v3(weights=None, aux_logits=False, init_weights=False)
        m.fc = nn.Linear(2048, 3)
        m.eval()
        fc = FlopCounterMode(display=False)
        with fc, torch.no_grad():
            m(torch.rand(1, 3, 299, 299))
        params_ref, macs_ref = sum(p.numel() for p in m.parameters()), fc.get_total_flops() / 2
    except Exception as e:  # cost of the reference is informative only
        print("reference cost failed:", e)
    R["reference-frozen-inception_v3"] = {"ensemble": metrics3(Pref, y[te]), "ensemble_ci": ci3(Pref, y[te], groups[te]),
                                          "params": params_ref, "macs": macs_ref, "n_seeds": 3}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"pcxr_finetune_{stamp}.json").write_text(json.dumps(R, indent=1, default=float))
    f = lambda x: "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"
    L = [f"# Pediatric CXR: transfer learning and wavelet-input models (D-040)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_finetune.py report`. Clean split v2 "
         "(test n = 618). Method: the script's docstring. Values in %; headline = 3-seed ensemble, 95% patient-group "
         "bootstrap CI in brackets. A = pneumonia vs normal, B = bacterial vs viral (true pneumonia only), both read off "
         "the 3-class softmax. MACs for one image (front-end included); CPU latency = median of 30 single-image "
         "forward passes, 4 threads.", "",
         "| Model | Params (M) | MACs (G) | CPU ms | 3-class bal. acc | Macro AUC | A AUC | A sens / spec | B AUC | B acc | "
         "Recall N / B / V | Seed mean bal. acc +/- SD |", "| " + " | ".join(["---"] * 12) + " |"]
    for exp, v in R.items():
        e, c = v["ensemble"], v["ensemble_ci"]
        sm = f"{f(v['seed_mean']['balanced_accuracy'])} +/- {f(v['seed_sd']['balanced_accuracy'])}" if "seed_mean" in v else ""
        L.append(f"| {exp} | {v['params'] / 1e6:.2f} | {v['macs'] / 1e9:.2f} | {v.get('cpu_ms', float('nan')):.0f} | "
                 f"{f(e['balanced_accuracy'])} ({f(c['balanced_accuracy'][0])}-{f(c['balanced_accuracy'][1])}) | "
                 f"{f(e['macro_auc'])} ({f(c['macro_auc'][0])}-{f(c['macro_auc'][1])}) | "
                 f"{f(e['A_auc'])} ({f(c['A_auc'][0])}-{f(c['A_auc'][1])}) | {f(e['A_sensitivity'])} / {f(e['A_specificity'])} | "
                 f"{f(e['B_auc'])} ({f(c['B_auc'][0])}-{f(c['B_auc'][1])}) | {f(e['B_accuracy'])} | "
                 f"{' / '.join(f(x) for x in e['recall_per_class'])} | {sm} |"
                 if v["params"] else f"| {exp} | | | | {f(e['balanced_accuracy'])} | {f(e['macro_auc'])} | {f(e['A_auc'])} | "
                 f"{f(e['A_sensitivity'])} / {f(e['A_specificity'])} | {f(e['B_auc'])} | {f(e['B_accuracy'])} | | |")
    L += ["", "Selected epochs and training time per seed:", ""]
    for exp, v in R.items():
        if "selected_epochs" in v:
            L.append(f"- {exp}: epochs {v['selected_epochs']}, {np.mean(v['train_time_s']) / 60:.1f} min per seed, "
                     f"val macro AUC (seed mean) {f(v['val_seed_mean_macro_auc'])}")
    out = ROOT / "reports" / f"pcxr_finetune_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--exps", default=",".join(EXPS))
    t.add_argument("--seeds", default="0,1,2")
    sp.add_parser("report")
    a = ap.parse_args()
    {"train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Pediatric lung-field segmenter trained on the V7 Kermany lung outlines, compared with the TorchXRayVision PSPNet (D-121).

Why: the PSPNet (trained on adult JSRT-style outlines) misses consolidated lung on Kermany (D-116: recall 0.944 on
pneumonia vs 0.978 on normal; lower recall predicts pneumonia with AUC 0.76), so any lung crop or box built from it
leaks the label. V7's outlines are human-reviewed lung fields on the same Kermany children, including the
retrocardiac region and consolidated lung.

Rules (fixed before the run):
  Data     V7-matched Kermany images (scripts/cxr_v7_lung_check.match), split from runs/cxr3/split_v1.csv (the
           patient-grouped Kermany clean split): train for fitting, val for choosing the epoch, test reported once.
  Target   two channels: patient's right lung (V7 polygon(s) with centroid on the image left half) and left lung;
           V7 "Ignore" polygons get zero loss weight. Input = the 448 cache, area-resized to 256.
  Model    U-Net, torchvision resnet34 encoder (ImageNet weights from models/torch), 2 sigmoid outputs, 24.4 M params.
  Train    AdamW lr 3e-4 wd 1e-4, cosine, 40 epochs, batch 16, AMP; loss BCE + soft Dice. Augmentation (GPU): rotation
           +-10 deg, scale 0.85-1.15, shift +-8%, gamma 0.6-1.6, contrast 0.8-1.2, Gaussian noise sd 0-0.03, blur
           p=0.3. No flips (they swap anatomy). Seeds 0, 1, 2; the seed-0 model is the one applied to other sites.
  Test     on the 224 grid of D-116: union of both channels > 0.5 vs V7 rasterised at 224, Ignore excluded. Dice,
           recall, precision; normal / bacterial / viral; paired difference vs PSPNet lungs and vs PSPNet lungs+heart
           (V7's lung includes most of the heart) with 2,000-resample bootstrap CIs; AUC of "low recall -> pneumonia"
           (0.5 = the outline does not depend on the label).
  Apply    seed-0 model and PSPNet on every image of VinDr-PCXR (train + test) and NIH; groups: Kermany test,
           VinDr <1 / 1-2 / 3-5 / 6+ y, NIH 0-5 / 6-11 / 12-17 / adult. Checks per image (same rule for both models):
           C1 both lungs present (each >= 2% of the image); C2 each lung in one piece (largest component >= 90%);
           C3 right lung centroid left of left lung centroid; C4 total lung area 10-55% of the image; C5 shift
           consistency (16 px shift, Dice of shifted-back prediction >= 0.9); C6 gamma consistency (gamma 0.7 and
           1.4, Dice >= 0.9). C5/C6 on up to 1,000 images per group. Wilson 95% CIs.

Usage: python scripts/cxr_lungseg.py train --seed 0 | test | apply
Writes runs/lungseg/seed<k>/{model.pt,log.csv}, runs/lungseg/test_per_image.csv, runs/lungseg/apply_*.npz,
reports/cxr_lungseg_<stamp>.md/.json (test + apply).
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch"))
sys.path.insert(0, str(ROOT / "scripts"))
import cxr_threesite as c3  # noqa: E402
import cxr_v7_lung_check as V7  # noqa: E402

OUT = ROOT / "runs" / "lungseg"
R, RT = 256, 224
EPOCHS, BS, LR = 40, 16, 3e-4
NB = 2000


# ------------------------------------------------------------------------------------------------------------ model
class Dec(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                               nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

    def forward(self, x, s):
        x = F.interpolate(x, size=s.shape[-2:] if s is not None else [2 * v for v in x.shape[-2:]], mode="nearest")
        return self.c(torch.cat([x, s], 1) if s is not None else x)


class UNet(nn.Module):
    def __init__(self, pretrained=True, nout=2):
        super().__init__()
        import torchvision
        e = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        self.l0 = nn.Sequential(e.conv1, e.bn1, e.relu)          # /2, 64
        self.l1 = nn.Sequential(e.maxpool, e.layer1)            # /4, 64
        self.l2, self.l3, self.l4 = e.layer2, e.layer3, e.layer4  # /8 128, /16 256, /32 512
        self.d4, self.d3, self.d2 = Dec(512, 256, 256), Dec(256, 128, 128), Dec(128, 64, 64)
        self.d1, self.d0 = Dec(64, 64, 32), Dec(32, 0, 16)
        self.head = nn.Conv2d(16, nout, 1)
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x (n,1,H,W) in [0,1]
        x = (x.expand(-1, 3, -1, -1) - self.m) / self.s
        f0 = self.l0(x); f1 = self.l1(f0); f2 = self.l2(f1); f3 = self.l3(f2); f4 = self.l4(f3)
        y = self.d4(f4, f3); y = self.d3(y, f2); y = self.d2(y, f1); y = self.d1(y, f0); y = self.d0(y, None)
        return self.head(y)


# ------------------------------------------------------------------------------------------------------------ data
def raster_sides(m, size):
    w, h = m["w"], m["h"]
    def ras(ps):
        im = Image.new("L", (size, size), 0); d = ImageDraw.Draw(im)
        for p in ps:
            if len(p) >= 3:
                d.polygon([(x * size / w, y * size / h) for x, y in p], fill=1)
        return np.array(im, bool)
    cx = [np.mean([q[0] for q in p]) for p in m["lungs"]]
    right = [p for p, c in zip(m["lungs"], cx) if c < w / 2]
    left = [p for p, c in zip(m["lungs"], cx) if c >= w / 2]
    return ras(right), ras(left), ras(m["ignore"]) if m["ignore"] else np.zeros((size, size), bool)


def build_kermany():
    """Images (n,1,256,256) uint8 on GPU, targets (n,3,256,256) uint8 [right, left, ignore], meta rows."""
    cache = OUT / "kermany_v7_256.npz"
    M = V7.match()
    split = {r["key"]: r["split"] for r in csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")) if r["site"] == "kermany"}
    meta = [dict(i=m["i"], key=m["key"], label=m["label"], split=split[m["key"]]) for m in M]
    if cache.exists():
        z = np.load(cache)
        return torch.from_numpy(z["X"]).cuda(), torch.from_numpy(z["Y"]).cuda(), meta, M
    XG, XN, *_ = c3.load()
    fetch = c3.Fetch(XG, XN)
    del XG, XN
    X = np.zeros((len(M), 1, R, R), np.uint8); Y = np.zeros((len(M), 3, R, R), np.uint8)
    for j in range(0, len(M), 64):
        ix = np.array([m["i"] for m in M[j:j + 64]])
        X[j:j + len(ix)] = (F.interpolate(fetch(ix), size=(R, R), mode="area") * 255).round().byte().cpu().numpy()
    for k, m in enumerate(M):
        Y[k] = np.stack(raster_sides(m, R))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, Y=Y)
    del fetch
    torch.cuda.empty_cache()
    return torch.from_numpy(X).cuda(), torch.from_numpy(Y).cuda(), meta, M


def augment(x, y, g):
    n = x.shape[0]; dev = x.device
    ang = (torch.rand(n, device=dev, generator=g) * 2 - 1) * math.radians(10)
    sc = 0.85 + torch.rand(n, device=dev, generator=g) * 0.30
    tx = (torch.rand(n, device=dev, generator=g) * 2 - 1) * 0.16
    ty = (torch.rand(n, device=dev, generator=g) * 2 - 1) * 0.16
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    th = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    gam = torch.exp((torch.rand(n, 1, 1, 1, device=dev, generator=g) * 2 - 1) * math.log(1.6))
    x = x.clamp(1e-4, 1) ** gam
    con = 0.8 + torch.rand(n, 1, 1, 1, device=dev, generator=g) * 0.4
    mu = x.mean((2, 3), keepdim=True)
    x = (x - mu) * con + mu
    blur = torch.rand(n, device=dev, generator=g) < 0.3
    if blur.any():
        k = torch.tensor([1., 4., 6., 4., 1.], device=dev); k = (k[:, None] * k[None]) / 256
        x[blur] = F.conv2d(F.pad(x[blur], (2, 2, 2, 2), mode="replicate"), k.view(1, 1, 5, 5))
    x = x + torch.randn(x.shape, device=dev, generator=g) * torch.rand(n, 1, 1, 1, device=dev, generator=g) * 0.03
    return x.clamp(0, 1), y


def loss_fn(logit, y):
    t, w = y[:, :2], 1 - y[:, 2:3]
    bce = (F.binary_cross_entropy_with_logits(logit, t, reduction="none") * w).sum() / (w.sum() * 2 + 1)
    p = torch.sigmoid(logit) * w
    tt = t * w
    dice = 1 - (2 * (p * tt).sum((2, 3)) + 1) / (p.sum((2, 3)) + tt.sum((2, 3)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def predict(net, x, size=R):
    """x (n,1,H,W) in [0,1] -> probs (n,2,size,size)."""
    net.eval()
    xi = F.interpolate(x, size=(R, R), mode="area") if x.shape[-1] != R else x
    with torch.autocast("cuda", dtype=torch.float16):
        p = torch.sigmoid(net(xi).float())
    return F.interpolate(p, size=(size, size), mode="bilinear", align_corners=False) if size != R else p


def dice_np(a, b, ign=None):
    if ign is not None:
        a, b = a & ~ign, b & ~ign
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else np.nan


# ------------------------------------------------------------------------------------------------------------ train
def cmd_train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    X, Y, meta, _ = build_kermany()
    tr = np.array([k for k, m in enumerate(meta) if m["split"] == "train"])
    va = np.array([k for k, m in enumerate(meta) if m["split"] == "val"])
    d = OUT / f"seed{a.seed}"; d.mkdir(parents=True, exist_ok=True)
    net = UNet().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * (len(tr) // BS)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    g = torch.Generator(device="cuda"); g.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    best, log = -1, open(d / "log.csv", "w")
    log.write("epoch,loss,val_dice,seconds\n")
    t0 = time.time()
    for ep in range(EPOCHS):
        net.train(); perm = rng.permutation(tr); tot = 0
        for b in range(len(tr) // BS):
            ix = torch.from_numpy(perm[b * BS:(b + 1) * BS]).cuda()
            x, y = augment(X[ix].float() / 255, Y[ix].float(), g)
            with torch.autocast("cuda", dtype=torch.float16):
                lo = net(x.contiguous(memory_format=torch.channels_last))
            l = loss_fn(lo.float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); sch.step()
            tot += l.item()
        ds = []
        for b in range(0, len(va), 64):
            ix = torch.from_numpy(va[b:b + 64]).cuda()
            p = (predict(net, X[ix].float() / 255) > 0.5).any(1).cpu().numpy()
            t = Y[ix, :2].any(1).cpu().numpy().astype(bool); ig = Y[ix, 2].cpu().numpy().astype(bool)
            ds += [dice_np(p[k], t[k], ig[k]) for k in range(len(ix))]
        vd = float(np.nanmean(ds))
        log.write(f"{ep},{tot / (len(tr) // BS):.4f},{vd:.4f},{time.time() - t0:.0f}\n"); log.flush()
        print(f"seed {a.seed} ep {ep} loss {tot / (len(tr) // BS):.4f} val dice {vd:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if vd > best:
            best = vd
            torch.save({"state": net.state_dict(), "epoch": ep, "val_dice": vd}, d / "model.pt")
    print(f"TRAIN DONE seed {a.seed} best val dice {best:.4f}", flush=True)


def load_model(seed):
    net = UNet(pretrained=False).cuda()
    ck = torch.load(OUT / f"seed{seed}" / "model.pt", map_location="cuda")
    net.load_state_dict(ck["state"]); net.eval()
    return net, ck


# ------------------------------------------------------------------------------------------------------------ stats
def med_ci(x, rng):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    b = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(NB)]
    return [float(np.median(x)), *map(float, np.percentile(b, (2.5, 97.5)))]


def paired_ci(a, b, rng):
    """Median of per-image differences a - b, bootstrap over images."""
    d = np.asarray(a, float) - np.asarray(b, float); d = d[~np.isnan(d)]
    bs = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(NB)]
    mb = [np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(NB)]
    return dict(median=[float(np.median(d)), *map(float, np.percentile(bs, (2.5, 97.5)))],
                mean=[float(np.mean(d)), *map(float, np.percentile(mb, (2.5, 97.5)))], n=int(len(d)))


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 3
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


# ------------------------------------------------------------------------------------------------------------ test
def cmd_test(a):
    import cxr_seg_audit as S
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    _, _, meta, M = build_kermany()
    te = [k for k, m in enumerate(meta) if m["split"] == "test"]
    XG, XN, *_ = c3.load()
    fetch = c3.Fetch(XG, XN); del XG, XN
    psp = S.load_net()
    nets = {s: load_model(s)[0] for s in (0, 1, 2) if (OUT / f"seed{s}" / "model.pt").exists()}
    rows = []
    for j in range(0, len(te), S.BS):
        ks = te[j:j + S.BS]
        x = fetch(np.array([meta[k]["i"] for k in ks]))
        pp = S.predict(psp, x).cpu().numpy() > 0.5
        ours = {s: (predict(n, x, RT) > 0.5).cpu().numpy() for s, n in nets.items()}
        for q, k in enumerate(ks):
            Rr, Ll, ig = raster_sides(M[k], RT)
            V = Rr | Ll
            P = pp[q, 4] | pp[q, 5]; PH = P | pp[q, 8]
            row = dict(key=meta[k]["key"], label=meta[k]["label"],
                       psp_dice=dice_np(P, V, ig), psph_dice=dice_np(PH, V, ig),
                       psp_recall=(P & V & ~ig).sum() / max((V & ~ig).sum(), 1))
            for s, o in ours.items():
                U = o[q, 0] | o[q, 1]
                row[f"s{s}_dice"] = dice_np(U, V, ig)
                row[f"s{s}_recall"] = (U & V & ~ig).sum() / max((V & ~ig).sum(), 1)
                row[f"s{s}_precision"] = (U & V & ~ig).sum() / max((U & ~ig).sum(), 1)
                row[f"s{s}_right_dice"] = dice_np(o[q, 0], Rr, ig)
                row[f"s{s}_left_dice"] = dice_np(o[q, 1], Ll, ig)
            rows.append(row)
    with open(OUT / "test_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    col = lambda c, sel=None: np.array([r[c] for r in rows if sel is None or sel(r)], float)
    groups = {"all": None, "normal": lambda r: r["label"] == "normal", "bacterial": lambda r: r["label"] == "bacterial",
              "viral": lambda r: r["label"] == "viral", "pneumonia": lambda r: r["label"] != "normal"}
    J = {"n_test": len(rows), "seeds": sorted(nets), "val_dice": {s: load_model(s)[1]["val_dice"] for s in nets},
         "epoch": {s: load_model(s)[1]["epoch"] for s in nets}, "groups": {}, "paired": {}, "auc_low_recall": {},
         "seed_spread": {}}
    y = np.array([r["label"] != "normal" for r in rows])
    J["auc_low_recall"]["psp"] = float(roc_auc_score(y, -col("psp_recall")))
    for s in nets:
        J["auc_low_recall"][f"s{s}"] = float(roc_auc_score(y, -col(f"s{s}_recall")))
    for g, sel in groups.items():
        e = {"n": int(len(col("psp_dice", sel)))}
        for c in ["psp_dice", "psph_dice", "psp_recall"] + [f"s{s}_{m}" for s in nets for m in
                                                            ("dice", "recall", "precision", "right_dice", "left_dice")]:
            e[c] = med_ci(col(c, sel), rng)
        e["share_dice_lt_0.85"] = {c: float((col(c, sel) < 0.85).mean()) for c in ["psp_dice", "psph_dice"] + [f"s{s}_dice" for s in nets]}
        J["groups"][g] = e
        J["paired"][g] = {f"s{s}_minus_psp": paired_ci(col(f"s{s}_dice", sel), col("psp_dice", sel), rng) for s in nets}
        J["paired"][g].update({f"s{s}_minus_psph": paired_ci(col(f"s{s}_dice", sel), col("psph_dice", sel), rng) for s in nets})
        J["seed_spread"][g] = [float(np.nanmean(col(f"s{s}_dice", sel))) for s in nets]
    for s in nets:
        J["paired"][f"s{s}_recall_pneu_minus_norm"] = {
            "ours": [float(np.median(col(f"s{s}_recall", groups["pneumonia"])) - np.median(col(f"s{s}_recall", groups["normal"])))],
            "psp": [float(np.median(col("psp_recall", groups["pneumonia"])) - np.median(col("psp_recall", groups["normal"])))]}
    (OUT / "test.json").write_text(json.dumps(J, indent=1))
    print(json.dumps({g: {k: v for k, v in e.items() if k in ("n", "psp_dice", "psph_dice", "s0_dice", "s1_dice", "s2_dice")}
                      for g, e in J["groups"].items()}, indent=1))
    print("AUC low recall -> pneumonia", J["auc_low_recall"])
    print("TEST DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ apply
def checks(pr, rl):
    """pr: (n,2,H,W) bool with [right, left]. Returns dict of per-image bool arrays C1-C4 and areas."""
    from scipy import ndimage as ndi
    n = pr.shape[0]; HW = pr.shape[-1] * pr.shape[-2]
    a = pr.reshape(n, 2, -1).mean(2)
    c1 = (a >= 0.02).all(1)
    c2 = np.zeros(n, bool); c3_ = np.zeros(n, bool)
    xs = np.arange(pr.shape[-1])
    for i in range(n):
        ok = True
        for s in range(2):
            m = pr[i, s]
            if not m.any():
                ok = False; continue
            l, k = ndi.label(m)
            if k > 1 and ndi.sum(m, l, range(1, k + 1)).max() < 0.9 * m.sum():
                ok = False
        c2[i] = ok
        if pr[i, 0].any() and pr[i, 1].any():
            c3_[i] = (pr[i, 0].sum(0) * xs).sum() / pr[i, 0].sum() < (pr[i, 1].sum(0) * xs).sum() / pr[i, 1].sum()
    tot = a.sum(1)
    return dict(C1=c1, C2=c2, C3=c3_, C4=(tot >= 0.10) & (tot <= 0.55), area=tot, area_r=a[:, 0], area_l=a[:, 1])


def cmd_apply(a):
    import cxr_seg_audit as S
    rng = np.random.default_rng(0)
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    _, _, meta, _ = build_kermany()
    kte = {m["i"] for m in meta if m["split"] == "test"}
    grp = np.full(len(rows), "", object)
    AGE = S.meta()["age"]  # VinDr ages from DICOM metadata, NIH from the data entry file (as in the D-113 audit)
    for i, r in enumerate(rows):
        age = AGE[i]
        if r["site"] == "kermany":
            grp[i] = "Kermany test" if i in kte else ""
        elif r["site"] in ("vindr_train", "vindr_test"):
            grp[i] = "" if np.isnan(age) else ("VinDr <1" if age < 1 else "VinDr 1-2" if age < 3 else "VinDr 3-5" if age < 6 else "VinDr 6+")
        elif r["site"] == "nih":
            grp[i] = "NIH 0-5" if age < 6 else "NIH 6-11" if age < 12 else "NIH 12-17" if age < 18 else "NIH adult"
    G = [g for g in ["Kermany test", "VinDr <1", "VinDr 1-2", "VinDr 3-5", "VinDr 6+", "NIH 0-5", "NIH 6-11", "NIH 12-17", "NIH adult"]]
    XG, XN, *_ = c3.load()
    fetch = c3.Fetch(XG, XN); del XG, XN
    psp = S.load_net(); net, _ = load_model(0)
    idx = np.nonzero(grp != "")[0]
    sub = set()
    for g in G:
        ii = np.nonzero(grp == g)[0]
        sub |= set(rng.choice(ii, min(1000, len(ii)), replace=False).tolist())
    res = {m: {k: np.zeros(len(rows)) * np.nan for k in ("C1", "C2", "C3", "C4", "C5", "C6", "area", "area_r", "area_l")}
           for m in ("ours", "psp")}
    t0 = time.time()

    def both(x):
        po = (predict(net, x, RT) > 0.5).cpu().numpy()
        pp = S.predict(psp, x).cpu().numpy() > 0.5
        return {"ours": po, "psp": np.stack([pp[:, 5], pp[:, 4]], 1)}  # PSPNet ch5 = right lung, ch4 = left lung

    def dice2(a_, b_):
        A, B = a_.any(1), b_.any(1)
        s = A.sum((1, 2)) + B.sum((1, 2))
        return np.where(s > 0, 2 * (A & B).sum((1, 2)) / np.maximum(s, 1), 1.0)

    for j in range(0, len(idx), S.BS):
        ix = idx[j:j + S.BS]
        x = fetch(ix)
        P = both(x)
        for m in P:
            c = checks(P[m], None)
            for k, v in c.items():
                res[m][k][ix] = v
        s = np.array([i in sub for i in ix])
        if s.any():
            xs = x[torch.from_numpy(np.nonzero(s)[0]).cuda()]
            sh = 32  # 16 px at 224 = 32 px at 448
            xsh = torch.roll(xs, shifts=(sh, sh), dims=(2, 3)); xsh[:, :, :sh] = 0; xsh[:, :, :, :sh] = 0
            Ps = both(xsh)
            g7, g14 = both(xs.clamp(1e-4, 1) ** 0.7), both(xs.clamp(1e-4, 1) ** 1.4)
            for m in P:
                base = P[m][s]
                back = np.roll(Ps[m], shift=(-16, -16), axis=(2, 3)); bb = base.copy(); bb[:, :, -16:] = 0; bb[:, :, :, -16:] = 0
                back[:, :, -16:] = 0; back[:, :, :, -16:] = 0
                res[m]["C5"][ix[s]] = dice2(back, bb) >= 0.9
                res[m]["C6"][ix[s]] = (dice2(g7[m], base) >= 0.9) & (dice2(g14[m], base) >= 0.9)
        if j % (S.BS * 500) == 0:
            print(f"apply {j}/{len(idx)} ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(OUT / "apply_checks.npz", grp=grp.astype(str), **{f"{m}_{k}": v for m in res for k, v in res[m].items()})
    J = {"groups": {}}
    for g in G:
        ii = grp == g
        e = {"n": int(ii.sum())}
        for m in res:
            for c in ("C1", "C2", "C3", "C4", "C5", "C6"):
                v = res[m][c][ii]; v = v[~np.isnan(v)]
                e[f"{m}_{c}"] = wilson(int(v.sum()), len(v)) + [len(v)]
            al = np.stack([res[m][c][ii] for c in ("C1", "C2", "C3", "C4")])
            e[f"{m}_C1-4"] = wilson(int((al == 1).all(0).sum()), int(ii.sum())) + [int(ii.sum())]
            e[f"{m}_area_median"] = float(np.nanmedian(res[m]["area"][ii]))
            e[f"{m}_rl_ratio_median"] = float(np.nanmedian(res[m]["area_r"][ii] / np.maximum(res[m]["area_l"][ii], 1e-6)))
        J["groups"][g] = e
    (OUT / "apply.json").write_text(json.dumps(J, indent=1))
    for g, e in J["groups"].items():
        print(g, e["n"], " ".join(f"{c}: ours {e['ours_' + c][0]:.3f} psp {e['psp_' + c][0]:.3f}" for c in ("C1", "C2", "C3", "C4", "C5", "C6", "C1-4")))
    print("APPLY DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "test", "apply"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"train": cmd_train, "test": cmd_test, "apply": cmd_apply}[a.cmd](a)

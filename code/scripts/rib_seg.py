"""Rib and lung segmenter trained on CT-derived radiographs (DRRs, D-120) plus real Kermany lung outlines (V7) (D-122).

Why: no rib labels exist for real radiographs. The DRRs from Lung-PET-CT-Dx CT carry exact rib, spine and lung masks
(scripts/ct_drr.py, runs/ribct/v4). Training on DRRs alone risks a domain gap, so every batch also holds real Kermany
images with their V7 lung outlines on separate output channels (the encoder sees real radiographs; the rib head is
supervised only on DRRs).

Rules (fixed before the run):
  Data     DRRs from runs/ribct/v4/index.csv, split by patient as stored (80/10/10 hash). Rib channels (posterior,
           anterior) supervised only where qc_ribs = 1 AND slice thickness <= 3 mm (5 mm CT fuses neighbouring ribs);
           DRR lung channels only where qc_lungs = 1; spine always. Real: Kermany V7 train split (runs/lungseg cache),
           channels 5-6 (V7 right / left lung field) only.
  Input    every image squashed to 256 x 256 (as the real caches are squashed to a square).
  Model    U-Net, resnet34 encoder (scripts/cxr_lungseg.UNet), 7 outputs: 0 right lung (DRR, air), 1 left lung,
           2 posterior ribs, 3 anterior ribs, 4 spine, 5 V7 right lung field, 6 V7 left lung field.
  Train    6,000 steps, batch 12 DRR + 4 real, AdamW 3e-4 one-cycle, AMP, BCE + soft Dice per supervised channel.
           Augmentation: rotation +-10 deg, scale 0.6-1.15 (zoom out to mimic the wider field of real films), shift
           +-10%, gamma 0.5-2.0, contrast 0.7-1.3, blur p=0.5 (sigma up to 2 px), noise sd 0-0.04, a smooth random
           low-frequency intensity field (soft tissue / exposure variation, DRR only). Seed 0.
           Model choice: best posterior-rib Dice on DRR val.
  Test     DRR test split (patients never seen): Dice per channel (supervised images only); rib count per side in the
           paravertebral band (spine +- 0.06-0.22 of the box width; box and spine from the CT reference): predicted
           count = connected pieces of the posterior-rib prediction inside the band (>= 6 px), reference = the CT rib
           centres in the band; position recall/precision with tolerance 0.4 x median reference spacing.
  Real     the 88-image outlining sample (datasets/Outline-sample-v1) and up to 500 random images per group (Kermany
           test, VinDr <1 / 1-2 / 3-5 / 6+, NIH 0-5 / 6-11 / 12-17 / adult): predicted posterior-rib count per side in
           the band (box from the model's own V7 lung-field channels + 5% margin, spine from its spine channel),
           spacing regularity (CV of gaps), left-right count difference. No ground truth on real images until the
           owner's rib points exist; these are plausibility numbers only. Contact sheets for the owner.

Result v1 (2026-12-26): DRR test fine (posterior-rib Dice 0.82), but on real films the rib channel fired on 1.4% of
the image and the DRR lung channel on 79%: the network told the two domains apart and answered differently.
v2 (rules fixed before its run; outputs runs/ribseg/v2_run2 (first attempt runs/ribseg/v2 cut off at step ~1,250, kept), v1 kept in runs/ribseg):
  - every input (train and inference) is histogram-equalised per image, after augmentation, so global intensity
    cannot identify the domain;
  - 5 outputs: shared right / left lung (DRR air lungs on DRRs where qc_lungs; V7 lung field on real images),
    posterior ribs, anterior ribs, spine; for the shared functions the output is mapped to the v1 7-channel layout
    (channels 5-6 = the shared lungs);
  - domain-adversarial training: a gradient-reversal domain classifier on the pooled bottleneck features (weight
    0.1, reversal strength ramped 0 -> 1 over training);
  - logged only (not used for model choice): rib and lung area predicted on 64 real Kermany val images.
  Model choice, test and real-image rules otherwise as v1.

Result v2 (2026-12-26): DRR test as v1 (posterior-rib Dice 0.81, chest box IoU 0.937), but on real films the rib
channel marks one large blob, almost all in the image-right half (96% of rib pixels in one piece): not ribs.
v3 (rules fixed before its run; outputs runs/ribseg/v3): v2 plus Fourier domain adaptation (Yang & Soatto, CVPR
2020) on every DRR in training with p = 0.8: the centred low-frequency amplitude spectrum (square of half-width
beta x 256, beta uniform 0.005-0.05) is replaced by that of a random real Kermany train image, phase kept, before
augmentation and equalisation. Everything else as v2. Stop rule: if v3 also fails the real-film plausibility check
(median posterior ribs per side < 6 in the paravertebral band on the outlining sample, or > 80% of rib pixels in one
piece), rib detection on real films is reported as not achieved with CT-derived labels alone.
Result v3 (2026-12-26): DRR test posterior-rib Dice mean 0.811 (count within +-1: right 59%, left 76%), lungs 0.96 /
0.95. Outlining sample: median posterior ribs right 0 (IQR 0-1), left 8 (5-13); left and right within 1 on 2% of
images. Same pattern at every site (right 0-1, left 5-15). Stop rule met: rib detection on real films is not
achieved with CT-derived labels alone.

Usage: python scripts/rib_seg.py [--v 2|3] train | test | real
Writes runs/ribseg/{model.pt,log.csv,test.json,real.json,sheets/}, reports/rib_seg_<stamp>.md/.json.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cxr_lungseg as LS  # noqa: E402

DRRDIR = ROOT / "runs" / "ribct" / "v4"
OUT = ROOT / "runs" / "ribseg"
VER = int(sys.argv[sys.argv.index("--v") + 1]) if "--v" in sys.argv else 1
# v2 first attempt (runs/ribseg/v2) was cut off at step ~1,250 on 2026-12-26 when its parent shell ended (no error);
# kept as is. The complete v2 run is runs/ribseg/v2_run2.
RUNO = {1: OUT, 2: OUT / "v2_run2", 3: OUT / "v3"}[VER]
R = 256
CH = ["right_lung", "left_lung", "ribs_post", "ribs_ant", "spine"]
STEPS, NB_D, NB_R, LR = 6000, 12, 4, 3e-4


# ------------------------------------------------------------------------------------------------------------ data
def load_drr():
    cache = OUT / "drr_256.npz"
    rows = list(csv.DictReader(open(DRRDIR / "index.csv", newline="")))
    meta = []
    for r in rows:
        j = json.loads((DRRDIR / "drr" / (r["png"][:-4] + ".json")).read_text())
        thin = float(j["thick"]) <= 3
        meta.append(dict(name=r["png"][:-4], patient=r["patient"], split=r["split"], h=int(r["h"]), w=int(r["w"]),
                         rib_ok=int(r["qc_ribs"]) == 1 and thin, lung_ok=int(r["qc_lungs"]) == 1, thin=thin,
                         box=j["box"], spine_x=j["spine_x"], centres=j["rib_centres"], chest_box=j["chest_box"]))
    if cache.exists():
        z = np.load(cache)
        if len(z["X"]) == len(meta):
            return z["X"], z["Y"], meta
    X = np.zeros((len(meta), 1, R, R), np.uint8); Y = np.zeros((len(meta), 5, R, R), np.uint8)
    for k, m in enumerate(meta):
        im = Image.open(DRRDIR / "drr" / (m["name"] + ".png")).convert("L")
        X[k, 0] = np.array(im.resize((R, R), Image.BILINEAR))
        z = np.load(DRRDIR / "drr" / (m["name"] + ".npz"))
        for c, name in enumerate(CH):
            Y[k, c] = np.array(Image.fromarray(z[name].astype(np.uint8) * 255).resize((R, R), Image.BILINEAR)) > 127
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, Y=Y)
    return X, Y, meta


def fda(src, ref, g):
    """Fourier domain adaptation: give src (n,1,H,W) the low-frequency amplitude of ref (n,1,H,W)."""
    n = src.shape[0]; dev = src.device
    Fs = torch.fft.fftshift(torch.fft.fft2(src.float()), dim=(-2, -1)); Fr = torch.fft.fftshift(torch.fft.fft2(ref.float()), dim=(-2, -1))
    amp, pha, ampr = Fs.abs(), Fs.angle(), Fr.abs()
    H, W = src.shape[-2:]; cy, cx = H // 2, W // 2
    for i in range(n):
        if float(torch.rand(1, device=dev, generator=g)) > 0.8:
            continue
        b = int(max(1, round(float(0.005 + torch.rand(1, device=dev, generator=g) * 0.045) * H)))
        amp[i, :, cy - b:cy + b + 1, cx - b:cx + b + 1] = ampr[i, :, cy - b:cy + b + 1, cx - b:cx + b + 1]
    out = torch.fft.ifft2(torch.fft.ifftshift(amp * torch.exp(1j * pha), dim=(-2, -1))).real
    lo = out.amin((2, 3), keepdim=True); hi = out.amax((2, 3), keepdim=True)
    return ((out - lo) / (hi - lo).clamp(min=1e-6)).clamp(0, 1)


def lowfreq_field(n, dev, g):
    f = torch.randn(n, 1, 4, 4, device=dev, generator=g)
    f = F.interpolate(f, size=(R, R), mode="bicubic", align_corners=False)
    return f * (torch.rand(n, 1, 1, 1, device=dev, generator=g) * 0.15)


def augment(x, y, g, drr):
    n = x.shape[0]; dev = x.device
    u = lambda *s: torch.rand(*s, device=dev, generator=g)
    ang = (u(n) * 2 - 1) * math.radians(10)
    sc = 0.6 + u(n) * 0.55
    tx, ty = (u(n) * 2 - 1) * 0.2, (u(n) * 2 - 1) * 0.2
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    th = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    if drr:
        x = x + lowfreq_field(n, dev, g)
    x = x.clamp(1e-4, 1) ** torch.exp((u(n, 1, 1, 1) * 2 - 1) * math.log(2.0))
    mu = x.mean((2, 3), keepdim=True)
    x = (x - mu) * (0.7 + u(n, 1, 1, 1) * 0.6) + mu
    b = u(n) < 0.5
    if b.any():
        sig = float(0.5 + u(1) * 1.5)
        r = int(math.ceil(3 * sig)); t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
        k = torch.exp(-t ** 2 / (2 * sig ** 2)); k = k / k.sum()
        xb = F.conv2d(F.pad(x[b], (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
        x[b] = F.conv2d(F.pad(xb, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    x = x + torch.randn(x.shape, device=dev, generator=g) * u(n, 1, 1, 1) * 0.04
    return x.clamp(0, 1), y


def loss_fn(logit, t, w):
    """logit/t (n,C,H,W); w (n,C) channel weights (0 = unsupervised)."""
    bce = F.binary_cross_entropy_with_logits(logit, t, reduction="none").mean((2, 3))
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * t).sum((2, 3)) + 1) / (p.sum((2, 3)) + t.sum((2, 3)) + 1)
    return ((bce + dice) * w).sum() / w.sum().clamp(min=1)


def weights(meta, ix):
    w = np.zeros((len(ix), 7), np.float32)
    for q, k in enumerate(ix):
        m = meta[k]
        w[q, 0:2] = m["lung_ok"]; w[q, 2:4] = m["rib_ok"]; w[q, 4] = 1
    return w


# ------------------------------------------------------------------------------------------------------------ train
def cmd_train(a):
    torch.manual_seed(0); rng = np.random.default_rng(0)
    X, Y, meta = load_drr()
    Xd, Yd = torch.from_numpy(X).cuda(), torch.from_numpy(Y).cuda()
    tr = np.array([k for k, m in enumerate(meta) if m["split"] == "train"])
    va = np.array([k for k, m in enumerate(meta) if m["split"] == "val" and m["rib_ok"]])
    z = np.load(LS.OUT / "kermany_v7_256.npz")
    ksplit = np.array([m["split"] for m in kmeta_rows()])
    Xk = torch.from_numpy(z["X"]).cuda(); Yk = torch.from_numpy(z["Y"]).cuda()
    ktr = np.nonzero(ksplit == "train")[0]
    print(f"DRR train {len(tr)} (rib-supervised {sum(meta[k]['rib_ok'] for k in tr)}), val rib {len(va)}, real {len(ktr)}", flush=True)
    net = LS.UNet(nout=7).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    g = torch.Generator(device="cuda"); g.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(RUNO / "log.csv", "w"); log.write("step,loss,val_ribpost_dice,val_spine_dice,seconds\n")
    best, t0, tot = -1, time.time(), 0
    for step in range(1, STEPS + 1):
        net.train()
        di = rng.choice(tr, NB_D); ri = rng.choice(ktr, NB_R)
        xd, yd = augment(Xd[torch.from_numpy(di).cuda()].float() / 255, Yd[torch.from_numpy(di).cuda()].float(), g, True)
        xr, yr = augment(Xk[torch.from_numpy(ri).cuda()].float() / 255, Yk[torch.from_numpy(ri).cuda()].float(), g, False)
        x = torch.cat([xd, xr])
        t = torch.zeros((len(x), 7, R, R), device="cuda")
        t[:NB_D, :5] = yd; t[NB_D:, 5:7] = yr[:, :2] * (1 - yr[:, 2:3])
        w = torch.zeros((len(x), 7), device="cuda")
        w[:NB_D] = torch.from_numpy(weights(meta, di)).cuda()
        w[NB_D:, 5:7] = 1
        ign = torch.zeros((len(x), 1, R, R), device="cuda"); ign[NB_D:] = yr[:, 2:3]
        with torch.autocast("cuda", dtype=torch.float16):
            lo = net(x.contiguous(memory_format=torch.channels_last))
        lo = lo.float()
        lo = torch.where(ign.bool().expand_as(lo), torch.full_like(lo, -20.0), lo)  # ignore regions: predict-nothing, target 0
        l = loss_fn(lo, t, w)
        opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); sch.step()
        tot += l.item()
        if step % 250 == 0:
            d = evaluate(net, Xd, Yd, va)
            log.write(f"{step},{tot / 250:.4f},{d['ribs_post']:.4f},{d['spine']:.4f},{time.time() - t0:.0f}\n"); log.flush()
            print(f"step {step} loss {tot / 250:.4f} val ribs_post {d['ribs_post']:.4f} spine {d['spine']:.4f} ({time.time() - t0:.0f} s)", flush=True)
            tot = 0
            if d["ribs_post"] > best:
                best = d["ribs_post"]
                torch.save({"state": net.state_dict(), "step": step, "val": d}, RUNO / "model.pt")
    print(f"TRAIN DONE best val ribs_post {best:.4f}", flush=True)


def cmd_train_v2(a):
    torch.manual_seed(0); rng = np.random.default_rng(0)
    X, Y, meta = load_drr()
    Xd, Yd = torch.from_numpy(X).cuda(), torch.from_numpy(Y).cuda()
    tr = np.array([k for k, m in enumerate(meta) if m["split"] == "train"])
    va = np.array([k for k, m in enumerate(meta) if m["split"] == "val" and m["rib_ok"]])
    z = np.load(LS.OUT / "kermany_v7_256.npz")
    ksplit = np.array([m["split"] for m in kmeta_rows()])
    Xk = torch.from_numpy(z["X"]).cuda(); Yk = torch.from_numpy(z["Y"]).cuda()
    ktr = np.nonzero(ksplit == "train")[0]; kva = np.nonzero(ksplit == "val")[0][:64]
    net = UNet2().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    g = torch.Generator(device="cuda"); g.manual_seed(0)
    RUNO.mkdir(parents=True, exist_ok=True)
    log = open(RUNO / "log.csv", "w")
    log.write("step,loss,dom_loss,dom_acc,val_ribpost_dice,val_spine_dice,val_lung_dice,real_post_area,real_lung_area,seconds\n")
    best, t0, tot, dl, da = -1, time.time(), 0, 0, 0
    for step in range(1, STEPS + 1):
        net.train()
        lam = 2 / (1 + math.exp(-10 * step / STEPS)) - 1
        di = rng.choice(tr, NB_D); ri = rng.choice(ktr, NB_R)
        xd0 = Xd[torch.from_numpy(di).cuda()].float() / 255
        if VER == 3:
            xd0 = fda(xd0, Xk[torch.from_numpy(rng.choice(ktr, NB_D)).cuda()].float() / 255, g)
        xd, yd = augment(xd0, Yd[torch.from_numpy(di).cuda()].float(), g, True)
        xr, yr = augment(Xk[torch.from_numpy(ri).cuda()].float() / 255, Yk[torch.from_numpy(ri).cuda()].float(), g, False)
        x = equalize(torch.cat([xd, xr]))
        t = torch.zeros((len(x), 5, R, R), device="cuda")
        t[:NB_D] = yd; t[NB_D:, 0:2] = yr[:, :2] * (1 - yr[:, 2:3])
        w = torch.zeros((len(x), 5), device="cuda")
        w[:NB_D] = torch.from_numpy(weights(meta, di)[:, :5]).cuda()
        w[NB_D:, 0:2] = 1
        ign = torch.zeros((len(x), 1, R, R), device="cuda"); ign[NB_D:] = yr[:, 2:3]
        with torch.autocast("cuda", dtype=torch.float16):
            lo, dlog = net(x.contiguous(memory_format=torch.channels_last), lam)
        lo = lo.float()
        lo = torch.where(ign.bool().expand_as(lo), torch.full_like(lo, -20.0), lo)
        dom_t = torch.cat([torch.ones(NB_D), torch.zeros(NB_R)]).cuda()[:, None]
        dw = torch.cat([torch.full((NB_D,), 0.5 / NB_D), torch.full((NB_R,), 0.5 / NB_R)]).cuda()[:, None]  # balance domains
        ldom = (F.binary_cross_entropy_with_logits(dlog.float(), dom_t, reduction="none") * dw).sum()
        l = loss_fn(lo, t, w) + 0.1 * ldom
        opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); sch.step()
        tot += l.item(); dl += ldom.item(); da += ((dlog.float() > 0).float() == dom_t).float().mean().item()
        if step % 250 == 0:
            d = evaluate(net, Xd, Yd, va)
            vl = evaluate(net, Xd, Yd, np.array([k for k, m in enumerate(meta) if m["split"] == "val" and m["lung_ok"]]))
            pr = predict(net, Xk[torch.from_numpy(kva).cuda()].float() / 255)
            rpa = float((pr[:, 2] > 0.5).float().mean()); rla = float((pr[:, 0:2] > 0.5).any(1).float().mean())
            lung = (vl["right_lung"] + vl["left_lung"]) / 2
            log.write(f"{step},{tot / 250:.4f},{dl / 250:.4f},{da / 250:.3f},{d['ribs_post']:.4f},{d['spine']:.4f},{lung:.4f},{rpa:.4f},{rla:.4f},{time.time() - t0:.0f}\n"); log.flush()
            print(f"step {step} loss {tot / 250:.4f} dom {dl / 250:.3f} acc {da / 250:.2f} val ribs_post {d['ribs_post']:.4f} lung {lung:.4f} | real post area {rpa:.3f} lung area {rla:.3f} ({time.time() - t0:.0f} s)", flush=True)
            tot = dl = da = 0
            if d["ribs_post"] > best:
                best = d["ribs_post"]
                torch.save({"state": net.state_dict(), "step": step, "val": d}, RUNO / "model.pt")
    print(f"TRAIN DONE best val ribs_post {best:.4f}", flush=True)


def kmeta_rows():
    import cxr_threesite as c3
    import cxr_v7_lung_check as V7
    split = {r["key"]: r["split"] for r in csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")) if r["site"] == "kermany"}
    return [dict(key=m["key"], split=split[m["key"]], i=m["i"], label=m["label"]) for m in V7.match()]


def equalize(x):
    """Per-image histogram equalisation of (n,1,H,W) in [0,1] (256 bins)."""
    q = (x.clamp(0, 1) * 255).round().long()
    out = torch.empty_like(x)
    for i in range(x.shape[0]):
        h = torch.bincount(q[i].flatten(), minlength=256).float()
        c = h.cumsum(0); c = (c - c[0]) / (c[-1] - c[0]).clamp(min=1)
        out[i] = c[q[i]]
    return out


class UNet2(LS.UNet):
    def __init__(self, pretrained=True):
        super().__init__(pretrained=pretrained, nout=5)
        self.dom = torch.nn.Sequential(torch.nn.Linear(512, 128), torch.nn.ReLU(True), torch.nn.Linear(128, 1))

    def forward(self, x, lam=None):
        x = (x.expand(-1, 3, -1, -1) - self.m) / self.s
        f0 = self.l0(x); f1 = self.l1(f0); f2 = self.l2(f1); f3 = self.l3(f2); f4 = self.l4(f3)
        y = self.d4(f4, f3); y = self.d3(y, f2); y = self.d2(y, f1); y = self.d1(y, f0); y = self.d0(y, None)
        out = self.head(y)
        if lam is None:
            return out
        return out, self.dom(GradRev.apply(f4.float().mean((2, 3)), lam))


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


@torch.no_grad()
def predict(net, x):
    net.eval()
    xi = F.interpolate(x, size=(R, R), mode="area") if x.shape[-1] != R or x.shape[-2] != R else x
    if VER >= 2:
        xi = equalize(xi)
    with torch.autocast("cuda", dtype=torch.float16):
        p = torch.sigmoid(net(xi).float())
    if VER >= 2:  # map to the v1 7-channel layout: 5-6 = shared lungs
        p = torch.cat([p, p[:, 0:2]], 1)
    return p


@torch.no_grad()
def evaluate(net, Xd, Yd, ix):
    ds = {c: [] for c in CH}
    for b in range(0, len(ix), 32):
        j = torch.from_numpy(ix[b:b + 32]).cuda()
        p = (predict(net, Xd[j].float() / 255) > 0.5)[:, :5].cpu().numpy(); t = Yd[j].cpu().numpy().astype(bool)
        for c, name in enumerate(CH):
            for q in range(len(j)):
                s = p[q, c].sum() + t[q, c].sum()
                ds[name].append(2 * (p[q, c] & t[q, c]).sum() / s if s else np.nan)
    return {k: float(np.nanmean(v)) for k, v in ds.items()}


def load_model():
    net = (UNet2(pretrained=False) if VER >= 2 else LS.UNet(pretrained=False, nout=7)).cuda()
    ck = torch.load(RUNO / "model.pt", map_location="cuda")
    net.load_state_dict(ck["state"]); net.eval()
    return net, ck


# ------------------------------------------------------------------------------------------------------------ counting
def band_count(post, spine_x, box, side, min_px=6):
    """post: (H,W) bool posterior-rib mask. Returns sorted y-centres of rib pieces inside the band for one side."""
    bw = box[2] - box[0]
    a, b = (spine_x - 0.22 * bw, spine_x - 0.06 * bw) if side == "right" else (spine_x + 0.06 * bw, spine_x + 0.22 * bw)
    a, b = int(round(max(0, a))), int(round(min(post.shape[1], b)))
    y0, y1 = int(max(0, box[1])), int(min(post.shape[0], box[3]))
    sub = np.zeros_like(post); sub[y0:y1, a:b] = post[y0:y1, a:b]
    l, n = ndi.label(sub)
    out = []
    for j in range(1, n + 1):
        yy = np.nonzero(l == j)[0]
        if len(yy) >= min_px:
            out.append(float(yy.mean()))
    return sorted(out)


def chest_box(p, rule="full"):
    """Track 4 automatic chest box from one prediction (7,H,W) probs; bottom = lowest lung row (as the CT reference).
    rule "full" (fixed before the test): lung field from DRR-air AND V7 channels, plus rib extent.
    rule "drr" (revised 2026-12-26 after the DRR test, post hoc: the V7 channels spill ~30 px laterally on DRRs, IoU
    0.74): lungs from the DRR-air channels only, plus rib extent."""
    lung = (p[0] > 0.5) | (p[1] > 0.5)
    if rule == "full":
        lung = lung | (p[5] > 0.5) | (p[6] > 0.5)
    allm = lung | (p[2] > 0.5) | (p[3] > 0.5)
    if lung.sum() < 50:
        return None
    ys, xs = np.nonzero(allm)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(np.nonzero(lung.any(1))[0].max() + 1)]


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def match_pos(pred, ref, tol):
    used, hit = set(), 0
    for r in ref:
        c = [(abs(p - r), k) for k, p in enumerate(pred) if k not in used and abs(p - r) <= tol]
        if c:
            used.add(min(c)[1]); hit += 1
    return hit


# ------------------------------------------------------------------------------------------------------------ test
def cmd_test(a):
    X, Y, meta = load_drr()
    net, ck = load_model()
    Xd, Yd = torch.from_numpy(X).cuda(), torch.from_numpy(Y).cuda()
    te = np.array([k for k, m in enumerate(meta) if m["split"] == "test"])
    rows = []
    for b in range(0, len(te), 32):
        j = te[b:b + 32]
        pp = predict(net, Xd[torch.from_numpy(j).cuda()].float() / 255).cpu().numpy()
        p = pp > 0.5
        for q, k in enumerate(j):
            m = meta[k]; t = Y[k].astype(bool)
            row = dict(name=m["name"], rib_ok=int(m["rib_ok"]), lung_ok=int(m["lung_ok"]), thin=int(m["thin"]))
            for c, name in enumerate(CH):
                s = p[q, c].sum() + t[c].sum()
                row[f"dice_{name}"] = 2 * (p[q, c] & t[c]).sum() / s if s else np.nan
            # V7-style lung field vs DRR air lungs (different definitions; reported, not a target)
            sx, sy = R / m["w"], R / m["h"]
            box = [m["box"][0] * sx, m["box"][1] * sy, m["box"][2] * sx, m["box"][3] * sy]
            spx = m["spine_x"] * sx
            cb = chest_box(pp[q]); ref_cb = [m["chest_box"][0] * sx, m["chest_box"][1] * sy, m["chest_box"][2] * sx, m["chest_box"][3] * sy]
            row["chestbox_iou"] = box_iou(cb, ref_cb) if cb else 0.0
            row["chestbox_err_frac"] = (max(abs(u - v) for u, v in zip(cb, ref_cb)) / R) if cb else 1.0
            cb2 = chest_box(pp[q], "drr")
            row["chestbox_drr_iou"] = box_iou(cb2, ref_cb) if cb2 else 0.0
            row["chestbox_drr_err_frac"] = (max(abs(u - v) for u, v in zip(cb2, ref_cb)) / R) if cb2 else 1.0
            for side in ("right", "left"):
                ref = sorted(v * sy for v in m["centres"][side])
                pr = band_count(p[q, 2], spx, box, side)
                gt = band_count(t[2], spx, box, side)
                sp = np.median(np.diff(ref)) if len(ref) >= 3 else np.nan
                tol = 0.4 * sp if not np.isnan(sp) else 6.0
                row[f"{side}_ref"] = len(ref); row[f"{side}_pred"] = len(pr); row[f"{side}_gtmask"] = len(gt)
                row[f"{side}_hit"] = match_pos(pr, ref, tol)
            rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(RUNO / "test_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    sel = [r for r in rows if r["rib_ok"]]
    J = {"model_step": ck["step"], "val": ck["val"], "n_test": len(rows), "n_test_rib_ok": len(sel),
         "n_test_patients": len({r["name"].rsplit("_", 1)[0] for r in rows}), "dice": {}, "count": {}}
    for name in CH:
        key = "rib_ok" if name.startswith("ribs") else ("lung_ok" if "lung" in name else None)
        v = np.array([r[f"dice_{name}"] for r in rows if key is None or r[key]], float)
        J["dice"][name] = dict(mean=float(np.nanmean(v)), median=float(np.nanmedian(v)), n=int(np.sum(~np.isnan(v))))
    cb = np.array([r["chestbox_iou"] for r in rows if r["lung_ok"]]); ce = np.array([r["chestbox_err_frac"] for r in rows if r["lung_ok"]])
    J["chest_box"] = dict(iou_median=float(np.median(cb)), iou_p10=float(np.percentile(cb, 10)), share_iou_ge_0_9=float(np.mean(cb >= 0.9)),
                          worst_edge_err_median=float(np.median(ce)), n=int(len(cb)))
    cb = np.array([r["chestbox_drr_iou"] for r in rows if r["lung_ok"]]); ce = np.array([r["chestbox_drr_err_frac"] for r in rows if r["lung_ok"]])
    J["chest_box_rule_drr_posthoc"] = dict(iou_median=float(np.median(cb)), iou_p10=float(np.percentile(cb, 10)),
                                           share_iou_ge_0_9=float(np.mean(cb >= 0.9)), worst_edge_err_median=float(np.median(ce)), n=int(len(cb)))
    for side in ("right", "left"):
        ref = np.array([r[f"{side}_ref"] for r in sel]); pr = np.array([r[f"{side}_pred"] for r in sel])
        hit = np.array([r[f"{side}_hit"] for r in sel])
        J["count"][side] = dict(ref_median=float(np.median(ref)), pred_median=float(np.median(pr)),
                                mae=float(np.mean(np.abs(pr - ref))), exact=float(np.mean(pr == ref)),
                                within1=float(np.mean(np.abs(pr - ref) <= 1)),
                                recall=float(hit.sum() / max(ref.sum(), 1)), precision=float(hit.sum() / max(pr.sum(), 1)))
    (RUNO / "test.json").write_text(json.dumps(J, indent=1))
    print(json.dumps(J, indent=1))
    print("TEST DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ real
def real_measures(p):
    """p: (7,H,W) probs for one real image. Lung field box from V7 channels, spine from channel 4."""
    lf = (p[5] > 0.5) | (p[6] > 0.5)
    if lf.sum() < 50:
        return None
    ys, xs = np.nonzero(lf)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    my, mx = 0.05 * (y1 - y0), 0.05 * (x1 - x0)
    box = [max(0, x0 - mx), max(0, y0 - my), min(R, x1 + mx), min(R, y1 + my)]
    sp = p[4] > 0.5
    spx = float(np.nonzero(sp)[1].mean()) if sp.sum() >= 20 else (box[0] + box[2]) / 2
    out = {"spine_found": int(sp.sum() >= 20)}
    for side in ("right", "left"):
        c = band_count(p[2] > 0.5, spx, box, side)
        out[f"{side}_n"] = len(c)
        g = np.diff(c)
        out[f"{side}_cv"] = float(np.std(g) / np.mean(g)) if len(g) >= 3 else np.nan
        out[f"{side}_gap"] = float(np.median(g) / (box[3] - box[1])) if len(g) >= 2 else np.nan
    out["post_area"] = float((p[2] > 0.5).mean()); out["ant_area"] = float((p[3] > 0.5).mean())
    cb = chest_box(p)
    if cb:
        out.update(cb_x0=cb[0] / R, cb_y0=cb[1] / R, cb_x1=cb[2] / R, cb_y1=cb[3] / R)
        lf_area = float(lf.mean())
        out["cb_area"] = (cb[2] - cb[0]) * (cb[3] - cb[1]) / R ** 2
        out["lungfield_share_of_box"] = lf_area / max(out["cb_area"], 1e-6)
        cb2 = chest_box(p, "drr")
        out["cb_full_vs_drr_iou"] = box_iou(cb, cb2) if cb2 else 0.0
        if cb2:
            out.update(cbd_x0=cb2[0] / R, cbd_y0=cb2[1] / R, cbd_x1=cb2[2] / R, cbd_y1=cb2[3] / R)
    return out


def overlay(x, p):
    g = (x * 255).astype(np.uint8)
    rgb = np.stack([g] * 3, -1).astype(np.float32)
    for c, col in ((2, (255, 60, 60)), (3, (255, 200, 0)), (4, (60, 160, 255))):
        m = p[c] > 0.5
        rgb[m] = rgb[m] * 0.55 + np.array(col) * 0.45
    for c in (5, 6):
        m = p[c] > 0.5
        e = m & ~ndi.binary_erosion(m)
        rgb[e] = (0, 255, 0)
    return Image.fromarray(rgb.clip(0, 255).astype(np.uint8))


def sheet(tiles, path, cols=8):
    W = Image.new("RGB", (cols * R, ((len(tiles) + cols - 1) // cols) * R))
    for j, t in enumerate(tiles):
        W.paste(t, ((j % cols) * R, (j // cols) * R))
    W.save(path)


def cmd_real(a):
    import cxr_seg_audit as S
    import cxr_threesite as c3
    rng = np.random.default_rng(0)
    net, ck = load_model()
    (RUNO / "sheets").mkdir(parents=True, exist_ok=True)
    J = {"model_step": ck["step"], "groups": {}}
    # 1. the outlining sample (native-resolution PNGs)
    samp = ROOT / "datasets" / "Outline-sample-v1"
    key = list(csv.DictReader(open(samp / "key.csv", newline="")))
    res, tiles = [], []
    for r in key:
        im = np.array(Image.open(samp / "images" / f"{r['code']}.png").convert("L").resize((R, R), Image.BILINEAR), np.float32) / 255
        p = predict(net, torch.from_numpy(im)[None, None].cuda())[0].cpu().numpy()
        mm = real_measures(p)
        res.append(dict(code=r["code"], stratum=r["stratum"], **(mm or {})))
        tiles.append(overlay(im, p))
    with open(RUNO / "real_sample_per_image.csv", "w", newline="") as f:
        fields = sorted({k for r in res for k in r}, key=lambda k: (k != "code", k))
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(res)
    for s in range(0, len(tiles), 48):
        sheet(tiles[s:s + 48], RUNO / "sheets" / f"outline_sample_{s // 48 + 1}.png")
    J["outline_sample"] = summarize(res)
    # 2. groups from the three-site caches
    meta = S.meta()
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    kte = {m["i"] for m in kmeta_rows() if m["split"] == "test"}
    age = meta["age"]
    grp = np.full(len(rows), "", object)
    for i, r in enumerate(rows):
        if r["site"] == "kermany":
            grp[i] = "Kermany test" if i in kte else ""
        elif r["site"] in ("vindr_train", "vindr_test") and not np.isnan(age[i]):
            grp[i] = "VinDr <1" if age[i] < 1 else "VinDr 1-2" if age[i] < 3 else "VinDr 3-5" if age[i] < 6 else "VinDr 6+"
        elif r["site"] == "nih":
            grp[i] = "NIH 0-5" if age[i] < 6 else "NIH 6-11" if age[i] < 12 else "NIH 12-17" if age[i] < 18 else "NIH adult"
    XG, XN, *_ = c3.load()
    fetch = c3.Fetch(XG, XN); del XG, XN
    for g in ["Kermany test", "VinDr <1", "VinDr 1-2", "VinDr 3-5", "VinDr 6+", "NIH 0-5", "NIH 6-11", "NIH 12-17", "NIH adult"]:
        ii = np.nonzero(grp == g)[0]
        ii = rng.choice(ii, min(500, len(ii)), replace=False)
        res, tiles = [], []
        for b in range(0, len(ii), 32):
            x = fetch(ii[b:b + 32])
            p = predict(net, x).cpu().numpy()
            xs = F.interpolate(x, size=(R, R), mode="area")[:, 0].cpu().numpy()
            for q in range(len(p)):
                mm = real_measures(p[q])
                res.append(mm or {})
                if len(tiles) < 24:
                    tiles.append(overlay(xs[q], p[q]))
        sheet(tiles, RUNO / "sheets" / f"group_{g.replace(' ', '_').replace('<', 'lt')}.png")
        J["groups"][g] = summarize(res) | {"n_group": int((grp == g).sum())}
        print(g, J["groups"][g], flush=True)
    (RUNO / "real.json").write_text(json.dumps(J, indent=1))
    print("REAL DONE", flush=True)


def summarize(res):
    ok = [r for r in res if "right_n" in r]
    f = lambda k: np.array([r[k] for r in ok], float)
    out = {"n": len(res), "n_lungfield_found": len(ok)}
    if not ok:
        return out
    for side in ("right", "left"):
        n = f(f"{side}_n")
        out[f"{side}_count_median"] = float(np.median(n)); out[f"{side}_count_iqr"] = [float(v) for v in np.percentile(n, (25, 75))]
        out[f"{side}_share_6_12"] = float(np.mean((n >= 6) & (n <= 12)))
        out[f"{side}_cv_median"] = float(np.nanmedian(f(f"{side}_cv")))
        out[f"{side}_gap_median"] = float(np.nanmedian(f(f"{side}_gap")))
    out["lr_within1"] = float(np.mean(np.abs(f("right_n") - f("left_n")) <= 1))
    if all("cb_area" in r for r in ok):
        out["chestbox_area_median"] = float(np.median(f("cb_area")))
        out["lungfield_share_of_box_median"] = float(np.median(f("lungfield_share_of_box")))
        out["chestbox_full_vs_drr_iou_median"] = float(np.median(f("cb_full_vs_drr_iou")))
        out["chestbox_touches_edge"] = float(np.mean([(r["cb_x0"] <= 0.005) or (r["cb_y0"] <= 0.005) or (r["cb_x1"] >= 0.995) or (r["cb_y1"] >= 0.995) for r in ok]))
    out["spine_found"] = float(np.mean(f("spine_found")))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "test", "real"])
    ap.add_argument("--v", type=int, default=1)
    a = ap.parse_args()
    {"train": cmd_train_v2 if VER >= 2 else cmd_train, "test": cmd_test, "real": cmd_real}[a.cmd](a)

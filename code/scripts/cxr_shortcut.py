"""Shortcut test (lung crop + intensity standardisation) and Grad-CAM attention on the pediatric CXR models (D-098).

Owner's request 2026-12-23 ("do 1, 2, 3, 4, and 7"): (1) crop to the lung field and standardise geometry and intensity,
retrain and re-test; (2) look at where the models look. Rules fixed here before any segmentation, training or scoring.

Segmentation  TorchXRayVision PSPNet (ChestX-Det, adult NIH images; weights in models/xrv). Input: the 448 px training
              caches (Kermany squash448, all 5,371; VinDr-PCXR test stretch448, all 1,397), scaled to [-1024, 1024].
              Lung mask = sigmoid > 0.5 for Left Lung OR Right Lung, resized to 448. QC: if the mask covers < 5% of the
              image or either lung is empty, the image keeps its full frame (counted and reported). Contact sheets of
              masks: Kermany (public) and VinDr-PCXR (owner only; never viewed by the assistant).
Variants      C (crop): bounding box of the lung mask + 5% of its size on each side (clipped), resized to 448 x 448, then
              global histogram equalisation of the crop. M (mask): C with pixels outside the lung mask (dilated by
              9 px, max-pooling) set to 0. Image size, aspect ratio, framing, borders, labels and global intensity are
              removed (C) and also everything outside the lungs (M). Original = the existing caches.
Models (1)    ResNet-18 and ConvNeXt-Tiny, image 224 front-end, Kermany clean split v2, 3-class, D-040 recipe
              (scripts/pcxr_finetune.py train_one, unchanged), seeds 0-2, on variants C and M (runs/shortcut/<v>/).
              Originals: the D-040 runs in runs/pcxr/finetune (same seeds).
Primary (1)   3-seed ensembles; pneumonia-vs-normal AUC (1 - P(normal)) and 3-class balanced accuracy.
  S1  Kermany test: variant minus original, paired bootstrap of patient groups (2,000): higher / lower / no clear
      difference by whether the 95% CI excludes 0.
  S2  VinDr-PCXR test (pneumonia + broncho-pneumonia vs no finding, 170 / 907; the D-053 external test, now
      internal): Kermany-trained variant minus original, image bootstrap stratified by label (2,000). Same verdicts.
Secondary     S3 shortcut probes: 5-fold logistic regression on the nine D-056 global image statistics, Kermany test
              (pneumonia vs normal) and VinDr-PCXR test, on original, C and M images (AUC with CIs). S4 lung-box
              geometry (box width, height, aspect, area as fractions of the frame) as a predictor of pneumonia
              (5-fold, Kermany test) - a cue that cropping removes from the image but that remains in the segmentation.
Grad-CAM (2)  Models: Kermany original and C (ResNet-18, ConvNeXt-Tiny) and the three-dataset 'all' plain and
              distilled ResNet-18 and ConvNeXt-Tiny (D-076, D-087), seeds 0-2 each. Target: pneumonia logit
              (logsumexp(bacterial, viral) - normal). Layer: last stage (ResNet layer4; ConvNeXt features[-1]). Map:
              ReLU(sum_c mean(grad_c) * A_c), upsampled to 448, normalised to sum 1. Images: Kermany test (618) and
              VinDr-PCXR test (1,077) in the model's own input (C models get C images and C masks). Per image: lung share
              = map mass inside the lung mask dilated by 9 px; border share = mass in the outer 10% frame; uniform
              expectation = mask area fraction. Reported: mean shares by model, test set and class, with image
              bootstrap CIs; lung-share ratio = lung share / uniform expectation. Descriptive, no verdicts.
              Sheet: 24 Kermany test images (12 pneumonia, 12 normal, seed 0), original and C ConvNeXt-Tiny seed 0.
Images, masks, maps and per-image values stay under runs/shortcut (git-ignored); the report holds aggregates only.

    python scripts/cxr_shortcut.py seg | sheet | crop | stats | train | score | gradcam | report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_external_vindr as v  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_vindr_shift as sh  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = f.ROOT
OUT = ROOT / "runs" / "shortcut"
XRV = ROOT / "models" / "xrv"
EXPS = ("resnet18-img224", "convnext_tiny-img224")
SEEDS = (0, 1, 2)
VARS = ("C", "M")
NB = 2000
DIL = 9


def kermany():
    rows, y, split, groups = f.load_split()
    return f.get_cache(rows), y, split, groups


def vindr():
    meta, _ = v.load_meta()
    M = v.masks(meta)
    return np.load(v.OUT / "cache_stretch448.npy"), M["pos"], M["pos"] | M["normal"]


# ------------------------------------------------------------------------------------------------------------ segmentation
def cmd_seg(a):
    import torchxrayvision as xrv
    net = xrv.baseline_models.chestx_det.PSPNet(cache_dir=str(XRV)).cuda().eval()
    li = [net.targets.index("Left Lung"), net.targets.index("Right Lung")]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, X in (("kermany", kermany()[0]), ("vindr_test", vindr()[0])):
        p = OUT / f"lung_{name}.npy"
        if p.exists():
            print("exists", p)
            continue
        t0, masks, qc = time.time(), [], []
        with torch.no_grad():
            for i in range(0, len(X), 16):
                x = torch.from_numpy(np.asarray(X[i:i + 16])).float().cuda().unsqueeze(1) / 255 * 2048 - 1024
                pr = torch.sigmoid(net(x)[:, li])
                pr = F.interpolate(pr, size=(448, 448), mode="bilinear", align_corners=False) > 0.5
                m = pr.any(1)
                ok = (m.flatten(1).float().mean(1) >= 0.05) & pr[:, 0].flatten(1).any(1) & pr[:, 1].flatten(1).any(1)
                masks.append(m.cpu().numpy())
                qc.append(ok.cpu().numpy())
        M, Q = np.concatenate(masks), np.concatenate(qc)
        np.save(p, np.packbits(M, axis=-1))
        np.save(OUT / f"lungqc_{name}.npy", Q)
        print(f"{name}: {len(M)} masks, QC pass {Q.sum()} ({time.time() - t0:.0f} s), mean area {M.mean():.3f}", flush=True)


def lung(name):
    return np.unpackbits(np.load(OUT / f"lung_{name}.npy"), axis=-1)[..., :448].astype(bool), np.load(OUT / f"lungqc_{name}.npy")


def boxes(M, Q):
    B = np.zeros((len(M), 4), int)  # y0, y1, x0, x1
    for i, (m, q) in enumerate(zip(M, Q)):
        if not q:
            B[i] = 0, 448, 0, 448
            continue
        r, c = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
        y0, y1, x0, x1 = r[0], r[-1] + 1, c[0], c[-1] + 1
        my, mx = round(0.05 * (y1 - y0)), round(0.05 * (x1 - x0))
        B[i] = max(0, y0 - my), min(448, y1 + my), max(0, x0 - mx), min(448, x1 + mx)
    return B


def cmd_sheet(a):
    from PIL import Image, ImageDraw
    for name, X in (("kermany", kermany()[0]), ("vindr_test", vindr()[0])):
        M, Q = lung(name)
        B = boxes(M, Q)
        ix = np.random.default_rng(0).choice(len(X), 48, replace=False)
        tiles = []
        for i in ix:
            im = Image.fromarray(np.asarray(X[i])).convert("RGB").resize((224, 224))
            edge = M[i] ^ (F.max_pool2d(torch.from_numpy(M[i]).float()[None, None], 5, 1, 2)[0, 0].numpy() > 0)
            ov = np.array(Image.fromarray(np.asarray(X[i])).convert("RGB"))
            ov[edge] = (255, 0, 0)
            im = Image.fromarray(ov).resize((224, 224))
            dr = ImageDraw.Draw(im)
            y0, y1, x0, x1 = B[i] / 2
            dr.rectangle([x0, y0, x1, y1], outline=(0, 255, 0) if Q[i] else (255, 255, 0))
            tiles.append(im)
        sheet = Image.new("RGB", (8 * 224, 6 * 224))
        for k, t in enumerate(tiles):
            sheet.paste(t, ((k % 8) * 224, (k // 8) * 224))
        (OUT / "sheets").mkdir(parents=True, exist_ok=True)
        sheet.save(OUT / "sheets" / f"lungs_{name}.png")
        print(OUT / "sheets" / f"lungs_{name}.png")


# ------------------------------------------------------------------------------------------------------------ crops
def make_variants(X, M, Q):
    B = boxes(M, Q)
    C = np.empty((len(X), 448, 448), np.uint8)
    MM = np.empty((len(X), 448, 448), np.uint8)
    MC = np.empty((len(X), 448, 448), bool)
    for i in range(len(X)):
        y0, y1, x0, x1 = B[i]
        x = torch.from_numpy(np.asarray(X[i][y0:y1, x0:x1])).float()[None, None]
        m = torch.from_numpy(M[i][y0:y1, x0:x1]).float()[None, None]
        x = F.interpolate(x, size=(448, 448), mode="bilinear", align_corners=False)[0, 0].round().clamp(0, 255).byte().numpy()
        m = F.interpolate(m, size=(448, 448), mode="nearest")[0, 0].numpy() > 0.5
        h = np.bincount(x.ravel(), minlength=256)
        cdf = np.cumsum(h) / x.size
        x = (cdf[x] * 255).round().astype(np.uint8)
        md = F.max_pool2d(torch.from_numpy(m).float()[None, None], 2 * DIL + 1, 1, DIL)[0, 0].numpy() > 0 if Q[i] else np.ones_like(m)
        C[i], MM[i], MC[i] = x, np.where(md, x, 0), m
    return C, MM, MC, B


def cmd_crop(a):
    for name, X in (("kermany", kermany()[0]), ("vindr_test", vindr()[0])):
        if (OUT / f"{name}_C448.npy").exists():
            print("exists", name)
            continue
        M, Q = lung(name)
        C, MM, MC, B = make_variants(X, M, Q)
        np.save(OUT / f"{name}_C448.npy", C)
        np.save(OUT / f"{name}_M448.npy", MM)
        np.save(OUT / f"lungC_{name}.npy", np.packbits(MC, axis=-1))
        np.save(OUT / f"box_{name}.npy", B)
        print(name, C.shape, flush=True)


def images(name, var):
    if var == "O":
        return kermany()[0] if name == "kermany" else vindr()[0]
    return np.load(OUT / f"{name}_{var}448.npy", mmap_mode="r")


def masks_for(name, var):
    if var == "O":
        return lung(name)[0]
    return np.unpackbits(np.load(OUT / f"lungC_{name}.npy"), axis=-1)[..., :448].astype(bool)


# ------------------------------------------------------------------------------------------------------------ training / scoring
def cmd_train(a):
    _, y, split, _ = kermany()
    torch.backends.cudnn.benchmark = True
    for var in VARS:
        X = torch.from_numpy(np.ascontiguousarray(images("kermany", var))).unsqueeze(1).cuda()
        f.RUNS = OUT / var
        for exp in EXPS:
            (f.RUNS / exp).mkdir(parents=True, exist_ok=True)
            for s in SEEDS:
                f.train_one(exp, s, X, y, split)
        del X
        torch.cuda.empty_cache()
    print("SHORTCUT TRAIN DONE", flush=True)


def run_dir(var):
    return f.RUNS if var == "O" else OUT / var


def load_net(d, exp, s):
    net, _ = f.build(exp)
    sd = torch.load(d / exp / f"s{s}.pt", map_location="cuda")
    net.load_state_dict({k: x.float() if x.is_floating_point() else x for k, x in sd.items()})
    return net.cuda().eval()


def cmd_score(a):
    (OUT / "scores").mkdir(parents=True, exist_ok=True)
    for var in ("O",) + VARS:
        X = torch.from_numpy(np.ascontiguousarray(images("vindr_test", var))).unsqueeze(1).cuda()
        for exp in EXPS:
            for s in SEEDS:
                p = OUT / "scores" / f"vindr_{var}_{exp}_s{s}.npy"
                if p.exists():
                    continue
                with torch.no_grad():
                    np.save(p, f.predict(load_net(run_dir(var), exp, s), X, np.arange(len(X))))
        del X
        torch.cuda.empty_cache()
    print("SCORE DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ Grad-CAM
def target_layer(net, exp):
    return net.m.layer4 if exp.startswith("resnet") else net.m.features[-1]


def gradcam(net, exp, X, bs=32):
    lay = target_layer(net, exp)
    store = {}
    h1 = lay.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).float().cuda().unsqueeze(1) / 255
        xb.requires_grad_(True)  # parameters are frozen; the input carries the graph to the activations
        lg = net(xb)
        sc = torch.logsumexp(lg[:, 1:3], 1) - lg[:, 0]
        A = store["a"]
        g, = torch.autograd.grad(sc.sum(), A)
        cam = F.relu((g.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(448, 448), mode="bilinear", align_corners=False)[:, 0]
        cam = cam / cam.flatten(1).sum(1).clamp_min(1e-12)[:, None, None]
        out.append(cam.detach().half().cpu())
    h1.remove()
    return torch.cat(out).float().numpy()


def gc_models():
    import cxr_threesite as c3
    import cxr3_distill as kd
    return {f"kermany-O/{e}": (f.RUNS, e, "O") for e in EXPS} | {f"kermany-C/{e}": (OUT / "C", e, "C") for e in EXPS} | \
        {f"threesite-plain/{e}": (c3.OUT / "all", e, "O") for e in EXPS} | {f"threesite-kd/{e}": (kd.OUT, e, "O") for e in EXPS}


def cmd_gradcam(a):
    _, y, split, _ = kermany()
    _, vpos, vmain = vindr()
    sets = {"kermany": (np.nonzero(split == "test")[0], y != 0), "vindr": (np.nonzero(vmain)[0], vpos)}
    frame = np.ones((448, 448), bool)
    frame[45:-45, 45:-45] = False
    R = {}
    for key, (d, exp, var) in gc_models().items():
        p = OUT / "gradcam" / f"{key.replace('/', '_')}.json"
        if p.exists():
            R[key] = json.loads(p.read_text())
            continue
        rec = {}
        for name, (ix, pos) in sets.items():
            nm = "kermany" if name == "kermany" else "vindr_test"
            X = images(nm, var)[ix]
            Mk = masks_for(nm, var)[ix]
            Md = F.max_pool2d(torch.from_numpy(Mk).float().unsqueeze(1), 2 * DIL + 1, 1, DIL)[:, 0].numpy() > 0
            share = np.zeros((len(SEEDS), len(ix)))
            border = np.zeros((len(SEEDS), len(ix)))
            for k, s in enumerate(SEEDS):
                net = load_net(d, exp, s)
                for p_ in net.parameters():
                    p_.requires_grad_(False)
                cams = []
                for j in range(0, len(X), 128):
                    cams.append(gradcam(net, exp, X[j:j + 128]))
                Cm = np.concatenate(cams)
                share[k] = (Cm * Md).sum((1, 2))
                border[k] = (Cm * frame).sum((1, 2))
                if name == "kermany" and s == 0 and exp == "convnext_tiny-img224" and key.startswith("kermany"):
                    np.save(OUT / "gradcam" / f"cams_{key.replace('/', '_')}_s0.npy", Cm.astype(np.float16))
                del net
                torch.cuda.empty_cache()
            ls, bs_ = share.mean(0), border.mean(0)
            area = Md.mean((1, 2))
            rec[name] = {"lung_share": ls.tolist(), "border_share": bs_.tolist(), "area": area.tolist(), "pos": pos[ix].tolist()}
            print(key, name, f"lung share {ls.mean():.3f} (uniform {area.mean():.3f}), border {bs_.mean():.3f}", flush=True)
        (OUT / "gradcam").mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec))
        R[key] = rec
    # sheet: original vs C ConvNeXt-Tiny, seed 0, 24 Kermany test images
    from PIL import Image
    te = sets["kermany"][0]
    pos = (y != 0)[te]
    rng = np.random.default_rng(0)
    pick = np.r_[rng.choice(np.nonzero(pos)[0], 12, replace=False), rng.choice(np.nonzero(~pos)[0], 12, replace=False)]
    rows = []
    for var in ("O", "C"):
        Cm = np.load(OUT / "gradcam" / f"cams_kermany-{var}_convnext_tiny-img224_s0.npy").astype(np.float32)
        X = images("kermany", var)
        tiles = []
        for j in pick:
            g = np.asarray(X[te[j]]).astype(np.float32) / 255
            c = Cm[j] / max(Cm[j].max(), 1e-12)
            rgb = np.stack([g * 0.6 + 0.4 * c, g * 0.6, g * 0.6 + 0.4 * (1 - c) * 0], -1)
            tiles.append(Image.fromarray((rgb.clip(0, 1) * 255).astype(np.uint8)).resize((160, 160)))
        rows.append(tiles)
    sheet = Image.new("RGB", (12 * 160, 4 * 160))
    for r_, tiles in enumerate(rows):
        for k, t in enumerate(tiles):
            sheet.paste(t, ((k % 12) * 160, (2 * r_ + k // 12) * 160))
    sheet.save(OUT / "sheets" / "gradcam_kermany_convnext.png")
    print("GRADCAM DONE", OUT / "sheets" / "gradcam_kermany_convnext.png", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def ens(d, exp):
    rs = [json.loads((d / exp / f"s{s}.json").read_text()) for s in SEEDS]
    return np.mean([r["test_probs"] for r in rs], 0), rs[0]["test_idx"], [r["selected_epoch"] for r in rs]


def bacc(P, y):
    pr = P.argmax(1)
    return float(np.mean([(pr[y == k] == k).mean() for k in range(3)]))


def cmd_report(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    XK, y, split, groups = kermany()
    te = np.nonzero(split == "test")[0]
    yt, gt = y[te], groups[te]
    kpos = yt != 0
    XV, vpos, vmain = vindr()
    vp = vpos[vmain]
    ci = lambda vals, x0: [float(x0), *map(float, np.percentile(vals, (2.5, 97.5)))]
    rng = np.random.default_rng(0)
    ug = np.unique(gt)
    gidx = {g: np.nonzero(gt == g)[0] for g in ug}
    KB = [np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))]) for _ in range(NB)]
    rng = np.random.default_rng(1)
    pi, ni = np.nonzero(vp)[0], np.nonzero(~vp)[0]
    VB = [np.r_[rng.choice(pi, len(pi)), rng.choice(ni, len(ni))] for _ in range(NB)]
    verdict = lambda x: "higher" if x[1] > 0 else "lower" if x[2] < 0 else "no clear difference"
    R = {"seg": {}, "kermany": {}, "vindr": {}, "paired": {}, "stats_probe": {}, "gradcam": {}}
    for name in ("kermany", "vindr_test"):
        M, Q = lung(name)
        R["seg"][name] = {"n": int(len(Q)), "qc_pass": int(Q.sum()), "mean_area": float(M[Q].mean())}
    S = {}
    for var in ("O",) + VARS:
        for exp in EXPS:
            P, tix, ep = ens(run_dir(var), exp)
            assert tix == te.tolist()
            sk = 1 - P[:, 0]
            PV = np.mean([np.load(OUT / "scores" / f"vindr_{var}_{exp}_s{s}.npy") for s in SEEDS], 0)[vmain]
            sv = 1 - PV[:, 0]
            S[(var, exp)] = (P, sk, sv)
            R["kermany"][f"{var}/{exp}"] = {"auc": ci([f.auc(kpos[b], sk[b]) for b in KB], f.auc(kpos, sk)),
                                           "bacc": ci([bacc(P[b], yt[b]) for b in KB], bacc(P, yt)), "epochs": ep}
            R["vindr"][f"{var}/{exp}"] = ci([f.auc(vp[b], sv[b]) for b in VB], f.auc(vp, sv))
    for var in VARS:
        for exp in EXPS:
            (P1, k1, v1), (P0, k0, v0) = S[(var, exp)], S[("O", exp)]
            for nm_, vals, x0 in (
                    ("S1 kermany auc", [f.auc(kpos[b], k1[b]) - f.auc(kpos[b], k0[b]) for b in KB], f.auc(kpos, k1) - f.auc(kpos, k0)),
                    ("S1 kermany bacc", [bacc(P1[b], yt[b]) - bacc(P0[b], yt[b]) for b in KB], bacc(P1, yt) - bacc(P0, yt)),
                    ("S2 vindr auc", [f.auc(vp[b], v1[b]) - f.auc(vp[b], v0[b]) for b in VB], f.auc(vp, v1) - f.auc(vp, v0))):
                x = ci(vals, x0)
                R["paired"][f"{nm_}/{var}/{exp}"] = {"diff": x, "verdict": verdict(x)}
    # S3 stats probes, S4 box geometry
    for var in ("O",) + VARS:
        stK = sh.img_stats(np.asarray(images("kermany", var))[te])
        stV = sh.img_stats(np.asarray(images("vindr_test", var))[vmain])
        R["stats_probe"][var] = {"kermany": sh.ci_auc(kpos, sh.probe(stK, kpos)), "vindr": sh.ci_auc(vp, sh.probe(stV, vp))}
    B = np.load(OUT / "box_kermany.npy")[te].astype(float)
    h, w = (B[:, 1] - B[:, 0]) / 448, (B[:, 3] - B[:, 2]) / 448
    G = np.c_[h, w, h / np.maximum(w, 1e-6), h * w]
    sG = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), G, kpos,
                           cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    R["box_geometry_probe_kermany"] = sh.ci_auc(kpos, sG)
    # Grad-CAM aggregates
    for key in gc_models():
        rec = json.loads((OUT / "gradcam" / f"{key.replace('/', '_')}.json").read_text())
        R["gradcam"][key] = {}
        for nm_, r in rec.items():
            ls, bs_, ar, pos = (np.array(r[k]) for k in ("lung_share", "border_share", "area", "pos"))
            rr = np.random.default_rng(2)
            bi = [rr.integers(0, len(ls), len(ls)) for _ in range(NB)]
            out = {}
            for cls, k in (("all", np.ones(len(ls), bool)), ("pneumonia", pos.astype(bool)), ("normal", ~pos.astype(bool))):
                l_, b_, a_ = ls[k], bs_[k], ar[k]
                bb = [rr.integers(0, len(l_), len(l_)) for _ in range(500)]
                out[cls] = {"lung_share": ci([l_[i].mean() for i in bb], l_.mean()), "uniform": float(a_.mean()),
                            "ratio": float(l_.mean() / a_.mean()), "border_share": ci([b_[i].mean() for i in bb], b_.mean())}
            R["gradcam"][key][nm_] = out
    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = ROOT / "reports" / f"cxr_shortcut_{stamp}.json"
    js.write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    dd = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    EN = {"resnet18-img224": "ResNet-18", "convnext_tiny-img224": "ConvNeXt-Tiny"}
    VN = {"O": "original", "C": "lung crop + equalised (C)", "M": "C + outside lungs blanked (M)"}
    L = ["# Shortcut test (lung crop) and Grad-CAM attention (D-098)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr_shortcut.py report`. Rules: the script's "
         "docstring, fixed before segmentation and training. 3-seed ensembles. CIs: 2,000 bootstrap resamples (patient "
         "groups for Kermany, images by label for VinDr-PCXR). VinDr-PCXR is the D-053 external test (now internal).", "",
         "Lung segmentation (TorchXRayVision PSPNet): " + "; ".join(
             f"{k}: {x['qc_pass']}/{x['n']} passed QC, mean lung area {100 * x['mean_area']:.0f}% of the frame" for k, x in R["seg"].items()), "",
         "## Primary: variant minus original", "", "| Comparison | Backbone | Variant | Difference (points) | Verdict |",
         "| --- | --- | --- | --- | --- |"]
    for nm_ in ("S1 kermany auc", "S1 kermany bacc", "S2 vindr auc"):
        for exp in EXPS:
            for var in VARS:
                x = R["paired"][f"{nm_}/{var}/{exp}"]
                L.append(f"| {nm_} | {EN[exp]} | {var} | {dd(x['diff'])} | **{x['verdict']}** |")
    L += ["", "## Test results", "", "| Backbone | Input | Kermany AUC | Kermany balanced acc. | VinDr-PCXR AUC | Epochs |",
          "| --- | --- | --- | --- | --- | --- |"]
    for exp in EXPS:
        for var in ("O",) + VARS:
            k_ = R["kermany"][f"{var}/{exp}"]
            L.append(f"| {EN[exp]} | {VN[var]} | {c(k_['auc'])} | {c(k_['bacc'])} | {c(R['vindr'][f'{var}/{exp}'])} | "
                     f"{', '.join(map(str, k_['epochs']))} |")
    L += ["", "## Shortcut probes (no network): pneumonia from nine global image statistics, 5-fold", "",
          "| Input | Kermany test | VinDr-PCXR test |", "| --- | --- | --- |"]
    L += [f"| {VN[var]} | {c(R['stats_probe'][var]['kermany'])} | {c(R['stats_probe'][var]['vindr'])} |" for var in ("O",) + VARS]
    L += ["", f"Lung-box geometry alone (box height, width, aspect, area), Kermany test: AUC {c(R['box_geometry_probe_kermany'])}.", "",
          "## Grad-CAM: share of attention inside the lungs and in the outer 10% frame", "",
          "Lung share = mean share of the map inside the (dilated) lung mask; uniform = the share a flat map would give; "
          "ratio = lung share / uniform. Seeds averaged.", "",
          "| Model | Test set | Class | Lung share | Uniform | Ratio | Border share |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for key, rec in R["gradcam"].items():
        for nm_, out in rec.items():
            for cls, o in out.items():
                L.append(f"| {key} | {nm_} | {cls} | {c(o['lung_share'])} | {100 * o['uniform']:.1f} | {o['ratio']:.2f} | {c(o['border_share'])} |")
    md = js.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["seg", "sheet", "crop", "train", "score", "gradcam", "report"])
    a = ap.parse_args()
    {"seg": cmd_seg, "sheet": cmd_sheet, "crop": cmd_crop, "train": cmd_train, "score": cmd_score, "gradcam": cmd_gradcam,
     "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

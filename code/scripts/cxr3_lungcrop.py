"""Three-dataset training on lung crops: plain and distilled students (D-105).

Owner's request 2026-12-24 ("Do 1 and 2, once the GPU is free"), item 1: D-102 showed that cropping to the lungs
helped a Kermany-only ConvNeXt-Tiny on VinDr-PCXR (68.7 to 75.2 AUC) and moved its Grad-CAM into the lungs. Does
cropping still help when VinDr-PCXR and NIH are in the training data? Rules fixed here before any segmentation or
training of this experiment.

Data      The D-076 three-dataset split (runs/cxr3/split_v1.csv) and inputs unchanged: Kermany and VinDr-PCXR 448 px
          caches; NIH 224 px cache bilinearly upsampled to 448 (scripts/cxr_threesite.py Fetch).
Lungs     TorchXRayVision PSPNet, as D-098 (input scaled to [-1024, 1024], Left Lung OR Right Lung, sigmoid > 0.5, QC:
          both lungs present and mask >= 5% of the image; QC failures keep the full frame). Kermany and VinDr-PCXR test
          masks: the D-098 masks (runs/shortcut). VinDr-PCXR training / validation and every NIH image (train and test,
          from the 448 upsampled input the models see): segmented here. Only boxes, QC flags and lung areas are saved
          (runs/lungcrop3/boxes.npz; C: has little free space), not crops.
Crop      Variant C of D-098, made on the GPU for each batch: lung bounding box + 5% of its size on each side (clipped),
          resized to 448 x 448 (torchvision roi_align, bilinear), then global histogram equalisation per image. Used
          for training, validation and every test set, so all inputs of these models are crops.
Models    ResNet-18 and ConvNeXt-Tiny (224 px front end), seeds 0-2, two arms:
          plain  scripts/cxr_threesite.py train_one, arm 'all', unchanged (runs/lungcrop3/all/<exp>/s<seed>).
          kd     scripts/cxr3_distill.py train_one, unchanged, RAD-DINO probe teacher of D-085 (runs/cxr3/kd/teacher.npz,
                 teacher logits from the full images, not re-fitted) (runs/lungcrop3/kd/<exp>/s<seed>).
          Recipe, site shares, NIH draw per epoch and epoch rule (mean Kermany / VinDr-PCXR validation AUC) as D-076 /
          D-085. Comparators: the existing full-image models, same students and seeds 0-2 (runs/cxr3/all, runs/cxr3/kd).
Primary   Per student and arm, 3-seed ensembles, pneumonia-vs-normal AUC on the VinDr-PCXR test (170 / 907), crop minus
          full image, paired bootstrap (2,000; images stratified by label): 'higher' if the 95% CI lower bound > 0,
          'lower' if the upper bound < 0, else 'no clear difference'. Four primary comparisons.
Secondary Same comparison on the Kermany test, the VinDr-PCXR and Kermany validation sets, NIH children and NIH adults
          (patient bootstrap; distilled students not independent on NIH, D-083). Crop-distilled minus crop-plain (does
          distillation still add with crops). Grad-CAM (D-098 definitions: pneumonia logit, last stage, map share in
          the 9 px-dilated lung mask and in the outer 10% frame, uniform expectation = mask area) of the crop models,
          seeds 0-2, on the VinDr-PCXR test, compared descriptively with the D-102 full-image values.
Caveats   The VinDr-PCXR and Kermany test sets have been used many times (internal tests). PSPNet was trained on adult
          radiographs. NIH crops are made from 224 px images upsampled to 448.

    python scripts/cxr3_lungcrop.py seg        # boxes for every image of the split (about 80 min)
    python scripts/cxr3_lungcrop.py train      # 12 runs (about 3.5 h)
    python scripts/cxr3_lungcrop.py gradcam
    python scripts/cxr3_lungcrop.py report     # reports/cxr3_lungcrop_<stamp>.md (+ .json), aggregates only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cxr3_distill as kd  # noqa: E402
import cxr_shortcut as cs  # noqa: E402
import cxr_threesite as c3  # noqa: E402
import pcxr_external_vindr as v  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.ops import roi_align  # noqa: E402

OUT = f.ROOT / "runs" / "lungcrop3"
EXPS = ("resnet18-img224", "convnext_tiny-img224")
SEEDS = (0, 1, 2)
NB = 2000
FULL = {"plain": c3.OUT / "all", "kd": kd.OUT}
CROP = {"plain": OUT / "all", "kd": OUT / "kd"}
SNAME = {"resnet18-img224": "ResNet-18", "convnext_tiny-img224": "ConvNeXt-Tiny"}


def vindr_test_order():
    """Positions of the split's vindr_test rows in the D-053 test cache (= the D-098 mask order)."""
    import csv
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    tmeta, _ = v.load_meta()
    tix = {m["image_id"]: i for i, m in enumerate(tmeta)}
    return np.array([tix[r["key"]] for r in rows if r["site"] == "vindr_test"])


# ------------------------------------------------------------------------------------------------------------ segmentation
def cmd_seg(a):
    p = OUT / "boxes.npz"
    if p.exists():
        print("exists", p)
        return
    import torchxrayvision as xrv
    XG, XN, tgt, site, split, child, _ = c3.load()
    nK = int((site == 0).sum())
    nVt = int(((site == 1) & (split != "test")).sum())
    nG = len(XG)
    N = nG + len(XN)
    B = np.zeros((N, 4), np.int16)
    Q = np.zeros(N, bool)
    A = np.zeros(N, np.float32)
    # Kermany and VinDr-PCXR test: D-098 masks
    Mk, Qk = cs.lung("kermany")
    B[:nK], Q[:nK], A[:nK] = cs.boxes(Mk, Qk), Qk, Mk.mean((1, 2))
    del Mk
    Mt, Qt = cs.lung("vindr_test")
    o = vindr_test_order()
    B[nK + nVt:nG], Q[nK + nVt:nG], A[nK + nVt:nG] = cs.boxes(Mt[o], Qt[o]), Qt[o], Mt[o].mean((1, 2))
    del Mt
    net = xrv.baseline_models.chestx_det.PSPNet(cache_dir=str(cs.XRV)).cuda().eval()
    li = [net.targets.index("Left Lung"), net.targets.index("Right Lung")]
    todo = np.r_[np.arange(nK, nK + nVt), np.arange(nG, N)]
    fetch = c3.Fetch(XG, XN)
    del XG, XN
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(todo), 16):
            ix = todo[i:i + 16]
            x = fetch(ix) * 2048 - 1024
            pr = torch.sigmoid(net(x)[:, li])
            pr = F.interpolate(pr, size=(448, 448), mode="bilinear", align_corners=False) > 0.5
            m = pr.any(1)
            ok = (m.flatten(1).float().mean(1) >= 0.05) & pr[:, 0].flatten(1).any(1) & pr[:, 1].flatten(1).any(1)
            mc, okc = m.cpu().numpy(), ok.cpu().numpy()
            B[ix], Q[ix], A[ix] = cs.boxes(mc, okc), okc, mc.mean((1, 2))
            if i % 8000 == 0:
                print(f"seg {i}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(p, boxes=B, qc=Q, area=A)
    for s_, nm in ((0, "Kermany"), (1, "VinDr-PCXR"), (2, "NIH")):
        k = site == s_
        print(f"{nm}: {k.sum()} images, QC pass {Q[k].sum()}, mean lung area {A[k][Q[k]].mean():.3f}", flush=True)
    print(f"SEG DONE ({time.time() - t0:.0f} s)", flush=True)


# ------------------------------------------------------------------------------------------------------------ crop fetch
class CropFetch:
    """c3.Fetch followed by the D-098 variant-C crop (box + 5% margin, 448 px, histogram equalisation) on the GPU."""

    def __init__(self, base, boxes):
        self.base = base
        b = torch.from_numpy(boxes.astype(np.float32)).cuda()  # y0, y1, x0, x1
        self.R = torch.stack([b[:, 2], b[:, 0], b[:, 3], b[:, 1]], 1)  # x0, y0, x1, y1

    def __call__(self, ix):
        x = self.base(ix)
        n = len(ix)
        rois = torch.cat([torch.arange(n, device="cuda", dtype=torch.float32)[:, None],
                          self.R[torch.from_numpy(np.asarray(ix)).cuda()]], 1)
        c = roi_align(x, rois, output_size=(448, 448), spatial_scale=1.0, sampling_ratio=2, aligned=True)
        q = (c * 255).round().clamp(0, 255).long().flatten(1)
        h = torch.zeros((n, 256), device="cuda").scatter_add_(1, q, torch.ones_like(q, dtype=torch.float32))
        cdf = h.cumsum(1) / q.shape[1]
        out = (cdf.gather(1, q) * 255).round() / 255
        return out.view(n, 1, 448, 448)


def crop_fetch():
    XG, XN, tgt, site, split, child, pid = c3.load()
    base = c3.Fetch(XG, XN)
    del XG, XN
    return CropFetch(base, np.load(OUT / "boxes.npz")["boxes"]), tgt, site, split, child, pid


# ------------------------------------------------------------------------------------------------------------ training
def cmd_train(a):
    z = np.load(kd.OUT / "teacher.npz")["z"]
    fetch, tgt, site, split, child, _ = crop_fetch()
    torch.backends.cudnn.benchmark = True
    c3.OUT, kd.OUT = OUT, CROP["kd"]  # module globals read at call time; earlier runs are untouched
    for exp in EXPS:
        for s in SEEDS:
            c3.train_one("all", exp, s, fetch, tgt, site, split, child)
            kd.train_one(exp, s, fetch, tgt, site, split, child, z)
    print("LUNGCROP TRAIN DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ Grad-CAM
def hook_detach(store):
    def fn(m, i, o):
        o = o.detach().requires_grad_(True)
        store["a"] = o
        return o
    return fn


def cmd_gradcam(a):
    p = OUT / "gradcam.json"
    if p.exists():
        print("exists", p)
        return
    fetch, tgt, site, split, child, _ = crop_fetch()
    te = np.nonzero((split == "test") & (site == 1))[0]
    Mt, _ = cs.lung("vindr_test")
    Mt = torch.from_numpy(Mt[vindr_test_order()])
    frame = torch.ones((448, 448), dtype=torch.bool, device="cuda")
    frame[45:-45, 45:-45] = False
    R = {}
    for arm in ("plain", "kd"):
        for exp in EXPS:
            share, border, area = [], [], None
            for s in SEEDS:
                net, _ = f.build(exp)
                sd = torch.load(CROP[arm] / exp / f"s{s}.pt", map_location="cuda", weights_only=True)
                net.load_state_dict({k: x.float() if x.is_floating_point() else x for k, x in sd.items()})
                net.cuda().eval()
                for q in net.parameters():
                    q.requires_grad_(False)
                lay = cs.target_layer(net, exp)
                store = {}
                hk = lay.register_forward_hook(hook_detach(store))  # graph starts at the target layer (input-grad graph leaked memory)
                sh, bo, ar = [], [], []
                for j in range(0, len(te), 8):
                    ix = te[j:j + 8]
                    xb = fetch(ix)
                    lg = net(xb)
                    sc = torch.logsumexp(lg[:, 1:3], 1) - lg[:, 0]
                    g, = torch.autograd.grad(sc.sum(), store["a"])
                    cam = F.relu((g.mean((2, 3), keepdim=True) * store["a"].detach()).sum(1, keepdim=True))
                    cam = F.interpolate(cam, size=(448, 448), mode="bilinear", align_corners=False)[:, 0]
                    cam = cam / cam.flatten(1).sum(1).clamp_min(1e-12)[:, None, None]
                    loc = torch.from_numpy(ix - te[0]).long()
                    m = Mt[loc].float().unsqueeze(1).cuda()
                    rois = torch.cat([torch.arange(len(ix), device="cuda", dtype=torch.float32)[:, None],
                                      fetch.R[torch.from_numpy(ix).cuda()]], 1)
                    mc = roi_align(m, rois, output_size=(448, 448), spatial_scale=1.0, sampling_ratio=2, aligned=True) > 0.5
                    md = F.max_pool2d(mc.float(), 2 * cs.DIL + 1, 1, cs.DIL)[:, 0] > 0
                    sh.append((cam * md).sum((1, 2)).cpu())
                    bo.append((cam * frame).sum((1, 2)).cpu())
                    ar.append(md.float().mean((1, 2)).cpu())
                hk.remove()
                share.append(torch.cat(sh).numpy())
                border.append(torch.cat(bo).numpy())
                area = torch.cat(ar).numpy()
                del net
                torch.cuda.empty_cache()
            ls, bs_ = np.mean(share, 0), np.mean(border, 0)
            rng = np.random.default_rng(0)
            bi = [rng.integers(0, len(ls), len(ls)) for _ in range(NB)]
            ci = lambda x: [float(x.mean()), *map(float, np.percentile([x[b].mean() for b in bi], (2.5, 97.5)))]
            R[f"{arm}/{exp}"] = {"lung_share": ci(ls), "border_share": ci(bs_), "uniform": float(area.mean())}
            print(arm, exp, R[f"{arm}/{exp}"], flush=True)
    p.write_text(json.dumps(R, indent=1))
    print("GRADCAM DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def cmd_report(a):
    _, _, tgt, site, split, child, pid = c3.load_light()
    y = tgt != 0
    te = np.nonzero(split == "test")[0]
    va = np.nonzero((split == "val") & (site < 2))[0]
    ts = site[te]
    G = {"vindr": (te, ts == 1), "kermany": (te, ts == 0), "vindr_val": (va, site[va] == 1), "kermany_val": (va, site[va] == 0),
         "nih_child": (te, (ts == 2) & child[te]), "nih_adult": (te, (ts == 2) & ~child[te])}
    GN = {"vindr": "VinDr-PCXR test", "kermany": "Kermany test", "vindr_val": "VinDr-PCXR validation",
          "kermany_val": "Kermany validation", "nih_child": "NIH children", "nih_adult": "NIH adults"}

    def scores(d, exp, g):
        out = []
        for s in SEEDS:
            r = json.loads((d / exp / f"s{s}.json").read_text())
            assert r["test_idx"] == te.tolist() and r["val_idx"] == va.tolist()
            out.append(1 - np.array(r["val_probs" if g.endswith("_val") else "test_probs"])[:, 0])
        return np.mean(out, 0)

    boots = {}
    for g, (ix, k) in G.items():
        rng = np.random.default_rng(0)
        loc = np.nonzero(k)[0]
        if g.startswith("nih"):
            up, inv = np.unique(pid[ix][loc], return_inverse=True)
            mem = [loc[inv == i] for i in range(len(up))]
            boots[g] = [np.concatenate([mem[j] for j in rng.integers(0, len(mem), len(mem))]) for _ in range(NB)]
        else:
            yy = y[ix][loc]
            p_, n_ = loc[yy], loc[~yy]
            boots[g] = [np.r_[rng.choice(p_, len(p_)), rng.choice(n_, len(n_))] for _ in range(NB)]

    def one(s_, g):
        ix, k = G[g]
        loc = np.nonzero(k)[0]
        yy = y[ix]
        return [float(f.auc(yy[loc], s_[loc])), *map(float, np.percentile([f.auc(yy[b], s_[b]) for b in boots[g]], (2.5, 97.5)))]

    def diff(a_, b_, g):
        ix, k = G[g]
        loc = np.nonzero(k)[0]
        yy = y[ix]
        x0 = f.auc(yy[loc], a_[loc]) - f.auc(yy[loc], b_[loc])
        vals = [f.auc(yy[b], a_[b]) - f.auc(yy[b], b_[b]) for b in boots[g]]
        return [float(x0), *map(float, np.percentile(vals, (2.5, 97.5)))]

    vd = lambda x: "higher" if x[1] > 0 else "lower" if x[2] < 0 else "no clear difference"
    R = {"auc": {}, "crop_minus_full": {}, "kd_minus_plain_crop": {}, "kd_minus_plain_full": {}}
    for exp in EXPS:
        for g in G:
            S = {(arm, var): scores((CROP if var == "crop" else FULL)[arm], exp, g) for arm in ("plain", "kd") for var in ("full", "crop")}
            for (arm, var), s_ in S.items():
                R["auc"][f"{arm}/{var}/{exp}/{g}"] = one(s_, g)
            for arm in ("plain", "kd"):
                x = diff(S[(arm, "crop")], S[(arm, "full")], g)
                R["crop_minus_full"][f"{arm}/{exp}/{g}"] = {"diff": x, "verdict": vd(x)}
            for var in ("crop", "full"):
                x = diff(S[("kd", var)], S[("plain", var)], g)
                R[f"kd_minus_plain_{var}"][f"{exp}/{g}"] = {"diff": x, "verdict": vd(x)}
    gp = OUT / "gradcam.json"
    R["gradcam"] = json.loads(gp.read_text()) if gp.exists() else None
    sc = sorted((f.ROOT / "reports").glob("cxr_shortcut_2*.json"))[-1]
    R["gradcam_full_d102"] = {k: v_["vindr"]["all"] for k, v_ in json.loads(sc.read_text())["gradcam"].items() if k.startswith("threesite")}
    bx = np.load(OUT / "boxes.npz")
    R["seg"] = {nm: {"n": int((site == s_).sum()), "qc_pass": int(bx["qc"][site == s_].sum())} for s_, nm in ((0, "kermany"), (1, "vindr"), (2, "nih"))}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = f.ROOT / "reports" / f"cxr3_lungcrop_{stamp}.json"
    js.write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    d = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    L = ["# Three-dataset training on lung crops (D-105)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr3_lungcrop.py report`. Rules: the script's "
         "docstring, fixed before segmentation and training. 3-seed ensembles (seeds 0-2), pneumonia-vs-normal AUC (%); "
         "differences in points with 95% CIs (2,000 paired bootstrap resamples; patients for NIH). Distilled students "
         "are not independent on NIH (D-083). Primary: VinDr-PCXR test, crop minus full image.", "",
         "Segmentation QC: " + "; ".join(f"{k} {x['qc_pass']:,} / {x['n']:,}" for k, x in R["seg"].items()) + ".", "",
         "## Crop minus full image", "",
         "| Student | Arm | Set | Full image | Lung crop | Crop minus full | Verdict |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for exp in EXPS:
        for arm in ("plain", "kd"):
            for g in G:
                r = R["crop_minus_full"][f"{arm}/{exp}/{g}"]
                L.append(f"| {SNAME[exp]} | {arm} | {GN[g]} | {c(R['auc'][f'{arm}/full/{exp}/{g}'])} | "
                         f"{c(R['auc'][f'{arm}/crop/{exp}/{g}'])} | {d(r['diff'])} | **{r['verdict']}** |")
    L += ["", "## Distilled minus plain, with and without crops", "",
          "| Student | Set | Full image | Lung crop |", "| --- | --- | --- | --- |"]
    for exp in EXPS:
        for g in G:
            a_, b_ = R["kd_minus_plain_full"][f"{exp}/{g}"], R["kd_minus_plain_crop"][f"{exp}/{g}"]
            L.append(f"| {SNAME[exp]} | {GN[g]} | {d(a_['diff'])} ({a_['verdict']}) | {d(b_['diff'])} ({b_['verdict']}) |")
    if R["gradcam"]:
        L += ["", "## Grad-CAM on the VinDr-PCXR test (share of the map, %)", "",
              "| Student | Arm | Input | In lungs (uniform) | Outer 10% border |", "| --- | --- | --- | --- | --- |"]
        for exp in EXPS:
            for arm in ("plain", "kd"):
                fu = R["gradcam_full_d102"][f"threesite-{arm}/{exp}"]
                cr = R["gradcam"][f"{arm}/{exp}"]
                L.append(f"| {SNAME[exp]} | {arm} | full (D-102) | {100 * fu['lung_share'][0]:.0f} ({100 * fu['uniform']:.0f}) | {100 * fu['border_share'][0]:.0f} |")
                L.append(f"| {SNAME[exp]} | {arm} | lung crop | {100 * cr['lung_share'][0]:.0f} ({100 * cr['uniform']:.0f}) | {100 * cr['border_share'][0]:.0f} |")
    md = js.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["seg", "train", "gradcam", "report"])
    a = ap.parse_args()
    {"seg": cmd_seg, "train": cmd_train, "gradcam": cmd_gradcam, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

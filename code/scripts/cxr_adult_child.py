"""Adult-only vs adult + child training, frozen probes and zero-shot: sensitivity / specificity on four test sets (D-094).

Owner's request 2026-12-23: sensitivity and specificity "of all models we trained along with zero-shots for the
different backbones: 1. Trained on adult alone 2. Trained on adult + child"; owner's choices: adult-only = the existing
D-070 14-label models and new matched pneumonia-only models; test sets = NIH adults, Kermany, VinDr-PCXR, NIH children;
zero-shot = EmbeddingGemma text prompts plus frozen-backbone linear probes. Rules fixed here before any training/scoring.

Index space and split: scripts/cxr_threesite.py, runs/cxr3/split_v1.csv (Kermany clean split v2; D-059 VinDr-PCXR split;
NIH official test list = test, the rest = train).
Training sets
  adult   NIH training rows with age >= 18. 10% of their patients (seed 0; patients with any pneumonia image and patients
          without dealt separately) form the adult validation set; the rest train (`split` writes runs/cxr3/adult/split.json).
  both    The D-076 'all' arm: Kermany + VinDr-PCXR + all NIH training rows (children included).
Models
  A1  New adult-only CNNs: convnext_tiny-img224, resnet50-img224, resnet34-img224, resnet18-img224, resnet18-img112,
      mobilenet_v3_small-img224 (ImageNet init), seeds 0-2, D-059 recipe and input path (NIH 224 cache upsampled to 448),
      D-058 loss; each epoch = every adult training pneumonia image + a fresh 5,000 adult training normals, class-balanced
      weights (each class half the loss); epoch by adult validation AUC. Outputs runs/cxr3/adult/<exp>/s<seed>.json.
  A2  The eight D-070 14-label models (runs/nih/m14; trained on adult NIH patients only; one seed): their Pneumonia
      output. NIH test scores from their saved official-test outputs; Kermany and VinDr-PCXR images scored here after
      downsampling the 448 caches to 224 (bilinear, antialiased), matching the NIH 224 cache they were trained on.
  B1  The D-076 / D-085 'all' CNNs (convnext_tiny, resnet50, resnet34, resnet18 at 224, resnet18 at 112, mobilenet_v3_small).
  B2  The D-087 distilled students (convnext_tiny, resnet50, resnet34, resnet18; not independent on NIH).
  P   Frozen-feature probes, for both training sets: RAD-DINO and EmbeddingGemma (D-084 features; NIH test extracted
      here) and ImageNet ConvNeXt-Tiny, ResNet-50, ResNet-18, MobileNetV3-Small (penultimate features, 448 px input;
      NIH 224 images upsampled to 448 on the GPU). StandardScaler + logistic regression, C from (0.001, 0.01, 0.1, 1).
      adult: class-balanced sample weights, C by adult validation AUC. both: D-076 site-share weights, C by the mean of
      Kermany and VinDr-PCXR validation AUC (the D-085 teacher rule; the RAD-DINO 'both' probe is the D-085 teacher).
  Z   Zero-shot EmbeddingGemma: mean cosine similarity of the image embedding to the pneumonia prompts minus to the
      normal prompts (scripts/fm_gemma_text.py). No labels used.
Test sets  Kermany test (387 / 231), VinDr-PCXR test (170 / 907, internal), NIH adults (official test, age >= 18),
           NIH children (official test, age < 18).
Thresholds Sensitivity targets 0.99, 0.97, 0.95, 0.90 (flag if score >= threshold), set on each test population's own
           data: Kermany and VinDr-PCXR validation splits; NIH adults and NIH children have no validation split, so their
           official test patients are split in two (seed 0, stratified by any pneumonia image), the cut-off from one half
           is applied to the other and the decisions pooled.
Metrics    AUC and test sensitivity / specificity with 95% CIs from 2,000 bootstrap resamples (images by label for Kermany
           and VinDr-PCXR; patients, stratified by any pneumonia image, for NIH). Descriptive: no verdicts.
Not independent on NIH: anything built on RAD-DINO or EmbeddingGemma (probes, zero-shot, distilled students), D-083.

    python scripts/cxr_adult_child.py split
    python scripts/cxr_adult_child.py feats            # RAD-DINO NIH test, ImageNet features, NIH test input file
    (AI-ML-gemma) python scripts/fm_gemma_feats.py --only nih_test ; python scripts/fm_gemma_text.py
    python scripts/cxr_adult_child.py train            # A1
    python scripts/cxr_adult_child.py m14              # A2 scores on Kermany / VinDr-PCXR
    python scripts/cxr_adult_child.py probes           # P (both training sets)
    python scripts/cxr_adult_child.py report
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
import cxr3_distill as kd  # noqa: E402
import cxr_threesite as c3  # noqa: E402
import fm_probe as fm  # noqa: E402
import nih_cxr14 as nh  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import pcxr_twosite as t2  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

OUT = c3.OUT / "adult"
EXPS = ("convnext_tiny-img224", "resnet50-img224", "resnet34-img224", "resnet18-img224", "resnet18-img112", "mobilenet_v3_small-img224")
IMNET = ("convnext_tiny", "resnet50", "resnet18", "mobilenet_v3_small")
EXTS = ("raddino", "gemma") + tuple(f"imagenet-{b}" for b in IMNET)
TARGETS = (0.99, 0.97, 0.95, 0.90)
N_NORMAL = 5000
NIH_TEST_IN = fm.OUT / "in_nih_test224.npy"
NB = 2000


def light():
    _, _, tgt, site, split, child, pid = c3.load_light()
    return tgt, site, split, child, pid


# ------------------------------------------------------------------------------------------------------------ split
def cmd_split(a):
    p = OUT / "split.json"
    if p.exists():
        sys.exit(f"{p} exists")
    tgt, site, split, child, pid = light()
    rows = np.nonzero((site == 2) & (split == "train") & ~child)[0]
    up = np.unique(pid[rows])
    anyp = {u: False for u in up}
    for i in rows:
        if tgt[i] != 0:
            anyp[pid[i]] = True
    rng = np.random.default_rng(0)
    val_p = set()
    for grp in ([u for u in up if anyp[u]], [u for u in up if not anyp[u]]):
        grp = np.array(grp, dtype=object)
        val_p |= set(rng.choice(grp, round(0.1 * len(grp)), replace=False).tolist())
    isv = np.array([pid[i] in val_p for i in rows])
    tr, va = rows[~isv], rows[isv]
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"train": tr.tolist(), "val": va.tolist()}))
    print(f"adult train {len(tr)} ({(tgt[tr] != 0).sum()} pneumonia), val {len(va)} ({(tgt[va] != 0).sum()} pneumonia), "
          f"val patients {len(val_p)}")


def adult_split():
    d = json.loads((OUT / "split.json").read_text())
    return np.array(d["train"]), np.array(d["val"])


# ------------------------------------------------------------------------------------------------------------ features
def nih_test_rows(site, split):
    te = np.nonzero(split == "test")[0]
    return te[site[te] == 2]


@torch.no_grad()
def imagenet_extract(bb, X, upsample):
    net, _ = f.build(f"{bb}-img224")
    net = net.cuda().eval()
    lin = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-1]
    store = []
    hk = lin.register_forward_hook(lambda m, i, o: store.append(i[0].float().cpu()))
    for i in range(0, len(X), 64):
        x = torch.from_numpy(np.ascontiguousarray(X[i:i + 64])).unsqueeze(1).cuda().float().div_(255)
        if upsample:
            x = F.interpolate(x, size=(448, 448), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16):
            net(x)
    hk.remove()
    Z = torch.cat(store).numpy()
    del net
    torch.cuda.empty_cache()
    return Z


def cmd_feats(a):
    tgt, site, split, child, pid = light()
    if not NIH_TEST_IN.exists():
        nr = [r for r in csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")) if r["site"] == "nih"]
        n0 = int(np.nonzero(site == 2)[0][0])
        gi = nih_test_rows(site, split)
        rows = np.array([int(nr[i - n0]["nih_row"]) for i in gi])
        XN = np.load(c3.NIH_CACHE, mmap_mode="r")
        order = np.argsort(rows)
        X = np.empty((len(rows), 224, 224), np.uint8)
        X[order] = XN[rows[order]]
        np.save(NIH_TEST_IN, X)
        inp = json.loads((fm.OUT / "inputs.json").read_text())
        inp["nih_test"] = str(NIH_TEST_IN)
        (fm.OUT / "inputs.json").write_text(json.dumps(inp, indent=1))
        print("NIH test input", X.shape, flush=True)
    p = fm.FE / "raddino_nih_test.npy"
    if not p.exists():
        Z, _ = fm.pr.extract("raddino", np.load(NIH_TEST_IN, mmap_mode="r"))
        np.save(p, Z)
        print("raddino nih_test", Z.shape, flush=True)
    inputs = {"kermany": (fm.INPUTS["kermany"], False), "vindr_train": (str(c3.VCACHE), False),
              "vindr_test": (fm.INPUTS["vindr_test"], False), "nih_train": (str(kd.NIH_IN), True), "nih_test": (str(NIH_TEST_IN), True)}
    for bb in IMNET:
        for name, (path, up) in inputs.items():
            p = fm.FE / f"imagenet-{bb}_{name}.npy"
            if p.exists():
                continue
            t0 = time.time()
            X = np.load(path, mmap_mode="r") if name != "kermany" else f.get_cache(f.load_split()[0])
            Z = imagenet_extract(bb, X, up)
            assert len(Z) == len(X) and np.isfinite(Z).all()
            np.save(p, Z)
            print(f"imagenet-{bb} {name} {Z.shape} in {time.time() - t0:.0f} s", flush=True)
    print("FEATS DONE", flush=True)


def feats(e, name):
    if e.startswith("imagenet-"):
        return np.load(fm.FE / f"{e}_{name}.npy")
    return fm.feats(e, name)


def global_feats(e, site, split):
    """Features for every row of the three-site index space."""
    Zk, Zv, Zvt, Zn, Znt = (feats(e, n) for n in ("kermany", "vindr_train", "vindr_test", "nih_train", "nih_test"))
    nK, nV = int((site == 0).sum()), len(Zv)
    vt = np.nonzero((site == 1) & (split == "test"))[0]
    gi, gt = kd.nih_train_idx(site, split), nih_test_rows(site, split)
    assert len(Zk) == nK and len(Zvt) == len(vt) and len(Zn) == len(gi) and len(Znt) == len(gt)
    Z = np.zeros((len(site), Zk.shape[1]), np.float32)
    Z[:nK], Z[nK:nK + nV], Z[vt], Z[gi], Z[gt] = Zk, Zv, Zvt, Zn, Znt
    return Z


# ------------------------------------------------------------------------------------------------------------ A1 training
def train_one(exp, seed, fetch, tgt, site, split, atr, ava):
    d = OUT / exp
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"s{seed}.json").exists():
        print("skip", exp, seed, flush=True)
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    rng = np.random.default_rng(seed)
    va = np.nonzero((split == "val") & (site < 2))[0]
    te = np.nonzero(split == "test")[0]
    pos, neg = atr[tgt[atr] != 0], atr[tgt[atr] == 0]
    net, head = f.build(exp)
    net.cuda()
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in hid], "lr": f.LR},
                             {"params": head, "lr": f.LR_HEAD}], weight_decay=f.WD)
    T = torch.tensor(tgt, device="cuda")
    spe = (len(pos) + N_NORMAL) // f.BATCH
    total, warm = f.EPOCHS * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / (total - warm)))))
    scaler = torch.amp.GradScaler("cuda")
    ya = tgt[ava] != 0
    hist, best, t0 = [], (-1.0, -1), time.time()
    for ep in range(f.EPOCHS):
        net.train()
        tr = np.sort(np.r_[pos, rng.choice(neg, N_NORMAL, replace=False)])
        yb = tgt[tr] != 0
        w = np.where(yb, 0.5 / yb.sum(), 0.5 / (~yb).sum()) * len(tr)
        w = torch.tensor(w, dtype=torch.float32, device="cuda")
        order = rng.permutation(len(tr))
        tl = 0.0
        for b in range(spe):
            o = order[b * f.BATCH:(b + 1) * f.BATCH]
            ix = tr[o]
            xb = f.augment(fetch(ix), g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = t2.loss_fn(net(xb), T[torch.from_numpy(ix).cuda()], w[torch.from_numpy(o).cuda()])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        Pa = c3.predict(net, fetch, ava)
        a_auc = f.auc(ya, 1 - Pa[:, 0])
        hist.append({"epoch": ep + 1, "train_loss": tl / spe, "n_train": int(len(tr)), "adult_val_auc": a_auc, "time_s": time.time() - t0})
        if a_auc >= best[0]:
            best = (a_auc, ep + 1)
            best_pa = Pa
            torch.save({k: x.half() if x.is_floating_point() else x for k, x in net.state_dict().items()}, d / f"s{seed}.pt")
        print(f"adult {exp} s{seed} ep{ep + 1} loss {tl / spe:.3f} adult val AUC {a_auc:.4f} ({time.time() - t0:.0f} s)", flush=True)
    sd = torch.load(d / f"s{seed}.pt", map_location="cuda")
    net.load_state_dict({k: x.float() if x.is_floating_point() else x for k, x in sd.items()})
    Pv, Pt = c3.predict(net, fetch, va), c3.predict(net, fetch, te)
    (d / f"s{seed}.json").write_text(json.dumps({
        "arm": "adult", "exp": exp, "seed": seed, "selected_epoch": best[1], "history": hist, "train_time_s": time.time() - t0,
        "adult_val_idx": ava.tolist(), "adult_val_probs": best_pa.tolist(), "val_idx": va.tolist(), "val_probs": Pv.tolist(),
        "test_idx": te.tolist(), "test_probs": Pt.tolist()}))
    del net, opt
    torch.cuda.empty_cache()


def cmd_train(a):
    atr, ava = adult_split()
    XG, XN, tgt, site, split, child, _ = c3.load()
    fetch = c3.Fetch(XG, XN)
    del XG, XN
    torch.backends.cudnn.benchmark = True
    for exp in a.exps.split(","):
        for s in c3.SEEDS:
            train_one(exp, s, fetch, tgt, site, split, atr, ava)
    print("ADULT TRAIN DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ A2 m14
def cmd_m14(a):
    tgt, site, split, child, pid = light()
    XG = load_G224()
    ix = np.nonzero((site < 2) & (split != "train"))[0]  # Kermany / VinDr-PCXR validation and test rows
    j = nh.LABELS.index("Pneumonia")
    (OUT / "m14").mkdir(parents=True, exist_ok=True)
    for name in nh.M14:
        p = OUT / "m14" / f"{name}.npz"
        if p.exists():
            continue
        net = nh.build14(name)
        sd = torch.load(nh.OUT / "m14" / name / "best.pt", map_location="cpu", weights_only=True)
        net.load_state_dict({k: x.float() if x.is_floating_point() else x for k, x in sd.items()})
        net.cuda()
        P = nh.predict14(net, XG, ix)[:, j]
        np.savez(p, idx=ix, score=P)
        print("m14", name, flush=True)
        del net
        torch.cuda.empty_cache()


def load_G224():
    """Kermany + VinDr-PCXR images (first nG rows of the index space) downsampled to 224 (bilinear, antialiased)."""
    import cxr3_followup as fu
    XG = fu.load_G()
    out = np.empty((len(XG), 224, 224), np.uint8)
    for i in range(0, len(XG), 256):
        x = torch.from_numpy(XG[i:i + 256]).unsqueeze(1).cuda().float()
        out[i:i + 256] = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True).round().clamp(0, 255).byte()[:, 0].cpu().numpy()
    return out


def m14_nih_scores(site, split):
    """The 14-label models' saved official-test Pneumonia outputs, mapped to the NIH test rows of the index space."""
    E = nh.entry()
    s = nh.split(E)
    te14 = np.nonzero(s == "test")[0]
    pos14 = {int(r): i for i, r in enumerate(te14)}
    nr = [r for r in csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")) if r["site"] == "nih"]
    n0 = int(np.nonzero(site == 2)[0][0])
    gt = nih_test_rows(site, split)
    take = np.array([pos14[int(nr[i - n0]["nih_row"])] for i in gt])
    j = nh.LABELS.index("Pneumonia")
    return gt, {name: np.load(nh.OUT / "m14" / name / "test_probs.npy")[take, j] for name in nh.M14}


# ------------------------------------------------------------------------------------------------------------ probes
def cmd_probes(a):
    p = OUT / "probes.npz"
    tgt, site, split, child, pid = light()
    atr, ava = adult_split()
    y = tgt != 0
    keep = np.nonzero(split != "train")[0]  # every validation and test row
    trb = np.nonzero(split == "train")[0]
    vkv = np.nonzero((split == "val") & (site < 2))[0]
    wb = c3.weights(tgt, site, trb)
    res = dict(np.load(p, allow_pickle=True)) if p.exists() else {}
    info = json.loads((OUT / "probes.json").read_text()) if (OUT / "probes.json").exists() else {}
    for e in EXTS:
        if f"adult/{e}" in res and f"both/{e}" in res:
            continue
        Z = global_feats(e, site, split)
        wa = np.where(y[atr], 0.5 / y[atr].sum(), 0.5 / (~y[atr]).sum()) * len(atr)
        cand = {C: fm.fit(Z[atr], y[atr], C, wa) for C in fm.CS}
        va_auc = {C: f.auc(y[ava], m.decision_function(Z[ava])) for C, m in cand.items()}
        C = max(va_auc, key=va_auc.get)
        res[f"adult/{e}"] = cand[C].decision_function(Z[keep]).astype(np.float32)
        info[f"adult/{e}"] = {"C": C, "adult_val_auc": va_auc}
        cand = {C: fm.fit(Z[trb], y[trb], C, wb) for C in fm.CS}
        vm = {C: float(np.mean([f.auc(y[vkv][site[vkv] == k], m.decision_function(Z[vkv])[site[vkv] == k]) for k in (0, 1)]))
              for C, m in cand.items()}
        C = max(vm, key=vm.get)
        res[f"both/{e}"] = cand[C].decision_function(Z[keep]).astype(np.float32)
        info[f"both/{e}"] = {"C": C, "val_mean_auc": vm}
        res["keep"] = keep
        np.savez(p, **res)
        (OUT / "probes.json").write_text(json.dumps(info, indent=1))
        print("probe", e, info[f"adult/{e}"]["C"], info[f"both/{e}"]["C"], flush=True)
    print("PROBES DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
NM = {"convnext_tiny-img224": "ConvNeXt-Tiny", "resnet50-img224": "ResNet-50", "resnet34-img224": "ResNet-34",
      "resnet18-img224": "ResNet-18", "resnet18-img112": "ResNet-18, 112 px", "mobilenet_v3_small-img224": "MobileNetV3-Small"}
M14N = {"densenet121-224": "DenseNet-121", "convnext_tiny-224": "ConvNeXt-Tiny", "resnet18-224": "ResNet-18",
        "resnet18-112": "ResNet-18, 112 px", "resnet18-haar1": "ResNet-18, Haar", "mobilenet_v3_small-224": "MobileNetV3-Small",
        "mobilenet_v3_small-112": "MobileNetV3-Small, 112 px", "mobilenet_v3_small-haar1": "MobileNetV3-Small, Haar"}
EN = {"raddino": "RAD-DINO", "gemma": "EmbeddingGemma", "imagenet-convnext_tiny": "ImageNet ConvNeXt-Tiny",
      "imagenet-resnet50": "ImageNet ResNet-50", "imagenet-resnet18": "ImageNet ResNet-18",
      "imagenet-mobilenet_v3_small": "ImageNet MobileNetV3-Small"}


def run_scores(d, exp, n):
    """3-seed ensemble pneumonia probability over the whole index space (validation and test rows filled)."""
    s = np.full(n, np.nan)
    acc = []
    for sd in c3.SEEDS:
        r = json.loads((d / exp / f"s{sd}.json").read_text())
        v = np.full(n, np.nan)
        v[r["val_idx"]] = 1 - np.array(r["val_probs"])[:, 0]
        v[r["test_idx"]] = 1 - np.array(r["test_probs"])[:, 0]
        acc.append(v)
    s[:] = np.mean(acc, 0)
    return s


def model_scores(site, split, n):
    """Scores of every D-094 model over the index space (S) and their descriptions (META)."""
    S, META = {}, {}

    def add(key, train, fam, name, score, indep_nih=True):
        S[key] = score
        META[key] = {"train": train, "family": fam, "name": name, "indep_nih": indep_nih}

    for e in EXPS:
        add(f"adult-cnn/{e}", "adult", "Fine-tuned CNN (pneumonia only, 3 seeds)", NM[e], run_scores(OUT, e, n))
    gt, m14n = m14_nih_scores(site, split)
    for name in nh.M14:
        s = np.full(n, np.nan)
        z = np.load(OUT / "m14" / f"{name}.npz")
        s[z["idx"]] = z["score"]
        s[gt] = m14n[name]
        add(f"adult-m14/{name}", "adult", "14-label NIH model (1 seed)", M14N[name], s)
    for e in EXPS:
        add(f"both-cnn/{e}", "both", "Fine-tuned CNN (3 seeds)", NM[e], run_scores(c3.OUT / "all", e, n))
    for e in kd.STUDENTS:
        add(f"both-kd/{e}", "both", "Distilled from RAD-DINO (3 seeds)", NM[e], run_scores(kd.OUT, e, n), indep_nih=False)
    PR = np.load(OUT / "probes.npz")
    keep = PR["keep"]
    for tr_ in ("adult", "both"):
        for e in EXTS:
            s = np.full(n, np.nan)
            s[keep] = PR[f"{tr_}/{e}"]
            add(f"{tr_}-probe/{e}", tr_, "Frozen backbone + linear probe", EN[e], s, indep_nih=e.startswith("imagenet-"))
    Zg = global_feats("gemma", site, split)
    Tp = np.load(fm.FE / "gemma_text_prompts.npy")
    tj = json.loads((fm.FE / "gemma_text_prompts.json").read_text())
    Zn = Zg / np.maximum(np.linalg.norm(Zg, axis=1, keepdims=True), 1e-12)
    npos = len(tj["pos"])
    add("zeroshot/gemma", "none", "Zero-shot (text prompts)", "EmbeddingGemma", (Zn @ Tp[:npos].T).mean(1) - (Zn @ Tp[npos:].T).mean(1),
        indep_nih=False)
    return S, META


def cmd_report(a):
    tgt, site, split, child, pid = light()
    n = len(tgt)
    y = tgt != 0
    te = np.nonzero(split == "test")[0]
    groups = {"kermany": (te[site[te] == 0], np.nonzero((split == "val") & (site == 0))[0]),
              "vindr": (te[site[te] == 1], np.nonzero((split == "val") & (site == 1))[0]),
              "nih_adult": (te[(site[te] == 2) & ~child[te]], None),
              "nih_child": (te[(site[te] == 2) & child[te]], None)}
    GN = {"kermany": "Kermany test", "vindr": "VinDr-PCXR test", "nih_adult": "NIH adults", "nih_child": "NIH children"}
    S, META = model_scores(site, split, n)

    # NIH patient halves (adults and children separately)
    half = {}
    for g in ("nih_adult", "nih_child"):
        ix = groups[g][0]
        up = np.unique(pid[ix])
        anyp = {u: y[ix][pid[ix] == u].any() for u in up}
        rng = np.random.default_rng(0)
        hp = {}
        for grp in ([u for u in up if anyp[u]], [u for u in up if not anyp[u]]):
            for k, u in enumerate(rng.permutation(np.array(grp, dtype=object))):
                hp[u] = k % 2
        half[g] = np.array([hp[pid[i]] for i in ix])
    boots = {g: (fm.boot_img(y[ix], np.random.default_rng(10 + k)) if g in ("kermany", "vindr")
                 else fm.boot_group(y[ix], pid[ix], np.random.default_rng(10 + k))) for k, (g, (ix, _)) in enumerate(groups.items())}

    R = {"models": META, "results": {}, "halves": {g: [int((half[g] == k).sum()) for k in (0, 1)] for g in half}}
    for key, s in S.items():
        for g, (ix, vix) in groups.items():
            st, yt = s[ix], y[ix]
            assert np.isfinite(st).all(), (key, g)
            B = boots[g]
            rec = {"auc": fm.ci([f.auc(yt[b], st[b]) for b in B], f.auc(yt, st))}
            for t in TARGETS:
                if vix is not None:
                    flag = st >= op.thr_for_sens(s[vix], y[vix], t)
                else:
                    h = half[g]
                    flag = np.zeros(len(ix), bool)
                    for k in (0, 1):
                        flag[h != k] = st[h != k] >= op.thr_for_sens(st[h == k], yt[h == k], t)
                se = lambda i: float(flag[i][yt[i]].mean())
                sp = lambda i: float((~flag[i][~yt[i]]).mean())
                al = np.arange(len(ix))
                rec[str(t)] = {"sens": fm.ci([se(b) for b in B], se(al)), "spec": fm.ci([sp(b) for b in B], sp(al)),
                               "missed": int((~flag[yt]).sum()), "n_pos": int(yt.sum()), "flagged": int(flag[~yt].sum()),
                               "n_neg": int((~yt).sum())}
            R["results"][f"{key}/{g}"] = rec
        print("scored", key, flush=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = f.ROOT / "reports" / f"cxr_adult_child_{stamp}.json"
    js.write_text(json.dumps(R, indent=1))

    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    p_ = lambda x: f"{100 * x[0]:.1f}"
    TRN = {"adult": "Adult alone", "both": "Adult + child", "none": "No training (zero-shot)"}
    cnt = {g: (int(y[ix].sum()), int((~y[ix]).sum())) for g, (ix, _) in groups.items()}
    L = ["# Adult-only vs adult + child training, frozen probes and zero-shot: sensitivity / specificity (D-094)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr_adult_child.py report`. Rules: the script's "
         "docstring, fixed before training. Sensitivity = share of pneumonia images flagged; specificity = share of normal "
         "images cleared. Thresholds set on each test population's own data (Kermany / VinDr-PCXR validation; NIH by a "
         "two-way patient split of the test set). 95% CIs: 2,000 bootstrap resamples (patients for NIH). "
         "\\* = not independent on NIH (built on a foundation model trained on NIH, D-083).", "",
         "Test sets (pneumonia / normal images): " + "; ".join(f"{GN[g]} {cnt[g][0]} / {cnt[g][1]}" for g in groups) + ".", ""]
    order = [k for k in S if META[k]["train"] == "adult"] + [k for k in S if META[k]["train"] == "both"] + ["zeroshot/gemma"]
    for t in (0.95, 0.90):
        L += [f"## Sensitivity / specificity (%) at the {int(round(100 * t))}% sensitivity target", "",
              "| Trained on | Model type | Backbone | " + " | ".join(GN[g] for g in groups) + " |",
              "| --- | --- | --- | " + " | ".join("---" for _ in groups) + " |"]
        for k in order:
            m = META[k]
            cells = []
            for g in groups:
                r = R["results"][f"{k}/{g}"][str(t)]
                star = " *" if g.startswith("nih") and not m["indep_nih"] else ""
                cells.append(f"{p_(r['sens'])} / {p_(r['spec'])}{star}")
            L.append(f"| {TRN[m['train']]} | {m['family']} | {m['name']} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## AUC (%, 95% CI)", "", "| Trained on | Model type | Backbone | " + " | ".join(GN[g] for g in groups) + " |",
          "| --- | --- | --- | " + " | ".join("---" for _ in groups) + " |"]
    for k in order:
        m = META[k]
        L.append(f"| {TRN[m['train']]} | {m['family']} | {m['name']} | " +
                 " | ".join(c(R["results"][f"{k}/{g}"]["auc"]) + (" *" if g.startswith("nih") and not m["indep_nih"] else "") for g in groups) + " |")
    L += ["", "## All targets: sensitivity / specificity with 95% CIs", ""]
    for g in groups:
        L += [f"### {GN[g]}", "", "| Trained on | Model type | Backbone | Target | Sensitivity | Specificity | Missed | Normal flagged |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for k in order:
            m = META[k]
            for t in TARGETS:
                r = R["results"][f"{k}/{g}"][str(t)]
                L.append(f"| {TRN[m['train']]} | {m['family']} | {m['name']} | {int(round(100 * t))}% | {c(r['sens'])} | {c(r['spec'])} | "
                         f"{r['missed']}/{r['n_pos']} | {r['flagged']}/{r['n_neg']} |")
        L.append("")
    md = js.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "feats", "train", "m14", "probes", "report"])
    ap.add_argument("--exps", default=",".join(EXPS))
    a = ap.parse_args()
    {"split": cmd_split, "feats": cmd_feats, "train": cmd_train, "m14": cmd_m14, "probes": cmd_probes, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

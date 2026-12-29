"""Which pretrained features separate VinDr-PCXR pneumonia from normal? Linear probes on 5 grouped CV folds (D-062).

Owner's go-ahead 2026-12-21 ("Go ahead with 1, 2, 3"): (1) a 5-fold split of the VinDr-PCXR training split, (2) download
the RAD-DINO and TorchXRayVision weights into models/, (3) compare ImageNet, TorchXRayVision and RAD-DINO features.
Rules fixed before any probe was run:

Data   VinDr-PCXR official TRAINING split, primary set only (pneumonia = "Pneumonia" or "Brocho-pneumonia"; normal = "No
       finding"; 915 / 5,143). The official TEST split is not touched. Preparation as D-058 (0.5-99.5 percentile stretch,
       448 x 448, polarity auto-fixed by correlation with the mean Kermany image; must reproduce the 13 D-058 flips).
Folds  5 folds, sklearn StratifiedGroupKFold (shuffle, seed 0), stratified by label x radiologist; near-identical images
       (pHash Hamming <= 10 and 64 x 64 thumbnail r >= 0.98, the D-038 rule) share a group. Written once to
       runs/pcxr/vindr_probe/folds_v1.csv (restricted image IDs, so under runs/).
Features (frozen; one forward pass, fp16 autocast; nothing is fine-tuned)
       imagenet-convnext_tiny, imagenet-resnet50, imagenet-densenet121   torchvision ImageNet weights, 224 px
       imagenet-dinov2_small            DINOv2 ViT-S/14 (natural images, self-supervised), 224 px, CLS + mean patch token
       kermany-convnext_tiny            the D-040 Kermany fine-tuned ConvNeXt-Tiny, seed 0, 224 px (reference)
       xrv-densenet121-all              TorchXRayVision DenseNet-121, 8 adult CXR datasets, 224 px
       xrv-densenet121-rsna             TorchXRayVision DenseNet-121, RSNA Pneumonia Challenge only, 224 px
       xrv-resnet50-all                 TorchXRayVision ResNet-50, 512 px (upsampled from the 448 cache); its training
                                        data include adult VinDr-CXR (same group/country as VinDr-PCXR), which may favour it
       raddino                          RAD-DINO ViT-B/14 (microsoft/rad-dino, chest radiographs), 518 px (upsampled from
                                        448), CLS + mean patch token
Probe  For each outer fold: StandardScaler + L2 logistic regression; C from {0.001, 0.01, 0.1, 1} by inner 4-fold grouped
       CV AUC on the training folds only. Out-of-fold scores are pooled over the 5 folds.
Metrics  Primary: pooled out-of-fold AUC, 95% bootstrap CI over groups (2,000 resamples, stratified by label).
       Paired differences (same resamples): xrv-densenet121-all minus imagenet-densenet121 (same architecture, chest vs
       natural pretraining); raddino minus imagenet-dinov2_small (both DINOv2-style self-supervised ViTs; note ViT-B vs
       ViT-S); best chest-pretrained minus best ImageNet. Secondary: per-fold AUC mean and SD; zero-shot AUC of the
       TorchXRayVision 'all' model's own Pneumonia, Consolidation and Infiltration outputs (no training at all).
Caveat  Frozen features with a linear probe measure what the features contain, not what fine-tuning would reach.
       VinDr-PCXR labels vary by radiologist, which caps every AUC.

    python scripts/pcxr_vindr_probe.py cache     # decode the training primary set (about 30 min)
    python scripts/pcxr_vindr_probe.py folds     # write folds_v1.csv (refuses to overwrite)
    python scripts/pcxr_vindr_probe.py weights   # download RAD-DINO + TorchXRayVision weights into models/
    python scripts/pcxr_vindr_probe.py features  # one .npy per extractor under runs/pcxr/vindr_probe/feats/
    python scripts/pcxr_vindr_probe.py report    # reports/pcxr_vindr_probe_<stamp>.md/.json (aggregates only)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_external_vindr as v  # noqa: E402
import pcxr_finetune as f  # noqa: E402  (sets TORCH_HOME / HF_HOME to models/)
import pcxr_twosite as t2  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = f.ROOT
OUT = ROOT / "runs" / "pcxr" / "vindr_probe"
FOLDS = OUT / "folds_v1.csv"
XRV_DIR = ROOT / "models" / "xrv"
HF_DIR = ROOT / "models" / "hf" / "hub"
RADDINO = "microsoft/rad-dino"
EXTRACTORS = ("imagenet-convnext_tiny", "imagenet-resnet50", "imagenet-densenet121", "imagenet-dinov2_small",
              "kermany-convnext_tiny", "xrv-densenet121-all", "xrv-densenet121-rsna", "xrv-resnet50-all", "raddino",
              "embeddinggemma-biomed")  # the last added 2026-12-22 (D-068); its features come from pcxr_vindr_gemma.py
CHEST = ("xrv-densenet121-all", "xrv-densenet121-rsna", "xrv-resnet50-all", "raddino", "embeddinggemma-biomed")
IMNET = ("imagenet-convnext_tiny", "imagenet-resnet50", "imagenet-densenet121", "imagenet-dinov2_small")
CS = (0.001, 0.01, 0.1, 1.0)


# ------------------------------------------------------------------------------------------------------------ cache
def cmd_cache(a):
    meta_p = OUT / "meta.json"
    if meta_p.exists():
        print("cache exists:", meta_p)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    tmpl = t2.kermany_template()
    rows = t2.vlabels("train")
    X, meta = [], []
    t0 = time.time()
    for i, r in enumerate(rows):
        im, m = v.decode(t2.VROOT / t2.TRAIN_DIR / f"{r['image_id']}.dicom")
        x = im["stretch"]
        c = t2.corr(x, tmpl)
        if c < 0:
            x = 255 - x
        X.append(x)
        meta.append({**r, "age": m.get("age"), "polarity_auto_fixed": c < 0})
        if (i + 1) % 1000 == 0:
            print(i + 1, "decoded", f"{time.time() - t0:.0f} s", flush=True)
    old = {m["image_id"] for m in json.loads((t2.OUT / "meta_train.json").read_text())["images"] if m["polarity_auto_fixed"]}
    new = {m["image_id"] for m in meta if m["polarity_auto_fixed"]}
    assert old == new, f"polarity flips differ from D-058: {len(old ^ new)}"
    np.save(OUT / "cache_train_stretch448.npy", np.stack(X))
    meta_p.write_text(json.dumps(meta))
    print(f"cached {len(meta)}; polarity flips {len(new)} (same as D-058); {time.time() - t0:.0f} s")


def load():
    meta = json.loads((OUT / "meta.json").read_text())
    return np.load(OUT / "cache_train_stretch448.npy", mmap_mode="r"), meta


# ------------------------------------------------------------------------------------------------------------ folds
def cmd_folds(a):
    if FOLDS.exists():
        sys.exit(f"{FOLDS} exists; the folds are fixed")
    from sklearn.model_selection import StratifiedGroupKFold
    X, meta = load()
    h, th = t2.phash_thumbs(X)
    within, _ = t2.near_pairs(h, th, h, th, same=True)
    parent = list(range(len(h)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j, _ in within:
        parent[find(i)] = find(j)
    groups = np.array([find(i) for i in range(len(h))])
    rads = sorted({m["rad"] for m in meta})
    strat = np.array([int(m["pos"]) * 10 + rads.index(m["rad"]) for m in meta])
    fold = np.full(len(meta), -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(meta)), strat, groups)):
        fold[te] = k
    assert (fold >= 0).all()
    with open(FOLDS, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "label", "rad", "group", "fold"])
        for m, g, k in zip(meta, groups, fold):
            w.writerow([m["image_id"], "pneumonia" if m["pos"] else "normal", m["rad"], int(g), int(k)])
    pos = np.array([m["pos"] for m in meta])
    print(f"near-identical pairs {len(within)}; groups with >1 image {int((np.bincount(np.unique(groups, return_inverse=True)[1]) > 1).sum())}")
    for k in range(5):
        print(f"fold {k}: pneumonia {int((pos & (fold == k)).sum())}, normal {int((~pos & (fold == k)).sum())}")
    print("written", FOLDS)


# ------------------------------------------------------------------------------------------------------------ weights
def xrv_model(name):
    import torchxrayvision as xrv
    XRV_DIR.mkdir(parents=True, exist_ok=True)
    if name.startswith("resnet50"):
        return xrv.models.ResNet(weights=name, cache_dir=str(XRV_DIR))
    return xrv.models.DenseNet(weights=name, cache_dir=str(XRV_DIR))


def raddino():
    from transformers import AutoModel
    import json as _j
    from huggingface_hub import hf_hub_download
    cfg = _j.loads(Path(hf_hub_download(RADDINO, "preprocessor_config.json", cache_dir=str(HF_DIR))).read_text())
    return AutoModel.from_pretrained(RADDINO, cache_dir=str(HF_DIR), use_safetensors=True), cfg


def cmd_weights(a):
    for n in ("densenet121-res224-all", "densenet121-res224-rsna", "resnet50-res512-all"):
        xrv_model(n)
        print("xrv", n, "ok")
    m, cfg = raddino()
    print("rad-dino ok:", sum(p.numel() for p in m.parameters()) / 1e6, "M params; preprocessor", cfg)


# ------------------------------------------------------------------------------------------------------------ features
def batches(X, bs):
    for i in range(0, len(X), bs):
        yield torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).unsqueeze(1).cuda().float().div_(255)  # N,1,448,448 in [0,1]


@torch.no_grad()
def extract(name, X):
    out, extra = [], []
    ac = torch.autocast("cuda", dtype=torch.float16)
    if name.startswith(("imagenet-", "kermany-")):
        bb = name.split("-", 1)[1]
        net, _ = f.build(f"{bb}-img224")
        if name.startswith("kermany-"):
            net.load_state_dict(torch.load(f.RUNS / f"{bb}-img224" / "s0.pt", map_location="cpu", weights_only=True))
        net = net.cuda().eval()
        if bb == "dinov2_small":
            for x in batches(X, 64):
                with ac:
                    tok = net.m.forward_features(net.fe(x)).float()
                p0 = net.m.num_prefix_tokens
                out.append(torch.cat([tok[:, 0], tok[:, p0:].mean(1)], 1).cpu())
        else:
            lin = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-1]
            store = []
            hk = lin.register_forward_hook(lambda m, i, o: store.append(i[0].float().cpu()))
            for x in batches(X, 64):
                with ac:
                    net(x)
            hk.remove()
            out = store
    elif name.startswith("xrv-"):
        arch, ds = name[4:].rsplit("-", 1)
        res = 512 if arch == "resnet50" else 224
        net = xrv_model(f"{arch}-res{res}-{ds}").cuda().eval()
        labs = list(net.pathologies)
        for x in batches(X, 32):
            x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False, antialias=res < 448)
            x = (x * 2 - 1) * 1024  # xrv convention: [-1024, 1024]
            with ac:
                z = (net.features(x) if arch == "resnet50" else net.features2(x)).float()
            if ds == "all" and arch == "densenet121":
                extra.append(net(x.float()).float().cpu())  # the model's own pathology outputs (fp32)
            out.append(z.cpu())
        if extra:
            np.save(OUT / "feats" / "xrv-densenet121-all_outputs.npy", torch.cat(extra).numpy())
            (OUT / "feats" / "xrv-densenet121-all_outputs.json").write_text(json.dumps(labs))
    elif name == "raddino":
        net, cfg = raddino()
        net = net.cuda().eval()
        size = cfg.get("crop_size", cfg.get("size"))
        size = size.get("height", size.get("shortest_edge")) if isinstance(size, dict) else size
        mean = torch.tensor(cfg["image_mean"], device="cuda").view(1, 3, 1, 1)
        std = torch.tensor(cfg["image_std"], device="cuda").view(1, 3, 1, 1)
        for x in batches(X, 16):
            x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
            x = (x.expand(-1, 3, -1, -1) - mean) / std
            with ac:
                hs = net(pixel_values=x).last_hidden_state.float()
            out.append(torch.cat([hs[:, 0], hs[:, 1:].mean(1)], 1).cpu())
        extra = [f"input {size} px, mean {cfg['image_mean']}, std {cfg['image_std']}"]
    elif name == "embeddinggemma-biomed":
        raise SystemExit("embeddinggemma-biomed features come from scripts/pcxr_vindr_gemma.py in the AI-ML-gemma env")
    else:
        raise ValueError(name)
    del net
    torch.cuda.empty_cache()
    return torch.cat(out).numpy().astype(np.float32), extra


def cmd_features(a):
    X, meta = load()
    (OUT / "feats").mkdir(exist_ok=True)
    for name in (a.only.split(",") if a.only else EXTRACTORS):
        p = OUT / "feats" / f"{name}.npy"
        if p.exists():
            print("exists", name)
            continue
        t0 = time.time()
        Z, extra = extract(name, X)
        assert len(Z) == len(meta) and np.isfinite(Z).all(), name
        np.save(p, Z)
        print(f"{name}: {Z.shape} in {time.time() - t0:.0f} s", extra if isinstance(extra, list) and extra and isinstance(extra[0], str) else "", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def probe(Z, pos, fold, groups):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s, chosen = np.zeros(len(pos)), []
    for k in range(5):
        tr, te = np.nonzero(fold != k)[0], np.nonzero(fold == k)[0]
        best = (-1, None)
        for C in CS:
            inner = []
            for itr, iva in StratifiedGroupKFold(4, shuffle=True, random_state=k).split(Z[tr], pos[tr], groups[tr]):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(Z[tr][itr], pos[tr][itr])
                inner.append(f.auc(pos[tr][iva], m.decision_function(Z[tr][iva])))
            if np.mean(inner) > best[0]:
                best = (np.mean(inner), C)
        chosen.append(best[1])
        m = make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=5000)).fit(Z[tr], pos[tr])
        s[te] = m.decision_function(Z[te])
    return s, chosen


def cmd_report(a):
    from sklearn.metrics import roc_auc_score
    rows = list(csv.DictReader(open(FOLDS, newline="")))
    meta = json.loads((OUT / "meta.json").read_text())
    assert [r["image_id"] for r in rows] == [m["image_id"] for m in meta]
    pos = np.array([r["label"] == "pneumonia" for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])
    groups = np.array([int(r["group"]) for r in rows])
    S, R = {}, {"n": [int(pos.sum()), int((~pos).sum())], "extractors": {}}
    for name in EXTRACTORS:
        p = OUT / "feats" / f"{name}.npy"
        if not p.exists():
            continue
        t0 = time.time()
        Z = np.load(p)
        s, chosen = probe(Z, pos, fold, groups)
        S[name] = s
        R["extractors"][name] = {"dim": int(Z.shape[1]), "C": chosen,
                                 "fold_auc": [f.auc(pos[fold == k], s[fold == k]) for k in range(5)]}
        print(name, f"{roc_auc_score(pos, s):.4f}", f"{time.time() - t0:.0f} s", flush=True)
    zs = {}
    po = OUT / "feats" / "xrv-densenet121-all_outputs.npy"
    if po.exists():
        O, labs = np.load(po), json.loads((OUT / "feats" / "xrv-densenet121-all_outputs.json").read_text())
        for n in ("Pneumonia", "Consolidation", "Infiltration", "Lung Opacity"):
            if n in labs:
                zs[f"zero-shot xrv {n}"] = O[:, labs.index(n)]
    # bootstrap over groups, stratified by label (a group takes the label of its first member)
    ug, inv = np.unique(groups, return_inverse=True)
    glab = np.array([pos[np.nonzero(inv == i)[0][0]] for i in range(len(ug))])
    mem = [np.nonzero(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(0)
    B = []
    for _ in range(2000):
        gi = np.concatenate([rng.choice(np.nonzero(glab == c)[0], (glab == c).sum()) for c in (True, False)])
        B.append(np.concatenate([mem[i] for i in gi]))
    allsc = {**S, **zs}
    boot = {n: np.array([f.auc(pos[b], sc[b]) for b in B]) for n, sc in allsc.items()}
    for n, sc in allsc.items():
        a_ = f.auc(pos, sc)
        lo, hi = np.percentile(boot[n], (2.5, 97.5))
        (R["extractors"].setdefault(n, {}))["auc"] = [a_, float(lo), float(hi)]
    best_im = max((n for n in IMNET if n in S), key=lambda n: R["extractors"][n]["auc"][0], default=None)
    best_ch = max((n for n in CHEST if n in S), key=lambda n: R["extractors"][n]["auc"][0], default=None)
    pairs = [("xrv-densenet121-all", "imagenet-densenet121"), ("raddino", "imagenet-dinov2_small"),
             ("embeddinggemma-biomed", "raddino")]
    if best_im and best_ch:
        pairs.append((best_ch, best_im))
    R["paired"] = {}
    for x, y in pairs:
        if x in S and y in S:
            d = boot[x] - boot[y]
            R["paired"][f"{x} minus {y}"] = [f.auc(pos, S[x]) - f.auc(pos, S[y]), *map(float, np.percentile(d, (2.5, 97.5)))]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (v.REPORTS / f"pcxr_vindr_probe_{stamp}.json").write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    L = ["# VinDr-PCXR: which pretrained features separate pneumonia from normal? (D-062)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_vindr_probe.py report`. Rules: the script's "
         f"docstring, fixed before any probe was run. Data: VinDr-PCXR official training split, primary set ({R['n'][0]} "
         f"pneumonia / {R['n'][1]} normal); the official test split was not used. Frozen features, linear probe, 5 grouped "
         "folds; pooled out-of-fold AUC with 95% bootstrap CIs over near-duplicate groups.", "",
         "| Features | Pretraining | Dim | Out-of-fold AUC (95% CI) | Per-fold AUC, mean (SD) | C chosen per fold |",
         "| --- | --- | --- | --- | --- | --- |"]
    PRE = {"imagenet": "ImageNet", "kermany": "ImageNet + Kermany fine-tuning", "xrv": "adult chest X-rays (TorchXRayVision)",
           "raddino": "chest X-rays, self-supervised (RAD-DINO)",
           "embeddinggemma": "biomedical images + text, incl. adult CXR (EmbeddingGemma for Biomedicine)"}
    for n in sorted(S, key=lambda n: -R["extractors"][n]["auc"][0]):
        e = R["extractors"][n]
        pre = PRE[n.split("-")[0]] + (", RSNA pneumonia only" if n.endswith("rsna") else "")
        if n == "imagenet-dinov2_small":
            pre = "natural images, self-supervised (DINOv2)"
        L.append(f"| {n} | {pre} | {e['dim']} | {c(e['auc'])} | {100 * np.mean(e['fold_auc']):.1f} ({100 * np.std(e['fold_auc']):.1f}) | "
                 f"{', '.join(map(str, e['C']))} |")
    if zs:
        L += ["", "Zero-shot (no training on VinDr-PCXR): TorchXRayVision 'all' model's own output used as the score.", "",
              "| Output | AUC (95% CI) |", "| --- | --- |"]
        L += [f"| {n.replace('zero-shot xrv ', '')} | {c(R['extractors'][n]['auc'])} |" for n in zs]
    L += ["", "## Paired differences (same bootstrap resamples)", "", "| Comparison | AUC difference [95% CI] |", "| --- | --- |"]
    L += [f"| {k} | {100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}] |" for k, x in R["paired"].items()]
    L += ["", "Caveats: frozen features and a linear probe measure what the features contain, not what fine-tuning would "
          "reach. VinDr-PCXR labels vary by radiologist. RAD-DINO and xrv-resnet50 inputs were upsampled from the 448-px cache. "
          "RAD-DINO (ViT-B) is larger than the DINOv2 control (ViT-S)."]
    (v.REPORTS / f"pcxr_vindr_probe_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(v.REPORTS / f"pcxr_vindr_probe_{stamp}.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "folds", "weights", "features", "report"])
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    {"cache": cmd_cache, "folds": cmd_folds, "weights": cmd_weights, "features": cmd_features, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

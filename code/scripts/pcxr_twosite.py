"""Two-hospital training for pediatric pneumonia: Kermany (Guangzhou) + VinDr-PCXR (Hanoi) (D-058).
Rules fixed before any model was trained (owner's request 2026-12-21: "go ahead with the two-hospital training. Make sure
there is an appropriate train-valid-test split").

Split (written once to runs/pcxr/twosite/split_v1.csv; VinDr-PCXR is restricted data, so the split stays under runs/)
  Kermany     the clean split v2 unchanged: train 4,181 / val 572 / test 618 (patient-grouped, D-038).
  VinDr-PCXR  train: the official training split, primary-set images only (pneumonia = "Pneumonia" or
              "Brocho-pneumonia"; normal = "No finding"; other images are not used). 85% train / 15% val, stratified by
              label x radiologist, random seed 0. No patient IDs exist, so near-identical images (64-bit difference hash,
              Hamming distance <= 3) are grouped and kept on one side; any training image that near-matches an official
              test image is dropped.
              test: the official test split, primary set (170 pneumonia / 907 normal), as in D-053.
  Neither test set is used for training, epoch selection, thresholds or any choice below. Caveat: the VinDr-PCXR test
  set was scored once before (D-056, Kermany-only models) and its failure analysis motivated this experiment, so it is
  an internal test for the second hospital, not an untouched external test. No third hospital is available.

Images  Kermany: the existing 448 x 448 cache. VinDr-PCXR: the D-053 preparation (0.5-99.5 percentile stretch, MONOCHROME1
        inverted, 448 x 448). Polarity: a training image is inverted if its correlation with the mean Kermany training
        image is negative (this rule matched the owner's eye check on the test set exactly, 4 of 4, D-056).
Task    Three-class head (normal / bacterial / viral) as before. Kermany images use their three-class label. VinDr-PCXR has
        no bacterial/viral labels, so a pneumonia image is scored by the probability of either pneumonia class
        (loss -log(p_bacterial + p_viral)); a normal image by -log(p_normal). Score = 1 - p_normal.
Weights Each site contributes half of the loss: Kermany normal 1/4, bacterial 1/8, viral 1/8; VinDr-PCXR normal 1/4,
        pneumonia 1/4 (per-image weights proportional to these shares). The VinDr-only arm: normal 1/2, pneumonia 1/2.
Recipe  As D-040 (AdamW, cosine, 20 epochs, augmentation, batch 32, ImageNet start). Epoch selection: highest mean of the
        per-site validation pneumonia-vs-normal AUCs (VinDr-only arm: VinDr-PCXR validation AUC).
Models  ConvNeXt-Tiny 224, ResNet-50 224, ResNet-18 112, MobileNetV3-Small 224; seeds 0-2; arms "twosite" and
        "vindr" (VinDr-PCXR only). The Kermany-only arm is the existing D-040 models, unchanged.
Thresholds  Attention tier: 99%-sensitivity threshold on the pooled validation set of the arm's own training sites (one
        threshold for both hospitals); site-specific validation thresholds are reported as secondary.
Primary (ConvNeXt-Tiny, 3-seed ensembles, pneumonia-vs-normal AUC, paired bootstrap over images, 2,000 resamples)
  Q1  VinDr-PCXR test: two-site minus Kermany-only. "Improves" if the CI lower bound > 0.
  Q2  Kermany test: two-site minus Kermany-only. "Holds" if the CI lower bound > -1.0 point.
  Q3  VinDr-PCXR test: two-site minus VinDr-only. "Kermany data helps" if lower bound > 0; "hurts" if upper bound < 0;
      otherwise "no clear effect".
  Q4  One pooled threshold, attention tier: "holds" if sensitivity >= 95% and specificity >= 50% at both hospitals.
Secondary  the other three models; argmax metrics; site-specific thresholds; bacterial-vs-viral AUC on Kermany; AUC by
        VinDr-PCXR radiologist and age band.

Amendment 2026-12-21, before any training: the near-duplicate rule above (64-bit difference hash, Hamming <= 3) was far
too loose for chest radiographs: it linked 56,569 pairs, dropped 2,855 of 6,058 training images as near a test image and
left validation (1,405) almost as large as training (1,798). split_v1.csv is kept as a record. split_v2.csv uses the rule
validated by eye in the Kermany cleaning (D-038): perceptual-hash (pHash) Hamming <= 10 as candidates, confirmed by
Pearson r >= 0.98 between 64 x 64 thumbnails. Training uses split_v2.csv.

    python scripts/pcxr_twosite.py cache    # decode + polarity-check the VinDr-PCXR training images; near-duplicate check
    python scripts/pcxr_twosite.py split    # write runs/pcxr/twosite/split_v2.csv (refuses to overwrite)
    python scripts/pcxr_twosite.py train [--arms twosite,vindr] [--exps ...] [--seeds 0,1,2]
    python scripts/pcxr_twosite.py report   # reports/pcxr_twosite_<stamp>.md (+ .json), aggregates only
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
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = f.ROOT
OUT = ROOT / "runs" / "pcxr" / "twosite"
VROOT = ROOT / "datasets" / "VinDr-PCXR"
TRAIN_DIR = Path("physionet.org/files/vindr-pcxr/1.0.0/train")
EXPS = ("convnext_tiny-img224", "resnet50-img224", "resnet18-img112", "mobilenet_v3_small-img224")
SPLIT = "split_v2.csv"
PH_MAX, R_MIN = 10, 0.98  # D-038 near-duplicate rule
ARMS, SEEDS, VAL_FRAC, HAMMING, HEAD = ("twosite", "vindr"), (0, 1, 2), 0.15, 3, "convnext_tiny-img224"
N_BOOT = 2000


# ------------------------------------------------------------------------------------------------------------ helpers
def vlabels(split):
    with open(VROOT / f"image_labels_{split}.csv", newline="") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda x: x["image_id"])
    has = lambda r, *n: any(float(r[k]) == 1 for k in n)
    out = []
    for r in rows:
        pos, nor = has(r, "Pneumonia", "Brocho-pneumonia"), has(r, "No finding")
        assert not (pos and nor)
        if pos or nor:
            out.append({"image_id": r["image_id"], "pos": bool(pos), "rad": r["rad_ID"]})
    return out


def kermany_template():
    rows, y, split, _ = f.load_split()
    X = f.get_cache(rows)
    from PIL import Image
    small = lambda a: np.asarray(Image.fromarray(a).resize((64, 64), Image.BILINEAR), np.float32)
    tr = np.nonzero(split == "train")[0]
    m = np.mean([small(X[i]) for i in tr[:: max(1, len(tr) // 1000)]], 0)
    return (m - m.mean()) / m.std()


def corr(img, tmpl):
    from PIL import Image
    a = np.asarray(Image.fromarray(np.asarray(img, np.uint8)).resize((64, 64), Image.BILINEAR), np.float32)
    a = (a - a.mean()) / (a.std() + 1e-6)
    return float((a * tmpl).mean())


def dhash(img):
    from PIL import Image
    a = np.asarray(Image.fromarray(np.asarray(img, np.uint8)).resize((9, 8), Image.BILINEAR), np.int16)
    bits = (a[:, 1:] > a[:, :-1]).ravel()
    return int(np.packbits(bits).view(">u8")[0])


def hamming(a, b):
    x = np.bitwise_xor(a[:, None], b[None, :])
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


# ------------------------------------------------------------------------------------------------------------ cache
def cmd_cache(a):
    meta_p = OUT / "meta_train.json"
    if meta_p.exists():
        print("cache exists:", meta_p)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    tmpl = kermany_template()
    rows = vlabels("train")
    X, meta, bad = [], [], []
    t0 = time.time()
    for i, r in enumerate(rows):
        try:
            im, m = v.decode(VROOT / TRAIN_DIR / f"{r['image_id']}.dicom")
        except Exception as e:
            bad.append(f"{r['image_id']}: {str(e)[:120]}")
            continue
        x = im["stretch"]
        c = corr(x, tmpl)
        if c < 0:
            x = 255 - x
        X.append(x)
        meta.append({**r, **m, "corr": c, "polarity_auto_fixed": c < 0, "dhash": dhash(x)})
        if (i + 1) % 500 == 0:
            print(i + 1, "decoded", f"{time.time() - t0:.0f} s", flush=True)
    if bad:
        sys.exit(f"{len(bad)} unreadable, nothing written: {bad[:3]}")
    np.save(OUT / "cache_train_stretch448.npy", np.stack(X))
    # test hashes, from the D-056 cache (with the owner's polarity fix)
    tmeta, _ = v.load_meta()
    XT = np.load(v.OUT / "cache_stretch448.npy", mmap_mode="r")
    test_hash = [dhash(XT[j]) for j in range(len(XT))]
    meta_p.write_text(json.dumps({"images": meta, "test_dhash": dict(zip([m["image_id"] for m in tmeta], test_hash))}))
    fixed = [m for m in meta if m["polarity_auto_fixed"]]
    print(f"cached {len(meta)} training images; polarity auto-fixed {len(fixed)}; {time.time() - t0:.0f} s")
    if fixed:  # contact sheet of the auto-fixed images, for the owner to look at (stays under runs/)
        from PIL import Image, ImageDraw
        idx = {m["image_id"]: k for k, m in enumerate(meta)}
        tiles = []
        for m in fixed[:64]:
            t = Image.fromarray(X[idx[m["image_id"]]][::2, ::2])
            ImageDraw.Draw(t).text((4, 4), str(len(tiles) + 1), fill=255)
            tiles.append(np.asarray(t))
        while len(tiles) % 8:
            tiles.append(np.zeros((224, 224), np.uint8))
        Image.fromarray(np.vstack([np.hstack(tiles[s:s + 8]) for s in range(0, len(tiles), 8)])).save(OUT / "sheet_polarity_fixed.png")
        print("sheet:", OUT / "sheet_polarity_fixed.png")


# ------------------------------------------------------------------------------------------------------------ split
def phash_thumbs(X):
    import imagehash
    from PIL import Image
    ph, th = [], []
    for x in X:
        g = Image.fromarray(np.asarray(x, np.uint8))
        ph.append(int(str(imagehash.phash(g)), 16))
        t = np.asarray(g.resize((64, 64), Image.BILINEAR), np.float32).ravel()
        th.append((t - t.mean()) / (t.std() + 1e-6))
    return np.array(ph, dtype=np.uint64), np.stack(th)


def near_pairs(ha, ta, hb, tb, same=False):
    """(i, j, r) with pHash Hamming <= PH_MAX and thumbnail r >= R_MIN."""
    out, rs = [], []
    for s in range(0, len(ha), 500):
        d = hamming(ha[s:s + 500], hb)
        for i, j in zip(*np.nonzero(d <= PH_MAX)):
            i = s + i
            if same and i >= j:
                continue
            r = float(ta[i] @ tb[j] / ta.shape[1])
            rs.append(r)
            if r >= R_MIN:
                out.append((i, j, r))
    return out, rs


def cmd_split(a):
    p = OUT / SPLIT
    if p.exists():
        sys.exit(f"{p} exists; the split is fixed")
    M = json.loads((OUT / "meta_train.json").read_text())
    meta = M["images"]
    tmeta0, _ = v.load_meta()
    tm0 = v.masks(tmeta0)
    XTr = np.load(OUT / "cache_train_stretch448.npy", mmap_mode="r")
    XTe = np.load(v.OUT / "cache_stretch448.npy", mmap_mode="r")
    keep_t = np.nonzero(tm0["pos"] | tm0["normal"])[0]
    h, tt = phash_thumbs(XTr)
    ht, ttt = phash_thumbs(XTe[keep_t])
    cross, rc = near_pairs(h, tt, ht, ttt)
    within, rw = near_pairs(h, tt, h, tt, same=True)
    near_test = np.zeros(len(h), bool)
    near_test[[i for i, _, _ in cross]] = True
    print(f"pHash candidates: train-test {len(rc)}, within train {len(rw)}; confirmed (r >= {R_MIN}): "
          f"train-test {len(cross)}, within train {len(within)}")
    parent = list(range(len(h)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pairs = len(within)
    for i, j, _ in within:
        parent[find(i)] = find(j)
    groups = np.array([find(i) for i in range(len(h))])
    rng = np.random.default_rng(0)
    keep = ~near_test
    split = np.array(["train"] * len(h), dtype=object)
    for lab in (True, False):
        for rad in sorted({m["rad"] for m in meta}):
            ix = [i for i, m in enumerate(meta) if keep[i] and m["pos"] == lab and m["rad"] == rad]
            gs = list(dict.fromkeys(groups[ix]))
            rng.shuffle(gs)
            n_val, got = round(VAL_FRAC * len(ix)), 0
            for g in gs:
                if got >= n_val:
                    break
                mem = [i for i in ix if groups[i] == g]
                split[mem] = "val"
                got += len(mem)
    # a group must not straddle train and val (groups can mix labels/radiologists): move stragglers to val's side
    for g in set(groups):
        mem = np.nonzero((groups == g) & keep)[0]
        if len(set(split[mem])) > 1:
            split[mem] = "val"
    split[~keep] = "dropped"
    rows, y, ks, _ = f.load_split()
    tmeta, _ = v.load_meta()
    tm = v.masks(tmeta)
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "key", "label", "split"])
        for r, yy, s in zip(rows, y, ks):
            w.writerow(["kermany", r["path"], int(yy), s])
        for m, s in zip(meta, split):
            w.writerow(["vindr_train", m["image_id"], "pneumonia" if m["pos"] else "normal", s])
        for m, pos_, nor in zip(tmeta, tm["pos"], tm["normal"]):
            if pos_ or nor:
                w.writerow(["vindr_test", m["image_id"], "pneumonia" if pos_ else "normal", "test"])
    lab = np.array([m["pos"] for m in meta])
    print(f"near-identical pairs within VinDr train: {pairs}; groups with >1 image: "
          f"{sum(np.bincount(np.unique(groups, return_inverse=True)[1]) > 1)}; dropped (near a test image): {int(near_test.sum())}")
    for s in ("train", "val", "dropped"):
        print(f"VinDr {s}: pneumonia {int((lab & (split == s)).sum())}, normal {int((~lab & (split == s)).sum())}")
    print("written", p)


def load_twosite():
    rows = list(csv.DictReader(open(OUT / SPLIT, newline="")))
    K = [r for r in rows if r["site"] == "kermany"]
    krows, ky, ksplit, _ = f.load_split()
    assert [r["key"] for r in K] == [r["path"] for r in krows]
    XK = f.get_cache(krows)
    M = json.loads((OUT / "meta_train.json").read_text())["images"]
    XV = np.load(OUT / "cache_train_stretch448.npy")
    vt = [r for r in rows if r["site"] == "vindr_train"]
    assert [r["key"] for r in vt] == [m["image_id"] for m in M]
    tmeta, _ = v.load_meta()
    XT = np.load(v.OUT / "cache_stretch448.npy")
    tix = {m["image_id"]: i for i, m in enumerate(tmeta)}
    te = [r for r in rows if r["site"] == "vindr_test"]
    X = np.concatenate([XK, XV, XT[[tix[r["key"]] for r in te]]])
    # target: 0 normal, 1 bacterial, 2 viral, 3 pneumonia of unknown type; site 0 Kermany, 1 VinDr
    tgt = np.r_[ky, [3 if r["label"] == "pneumonia" else 0 for r in vt], [3 if r["label"] == "pneumonia" else 0 for r in te]]
    site = np.r_[np.zeros(len(K), int), np.ones(len(vt) + len(te), int)]
    split = np.r_[ksplit, [r["split"] for r in vt], ["test"] * len(te)]
    rad = np.r_[[""] * len(K), [m["rad"] for m in M], [r_ for r_ in (rad_of(tmeta, tix, r["key"]) for r in te)]]
    age = np.r_[[np.nan] * len(K), [np.nan if m["age"] is None else m["age"] for m in M],
                [np.nan if tmeta[tix[r["key"]]]["age"] is None else tmeta[tix[r["key"]]]["age"] for r in te]]
    return X, tgt, site, split, {"rad": rad, "age": age, "test_keys": [r["key"] for r in te], "tmeta_idx": [tix[r["key"]] for r in te]}


_RAD = {}


def rad_of(tmeta, tix, key):
    if not _RAD:
        with open(VROOT / "image_labels_test.csv", newline="") as fh:
            _RAD.update({x["image_id"]: x["rad_ID"] for x in csv.DictReader(fh)})
    return _RAD[key]


# ------------------------------------------------------------------------------------------------------------ train
def weights(tgt, site, idx, arm):
    cell = np.where(site[idx] == 0, tgt[idx], 3 + (tgt[idx] == 3))  # K: 0,1,2; V: 3 normal, 4 pneumonia
    share = ({0: 0.25, 1: 0.125, 2: 0.125, 3: 0.25, 4: 0.25} if arm == "twosite" else {3: 0.5, 4: 0.5})
    n = np.bincount(cell, minlength=5)
    w = np.array([share[c] / n[c] for c in cell])
    return w / w.mean()


def loss_fn(logits, t, w):
    lp = F.log_softmax(logits.float(), 1)
    nll = torch.where(t == 3, -torch.logsumexp(lp[:, 1:3], 1), -lp.gather(1, t.clamp(max=2)[:, None])[:, 0])
    return (w * nll).mean()


def site_auc(P, tgt, site, ix, s):
    k = ix[site[ix] == s]
    return f.auc(tgt[k] != 0, 1 - P[np.searchsorted(ix, k)][:, 0])


def train_one(arm, exp, seed, X, tgt, site, split):
    d = OUT / arm / exp
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"s{seed}.json").exists():
        print("skip", arm, exp, seed, flush=True)
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    use = (site == 1) if arm == "vindr" else np.ones(len(site), bool)
    tr = np.nonzero((split == "train") & use)[0]
    va = np.nonzero((split == "val") & use)[0]
    te = np.nonzero(split == "test")[0]
    w = torch.tensor(np.zeros(len(tgt)), dtype=torch.float32, device="cuda")
    w[torch.tensor(tr, device="cuda")] = torch.tensor(weights(tgt, site, tr, arm), dtype=torch.float32, device="cuda")
    net, head = f.build(exp)
    net.cuda()
    hid = {id(p) for p in head}
    lr, wd = (f.VIT_LR, f.VIT_WD) if f.is_vit(exp) else (f.LR, f.WD)
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in hid], "lr": lr},
                             {"params": head, "lr": f.LR_HEAD}], weight_decay=wd)
    T = torch.tensor(tgt, device="cuda")
    spe = len(tr) // f.BATCH
    total, warm = f.EPOCHS * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(seed)
    hist, best, t0 = [], (-1.0, -1), time.time()
    sites_v = sorted(set(site[va]))
    for ep in range(f.EPOCHS):
        net.train()
        perm = rng.permutation(tr)
        tl = 0.0
        for b in range(spe):
            ix = torch.tensor(perm[b * f.BATCH:(b + 1) * f.BATCH], device="cuda")
            xb = f.augment(X[ix].float().div_(255), g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(net(xb), T[ix], w[ix])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        Pv, Pt = f.predict(net, X, va), f.predict(net, X, te)
        va_auc = {int(s): site_auc(Pv, tgt, site, va, s) for s in sites_v}
        te_auc = {int(s): site_auc(Pt, tgt, site, te, s) for s in (0, 1)}
        score = float(np.mean(list(va_auc.values())))
        hist.append({"epoch": ep + 1, "train_loss": tl / spe, "val_auc": va_auc, "test_auc": te_auc, "time_s": time.time() - t0})
        if score >= best[0]:
            best = (score, ep + 1)
            sel = {"Pv": Pv, "Pt": Pt}
            torch.save({k: x.half() if x.is_floating_point() else x for k, x in net.state_dict().items()}, d / f"s{seed}.pt")
        print(f"{arm} {exp} s{seed} ep{ep + 1} loss {tl / spe:.3f} val AUC {va_auc} ({time.time() - t0:.0f} s)", flush=True)
    (d / f"s{seed}.json").write_text(json.dumps({
        "arm": arm, "exp": exp, "seed": seed, "selected_epoch": best[1], "history": hist, "train_time_s": time.time() - t0,
        "val_idx": va.tolist(), "test_idx": te.tolist(), "val_probs": sel["Pv"].tolist(), "test_probs": sel["Pt"].tolist()}))
    del net, opt
    torch.cuda.empty_cache()


def cmd_train(a):
    X, tgt, site, split, _ = load_twosite()
    X = torch.from_numpy(X).unsqueeze(1).cuda()
    torch.backends.cudnn.benchmark = True
    for arm in a.arms.split(","):
        for exp in a.exps.split(","):
            for s in map(int, a.seeds.split(",")):
                train_one(arm, exp, s, X, tgt, site, split)


# ------------------------------------------------------------------------------------------------------------ report
def cmd_report(a):
    X, tgt, site, split, extra = load_twosite()
    del X
    te = np.nonzero(split == "test")[0]
    pos_all = tgt != 0
    tsite = site[te]
    rows, ky, ksplit, _ = f.load_split()
    kva = np.nonzero(ksplit == "val")[0]

    def arm_probs(arm, exp):
        rs = [json.loads((OUT / arm / exp / f"s{s}.json").read_text()) for s in SEEDS]
        assert all(r["test_idx"] == te.tolist() for r in rs)
        va = np.array(rs[0]["val_idx"])
        return np.mean([r["val_probs"] for r in rs], 0), va, np.mean([r["test_probs"] for r in rs], 0), [r["selected_epoch"] for r in rs]

    def kermany_only(exp):
        rs = [json.loads((f.RUNS / exp / f"s{s}.json").read_text()) for s in SEEDS]
        Pk = np.mean([r["test_probs"] for r in rs], 0)
        Pvk = np.mean([r["val_probs"] for r in rs], 0)
        PV = np.mean([np.load(v.OUT / "scores" / "ft" / exp / f"s{s}.npy") for s in SEEDS], 0)[extra["tmeta_idx"]]
        return Pvk, kva, np.concatenate([Pk, PV]), [r["selected_epoch"] for r in rs]

    def boot(fn, strata, n=N_BOOT):
        rng, out = np.random.default_rng(0), []
        groups = [np.nonzero(strata == s)[0] for s in np.unique(strata)]
        for _ in range(n):
            out.append(fn(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])))
        p0 = fn(np.arange(len(strata)))
        lo, hi = np.percentile(np.array(out), (2.5, 97.5), axis=0)
        return [[float(x), float(l), float(h)] for x, l, h in zip(np.atleast_1d(p0), np.atleast_1d(lo), np.atleast_1d(hi))]

    R, S = {"models": {}, "paired": {}}, {}
    for exp in EXPS:
        for arm in ("kermany", "twosite", "vindr"):
            try:
                Pv, va, Pt, ep = kermany_only(exp) if arm == "kermany" else arm_probs(arm, exp)
            except FileNotFoundError:
                continue
            sv = 1 - Pv[:, 0]
            t_pool = op.thr_for_sens(sv, tgt[va] != 0, 0.99)
            res = {"selected_epochs": ep}
            for s, name in ((0, "kermany"), (1, "vindr")):
                k = tsite == s
                y, sc = pos_all[te][k], 1 - Pt[k][:, 0]
                vk = site[va] == s
                t_site = op.thr_for_sens(sv[vk], (tgt[va] != 0)[vk], 0.99) if vk.any() else None
                strata = y.astype(int)
                st = lambda i, t: [f.auc(y[i], sc[i]), (sc[i][y[i]] >= t).mean(), (sc[i][~y[i]] < t).mean()]
                res[name] = {"auc_pool": boot(lambda i: st(i, t_pool), strata), "t_pool": float(t_pool),
                             "argmax": boot(lambda i: [(Pt[k][i][y[i]].argmax(1) != 0).mean(), (Pt[k][i][~y[i]].argmax(1) == 0).mean()], strata)}
                if t_site is not None:
                    res[name]["site_thr"] = boot(lambda i: st(i, t_site)[1:], strata)
                if s == 0:
                    pk = Pt[k]
                    bv = (ky[ksplit == "test"] != 0)
                    yy = ky[ksplit == "test"][bv]
                    res[name]["bact_vs_viral_auc"] = f.auc(yy == 1, pk[bv][:, 1] / np.clip(pk[bv][:, 1] + pk[bv][:, 2], 1e-12, None))
            R["models"][f"{arm}/{exp}"] = res
            S[(arm, exp)] = Pt
        for a_, b_ in (("twosite", "kermany"), ("twosite", "vindr")):
            if (a_, exp) in S and (b_, exp) in S:
                for s, name in ((0, "kermany"), (1, "vindr")):
                    k = tsite == s
                    y = pos_all[te][k]
                    sa, sb = 1 - S[(a_, exp)][k][:, 0], 1 - S[(b_, exp)][k][:, 0]
                    R["paired"][f"{a_}-{b_}/{exp}/{name}"] = boot(lambda i: [f.auc(y[i], sa[i]) - f.auc(y[i], sb[i])], y.astype(int))[0]
        print(exp, flush=True)
    P = R["paired"]
    g = lambda key: P.get(key)
    q = {}
    if g(f"twosite-kermany/{HEAD}/vindr"):
        q["Q1"] = "improves" if g(f"twosite-kermany/{HEAD}/vindr")[1] > 0 else "does not improve"
        q["Q2"] = "holds" if g(f"twosite-kermany/{HEAD}/kermany")[1] > -0.01 else "does not hold"
    if g(f"twosite-vindr/{HEAD}/vindr"):
        x = g(f"twosite-vindr/{HEAD}/vindr")
        q["Q3"] = "Kermany data helps" if x[1] > 0 else "Kermany data hurts" if x[2] < 0 else "no clear effect"
    h = R["models"].get(f"twosite/{HEAD}")
    if h:
        q["Q4"] = "holds" if all(h[s]["auc_pool"][1][0] >= 0.95 and h[s]["auc_pool"][2][0] >= 0.50 for s in ("kermany", "vindr")) else "does not hold"
    R["primary"] = q
    # subgroups for the two-site head model on VinDr-PCXR test
    if (("twosite", HEAD)) in S:
        k = tsite == 1
        y, sc = pos_all[te][k], 1 - S[("twosite", HEAD)][k][:, 0]
        rad, age = extra["rad"][te][k], extra["age"][te][k]
        R["subgroups"] = {f"radiologist {r_}": [int(y[rad == r_].sum()), int((~y[rad == r_]).sum()),
                                                 f.auc(y[rad == r_], sc[rad == r_]) if 0 < y[rad == r_].sum() < (rad == r_).sum() else None]
                          for r_ in sorted(set(rad))}
        for lo, hi, n in ((0, 1, "age under 1"), (1, 6, "age 1-5")):
            m = (age >= lo) & (age < hi)
            R["subgroups"][n] = [int(y[m].sum()), int((~y[m]).sum()), f.auc(y[m], sc[m])]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (v.REPORTS / f"pcxr_twosite_{stamp}.json").write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    dd = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    n = {s: (int(pos_all[te][tsite == s].sum()), int((~pos_all[te][tsite == s]).sum())) for s in (0, 1)}
    L = ["# Pediatric CXR: two-hospital training, Kermany + VinDr-PCXR (D-058)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_twosite.py report`. Rules: the script's docstring, "
         f"fixed before training. Test sets: Kermany clean test ({n[0][0]} pneumonia / {n[0][1]} normal) and VinDr-PCXR official "
         f"test, primary set ({n[1][0]} / {n[1][1]}); neither was used for training, selection or thresholds. The VinDr-PCXR test "
         "set was scored once before (D-056), so it is an internal test of the second hospital, not an untouched external test. "
         "3-seed ensembles; 95% bootstrap CIs over images (stratified by label).", "", "## Primary (ConvNeXt-Tiny)", "",
         "| Question | Result | Verdict |", "| --- | --- | --- |"]
    if q:
        L += [f"| Q1 VinDr-PCXR test AUC, two-site minus Kermany-only | {dd(g(f'twosite-kermany/{HEAD}/vindr'))} | **{q['Q1']}** |",
              f"| Q2 Kermany test AUC, two-site minus Kermany-only | {dd(g(f'twosite-kermany/{HEAD}/kermany'))} | **{q['Q2']}** |"]
        if "Q3" in q:
            L.append(f"| Q3 VinDr-PCXR test AUC, two-site minus VinDr-only | {dd(g(f'twosite-vindr/{HEAD}/vindr'))} | **{q['Q3']}** |")
        if h:
            L.append(f"| Q4 one pooled threshold: sensitivity / specificity, Kermany; VinDr-PCXR | "
                     f"{100 * h['kermany']['auc_pool'][1][0]:.1f} / {100 * h['kermany']['auc_pool'][2][0]:.1f}; "
                     f"{100 * h['vindr']['auc_pool'][1][0]:.1f} / {100 * h['vindr']['auc_pool'][2][0]:.1f} | **{q['Q4']}** |")
    L += ["", "## All models", "",
          "| Arm | Model | Kermany AUC | VinDr-PCXR AUC | Pooled threshold: sens / spec, Kermany | Pooled threshold: sens / spec, VinDr-PCXR | Site thresholds: sens / spec, VinDr-PCXR | Kermany bacterial-vs-viral AUC | Selected epochs |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key, r in R["models"].items():
        arm, exp = key.split("/")
        ss = lambda s: f"{100 * r[s]['auc_pool'][1][0]:.1f} / {100 * r[s]['auc_pool'][2][0]:.1f}"
        st = (f"{100 * r['vindr']['site_thr'][0][0]:.1f} / {100 * r['vindr']['site_thr'][1][0]:.1f}" if "site_thr" in r["vindr"] else "-")
        L.append(f"| {arm} | {exp} | {c(r['kermany']['auc_pool'][0])} | {c(r['vindr']['auc_pool'][0])} | {ss('kermany')} | {ss('vindr')} | {st} | "
                 f"{100 * r['kermany']['bact_vs_viral_auc']:.1f} | {', '.join(map(str, r['selected_epochs']))} |")
    L += ["", "Arms: kermany = the existing Kermany-only models (D-040); twosite = Kermany + VinDr-PCXR training; vindr = "
          "VinDr-PCXR only. Pooled threshold: 99% sensitivity on the arm's own validation set. VinDr-only models never saw "
          "bacterial/viral labels, so their bacterial-vs-viral AUC is not meaningful.", "", "## Paired differences in AUC", "",
          "| Comparison | Model | Kermany test | VinDr-PCXR test |", "| --- | --- | --- | --- |"]
    for exp in EXPS:
        for a_, b_ in (("twosite", "kermany"), ("twosite", "vindr")):
            if g(f"{a_}-{b_}/{exp}/vindr"):
                L.append(f"| {a_} minus {b_} | {exp} | {dd(g(f'{a_}-{b_}/{exp}/kermany'))} | {dd(g(f'{a_}-{b_}/{exp}/vindr'))} |")
    if "subgroups" in R:
        L += ["", "## Two-site ConvNeXt-Tiny on VinDr-PCXR test, subgroups", "", "| Subgroup | Pneumonia / normal | AUC |", "| --- | --- | --- |"]
        for k_, (p_, n_, a_) in R["subgroups"].items():
            L.append(f"| {k_} | {p_} / {n_} | {'-' if a_ is None else f'{100 * a_:.1f}'} |")
    (v.REPORTS / f"pcxr_twosite_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(v.REPORTS / f"pcxr_twosite_{stamp}.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "split", "train", "report"])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--exps", default=",".join(EXPS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    a = ap.parse_args()
    {"cache": cmd_cache, "split": cmd_split, "train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

"""External test of the pediatric CXR models on VinDr-PCXR (D-052, D-053). Rules fixed before any model was scored on it.

Known when these rules were written: the label counts of image_labels_test.csv and the DICOM headers (encoding, age, sex,
size, window). No model had been run on any VinDr-PCXR image.

Data      Official VinDr-PCXR v1.0.0 test split, 1,397 images, one radiologist's global labels per image. Nothing is
          trained, tuned, calibrated or thresholded on it. The training split is not used. Restricted data (PhysioNet
          DUA): images, caches, per-image scores and contact sheets stay under runs/ (git-ignored); reports hold
          aggregates only.
Labels    Primary set: pneumonia = "Pneumonia" or "Brocho-pneumonia" marked (170 images); normal = "No finding" marked
          (907 images). Every other image (bronchitis, bronchiolitis, other diseases, no label) is left out of the
          primary set. VinDr-PCXR has no bacterial/viral labels, so the three-class balanced accuracy on which the
          distillation gain was measured cannot be tested here; only pneumonia vs normal can.
Images    Pixels x rescale slope + intercept; linear stretch from the 0.5th to the 99.5th percentile to 0-255; inverted
          if MONOCHROME1; resized to 448 x 448 exactly as the training cache (PIL bilinear, aspect ratio not kept).
          The stretch is primary because the stored windows looked generic (centre 2048, width 4096) in the files
          opened; the stored window is run as a sensitivity analysis ("window").
          `sheet` writes contact sheets to check orientation and polarity by eye BEFORE scoring.
Models    Selected epochs and weights as they are: the 24 fine-tuned models (seeds 0-2), the D-048 arms plain / vit / cnn
          for MobileNetV3-Small 224 px and ResNet-18 112 px (seeds 0-8), and INT8 ResNet-18 112 px (plain, vit; seeds
          0-8, D-043 static recipe, calibrated on the same 256 Kermany training images).
Score     P(bacterial) + P(viral). Argmax rule: pneumonia if the argmax is not "normal". Attention tier: score >= t1, the
          99%-sensitivity threshold (D-041) taken from each ensemble's saved Kermany validation predictions, unchanged.
Intervals 95% bootstrap CIs, 2,000 resamples of images. The files carry no patient ID, so images cannot be grouped by
          child; if some children have several images the intervals are slightly too narrow.

Primary 1 (generalisation) ConvNeXt-Tiny image 224, 3-seed ensemble (the best model by validation). Pneumonia-vs-normal
          AUC: "generalises" if the CI lower bound >= 0.90, "partly" if >= 0.80, otherwise "does not generalise".
Primary 2 (distillation) vit minus plain, pneumonia-vs-normal AUC, 3-seed ensembles, paired bootstrap, per student, in
          R1 = seeds 3-5 and R2 = seeds 6-8, with the D-048 rule: "supported" if the CI lower bound > 0 in both, "partly"
          if both point estimates > 0, otherwise "not supported". AUC is used because it does not depend on calibration,
          which is expected to shift between hospitals. It is not the metric of the original claim, so a negative result
          means "no benefit for detecting pneumonia elsewhere", not "the three-class gain was false".
Primary 3 (screening) attention tier of the Primary 1 model: "holds" if sensitivity >= 95% and specificity >= 50% (point
          estimates), otherwise "does not hold".
Secondary (descriptive, no verdict, no correction for multiplicity)
          all other models; argmax sensitivity, specificity and their mean; cnn minus plain, vit minus cnn, and the
          same differences for argmax balanced accuracy; 9-seed ensembles; single models; INT8. For the Primary 1 model:
          Pneumonia only; Brocho-pneumonia only; bronchiolitis added to the positives; pneumonia vs every other image;
          ages 1-5; the stored-window images; share flagged per diagnosis. AUC of image size and shape alone (shortcut
          baseline, best direction, so it is optimistic).

    python scripts/pcxr_external_vindr.py selftest   # no VinDr data: checkpoints reproduce saved Kermany test results
    python scripts/pcxr_external_vindr.py cache      # decode + checksum-verify the 1,397 images
    python scripts/pcxr_external_vindr.py sheet      # contact sheets, to look at before scoring
    python scripts/pcxr_external_vindr.py score      # runs the models (skips finished ones)
    python scripts/pcxr_external_vindr.py report     # reports/pcxr_external_vindr_<stamp>.md (+ .json)
--root defaults to datasets/VinDr-PCXR (a link to the download folder). Lossless-JPEG files need pylibjpeg + pylibjpeg-libjpeg.

Added 2026-12-21, before any model was scored: the owner checked the contact sheets by eye. No image was upside down and
every image contains the chest, but 4 images display inverted (lungs white) under their stored MONOCHROME1 tag; all 4 are
"Explicit VR Little Endian" files, and a numerical check (correlation with the mean Kermany training image, which is
negative only for these 4) agrees. Their polarity is flipped (OWNER_INVERTED). No other change to the rules. The first
cache is kept as cache_*448_v1.npy / meta_v1.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_distill as d  # noqa: E402
import pcxr_distill_replicate as r  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import torch  # noqa: E402

OUT = f.ROOT / "runs" / "pcxr" / "external_vindr"
REPORTS = f.ROOT / "reports"
IMG = Path("physionet.org/files/vindr-pcxr/1.0.0/test")
N_TEST, N_BOOT, HEAD = 1397, 2000, "convnext_tiny-img224"
VARIANTS = ("stretch", "window")
SETS = {"all": r.ALL, "R1": r.R1, "R2": r.R2}
# Shown inverted under their stored photometric tag; found by the owner's eye check of the contact sheets (2026-12-21).
OWNER_INVERTED = set(__import__("os").environ.get("VINDR_INVERTED_IDS", "").split())
# Four VinDr-PCXR test images are stored with an inverted photometric tag (found by eye, 2026-12-21). Their
# IDs are restricted data and are not published: list them yourself (space-separated) in VINDR_INVERTED_IDS.


# ------------------------------------------------------------------------------------------------------------ images
def labels(root):
    with open(root / "image_labels_test.csv", newline="") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda x: x["image_id"])
    assert len(rows) == N_TEST == len({x["image_id"] for x in rows}), "unexpected label file"
    return rows


def to8(px, lo, hi, invert):
    x = np.clip((px - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.round(255 * (1 - x if invert else x)).astype(np.uint8)


def decode(path):
    import pydicom
    from PIL import Image
    ds = pydicom.dcmread(path)
    px = ds.pixel_array.astype(np.float32) * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
    assert px.ndim == 2, f"{path}: shape {px.shape}"
    pi = ds.PhotometricInterpretation
    assert pi in ("MONOCHROME1", "MONOCHROME2"), f"{path}: {pi}"
    first = lambda v: float(v[0] if isinstance(v, pydicom.multival.MultiValue) else v)
    c, w = first(ds.WindowCenter), first(ds.WindowWidth)
    rng = {"stretch": np.percentile(px, (0.5, 99.5)), "window": (c - 0.5 - (w - 1) / 2, c - 0.5 + (w - 1) / 2)}
    im = {k: np.asarray(Image.fromarray(to8(px, *rng[k], pi == "MONOCHROME1")).resize((448, 448), Image.BILINEAR,
                                                                                       reducing_gap=None)) for k in VARIANTS}
    a = str(ds.get("PatientAge", "") or "")
    age = int(a[:3]) / {"Y": 1, "M": 12, "W": 52.18, "D": 365.25}[a[3]] if len(a) == 4 and a[:3].isdigit() and a[3] in "YMWD" else None
    return im, {"rows": int(ds.Rows), "cols": int(ds.Columns), "age": age, "photometric": pi,
                "syntax": ds.file_meta.TransferSyntaxUID.name, "window": [c, w]}


def cmd_cache(a):
    if (OUT / "meta.json").exists():
        print("cache exists:", OUT)
        return
    rows = labels(a.root)
    sums = {}
    for line in (a.root / "SHA256SUMS.txt").read_text().splitlines():
        h, p = line.split(maxsplit=1)
        sums[p.strip().lstrip("*")] = h
    X, meta, missing, broken = {k: [] for k in VARIANTS}, [], [], []
    for i, x in enumerate(rows):
        p = a.root / IMG / f"{x['image_id']}.dicom"
        if not p.exists():
            missing.append(x["image_id"])
            continue
        try:
            assert hashlib.sha256(p.read_bytes()).hexdigest() == sums[f"test/{x['image_id']}.dicom"], "checksum mismatch"
            im, m = decode(p)
            m["polarity_fixed"] = x["image_id"] in OWNER_INVERTED
            if m["polarity_fixed"]:
                im = {k: 255 - v for k, v in im.items()}
        except Exception as e:  # collected and reported together; the cache is not written if any file fails
            broken.append(f"{x['image_id']}: {str(e).splitlines()[0][:160]}")
            continue
        for k in VARIANTS:
            X[k].append(im[k])
        meta.append({"image_id": x["image_id"], **m, "labels": [k for k, v in x.items()
                                                                if k not in ("image_id", "rad_ID") and float(v) == 1]})
        if (i + 1) % 200 == 0:
            print(i + 1, "read", flush=True)
    if broken:
        sys.exit(f"{len(broken)} files unreadable, nothing written. First: {broken[:3]}")
    if missing and not a.allow_missing:
        sys.exit(f"{len(missing)} of {N_TEST} images missing, nothing written (download them, or pass --allow-missing "
                 f"to go ahead; the report will say so): {missing}")
    OUT.mkdir(parents=True, exist_ok=True)
    for k in VARIANTS:
        np.save(OUT / f"cache_{k}448.npy", np.stack(X[k]))
    (OUT / "meta.json").write_text(json.dumps({"missing": missing, "images": meta}))
    print(f"cached {len(meta)} images, {len(missing)} missing")


def load_meta():
    M = json.loads((OUT / "meta.json").read_text())
    return M["images"], M["missing"]


def masks(meta):
    has = lambda *n: np.array([any(k in m["labels"] for k in n) for m in meta])
    return {"pos": has("Pneumonia", "Brocho-pneumonia"), "normal": has("No finding"), "pneumonia": has("Pneumonia"),
            "broncho": has("Brocho-pneumonia"), "bronchiolitis": has("Bronchiolitis")}


def cmd_sheet(a):
    from PIL import Image
    meta, _ = load_meta()
    X = {k: np.load(OUT / f"cache_{k}448.npy", mmap_mode="r") for k in VARIANTS}
    rng = np.random.default_rng(0)
    groups = {"mono1": [i for i, m in enumerate(meta) if m["photometric"] == "MONOCHROME1"],
              "mono2": [i for i, m in enumerate(meta) if m["photometric"] == "MONOCHROME2"],
              "jpeg_lossless": [i for i, m in enumerate(meta) if "JPEG Lossless" in m["syntax"]]}
    for name, ix in groups.items():
        pick = rng.permutation(ix)[:24]
        rows = [np.hstack([np.array(X[k][j])[::2, ::2] for j in pick[s:s + 8]]) for s in range(0, len(pick) - 7, 8) for k in VARIANTS]
        if rows:
            Image.fromarray(np.vstack(rows)).save(OUT / f"sheet_{name}.png")
            print(OUT / f"sheet_{name}.png", "(rows alternate: stretch, window)")


# ------------------------------------------------------------------------------------------------------------ scoring
def jobs():
    """(key, experiment, path of the saved run json). Checkpoint = same path with .pt"""
    J = [(f"ft/{e}/s{s}", e, f.RUNS / e / f"s{s}.json") for e in f.EXPS for s in d.SEEDS]
    return J + [(f"{arm}/{e}/s{s}", e, r.path(arm, e, s)) for arm in ("plain", "vit", "cnn") for e in r.STUD for s in r.ALL]


def gpu_probs(exp, ckpt, X):
    net = d.load(exp, ckpt)
    P = f.predict(net, X.cuda(), np.arange(len(X)))
    del net
    torch.cuda.empty_cache()
    return P


def save(key, P):
    p = OUT / "scores" / f"{key}.npy"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, P)


def cmd_score(a):
    meta, _ = load_meta()
    X = {k: torch.from_numpy(np.load(OUT / f"cache_{k}448.npy")).unsqueeze(1) for k in VARIANTS}
    assert all(len(v) == len(meta) for v in X.values())
    todo = [(k, e, p, "stretch") for k, e, p in jobs()]
    todo += [(f"window/{HEAD}/s{s}", HEAD, f.RUNS / HEAD / f"s{s}.json", "window") for s in d.SEEDS]
    lost = [str(p.with_suffix(".pt")) for _, _, p, _ in todo if not p.with_suffix(".pt").exists()]
    assert not lost, f"checkpoints missing: {lost[:5]}"
    for k, e, p, v in todo:
        if not (OUT / "scores" / f"{k}.npy").exists():
            save(k, gpu_probs(e, p.with_suffix(".pt"), X[v]))
            print(k, flush=True)
    torch.set_num_threads(8)
    _, _, split, _, XK = d.get_X()
    Xcal = XK[np.random.default_rng(0).choice(np.nonzero(split == "train")[0], d.N_CALIB, replace=False)]
    for arm in ("plain", "vit"):
        for s in r.ALL:
            k = f"int8-{arm}/{r.INT8_EXP}/s{s}"
            if not (OUT / "scores" / f"{k}.npy").exists():
                q = d.quantize(d.load(r.INT8_EXP, r.ckpt(arm, r.INT8_EXP, s), device="cpu"), Xcal)
                save(k, d.cpu_probs(q, X["stretch"], np.arange(len(meta))))
                print(k, flush=True)


def cmd_selftest(a):
    """The loading + scoring path must reproduce the saved Kermany test predictions (weights were saved as fp16)."""
    _, y, split, _, X = d.get_X()
    te = np.nonzero(split == "test")[0]
    bad = 0
    J = {k: (e, p) for k, e, p in jobs()}
    for k in (f"ft/{HEAD}/s0", "ft/deit_tiny-img224/s0", "plain/resnet18-img112/s3", "vit/resnet18-img112/s3",
              "cnn/mobilenet_v3_small-img224/s6"):
        e, p = J[k]
        old = np.array(json.loads(p.read_text())["test_probs"])
        new = gpu_probs(e, p.with_suffix(".pt"), X[te])
        auc = [f.auc(y[te] != 0, 1 - P[:, 0]) for P in (old, new)]
        agree = float((old.argmax(1) == new.argmax(1)).mean())
        ok = agree >= 0.99 and abs(auc[0] - auc[1]) < 0.002
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {k}: argmax agreement {agree:.4f}, AUC saved {auc[0]:.4f} rescored {auc[1]:.4f}, "
              f"max |dp| {np.abs(old - new).max():.4f}", flush=True)
    sys.exit(1 if bad else 0)


# ------------------------------------------------------------------------------------------------------------ report
def stats(S, pos, flag):
    """AUC, sensitivity, specificity, balanced accuracy of a score + a flag on a binary set."""
    return np.array([f.auc(pos, S), flag[pos].mean(), 1 - flag[~pos].mean(), (flag[pos].mean() + 1 - flag[~pos].mean()) / 2])


def boot(fn, pos, n=N_BOOT):
    """Point estimate + percentile CI per output of fn(idx), resampling images (same resamples for every call)."""
    rng, v = np.random.default_rng(0), []
    while len(v) < n:
        i = rng.integers(0, len(pos), len(pos))
        if 0 < pos[i].sum() < len(i):
            v.append(fn(i))
    p0 = fn(np.arange(len(pos)))
    lo, hi = np.percentile(np.array(v), (2.5, 97.5), axis=0)
    return [[float(x), float(l), float(h)] for x, l, h in zip(p0, lo, hi)]


def cmd_report(a):
    meta, missing = load_meta()
    M = masks(meta)
    assert not (M["pos"] & M["normal"]).any(), "an image is both normal and pneumonia"
    _, yk, split, _ = f.load_split()
    yv, yt = yk[split == "val"], yk[split == "test"]
    J = {k: p for k, _, p in jobs()}
    sc = lambda k: np.load(OUT / "scores" / f"{k}.npy")
    saved = lambda k, w: np.array(json.loads(J[k].read_text())[f"{w}_probs"])
    ens = lambda fam, e, seeds: np.mean([sc(f"{fam}/{e}/s{s}") for s in seeds], 0)
    kens = lambda fam, e, seeds, w: np.mean([saved(f"{fam}/{e}/s{s}", w) for s in seeds], 0)
    t1 = lambda Pv: op.thr_for_sens(1 - Pv[:, 0], yv != 0, 0.99)
    main_ = M["pos"] | M["normal"]
    pos = M["pos"][main_]

    def evaluate(P, t, sel=main_, p=None):
        p = pos if p is None else p
        S, A = 1 - P[sel][:, 0], P[sel].argmax(1) != 0
        b = boot(lambda i: np.concatenate([stats(S[i], p[i], A[i]), stats(S[i], p[i], S[i] >= t)[1:3]]), p)
        return dict(zip(("auc", "sens", "spec", "bacc", "att_sens", "att_spec"), b)) | {
            "t1": t, "n_pos": int(p.sum()), "n_neg": int((~p).sum())}

    def diff(Pa, Pb):
        a_, b_ = Pa[main_], Pb[main_]
        s = lambda P, i: stats(1 - P[i][:, 0], pos[i], P[i].argmax(1) != 0)[[0, 3]]
        return dict(zip(("auc", "bacc"), boot(lambda i: s(a_, i) - s(b_, i), pos)))

    R = {"n_images": len(meta), "missing": missing, "models": {}, "distillation": {}, "int8": {}, "head": {}}
    for e in f.EXPS:
        R["models"][e] = evaluate(ens("ft", e, d.SEEDS), t1(kens("ft", e, d.SEEDS, "val")))
        R["models"][e]["kermany_auc"] = f.auc(yt != 0, 1 - kens("ft", e, d.SEEDS, "test")[:, 0])
        print(e, flush=True)
    h = R["models"][HEAD]
    R["primary1"] = ("generalises" if h["auc"][1] >= 0.90 else "partly" if h["auc"][1] >= 0.80 else "does not generalise")
    R["primary3"] = "holds" if h["att_sens"][0] >= 0.95 and h["att_spec"][0] >= 0.50 else "does not hold"
    for e in r.STUD:
        o = {n: {f"{x}_minus_{z}": diff(ens(x, e, s), ens(z, e, s)) for x, z in (("vit", "plain"), ("cnn", "plain"), ("vit", "cnn"))}
             for n, s in SETS.items()}
        v = [o[n]["vit_minus_plain"]["auc"] for n in ("R1", "R2")]
        o["verdict"] = "supported" if all(x[1] > 0 for x in v) else "partly" if all(x[0] > 0 for x in v) else "not supported"
        for arm in ("plain", "vit", "cnn"):
            one = np.array([stats(1 - sc(f"{arm}/{e}/s{s}")[main_][:, 0], pos, sc(f"{arm}/{e}/s{s}")[main_].argmax(1) != 0)[[0, 3]]
                            for s in r.ALL])
            o[arm] = evaluate(ens(arm, e, r.ALL), t1(kens(arm, e, r.ALL, "val"))) | {
                "single_mean": one.mean(0).tolist(), "single_sd": one.std(0, ddof=1).tolist()}
        R["distillation"][e] = o
        print(e, "distillation", flush=True)
    for arm in ("plain", "vit"):
        Pv = np.mean([json.loads((r.REP / "int8" / f"{arm}-{r.INT8_EXP}-s{s}.json").read_text())["val_probs"] for s in r.ALL], 0)
        agree = [float((sc(f"int8-{arm}/{r.INT8_EXP}/s{s}").argmax(1) == sc(f"{arm}/{r.INT8_EXP}/s{s}").argmax(1)).mean()) for s in r.ALL]
        R["int8"][arm] = evaluate(ens(f"int8-{arm}", r.INT8_EXP, r.ALL), t1(Pv)) | {"agreement_min": min(agree)}

    P, t = ens("ft", HEAD, d.SEEDS), h["t1"]
    age = np.array([np.nan if m["age"] is None else m["age"] for m in meta])
    young = (age >= 1) & (age < 6)
    sub = {"Primary set": (main_, M["pos"], P), "Pneumonia only vs normal": (M["pneumonia"] | M["normal"], M["pneumonia"], P),
           "Brocho-pneumonia only vs normal": (M["broncho"] | M["normal"], M["broncho"], P),
           "Bronchiolitis added to positives": (main_ | M["bronchiolitis"], M["pos"] | M["bronchiolitis"], P),
           "Pneumonia vs every other image": (np.ones(len(meta), bool), M["pos"], P),
           "Primary set, ages 1-5": (main_ & young, M["pos"], P),
           "Primary set, stored DICOM window": (main_, M["pos"], ens("window", HEAD, d.SEEDS))}
    R["head"]["subsets"] = {k: evaluate(Q, t, s, q[s]) for k, (s, q, Q) in sub.items()}
    S = 1 - P[:, 0]
    names = sorted({x for m in meta for x in m["labels"]})
    R["head"]["flagged"] = {n: [int((S[ix] >= t).sum()), int(ix.sum())] for n in names
                            for ix in [np.array([n in m["labels"] for m in meta])] if ix.sum() >= 10}
    geo = {"aspect ratio": np.array([m["cols"] / m["rows"] for m in meta]), "pixel count": np.array([m["cols"] * m["rows"] for m in meta], float)}
    R["geometry_auc"] = {k: max(x, 1 - x) for k, v in geo.items() for x in [f.auc(pos, v[main_])]}

    stamp = time.strftime("%Y%m%d-%H%M%S")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"pcxr_external_vindr_{stamp}.json").write_text(json.dumps(R, indent=1))
    q = lambda v: f"{100 * v[0]:.1f} ({100 * v[1]:.1f}-{100 * v[2]:.1f})"
    c = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
    line = lambda v: " | ".join(q(v[k]) for k in ("auc", "sens", "spec", "att_sens", "att_spec"))
    cols = "AUC | Argmax sensitivity | Argmax specificity | Attention-tier sensitivity | Attention-tier specificity |"
    L = ["# Pediatric CXR: external test on VinDr-PCXR (D-053)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_external_vindr.py report`. Rules: the script's "
         f"docstring, fixed before scoring. Official test split, {len(meta)} of {N_TEST} images"
         + (f" ({len(missing)} missing from the download)" if missing else "")
         + f"; primary set {h['n_pos']} pneumonia, {h['n_neg']} normal. Values in % with 95% bootstrap CIs over images (no "
         "patient IDs are available). Bacterial vs viral cannot be tested here.", "", "## Primary results", "",
         "| Question | Result | Verdict |", "| --- | --- | --- |",
         f"| 1. Generalisation: {HEAD}, AUC (Kermany test {100 * h['kermany_auc']:.1f}) | {q(h['auc'])} | **{R['primary1']}** |"]
    for e in r.STUD:
        o = R["distillation"][e]
        L.append(f"| 2. Distillation, vit - plain AUC, {e} | R1 {c(o['R1']['vit_minus_plain']['auc'])}; R2 "
                 f"{c(o['R2']['vit_minus_plain']['auc'])} | **{o['verdict']}** |")
    L += [f"| 3. Screening: {HEAD}, attention tier | sensitivity {q(h['att_sens'])}, specificity {q(h['att_spec'])} | **{R['primary3']}** |",
          "", "## Secondary (descriptive): all fine-tuned models, 3-seed ensembles", "",
          f"| Model | Kermany test AUC | {cols}", "| --- | --- | --- | --- | --- | --- | --- |"]
    L += [f"| {e} | {100 * v['kermany_auc']:.1f} | {line(v)} |" for e, v in R["models"].items()]
    L += ["", "## Secondary: distillation", "", "| Student | Seeds | Comparison | AUC | Argmax balanced accuracy |", "| --- | --- | --- | --- | --- |"]
    L += [f"| {e} | {n} | {k.replace('_', ' ')} | {c(v['auc'])} | {c(v['bacc'])} |"
          for e in r.STUD for n in SETS for k, v in R["distillation"][e][n].items()]
    L += ["", f"| 9-seed ensemble | {cols} Single-model AUC, mean +/- SD |", "| --- | --- | --- | --- | --- | --- | --- |"]
    L += [f"| {e}, {arm} | {line(v)} | {100 * v['single_mean'][0]:.1f} +/- {100 * v['single_sd'][0]:.1f} |"
          for e in r.STUD for arm in ("plain", "vit", "cnn") for v in [R["distillation"][e][arm]]]
    L += ["", f"## Secondary: INT8 {r.INT8_EXP}, 9-seed ensembles", "", f"| Arm | {cols} Lowest argmax agreement with FP32 |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    L += [f"| {k} | {line(v)} | {100 * v['agreement_min']:.1f} |" for k, v in R["int8"].items()]
    L += ["", f"## Secondary: {HEAD}, other definitions", "", f"| Set | Positive / negative | {cols}", "| --- | --- | --- | --- | --- | --- | --- |"]
    L += [f"| {k} | {v['n_pos']} / {v['n_neg']} | {line(v)} |" for k, v in R["head"]["subsets"].items()]
    L += ["", "Share of images in the attention tier by radiologist label (labels with at least 10 images; an image can have several):", "",
          "| Label | Flagged |", "| --- | --- |"]
    L += [f"| {k} | {n} / {m} ({100 * n / m:.0f}%) |" for k, (n, m) in R["head"]["flagged"].items()]
    L += ["", "Shortcut baseline, AUC of one image property alone (best direction): "
          + "; ".join(f"{k} {100 * v:.1f}" for k, v in R["geometry_auc"].items()) + "."]
    out = REPORTS / f"pcxr_external_vindr_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "cache", "sheet", "score", "report"])
    ap.add_argument("--root", type=Path, default=f.ROOT / "datasets" / "VinDr-PCXR")
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    {"selftest": cmd_selftest, "cache": cmd_cache, "sheet": cmd_sheet, "score": cmd_score, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

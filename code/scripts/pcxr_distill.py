"""Pediatric CXR: knowledge distillation into MobileNetV3-Small, then post-training INT8 quantization (D-043).

Rules fixed before any run (no tuning on validation or test):
  Teacher  the three standard backbones (image input, ResNet-18 and larger; D-040/D-042 runs) with the highest
           validation macro AUC (seed mean), all three seeds each (9 networks). Teacher logits are computed once on the
           un-augmented 448 x 448 cache for every image and averaged over the 9 networks (logit space).
  Students MobileNetV3-Small with the D-040 front-ends image 224, image 112 and Haar 2 levels (the small models of
           D-040), seeds 0/1/2, same recipe as D-040 (AdamW, 20 epochs, cosine, same augmentation, applied to the
           student input only), epoch selected by validation macro AUC.
  Loss     alpha * T^2 * KL(softmax(teacher/T) || softmax(student/T)) + (1 - alpha) * class-weighted CE,
           alpha = 0.7, T = 4 (Hinton et al. 2015 defaults).
  INT8     post-training static quantization (PyTorch FX graph mode, x86/fbgemm backend, per-channel weights),
           calibrated on 256 training images (fixed random subset, seed 0); applied to every seed of the plain and
           the distilled MobileNetV3-Small students. Run on CPU.
  QAT      (amendment, 2026-11-26, written after the INT8 results above failed and before any QAT model was scored):
           post-training quantization collapsed (arg-max agreement with FP32 32-47%). Diagnosis
           (runs/pcxr/distill/q_debug*.py): one output channel of the first block reaches 450 while the median channel
           reaches 5 (the ImageNet weights already have a 120 outlier), so the per-tensor 7-bit activation scale wipes out
           the other channels; keeping the first 1-3 blocks in float only reaches 43-85% agreement. Remedy: quantization-
           aware training from each FP32 checkpoint, FX graph mode, x86 QAT qconfig, 5 epochs, AdamW lr 5e-5 with cosine
           decay, same augmentation, the model's own training loss (KD loss for distilled students, class-weighted CE for
           plain ones), FP32 arithmetic, batch-norm statistics frozen after epoch 3 and observers after epoch 4; the
           final epoch is converted to INT8 (no selection). Non-fused fake-quantize modules (the fused CUDA kernel
           rejects the 7-bit range); batch-norm scales with |gamma| < 1e-4 (38 of 6,056, dead channels present in the
           ImageNet weights) set to +/-1e-4, because QAT's conv-bn folding divides by them.
  INT8 on ResNet-18 (second amendment, same day, before scoring): QAT on one MobileNetV3-Small model (plain, image
           224, seed 0) reached only 71% arg-max agreement, and the 8-bit onednn backend 43%, so MobileNetV3-Small is
           reported as not INT8-quantizable here. The PTQ recipe above is applied unchanged to the plain ResNet-18 image
           224 and image 112 models (ReLU network; 98% / 96.5% agreement on 200 validation images in the diagnostic).
  Scoring  as D-040 (3-seed ensemble, patient-group bootstrap CIs, paired comparisons on shared resamples) and the
           D-041 two-tier screen with thresholds re-chosen on validation for each model (99% pneumonia, 95% bacterial).

    python scripts/pcxr_distill.py teacher     # caches teacher logits (runs/pcxr/distill/teacher_logits.npy)
    python scripts/pcxr_distill.py train       # distilled students -> runs/pcxr/distill/<student>/s<seed>.json/.pt
    python scripts/pcxr_distill.py quantize    # INT8 copies of plain and distilled students (CPU) -> .json
    python scripts/pcxr_distill.py qat         # INT8 by quantization-aware training -> runs/pcxr/distill/qat/*.json
    python scripts/pcxr_distill.py report      # reports/pcxr_distill_<stamp>.md (+ .json)
A finished run is never rerun or overwritten.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = f.ROOT
OUT = ROOT / "runs" / "pcxr" / "distill"
STUDENTS = ("mobilenet_v3_small-img224", "mobilenet_v3_small-img112", "mobilenet_v3_small-haar2")
INT8_EXTRA = ("resnet18-img224", "resnet18-img112")  # amendment: ReLU backbone for INT8 (see docstring)
ALPHA, TEMP, SEEDS, N_CALIB = 0.7, 4.0, (0, 1, 2), 256
TITLE_TAG, REPORT_PREFIX = "D-043", "pcxr_distill"
BIG = ("convnext_tiny-img224", "resnet50-img224", "densenet121-img224", "inception_v3-img299", "efficientnet_b0-img224",
       "resnet18-img224")


def val_auc(exp):
    rs = [json.loads((f.RUNS / exp / f"s{s}.json").read_text()) for s in SEEDS]
    return float(np.mean([r["history"][r["selected_epoch"] - 1]["val"]["macro_auc"] for r in rs]))


def teachers():
    avail = [e for e in BIG if all((f.RUNS / e / f"s{s}.json").exists() for s in SEEDS)]
    return sorted(avail, key=val_auc, reverse=True)[:3]


def load(exp, path, device="cuda"):
    net, _ = f.build(exp)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return net.to(device).eval()


@torch.no_grad()
def logits(net, X, device="cuda", bs=64):
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(device).float().div_(255)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            out.append(net(xb).float().cpu())
    return torch.cat(out).numpy()


def get_X():
    rows, y, split, g = f.load_split()
    X = torch.from_numpy(f.get_cache(rows)).unsqueeze(1)
    return rows, y, split, g, X


def cmd_teacher(a):
    path = OUT / "teacher_logits.npy"
    if path.exists():
        print("teacher logits exist")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    _, _, _, _, X = get_X()
    T = teachers()
    print("teachers (by validation macro AUC):", T, flush=True)
    L = []
    for e in T:
        for s in SEEDS:
            L.append(logits(load(e, f.RUNS / e / f"s{s}.pt"), X))
            print(e, s, "done", flush=True)
            torch.cuda.empty_cache()
    np.save(path, np.mean(L, 0))
    (OUT / "teacher.json").write_text(json.dumps({"teachers": T, "val_macro_auc": {e: val_auc(e) for e in T},
                                                  "n_networks": len(L)}, indent=1))


def train_student(exp, seed, X, y, split, TL):
    out_json = OUT / exp / f"s{seed}.json"
    if out_json.exists():
        print(f"skip {exp} s{seed}", flush=True)
        return
    (OUT / exp).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    net, head = f.build(exp)
    net.cuda()
    hid = {id(p) for p in head}
    lr, wd = (f.VIT_LR, f.VIT_WD) if f.is_vit(exp) else (f.LR, f.WD)  # transformer students: D-044 recipe
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in hid], "lr": lr},
                             {"params": head, "lr": f.LR_HEAD}], weight_decay=wd)
    tr, va, te = (np.nonzero(split == s)[0] for s in ("train", "val", "test"))
    cnt = np.bincount(y[tr], minlength=3)
    cw = torch.tensor(cnt.sum() / (3 * cnt), dtype=torch.float32, device="cuda")
    cw = cw / cw.mean()
    yt, tl_all = torch.tensor(y, device="cuda"), torch.tensor(TL, device="cuda")
    spe = len(tr) // f.BATCH
    total, warm = f.EPOCHS * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(seed)
    hist, best, t0 = [], (-1.0, -1), time.time()
    for ep in range(f.EPOCHS):
        net.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for b in range(spe):
            ix = torch.tensor(perm[b * f.BATCH:(b + 1) * f.BATCH], device="cuda")
            xb = f.augment(X[ix].float().div_(255), g)
            with torch.autocast("cuda", dtype=torch.float16):
                s_log = net(xb).float()
            kd = F.kl_div(F.log_softmax(s_log / TEMP, 1), F.softmax(tl_all[ix] / TEMP, 1), reduction="batchmean")
            loss = ALPHA * TEMP ** 2 * kd + (1 - ALPHA) * F.cross_entropy(s_log, yt[ix], weight=cw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        Pv, Pt = f.predict(net, X, va), f.predict(net, X, te)
        mv, mt = f.metrics3(Pv, y[va]), f.metrics3(Pt, y[te])
        hist.append({"epoch": ep + 1, "train_loss": tot / spe, "val": mv, "test": mt, "time_s": time.time() - t0})
        if mv["macro_auc"] >= best[0]:
            best = (mv["macro_auc"], ep + 1)
            sel = {"Pv": Pv, "Pt": Pt}
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()},
                       OUT / exp / f"s{seed}.pt")
        print(f"KD {exp} s{seed} ep{ep + 1} loss {tot / spe:.3f} val bacc {mv['balanced_accuracy']:.3f} "
              f"mAUC {mv['macro_auc']:.3f} ({time.time() - t0:.0f} s)", flush=True)
    out_json.write_text(json.dumps({"exp": exp, "seed": seed, "selected_epoch": best[1], "history": hist,
                                    "train_time_s": time.time() - t0, "val_probs": sel["Pv"].tolist(),
                                    "test_probs": sel["Pt"].tolist(), "val_idx": va.tolist(), "test_idx": te.tolist()}))


def cmd_train(a):
    _, y, split, _, X = get_X()
    X = X.cuda()
    TL = np.load(OUT / "teacher_logits.npy")
    torch.backends.cudnn.benchmark = True
    for exp in STUDENTS:
        for s in SEEDS:
            train_student(exp, s, X, y, split, TL)


# --------------------------------------------------------------------------------------------------- quantization
def quantize(net, Xcal, float_modules=()):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    torch.backends.quantized.engine = "x86"
    qmap = get_default_qconfig_mapping("x86")
    net = copy.deepcopy(net).cpu().eval()
    for mod in net.modules():  # the wavelet front-end's BatchNorm has no affine parameters, which INT8 needs:
        if isinstance(mod, f.HaarFE) and not mod.bn.affine:  # swap in the identical affine version (weight 1, bias 0)
            bn = torch.nn.BatchNorm2d(mod.bn.num_features)
            bn.running_mean.copy_(mod.bn.running_mean)
            bn.running_var.copy_(mod.bn.running_var)
            bn.eps = mod.bn.eps
            mod.bn = bn.eval()
    for name in float_modules:  # keep these sub-modules in FP32 (D-045 amendment: the input front-end)
        qmap = qmap.set_module_name(name, None)
    m = prepare_fx(net, qmap, (Xcal[:2].float() / 255,))
    with torch.no_grad():
        for i in range(0, len(Xcal), 32):
            m(Xcal[i:i + 32].float() / 255)
    return convert_fx(m)


def size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


def latency(model, threads=4, n=30):
    torch.set_num_threads(threads)
    x = torch.rand(1, 1, 448, 448)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            model(x)
            ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1000)


@torch.no_grad()
def cpu_probs(model, X, idx, bs=32):
    return np.concatenate([F.softmax(model(X[idx[i:i + bs]].float() / 255), 1).numpy() for i in range(0, len(idx), bs)])


def cmd_quantize(a):
    _, y, split, _, X = get_X()
    tr, va, te = (np.nonzero(split == s)[0] for s in ("train", "val", "test"))
    cal = np.random.default_rng(0).choice(tr, N_CALIB, replace=False)
    Xcal = X[cal]
    for kind, base, exps in (("plain", f.RUNS, STUDENTS + INT8_EXTRA), ("distilled", OUT, STUDENTS)):
        for exp in exps:
            for s in SEEDS:
                out = OUT / "int8" / f"{kind}-{exp}-s{s}.json"
                if out.exists() or not (base / exp / f"s{s}.pt").exists():
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                fp = load(exp, base / exp / f"s{s}.pt", device="cpu")
                t0 = time.time()
                if f.is_vit(exp):  # transformers: dynamic INT8 of every Linear (D-045)
                    torch.backends.quantized.engine = "x86"
                    q = torch.ao.quantization.quantize_dynamic(fp, {torch.nn.Linear}, dtype=torch.qint8)
                else:
                    q = quantize(fp, Xcal)
                Pv_q, Pt_q = cpu_probs(q, X, va), cpu_probs(q, X, te)
                Pt_f = cpu_probs(fp, X, te)
                out.write_text(json.dumps({
                    "kind": kind, "exp": exp, "seed": s, "val_probs": Pv_q.tolist(), "test_probs": Pt_q.tolist(),
                    "fp32_test_probs": Pt_f.tolist(), "size_mb_fp32": size_mb(fp), "size_mb_int8": size_mb(q),
                    "cpu_ms_fp32": latency(fp), "cpu_ms_int8": latency(q),
                    "argmax_agreement_with_fp32": float((Pt_q.argmax(1) == Pt_f.argmax(1)).mean()),
                    "quantize_time_s": time.time() - t0}))
                print(out.name, "done", flush=True)


def qat_qconfig_mapping():
    """x86 QAT qconfig rebuilt from the non-fused FakeQuantize (the fused CUDA kernel rejects the 7-bit activation range):
    activations: moving-average min/max, quint8 0..127 (reduce_range, as the x86 backend expects); weights: per-channel
    symmetric qint8 -128..127, moving-average min/max."""
    from torch.ao.quantization import FakeQuantize, MovingAverageMinMaxObserver, MovingAveragePerChannelMinMaxObserver, QConfig
    from torch.ao.quantization.qconfig_mapping import _get_default_qconfig_mapping_with_default_qconfig
    act = FakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=0, quant_max=127, dtype=torch.quint8,
                                 qscheme=torch.per_tensor_affine)
    wt = FakeQuantize.with_args(observer=MovingAveragePerChannelMinMaxObserver, quant_min=-128, quant_max=127,
                                dtype=torch.qint8, qscheme=torch.per_channel_symmetric, ch_axis=0)
    return _get_default_qconfig_mapping_with_default_qconfig(True, "x86", QConfig(activation=act, weight=wt))


def qat_one(kind, exp, seed, X, y, split, TL, Xcal):
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx
    out = OUT / "qat" / f"{kind}-{exp}-s{seed}.json"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    base = f.RUNS if kind == "plain" else OUT
    fp = load(exp, base / exp / f"s{seed}.pt", device="cpu")
    net = copy.deepcopy(fp)
    for mod in net.modules():
        if isinstance(mod, f.HaarFE) and not mod.bn.affine:
            bn = torch.nn.BatchNorm2d(mod.bn.num_features)
            bn.running_mean.copy_(mod.bn.running_mean)
            bn.running_var.copy_(mod.bn.running_var)
            bn.eps = mod.bn.eps
            mod.bn = bn
    with torch.no_grad():  # QAT's conv-bn fusion divides by the BN scale: 38 of 6,056 scales are ~0 (dead channels already
        for mod in net.modules():  # in the ImageNet weights), which gives NaN; set |gamma| < 1e-4 to +/-1e-4 (negligible)
            if isinstance(mod, torch.nn.BatchNorm2d) and mod.affine:
                w = mod.weight
                small = w.abs() < 1e-4
                w[small] = torch.where(w[small] < 0, -1e-4, 1e-4)
    torch.backends.quantized.engine = "x86"
    net.train()
    m = prepare_qat_fx(net, qat_qconfig_mapping(), (Xcal[:2].float() / 255,)).cuda()
    torch.manual_seed(seed)
    g = torch.Generator(device="cuda").manual_seed(seed)
    tr, va, te = (np.nonzero(split == s)[0] for s in ("train", "val", "test"))
    cnt = np.bincount(y[tr], minlength=3)
    cw = torch.tensor(cnt.sum() / (3 * cnt), dtype=torch.float32, device="cuda")
    cw = cw / cw.mean()
    yt, tl_all = torch.tensor(y, device="cuda"), torch.tensor(TL, device="cuda")
    epochs, spe = 5, len(tr) // f.BATCH
    opt = torch.optim.AdamW(m.parameters(), lr=5e-5, weight_decay=f.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * spe)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        if ep >= 3:
            m.apply(torch.ao.nn.intrinsic.qat.freeze_bn_stats)
        if ep >= 4:
            m.apply(torch.ao.quantization.disable_observer)
        perm = rng.permutation(tr)
        for b in range(spe):
            ix = torch.tensor(perm[b * f.BATCH:(b + 1) * f.BATCH], device="cuda")
            s_log = m(f.augment(X[ix].float().div_(255), g))
            if kind == "distilled":
                kd = F.kl_div(F.log_softmax(s_log / TEMP, 1), F.softmax(tl_all[ix] / TEMP, 1), reduction="batchmean")
                loss = ALPHA * TEMP ** 2 * kd + (1 - ALPHA) * F.cross_entropy(s_log, yt[ix], weight=cw)
            else:
                loss = F.cross_entropy(s_log, yt[ix], weight=cw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        print(f"QAT {kind} {exp} s{seed} ep{ep + 1} loss {loss.item():.3f} ({time.time() - t0:.0f} s)", flush=True)
    q = convert_fx(m.cpu().eval())
    Xc = X.cpu()
    Pv_q, Pt_q, Pt_f = cpu_probs(q, Xc, va), cpu_probs(q, Xc, te), cpu_probs(fp, Xc, te)
    out.write_text(json.dumps({
        "kind": kind, "exp": exp, "seed": seed, "val_probs": Pv_q.tolist(), "test_probs": Pt_q.tolist(),
        "fp32_test_probs": Pt_f.tolist(), "size_mb_fp32": size_mb(fp), "size_mb_int8": size_mb(q),
        "cpu_ms_fp32": latency(fp), "cpu_ms_int8": latency(q),
        "argmax_agreement_with_fp32": float((Pt_q.argmax(1) == Pt_f.argmax(1)).mean()), "qat_time_s": time.time() - t0}))
    print(out.name, "agreement", float((Pt_q.argmax(1) == Pt_f.argmax(1)).mean()), flush=True)


def cmd_qat(a):
    _, y, split, _, X = get_X()
    tr = np.nonzero(split == "train")[0]
    Xcal = X[np.random.default_rng(0).choice(tr, N_CALIB, replace=False)]
    Xg = X.cuda()
    TL = np.load(OUT / "teacher_logits.npy")
    for kind in ("plain", "distilled"):
        for exp in STUDENTS:
            for s in SEEDS:
                qat_one(kind, exp, s, Xg, y, split, TL, Xcal)


# --------------------------------------------------------------------------------------------------------- report
def two_tier(Pv, Pt, y, va, te, g):
    yv, yt = y[va], y[te]
    t1 = op.thr_for_sens(Pv[:, 1] + Pv[:, 2], yv != 0, 0.99)
    t2 = op.thr_for_sens(Pv[:, 1], yv == 1, 0.95)
    urgent = Pt[:, 1] >= t2
    tier = np.where(urgent, 2, np.where(Pt[:, 1] + Pt[:, 2] >= t1, 1, 0))
    return {"t1": t1, "t2": t2, "by_class_tier": [[int(((yt == c) & (tier == k)).sum()) for k in (2, 1, 0)] for c in range(3)],
            "flagged_any": op.summarise(tier > 0, yt != 0, g[te]), "urgent": op.summarise(tier == 2, yt == 1, g[te])}


def paired(Pa, Pb, y, g, n=2000):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    ug, inv = np.unique(g, return_inverse=True)
    mem = [np.nonzero(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(0)
    m = lambda P, i: np.array([balanced_accuracy_score(y[i], P[i].argmax(1)), roc_auc_score(y[i] != 0, P[i, 1] + P[i, 2]),
                               np.mean([roc_auc_score(y[i] == c, P[i, c]) for c in range(3)])])
    allix = np.arange(len(y))
    d0 = m(Pa, allix) - m(Pb, allix)
    d = np.array([m(Pa, i) - m(Pb, i) for i in
                  (np.concatenate([mem[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(n))])
    return {k: [float(d0[j]), float(np.percentile(d[:, j], 2.5)), float(np.percentile(d[:, j], 97.5))]
            for j, k in enumerate(("bacc", "A_auc", "macro"))}


def cmd_report(a):
    _, y, split, g = f.load_split()
    va, te = np.nonzero(split == "val")[0], np.nonzero(split == "test")[0]
    TLg = np.load(OUT / "teacher_logits.npy")
    Pteach = torch.softmax(torch.tensor(TLg), 1).numpy()
    R = {"teacher": json.loads((OUT / "teacher.json").read_text())}
    R["teacher"]["test"] = f.metrics3(Pteach[te], y[te])
    R["teacher"]["test_ci"] = f.ci3(Pteach[te], y[te], g[te])
    R["teacher"]["two_tier"] = two_tier(Pteach[va], Pteach[te], y, va, te, g)

    def ens(base, exp):
        rs = [json.loads((base / exp / f"s{s}.json").read_text()) for s in SEEDS]
        return np.mean([r["val_probs"] for r in rs], 0), np.mean([r["test_probs"] for r in rs], 0), rs

    Pr50 = ens(f.RUNS, "resnet50-img224")[1]
    for exp in STUDENTS + INT8_EXTRA:
        for kind, base in (("plain", f.RUNS), ("distilled", OUT)):
            if exp in INT8_EXTRA and kind == "distilled":
                continue
            Pv, Pt, rs = ens(base, exp)
            seeds = [f.metrics3(np.array(r["test_probs"]), y[te]) for r in rs]
            R[f"{kind}:{exp}"] = {"test": f.metrics3(Pt, y[te]), "test_ci": f.ci3(Pt, y[te], g[te]),
                                  "seed_mean_bacc": float(np.mean([s["balanced_accuracy"] for s in seeds])),
                                  "seed_sd_bacc": float(np.std([s["balanced_accuracy"] for s in seeds])),
                                  "seed_mean_A_auc": float(np.mean([s["A_auc"] for s in seeds])),
                                  "two_tier": two_tier(Pv, Pt, y, va, te, g),
                                  "vs_resnet50": paired(Pt, Pr50, y[te], g[te])}
            qf = [OUT / "int8" / f"{kind}-{exp}-s{s}.json" for s in SEEDS]
            if all(p.exists() for p in qf):
                Q = [json.loads(p.read_text()) for p in qf]
                Qv, Qt = np.mean([q["val_probs"] for q in Q], 0), np.mean([q["test_probs"] for q in Q], 0)
                Ft = np.mean([q["fp32_test_probs"] for q in Q], 0)
                R[f"{kind}:{exp}"]["int8"] = {
                    "test": f.metrics3(Qt, y[te]), "test_ci": f.ci3(Qt, y[te], g[te]),
                    "two_tier": two_tier(Qv, Qt, y, va, te, g), "vs_fp32": paired(Qt, Ft, y[te], g[te]),
                    "size_mb_fp32": float(np.mean([q["size_mb_fp32"] for q in Q])),
                    "size_mb_int8": float(np.mean([q["size_mb_int8"] for q in Q])),
                    "cpu_ms_fp32": float(np.mean([q["cpu_ms_fp32"] for q in Q])),
                    "cpu_ms_int8": float(np.mean([q["cpu_ms_int8"] for q in Q])),
                    "argmax_agreement": float(np.mean([q["argmax_agreement_with_fp32"] for q in Q]))}
        if exp in STUDENTS:
            Pd, Pp = ens(OUT, exp)[1], ens(f.RUNS, exp)[1]
            R[f"paired:{exp}"] = paired(Pd, Pp, y[te], g[te])
    qd = OUT / "qat" / "plain-mobilenet_v3_small-img224-s0.json"
    if qd.exists():
        q = json.loads(qd.read_text())
        R["qat_diagnostic"] = {k: q[k] for k in ("argmax_agreement_with_fp32", "size_mb_int8", "cpu_ms_int8", "cpu_ms_fp32")}
        R["qat_diagnostic"]["test"] = f.metrics3(np.array(q["test_probs"]), y[te])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"{REPORT_PREFIX}_{stamp}.json").write_text(json.dumps(R, indent=1))
    pc = lambda x: f"{100 * x:.1f}"
    cis = lambda m, c, k: f"{pc(m[k])} ({pc(c[k][0])}-{pc(c[k][1])})"
    pd = lambda d: f"{100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]"
    L = [f"# Pediatric CXR: knowledge distillation and INT8 quantization ({TITLE_TAG})", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_distill.py report`. Rules: the script's "
         "docstring. Test n = 618; 3-seed ensembles; 95% patient-group bootstrap CIs; values in %.", "",
         f"Teacher: {', '.join(R['teacher']['teachers'])} (3 seeds each, logits averaged). Test balanced accuracy "
         f"{cis(R['teacher']['test'], R['teacher']['test_ci'], 'balanced_accuracy')}, pneumonia vs normal AUC "
         f"{cis(R['teacher']['test'], R['teacher']['test_ci'], 'A_auc')}, macro AUC "
         f"{cis(R['teacher']['test'], R['teacher']['test_ci'], 'macro_auc')}.", "",
         "## Students (FP32)", "",
         "| Student | Training | Balanced accuracy | Macro AUC | Pneumonia vs normal AUC | Bacterial vs viral AUC | "
         "Seed mean bal. acc | Minus ResNet-50: bal. acc / A AUC |", "| " + " | ".join(["---"] * 8) + " |"]
    for exp in STUDENTS:
        for kind in ("plain", "distilled"):
            v = R[f"{kind}:{exp}"]
            L.append(f"| {exp} | {kind} | {cis(v['test'], v['test_ci'], 'balanced_accuracy')} | "
                     f"{cis(v['test'], v['test_ci'], 'macro_auc')} | {cis(v['test'], v['test_ci'], 'A_auc')} | "
                     f"{cis(v['test'], v['test_ci'], 'B_auc')} | {pc(v['seed_mean_bacc'])} +/- {pc(v['seed_sd_bacc'])} | "
                     f"{pd(v['vs_resnet50']['bacc'])} / {pd(v['vs_resnet50']['A_auc'])} |")
    L += ["", "Distilled minus plain (paired): balanced accuracy / pneumonia-vs-normal AUC / macro AUC", ""]
    for exp in STUDENTS:
        d = R[f"paired:{exp}"]
        L.append(f"- {exp}: {pd(d['bacc'])} / {pd(d['A_auc'])} / {pd(d['macro'])}")
    L += ["", "## INT8 (post-training static quantization, CPU)", "",
          "| Student | Training | Size FP32 -> INT8 (MB) | CPU ms FP32 -> INT8 | Arg-max agreement | Balanced accuracy | "
          "Pneumonia vs normal AUC | INT8 minus FP32: bal. acc / A AUC |", "| " + " | ".join(["---"] * 8) + " |"]
    for exp in STUDENTS + INT8_EXTRA:
        for kind in ("plain", "distilled"):
            q = R.get(f"{kind}:{exp}", {}).get("int8")
            if q:
                L.append(f"| {exp} | {kind} | {q['size_mb_fp32']:.2f} -> {q['size_mb_int8']:.2f} | "
                         f"{q['cpu_ms_fp32']:.1f} -> {q['cpu_ms_int8']:.1f} | {pc(q['argmax_agreement'])} | "
                         f"{cis(q['test'], q['test_ci'], 'balanced_accuracy')} | {cis(q['test'], q['test_ci'], 'A_auc')} | "
                         f"{pd(q['vs_fp32']['bacc'])} / {pd(q['vs_fp32']['A_auc'])} |")
    L += ["", "## Two-tier screen (thresholds re-chosen on validation for each model)", "",
          "| Model | Pneumonia missed / 387 | Bacterial not urgent / 240 | Normal flagged / 231 | Normal urgent |",
          "| --- | --- | --- | --- | --- |"]
    rows_tt = [("teacher ensemble", R["teacher"]["two_tier"])]
    for exp in STUDENTS + INT8_EXTRA:
        for kind in ("plain", "distilled"):
            if f"{kind}:{exp}" not in R:
                continue
            v = R[f"{kind}:{exp}"]
            rows_tt.append((f"{exp} {kind}", v["two_tier"]))
            if "int8" in v:
                rows_tt.append((f"{exp} {kind} INT8", v["int8"]["two_tier"]))
    for name, t in rows_tt:
        n_, b_, _ = t["by_class_tier"]
        L.append(f"| {name} | {t['flagged_any']['missed']} | {b_[1] + b_[2]} | {n_[0] + n_[1]} | {n_[0]} |")
    if "qat_diagnostic" in R:
        q = R["qat_diagnostic"]
        L += ["", f"QAT diagnostic (plain MobileNetV3-Small image 224, seed 0, 5 epochs): arg-max agreement with FP32 "
              f"{pc(q['argmax_agreement_with_fp32'])}%, test balanced accuracy {pc(q['test']['balanced_accuracy'])}%, "
              f"pneumonia-vs-normal AUC {pc(q['test']['A_auc'])}."]
    out = ROOT / "reports" / f"{REPORT_PREFIX}_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["teacher", "train", "quantize", "qat", "report"])
    a = ap.parse_args()
    {"teacher": cmd_teacher, "train": cmd_train, "quantize": cmd_quantize, "qat": cmd_qat, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

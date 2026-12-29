"""Three follow-ups to D-066, rules fixed before any of them ran (D-067). Owner's go-ahead 2026-12-22: "Try the first three
that you suggested - easiest first".

Shared  VinDr-PCXR training primary set (915 / 5,143), D-062 folds and decoded cache; for held-out fold k the validation
        fold is (k + 1) mod 5 and the other three train (as D-064). Test = VinDr-PCXR official test split, primary set
        (170 / 907), the D-056 cache with the owner's polarity fix, rows in split_v2.csv order. The test set has been
        scored twice before (D-056, D-059), so it is an internal test of this hospital. Nothing below is chosen by test
        results: every recipe and every test model is fixed here.

A  test-probe   Frozen RAD-DINO + linear probe (D-063) scored on the test set. Probe: StandardScaler + logistic
        regression, C = 0.001 (chosen in all five D-063 folds), fitted on all 6,058 training images. Threshold: 99%
        sensitivity on the pooled D-063 out-of-fold training scores. Reported: test AUC (95% bootstrap CI over images,
        stratified by label), sensitivity / specificity and confusion counts at that threshold; paired AUC differences
        against the D-059 3-seed VinDr-only and two-site ConvNeXt-Tiny ensembles on the same test images.
B  lpft         Gentler fine-tuning (linear probe, then fine-tune; Kumar et al. 2022). Per fold: (1) the head
        (LayerNorm + Linear on [CLS, mean patch]) is trained alone on the frozen training-fold features (AdamW lr 1e-3,
        wd 0.05, 300 full-batch steps, D-058 loss and weights) = "epoch 0"; (2) only the last 4 transformer blocks, the
        final LayerNorm and the head are unfrozen; AdamW lr 1e-5 for the top block with layer decay 0.75 below it, 1e-4
        for the head, wd 0.05, 5 epochs (1 warm-up, cosine), batch 16, clipping 1.0, 518 px, gradient checkpointing. The
        epoch (0-5) with the best validation-fold AUC is kept, so the step cannot do worse on validation than its own
        linear head.
C  distill      Distil the frozen RAD-DINO probe into small CNNs. Teacher for held-out fold k: the probe (C = 0.001)
        fitted on the four folds other than k; its logit z gives the binary target [0, z]. Students ResNet-18 and
        MobileNetV3-Small (ImageNet, 224 px, the CNN recipe: 20 epochs, batch 32, AdamW 3e-4 / head 1e-3, wd 1e-4), 3-class
        head read as normal vs pneumonia = logsumexp(bacterial, viral). Loss 0.7 * T^2 * KL(teacher || student, T = 4)
        + 0.3 * D-058 loss (the D-043 alpha and T), both with the balanced weights. Plain counterparts: same students,
        same folds, hard loss only. Epoch by validation-fold AUC.
Metrics (B, C)  Primary: fold-averaged AUC (AUC within each held-out fold, averaged), 95% CI from the D-063 group
        bootstrap with the AUC recomputed per fold. Chosen because D-066 showed that pooling scores of separately trained
        networks penalises them for scale differences between folds. Pooled out-of-fold AUC is reported as secondary.
        Paired: B minus the frozen probe, B minus the D-064 full fine-tune; each distilled student minus its plain
        counterpart and minus the teacher probe. Better / worse / no clear difference by whether the CI excludes 0.
        Test (B, C): the 5 fold models' mean probability; AUC with CI; sensitivity / specificity at the median of the
        five validation-fold 99%-sensitivity thresholds. Cost: parameters and multiply-accumulates per image.

    python scripts/pcxr_vindr_next.py test-probe
    python scripts/pcxr_vindr_next.py lpft
    python scripts/pcxr_vindr_next.py distill
    python scripts/pcxr_vindr_next.py report     # B and C report (aggregates only)

D-073 (added 2026-12-22, before any run; owner: "I also want to do distillation on ResNet34 and ResNet50 ... DenseNet-121
        ... from EmbeddingGemma"). Same folds, recipe, loss, alpha, T, epoch rule and metrics as C. New students
        ResNet-34, ResNet-50, DenseNet-121 (ImageNet, 224 px). Second teacher: the frozen EmbeddingGemma-biomed probe
        (D-072 features, StandardScaler + logistic regression, C = 0.001, the value chosen in all five D-072 folds), fitted
        per held-out fold exactly as the RAD-DINO teacher. Runs: RAD-DINO teacher -> the 3 new students; EmbeddingGemma
        teacher -> all 5 students; plain counterparts of the 3 new students. Paired (fold-averaged AUC, group bootstrap):
        each distilled student minus its plain counterpart, minus its teacher probe, and (same student) EmbeddingGemma-
        taught minus RAD-DINO-taught; each RAD-DINO-taught new student minus RAD-DINO-taught ResNet-18 (does a larger
        student help). The EmbeddingGemma teacher has no test-set score (its features were extracted for the training
        set only), so its students are compared with it on cross-validation only.

    python scripts/pcxr_vindr_next.py distill --teacher raddino --students resnet34-img224,resnet50-img224,densenet121-img224
    python scripts/pcxr_vindr_next.py distill --teacher gemma --no-plain --students <all five>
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
import pcxr_twosite as t2  # noqa: E402
import pcxr_vindr_ft as ft  # noqa: E402
import pcxr_vindr_probe as pr  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

OUT = pr.OUT / "next"
C_PROBE = 0.001
STUDENTS = ("resnet18-img224", "mobilenet_v3_small-img224")
STUDENTS2 = ("resnet34-img224", "resnet50-img224", "densenet121-img224")  # D-073
ALL_STUDENTS = STUDENTS + STUDENTS2
TEACHERS = {"raddino": ("raddino.npy", ""), "gemma": ("embeddinggemma-biomed.npy", "-gemma")}  # features, run-name tag
ALPHA, TEMP = 0.7, 4.0
LP = {"lr": 1e-3, "wd": 0.05, "steps": 300}
FT = {"epochs": 5, "batch": 16, "lr": 1e-5, "decay": 0.75, "lr_head": 1e-4, "wd": 0.05, "clip": 1.0, "n_unfrozen": 4}


# ------------------------------------------------------------------------------------------------------------ data
def test_set():
    rows = [r for r in csv.DictReader(open(t2.OUT / t2.SPLIT, newline="")) if r["site"] == "vindr_test"]
    tmeta, _ = v.load_meta()
    tix = {m["image_id"]: i for i, m in enumerate(tmeta)}
    idx = np.array([tix[r["key"]] for r in rows])
    XT = np.load(v.OUT / "cache_stretch448.npy", mmap_mode="r")
    return np.ascontiguousarray(XT[np.sort(idx)])[np.argsort(np.argsort(idx))], np.array([r["label"] == "pneumonia" for r in rows])


def probe_fit(Z, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_PROBE, max_iter=5000)).fit(Z, y)


def img_boot(y, n=2000):
    rng = np.random.default_rng(0)
    P, N = np.nonzero(y)[0], np.nonzero(~y)[0]
    return [np.concatenate([rng.choice(P, len(P)), rng.choice(N, len(N))]) for _ in range(n)]


def ci(vals, x0):
    lo, hi = np.percentile(vals, (2.5, 97.5))
    return [float(x0), float(lo), float(hi)]


def at_thr(s, y, t):
    fl = s >= t
    return {"sens": float(fl[y].mean()), "spec": float((~fl[~y]).mean()), "TP": int((fl & y).sum()), "FN": int((~fl & y).sum()),
            "FP": int((fl & ~y).sum()), "TN": int((~fl & ~y).sum())}


def d059_vindr_test(arm, exp="convnext_tiny-img224"):
    P = np.mean([json.loads((t2.OUT / arm / exp / f"s{s}.json").read_text())["test_probs"] for s in (0, 1, 2)], 0)
    return 1 - P[-1077:, 0]  # the VinDr-PCXR test rows come last, in split_v2.csv order


c_ = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
dd = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"


# ------------------------------------------------------------------------------------------------------------ A
def test_feats():
    p = OUT / "raddino_test_feats.npy"
    if not p.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        XT, _ = test_set()
        Z, _ = pr.extract("raddino", XT)
        np.save(p, Z)
    return np.load(p)


def cmd_test_probe(a):
    pos, fold, groups = ft.load()
    Z = np.load(pr.OUT / "feats" / "raddino.npy")
    ZT = test_feats()
    _, yt = test_set()
    assert len(yt) == len(ZT) == 1077 and yt.sum() == 170
    oof, chosen = pr.probe(Z, pos, fold, groups)
    assert all(c == C_PROBE for c in chosen)
    thr = op.thr_for_sens(oof, pos, 0.99)
    m = probe_fit(Z, pos)
    s = m.decision_function(ZT)
    B = img_boot(yt)
    comp = {"VinDr-only ConvNeXt-Tiny (D-059)": d059_vindr_test("vindr"), "two-site ConvNeXt-Tiny (D-059)": d059_vindr_test("twosite")}
    R = {"n": [int(yt.sum()), int((~yt).sum())], "threshold_oof99": thr,
         "auc": ci([f.auc(yt[b], s[b]) for b in B], f.auc(yt, s)), "at_thr": at_thr(s, yt, thr),
         "at_thr_ci": {k: ci([at_thr(s[b], yt[b], thr)[k] for b in B], at_thr(s, yt, thr)[k]) for k in ("sens", "spec")},
         "compare": {}}
    for n, sc in comp.items():
        R["compare"][n] = {"auc": f.auc(yt, sc),
                           "probe_minus": ci([f.auc(yt[b], s[b]) - f.auc(yt[b], sc[b]) for b in B], f.auc(yt, s) - f.auc(yt, sc))}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (v.REPORTS / f"pcxr_vindr_test_raddino_{stamp}.json").write_text(json.dumps(R, indent=1))
    t = R["at_thr"]
    L = ["# VinDr-PCXR test set: frozen RAD-DINO + linear probe (D-067 A)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_vindr_next.py test-probe`. Rules: the script's "
         f"docstring, fixed before scoring. Probe fitted on all {len(pos)} VinDr-PCXR training images (C = {C_PROBE}); test = "
         f"official test split, primary set ({R['n'][0]} pneumonia / {R['n'][1]} normal), scored once here. This test set was "
         "scored twice before (D-056, D-059), so it is an internal test of the hospital, not an untouched one. 95% CIs: "
         "2,000 bootstrap resamples of images, stratified by label.", "",
         "| Measure | Value |", "| --- | --- |",
         f"| Test AUC | {c_(R['auc'])} |",
         f"| Threshold | 99% sensitivity on the pooled out-of-fold training scores |",
         f"| Sensitivity at that threshold | {c_(R['at_thr_ci']['sens'])} ({t['TP']} of {R['n'][0]}) |",
         f"| Specificity at that threshold | {c_(R['at_thr_ci']['spec'])} ({t['TN']} of {R['n'][1]}) |",
         f"| Confusion (TP / FN / FP / TN) | {t['TP']} / {t['FN']} / {t['FP']} / {t['TN']} |", "",
         "## Same test images, earlier models", "", "| Model | Test AUC | Frozen RAD-DINO minus model [95% CI] |", "| --- | --- | --- |"]
    L += [f"| {n} | {100 * x['auc']:.1f} | {dd(x['probe_minus'])} |" for n, x in R["compare"].items()]
    (v.REPORTS / f"pcxr_vindr_test_raddino_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(v.REPORTS / f"pcxr_vindr_test_raddino_{stamp}.md")


# ------------------------------------------------------------------------------------------------------------ shared train helpers
def split_k(fold, k):
    kv = (k + 1) % 5
    return np.nonzero((fold != k) & (fold != kv))[0], np.nonzero(fold == kv)[0], np.nonzero(fold == k)[0], kv


def finish(d, name, k, kv, net, X, XT, va, te, pos, best, hist, t0):
    net.load_state_dict({n: x.float() if x.is_floating_point() else x for n, x in torch.load(d / f"{name}.pt", weights_only=True).items()})
    Pv, Pt = ft.predict(net, X, va), ft.predict(net, X, te)
    idx = np.arange(len(XT))
    Ptest = ft.predict(net, XT, idx)
    (d / f"{name}.json").write_text(json.dumps({
        "fold": k, "val_fold": kv, "selected_epoch": best[1], "history": hist, "train_time_s": time.time() - t0,
        "val_idx": va.tolist(), "test_idx": te.tolist(), "val_probs": Pv.tolist(), "test_probs": Pt.tolist(),
        "vindr_test_probs": Ptest.tolist()}))
    print(f"{d.name}/{name} done: selected epoch {best[1]}, held-out AUC {f.auc(pos[te], 1 - Pt[:, 0]):.4f}", flush=True)


def gpu(X):
    return torch.from_numpy(np.ascontiguousarray(X)).unsqueeze(1).cuda()


# ------------------------------------------------------------------------------------------------------------ B
def lpft_one(k, X, XT, Z, pos, fold):
    d = OUT / "lpft"
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"fold{k}.json").exists():
        print("skip lpft", k, flush=True)
        return
    torch.manual_seed(0)
    g = torch.Generator(device="cuda").manual_seed(0)
    tr, va, te, kv = split_k(fold, k)
    tgt = np.where(pos, 3, 0)
    T = torch.tensor(tgt, device="cuda")
    wts = torch.zeros(len(pos), device="cuda")
    wts[torch.as_tensor(tr, device="cuda")] = torch.tensor(t2.weights(tgt, np.ones(len(pos), int), tr, "vindr"), dtype=torch.float32, device="cuda")
    net = ft.RadDino().cuda()
    # non-reentrant checkpointing: with the early blocks frozen, reentrant checkpointing would silently drop the
    # gradients of the unfrozen blocks
    net.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    t0 = time.time()
    # (1) linear head on frozen features
    Zt = torch.tensor(Z[tr], device="cuda")
    hopt = torch.optim.AdamW(net.head.parameters(), lr=LP["lr"], weight_decay=LP["wd"])
    trt = torch.as_tensor(tr, device="cuda")
    for _ in range(LP["steps"]):
        loss = t2.loss_fn(net.head(Zt), T[trt], wts[trt])
        hopt.zero_grad()
        loss.backward()
        hopt.step()
    Pv = ft.predict(net, X, va)
    best = (f.auc(pos[va], 1 - Pv[:, 0]), 0)
    hist = [{"epoch": 0, "val_auc": best[0], "time_s": time.time() - t0}]
    torch.save({n: x.half() if x.is_floating_point() else x for n, x in net.state_dict().items()}, d / f"fold{k}.pt")
    print(f"lpft fold{k} ep0 (linear head) val AUC {best[0]:.4f} ({time.time() - t0:.0f} s)", flush=True)
    # (2) unfreeze the last blocks
    L = net.m.config.num_hidden_layers
    for p in net.m.parameters():
        p.requires_grad_(False)
    pg = []
    for i in range(L - FT["n_unfrozen"], L):
        ps = list(net.m.encoder.layer[i].parameters())
        for p in ps:
            p.requires_grad_(True)
        pg.append({"params": ps, "lr": FT["lr"] * FT["decay"] ** (L - 1 - i)})
    pl = list(net.m.layernorm.parameters())
    for p in pl:
        p.requires_grad_(True)
    pg += [{"params": pl, "lr": FT["lr"]}, {"params": list(net.head.parameters()), "lr": FT["lr_head"]}]
    opt = torch.optim.AdamW(pg, weight_decay=FT["wd"])
    spe = len(tr) // FT["batch"]
    total, warm = FT["epochs"] * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(0)
    trainable = [p for p in net.parameters() if p.requires_grad]
    for ep in range(FT["epochs"]):
        net.train()
        perm = rng.permutation(tr)
        tl = 0.0
        for b in range(spe):
            ix = torch.as_tensor(perm[b * FT["batch"]:(b + 1) * FT["batch"]], device="cuda")
            xb = f.augment(X[ix].float().div_(255), g)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = t2.loss_fn(net(xb), T[ix], wts[ix])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, FT["clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        Pv = ft.predict(net, X, va)
        a_ = f.auc(pos[va], 1 - Pv[:, 0])
        hist.append({"epoch": ep + 1, "train_loss": tl / spe, "val_auc": a_, "time_s": time.time() - t0})
        if a_ >= best[0]:
            best = (a_, ep + 1)
            torch.save({n: x.half() if x.is_floating_point() else x for n, x in net.state_dict().items()}, d / f"fold{k}.pt")
        print(f"lpft fold{k} ep{ep + 1} loss {tl / spe:.3f} val AUC {a_:.4f} ({time.time() - t0:.0f} s)", flush=True)
    finish(d, f"fold{k}", k, kv, net, X, XT, va, te, pos, best, hist, t0)
    del net, opt
    torch.cuda.empty_cache()


def cmd_lpft(a):
    pos, fold, _ = ft.load()
    Z = np.load(pr.OUT / "feats" / "raddino.npy")
    XT, _ = test_set()
    X, XT = gpu(pr.load()[0]), gpu(XT)
    for k in map(int, a.folds.split(",")):
        lpft_one(k, X, XT, Z, pos, fold)


# ------------------------------------------------------------------------------------------------------------ C
def teacher_logits(Z, pos, fold, tag=""):
    p = OUT / "distill" / f"teacher_logits{tag.replace('-', '_')}.npy"
    if p.exists():
        return np.load(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    TL = np.stack([probe_fit(Z[fold != k], pos[fold != k]).decision_function(Z) for k in range(5)])
    np.save(p, TL)
    return TL


def student_one(exp, kd, k, X, XT, pos, fold, TL, tag=""):
    d = OUT / "distill" / f"{exp}-{'kd' + tag if kd else 'plain'}"
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"fold{k}.json").exists():
        print("skip", d.name, k, flush=True)
        return
    torch.manual_seed(0)
    g = torch.Generator(device="cuda").manual_seed(0)
    tr, va, te, kv = split_k(fold, k)
    tgt = np.where(pos, 3, 0)
    T = torch.tensor(tgt, device="cuda")
    wts = torch.zeros(len(pos), device="cuda")
    wts[torch.as_tensor(tr, device="cuda")] = torch.tensor(t2.weights(tgt, np.ones(len(pos), int), tr, "vindr"), dtype=torch.float32, device="cuda")
    z = torch.tensor(TL[k], dtype=torch.float32, device="cuda")
    tprob = F.softmax(torch.stack([torch.zeros_like(z), z], 1) / TEMP, 1)
    net, head = f.build(exp)
    net.cuda()
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in hid], "lr": f.LR},
                             {"params": head, "lr": f.LR_HEAD}], weight_decay=f.WD)
    spe = len(tr) // f.BATCH
    total, warm = f.EPOCHS * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(0)
    hist, best, t0 = [], (-1.0, -1), time.time()
    for ep in range(f.EPOCHS):
        net.train()
        perm = rng.permutation(tr)
        tl = 0.0
        for b in range(spe):
            ix = torch.as_tensor(perm[b * f.BATCH:(b + 1) * f.BATCH], device="cuda")
            xb = f.augment(X[ix].float().div_(255), g)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = net(xb)
            lg = lg.float()
            loss = t2.loss_fn(lg, T[ix], wts[ix])
            if kd:
                bl = torch.stack([lg[:, 0], torch.logsumexp(lg[:, 1:3], 1)], 1) / TEMP
                kl = (tprob[ix] * (tprob[ix].clamp_min(1e-12).log() - F.log_softmax(bl, 1))).sum(1)
                loss = ALPHA * TEMP ** 2 * (wts[ix] * kl).mean() + (1 - ALPHA) * loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        Pv = ft.predict(net, X, va)
        a_ = f.auc(pos[va], 1 - Pv[:, 0])
        hist.append({"epoch": ep + 1, "train_loss": tl / spe, "val_auc": a_, "time_s": time.time() - t0})
        if a_ >= best[0]:
            best = (a_, ep + 1)
            torch.save({n: x.half() if x.is_floating_point() else x for n, x in net.state_dict().items()}, d / f"fold{k}.pt")
    finish(d, f"fold{k}", k, kv, net, X, XT, va, te, pos, best, hist, t0)
    del net, opt
    torch.cuda.empty_cache()


def cmd_distill(a):
    pos, fold, _ = ft.load()
    feats, tag = TEACHERS[a.teacher]
    TL = teacher_logits(np.load(pr.OUT / "feats" / feats), pos, fold, tag)
    XT, _ = test_set()
    X, XT = gpu(pr.load()[0]), gpu(XT)
    torch.backends.cudnn.benchmark = True
    for exp in (a.students.split(",") if a.students else STUDENTS):
        for kd in ((True,) if a.no_plain else (True, False)):
            for k in map(int, a.folds.split(",")):
                student_one(exp, kd, k, X, XT, pos, fold, TL, tag)


# ------------------------------------------------------------------------------------------------------------ report (B, C)
def macs(model):
    from torch.utils.flop_counter import FlopCounterMode
    net = ft.RadDino() if model == "raddino" else f.build(model)[0]
    net.eval()
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        net(torch.rand(1, 1, 448, 448))
    return sum(p.numel() for p in net.parameters()), fc.get_total_flops() / 2


def cmd_report(a):
    pos, fold, groups = ft.load()
    _, yt = test_set()
    runs = {"lpft": OUT / "lpft", "full-ft": ft.OUT / "raddino"}
    for exp in ALL_STUDENTS:
        for kind in ("kd", "kd-gemma", "plain"):
            runs[f"{exp}-{kind}"] = OUT / "distill" / f"{exp}-{kind}"
    S, M = {}, {}
    for n, d in runs.items():
        rs = [json.loads((d / f"fold{k}.json").read_text()) for k in range(5) if (d / f"fold{k}.json").exists()]
        if len(rs) < 5:
            print(n, "incomplete")
            continue
        s = np.full(len(pos), np.nan)
        thr = []
        for r in rs:
            s[r["test_idx"]] = 1 - np.array(r["test_probs"])[:, 0]
            thr.append(op.thr_for_sens(1 - np.array(r["val_probs"])[:, 0], pos[r["val_idx"]], 0.99))
        S[n] = s
        M[n] = {"selected_epochs": [r["selected_epoch"] for r in rs], "train_min": float(np.mean([r["train_time_s"] for r in rs]) / 60)}
        if "vindr_test_probs" in rs[0]:
            st = 1 - np.mean([np.array(r["vindr_test_probs"])[:, 0] for r in rs], 0)
            M[n]["test"] = {"scores": st, "thr": float(np.median(thr))}
    Z = np.load(pr.OUT / "feats" / "raddino.npy")
    S["probe"], _ = pr.probe(Z, pos, fold, groups)
    S["probe-gemma"], _ = pr.probe(np.load(pr.OUT / "feats" / "embeddinggemma-biomed.npy"), pos, fold, groups)
    ug, inv = np.unique(groups, return_inverse=True)
    glab = np.array([pos[np.nonzero(inv == i)[0][0]] for i in range(len(ug))])
    mem = [np.nonzero(inv == i)[0] for i in range(len(ug))]
    rng = np.random.default_rng(0)
    B = []
    for _ in range(2000):
        gi = np.concatenate([rng.choice(np.nonzero(glab == c)[0], (glab == c).sum()) for c in (True, False)])
        B.append(np.concatenate([mem[i] for i in gi]))
    favg = lambda sc, ix: float(np.mean([f.auc(pos[ix][fold[ix] == k], sc[ix][fold[ix] == k]) for k in range(5)]))
    allix = np.arange(len(pos))
    boot = {n: np.array([favg(sc, b) for b in B]) for n, sc in S.items()}
    R = {"fold_avg_auc": {n: ci(boot[n], favg(sc, allix)) for n, sc in S.items()},
         "pooled_auc": {n: f.auc(pos, sc) for n, sc in S.items()}, "paired": {}, "test": {}, "cost": {}, "runs": M}
    pairs = [("lpft", "probe"), ("lpft", "full-ft")]
    for exp in ALL_STUDENTS:
        pairs += [(f"{exp}-kd", f"{exp}-plain"), (f"{exp}-kd", "probe"), (f"{exp}-kd-gemma", f"{exp}-plain"),
                  (f"{exp}-kd-gemma", "probe-gemma"), (f"{exp}-kd-gemma", f"{exp}-kd")]
    pairs += [(f"{exp}-kd", "resnet18-img224-kd") for exp in STUDENTS2] + [("probe-gemma", "probe")]
    for x, y in pairs:
        if x in S and y in S:
            R["paired"][f"{x} minus {y}"] = ci(boot[x] - boot[y], favg(S[x], allix) - favg(S[y], allix))
    R["verdicts"] = {k: ("better" if x[1] > 0 else "worse" if x[2] < 0 else "no clear difference") for k, x in R["paired"].items()}
    TB = img_boot(yt)
    for n, m in M.items():
        if "test" in m:
            st, t = m.pop("test").values()
            R["test"][n] = {"auc": ci([f.auc(yt[b], st[b]) for b in TB], f.auc(yt, st)), **at_thr(st, yt, t)}
    for n in ["raddino", *ALL_STUDENTS]:
        p_, m_ = macs(n)
        R["cost"][n] = {"params_M": p_ / 1e6, "GMACs": m_ / 1e9}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (v.REPORTS / f"pcxr_vindr_next_{stamp}.json").write_text(json.dumps(R, indent=1))
    names = {"probe": "RAD-DINO frozen + linear probe (D-063)", "full-ft": "RAD-DINO full fine-tune (D-066)",
             "lpft": "RAD-DINO linear probe then fine-tune last 4 blocks (B)",
             "probe-gemma": "EmbeddingGemma-biomed frozen + linear probe (D-072)"}
    for exp in ALL_STUDENTS:
        tg = "C" if exp in STUDENTS else "D-073"
        names[f"{exp}-kd"] = f"{exp.split('-')[0]} distilled from the RAD-DINO probe ({tg})"
        names[f"{exp}-kd-gemma"] = f"{exp.split('-')[0]} distilled from the EmbeddingGemma probe (D-073)"
        names[f"{exp}-plain"] = f"{exp.split('-')[0]} trained alone ({tg})"
    L = ["# VinDr-PCXR: gentler RAD-DINO fine-tuning and distillation into CNNs (D-067 B, C; D-073)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_vindr_next.py report`. Rules: the script's "
         "docstring, fixed before training. Cross-validation on the 5 D-062 folds of the VinDr-PCXR training primary set "
         "(915 / 5,143); primary metric = fold-averaged AUC with 95% CIs over near-duplicate groups. Test = the VinDr-PCXR "
         "official test split (170 / 907; scored before in D-056, D-059 and D-067 A), the 5 fold models' mean probability.", "",
         "| Model | Fold-averaged AUC (95% CI) | Pooled AUC | Test AUC (95% CI) | Test sens / spec | Test TP / FN / FP / TN | Selected epochs | Train min/fold |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for n in ["probe", "probe-gemma", "full-ft", "lpft"] + [f"{e}-{k}" for e in ALL_STUDENTS for k in ("kd", "kd-gemma", "plain")]:
        if n not in S:
            continue
        te_, m = R["test"].get(n), M.get(n, {})
        L.append(f"| {names[n]} | {c_(R['fold_avg_auc'][n])} | {100 * R['pooled_auc'][n]:.1f} | "
                 + (f"{c_(te_['auc'])} | {100 * te_['sens']:.1f} / {100 * te_['spec']:.1f} | {te_['TP']} / {te_['FN']} / {te_['FP']} / {te_['TN']} | "
                    if te_ else "see D-067 A report | - | - | " if n == "probe" else "- | - | - | ")
                 + (f"{', '.join(map(str, m['selected_epochs']))} | {m['train_min']:.0f} |" if m else "- | - |"))
    L += ["", "## Paired differences in fold-averaged AUC", "", "| Comparison | Difference [95% CI] | Verdict |", "| --- | --- | --- |"]
    L += [f"| {k} | {dd(x)} | {R['verdicts'][k]} |" for k, x in R["paired"].items()]
    L += ["", "## Cost per image (448 x 448 grey input)", "", "| Model | Parameters (M) | GMACs |", "| --- | --- | --- |"]
    L += [f"| {n} | {x['params_M']:.1f} | {x['GMACs']:.2f} |" for n, x in R["cost"].items()]
    L += ["", "Test sens / spec use the median of the five validation-fold 99%-sensitivity thresholds. The full fine-tune "
          "(D-066) did not score the test set."]
    (v.REPORTS / f"pcxr_vindr_next_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(v.REPORTS / f"pcxr_vindr_next_{stamp}.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["test-probe", "lpft", "distill", "report"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--teacher", choices=list(TEACHERS), default="raddino")  # D-073
    ap.add_argument("--students", default="")  # comma list; default STUDENTS
    ap.add_argument("--no-plain", action="store_true")
    a = ap.parse_args()
    {"test-probe": cmd_test_probe, "lpft": cmd_lpft, "distill": cmd_distill, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

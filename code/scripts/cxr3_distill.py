"""Distillation on the three-dataset training set (Kermany + VinDr-PCXR + all NIH ChestX-ray14) (D-085).

Owner's request 2026-12-22: "Do the distillation on the smaller models - ResNet18, ResNet34, ResNet50, ConvNeXt-Tiny once
these are complete." Rules fixed here before any teacher was fitted or student trained.

Data      The D-076 'all' arm exactly: split runs/cxr3/split_v1.csv, the same images, input path (Kermany and VinDr-PCXR
          448 px caches, NIH 224 px cache upsampled to 448), site shares, per-epoch draw of every NIH pneumonia image
          plus a fresh 5,000 NIH normals, recipe (D-059), epoch rule (mean of Kermany and VinDr-PCXR validation AUC) and
          seeds 0-2. Test sets as D-076: Kermany, VinDr-PCXR (internal), NIH children, NIH adults.
Teacher   A frozen foundation model + linear probe, as D-067 C / D-073. Features: Kermany (all 5,371) and VinDr-PCXR
          training (6,058) from D-084 / D-063 / D-072; NIH training images (51,376; `prep` writes them in split order,
          224 px) extracted here: RAD-DINO by `raddino`, EmbeddingGemma by scripts/fm_gemma_feats.py --only nih_train.
          For each extractor: StandardScaler + logistic regression on all training images of the three sites
          (pneumonia vs normal), sample weights = the D-076 site shares; C from (0.001, 0.01, 0.1, 1) by the mean of the
          Kermany and VinDr-PCXR validation AUCs. The teacher is the extractor with the higher validation mean (chosen
          on validation only; no test set is used). Its logit z on every training image gives the target [0, z].
Students  ConvNeXt-Tiny 224, ResNet-50 224, ResNet-34 224, ResNet-18 224 (ImageNet), 3 seeds each. Loss: 0.7 * T^2 *
          KL(teacher || student, T = 4) on [normal logit, logsumexp(bacterial, viral)] + 0.3 * the D-076 loss, both with
          the D-076 site-share weights (the D-067 C loss). Plain counterparts: ConvNeXt-Tiny and ResNet-50 'all' runs of
          D-076 (existing); ResNet-34 and ResNet-18 at 224 px are trained here in the same 'all' arm without the teacher
          (`python scripts/cxr_threesite.py train --arms all --exps resnet34-img224,resnet18-img224`).
Primary   3-seed ensembles, pneumonia-vs-normal test AUC; paired bootstrap as D-076 (2,000; images by label for Kermany
          and VinDr-PCXR, patients for NIH).
  Q1  For each student, distilled minus plain on the VinDr-PCXR test and on the Kermany test: better / worse / no clear
      difference by whether the 95% CI excludes 0.
  Q2  Distilled ResNet-18 minus plain ConvNeXt-Tiny ('all' arm) on the VinDr-PCXR test: same verdicts.
Secondary NIH children and adults (both foundation models were trained on NIH images, D-083, so the teacher may carry
          knowledge of NIH test images: NIH results of distilled students are not independent); each student minus the
          teacher probe on the Kermany and VinDr-PCXR tests; sensitivity / specificity at the pooled 99%-sensitivity
          validation threshold.

    python scripts/cxr3_distill.py prep
    python scripts/cxr3_distill.py raddino
    (AI-ML-gemma) python scripts/fm_gemma_feats.py --only nih_train
    python scripts/cxr3_distill.py teacher
    python scripts/cxr3_distill.py train
    python scripts/cxr_threesite.py train --arms all --exps resnet34-img224,resnet18-img224
    python scripts/cxr3_distill.py report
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
import cxr_threesite as c3  # noqa: E402
import fm_probe as fm  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import pcxr_twosite as t2  # noqa: E402
import pcxr_vindr_probe as pr  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

OUT = c3.OUT / "kd"
STUDENTS = ("convnext_tiny-img224", "resnet50-img224", "resnet34-img224", "resnet18-img224")
SNAME = {"convnext_tiny-img224": "ConvNeXt-Tiny", "resnet50-img224": "ResNet-50", "resnet34-img224": "ResNet-34",
         "resnet18-img224": "ResNet-18"}
ALPHA, TEMP = 0.7, 4.0
NIH_IN = fm.OUT / "in_nih_train224.npy"


def nih_train_idx(site, split):
    return np.nonzero((site == 2) & (split == "train"))[0]


# ------------------------------------------------------------------------------------------------------------ prep / features
def cmd_prep(a):
    _, _, tgt, site, split, child, pid = c3.load_light()
    gi = nih_train_idx(site, split)
    if not NIH_IN.exists():
        nr = [r for r in csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")) if r["site"] == "nih"]
        n0 = int(np.nonzero(site == 2)[0][0])
        rows = np.array([int(nr[i - n0]["nih_row"]) for i in gi])
        XN = np.load(c3.NIH_CACHE, mmap_mode="r")
        order = np.argsort(rows)
        X = np.empty((len(rows), 224, 224), np.uint8)
        X[order] = XN[rows[order]]
        np.save(NIH_IN, X)
    inp = json.loads((fm.OUT / "inputs.json").read_text())
    inp["nih_train"] = str(NIH_IN)
    (fm.OUT / "inputs.json").write_text(json.dumps(inp, indent=1))
    print("NIH training images", len(gi), np.load(NIH_IN, mmap_mode="r").shape)


def cmd_raddino(a):
    p = fm.FE / "raddino_nih_train.npy"
    if p.exists():
        sys.exit(f"{p} exists")
    X = np.load(NIH_IN, mmap_mode="r")
    t0 = time.time()
    Z, _ = pr.extract("raddino", X)
    assert len(Z) == len(X) and np.isfinite(Z).all()
    np.save(p, Z)
    print(f"raddino nih_train {Z.shape} in {time.time() - t0:.0f} s", flush=True)


def global_feats(e, site, split):
    """Features in the three-site index space for Kermany (all), VinDr-PCXR training (all) and NIH training rows."""
    Zk, Zv, Zn = fm.feats(e, "kermany"), fm.feats(e, "vindr_train"), fm.feats(e, "nih_train")
    nK, nV = (site == 0).sum(), len(Zv)
    assert len(Zk) == nK and np.array_equal(split[nK:nK + nV] != "test", np.ones(nV, bool))
    gi = nih_train_idx(site, split)
    assert len(Zn) == len(gi)
    Z = np.zeros((len(site), Zk.shape[1]), np.float32)
    Z[:nK], Z[nK:nK + nV], Z[gi] = Zk, Zv, Zn
    have = np.zeros(len(site), bool)
    have[:nK + nV], have[gi] = True, True
    return Z, have


# ------------------------------------------------------------------------------------------------------------ teacher
def cmd_teacher(a):
    p = OUT / "teacher.npz"
    if p.exists():
        sys.exit(f"{p} exists")
    _, _, tgt, site, split, child, pid = c3.load_light()
    y = tgt != 0
    tr = np.nonzero((split == "train") & ((site < 2) | (site == 2)))[0]
    va = np.nonzero((split == "val") & (site < 2))[0]
    w = c3.weights(tgt, site, tr)
    res, best = {}, None
    for e in fm.EXT:
        Z, have = global_feats(e, site, split)
        assert have[tr].all() and have[va].all()
        cand = {}
        for C in fm.CS:
            m = fm.fit(Z[tr], y[tr], C, w)
            s = m.decision_function(Z[va])
            cand[C] = (float(np.mean([f.auc(y[va][site[va] == k], s[site[va] == k]) for k in (0, 1)])), m)
            print(e, C, round(cand[C][0], 4), flush=True)
        C = max(cand, key=lambda c: cand[c][0])
        res[e] = {"C": C, "val_mean_auc": cand[C][0], "val_by_C": {str(c): v[0] for c, v in cand.items()}}
        if best is None or cand[C][0] > best[1]:
            best = (e, cand[C][0], cand[C][1], Z)
    e, _, m, Z = best
    z = np.full(len(site), np.nan, np.float32)
    z[tr] = m.decision_function(Z[tr])
    OUT.mkdir(parents=True, exist_ok=True)
    # teacher scores on the Kermany and VinDr-PCXR tests, for the secondary student-minus-teacher comparison
    te = np.nonzero(split == "test")[0]
    kt = te[site[te] == 0]
    vt = te[site[te] == 1]
    zk = m.decision_function(Z[kt])
    zv = m.decision_function(fm.feats(e, "vindr_test"))
    np.savez(p, z=z, extractor=e, kermany_test_idx=kt, kermany_test=zk, vindr_test_idx=vt, vindr_test=zv)
    (OUT / "teacher.json").write_text(json.dumps({"chosen": e, "extractors": res}, indent=1))
    print("teacher:", e, res[e], flush=True)


# ------------------------------------------------------------------------------------------------------------ students
def train_one(exp, seed, fetch, tgt, site, split, child, z):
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
    net, head = f.build(exp)
    net.cuda()
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in hid], "lr": f.LR},
                             {"params": head, "lr": f.LR_HEAD}], weight_decay=f.WD)
    T = torch.tensor(tgt, device="cuda")
    Z = torch.tensor(np.nan_to_num(z), dtype=torch.float32, device="cuda")
    TP = F.softmax(torch.stack([torch.zeros_like(Z), Z], 1) / TEMP, 1)
    spe = len(c3.epoch_indices("all", np.random.default_rng(0), tgt, site, split, child)) // f.BATCH
    total, warm = f.EPOCHS * spe, spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / (total - warm)))))
    scaler = torch.amp.GradScaler("cuda")
    hist, best, t0 = [], (-1.0, -1), time.time()
    for ep in range(f.EPOCHS):
        net.train()
        tr = c3.epoch_indices("all", rng, tgt, site, split, child)
        assert not np.isnan(z[tr]).any()
        w = torch.tensor(c3.weights(tgt, site, tr), dtype=torch.float32, device="cuda")
        order = rng.permutation(len(tr))
        tl = 0.0
        for b in range(spe):
            o = order[b * f.BATCH:(b + 1) * f.BATCH]
            ix = torch.from_numpy(tr[o]).cuda()
            wb = w[torch.from_numpy(o).cuda()]
            xb = f.augment(fetch(tr[o]), g)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = net(xb)
            lg = lg.float()
            hard = t2.loss_fn(lg, T[ix], wb)
            bl = torch.stack([lg[:, 0], torch.logsumexp(lg[:, 1:3], 1)], 1) / TEMP
            tp = TP[ix]
            kl = (tp * (tp.clamp_min(1e-12).log() - F.log_softmax(bl, 1))).sum(1)
            loss = ALPHA * TEMP ** 2 * (wb * kl).mean() + (1 - ALPHA) * hard
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        Pv = c3.predict(net, fetch, va)
        va_auc = {int(s): c3.site_auc(Pv, tgt, site, va, s) for s in (0, 1)}
        score = float(np.mean(list(va_auc.values())))
        hist.append({"epoch": ep + 1, "train_loss": tl / spe, "n_train": int(len(tr)), "val_auc": va_auc, "time_s": time.time() - t0})
        if score >= best[0]:
            best = (score, ep + 1)
            best_pv = Pv
            torch.save({k: x.half() if x.is_floating_point() else x for k, x in net.state_dict().items()}, d / f"s{seed}.pt")
        print(f"kd {exp} s{seed} ep{ep + 1} loss {tl / spe:.3f} val AUC {va_auc} ({time.time() - t0:.0f} s)", flush=True)
    sd = torch.load(d / f"s{seed}.pt", map_location="cuda")
    net.load_state_dict({k: x.float() if x.is_floating_point() else x for k, x in sd.items()})
    Pt = c3.predict(net, fetch, te)
    (d / f"s{seed}.json").write_text(json.dumps({
        "arm": "all-kd", "exp": exp, "seed": seed, "selected_epoch": best[1], "history": hist, "train_time_s": time.time() - t0,
        "val_idx": va.tolist(), "test_idx": te.tolist(), "val_probs": best_pv.tolist(), "test_probs": Pt.tolist()}))
    del net, opt
    torch.cuda.empty_cache()


def cmd_train(a):
    z = np.load(OUT / "teacher.npz")["z"]
    XG, XN, tgt, site, split, child, _ = c3.load()
    fetch = c3.Fetch(XG, XN)
    del XG, XN
    torch.backends.cudnn.benchmark = True
    for exp in a.exps.split(","):
        for s in c3.SEEDS:
            train_one(exp, s, fetch, tgt, site, split, child, z)
    print("KD TRAIN DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def cmd_report(a):
    _, _, tgt, site, split, child, pid = c3.load_light()
    te = np.nonzero(split == "test")[0]
    va = np.nonzero((split == "val") & (site < 2))[0]
    ts, y = site[te], tgt[te] != 0
    groups = {"kermany": ts == 0, "vindr": ts == 1, "nih_child": (ts == 2) & child[te], "nih_adult": (ts == 2) & ~child[te]}
    TD = np.load(OUT / "teacher.npz")
    tinfo = json.loads((OUT / "teacher.json").read_text())

    def ens(d, exp):
        rs = [json.loads((d / exp / f"s{s}.json").read_text()) for s in c3.SEEDS]
        assert all(r["test_idx"] == te.tolist() for r in rs)
        return (1 - np.mean([r["test_probs"] for r in rs], 0)[:, 0], 1 - np.mean([r["val_probs"] for r in rs], 0)[:, 0],
                [r["selected_epoch"] for r in rs])

    def boot(fn, k):
        ix = np.nonzero(k)[0]
        rng, out = np.random.default_rng(0), []
        if (ts[ix] == 2).all():
            up, inv = np.unique(pid[te][ix], return_inverse=True)
            mem = [ix[inv == i] for i in range(len(up))]
            anyp = np.array([y[m_].any() for m_ in mem])
            strata = [np.nonzero(anyp)[0], np.nonzero(~anyp)[0]]
            draw = lambda: np.concatenate([mem[j] for s_ in strata for j in s_[rng.integers(0, len(s_), len(s_))]])
        else:
            strata = [ix[y[ix]], ix[~y[ix]]]
            draw = lambda: np.concatenate([s_[rng.integers(0, len(s_), len(s_))] for s_ in strata])
        for _ in range(c3.N_BOOT):
            out.append(fn(draw()))
        p0 = fn(ix)
        lo, hi = np.percentile(np.array(out), (2.5, 97.5), axis=0)
        return [[float(x), float(l), float(h)] for x, l, h in zip(np.atleast_1d(p0), np.atleast_1d(lo), np.atleast_1d(hi))]

    S, R = {}, {"teacher": tinfo, "models": {}, "paired": {}}
    for exp in STUDENTS:
        for kind, d in (("kd", OUT), ("plain", c3.OUT / "all")):
            sc, sv, ep = ens(d, exp)
            thr = op.thr_for_sens(sv, tgt[va] != 0, 0.99)
            S[f"{kind}/{exp}"] = sc
            R["models"][f"{kind}/{exp}"] = {"selected_epochs": ep, **{g: boot(
                lambda i: [f.auc(y[i], sc[i]), (sc[i][y[i]] >= thr).mean(), (sc[i][~y[i]] < thr).mean()], k) for g, k in groups.items()}}
    tsc = np.full(len(te), np.nan)
    pos_in_te = {g: i for i, g in enumerate(te)}
    for key in ("kermany", "vindr"):
        tsc[[pos_in_te[g] for g in TD[f"{key}_test_idx"]]] = TD[f"{key}_test"]
    for g in ("kermany", "vindr"):
        R["models"][f"teacher/{g}"] = boot(lambda i: [f.auc(y[i], tsc[i])], groups[g])[0]

    def pdiff(a_, b_, g):
        return boot(lambda i: [f.auc(y[i], a_[i]) - f.auc(y[i], b_[i])], groups[g])[0]

    for exp in STUDENTS:
        for g in groups:
            R["paired"][f"kd-plain/{exp}/{g}"] = pdiff(S[f"kd/{exp}"], S[f"plain/{exp}"], g)
        for g in ("kermany", "vindr"):
            R["paired"][f"kd-teacher/{exp}/{g}"] = pdiff(S[f"kd/{exp}"], tsc, g)
    for g in groups:
        R["paired"][f"kd resnet18 - plain convnext/{g}"] = pdiff(S["kd/resnet18-img224"], S["plain/convnext_tiny-img224"], g)
    v = lambda x: "better" if x[1] > 0 else "worse" if x[2] < 0 else "no clear difference"
    R["primary"] = {f"Q1 {SNAME[e]} {g}": v(R["paired"][f"kd-plain/{e}/{g}"]) for e in STUDENTS for g in ("vindr", "kermany")}
    R["primary"]["Q2 distilled ResNet-18 minus plain ConvNeXt-Tiny, VinDr-PCXR"] = v(R["paired"]["kd resnet18 - plain convnext/vindr"])
    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = f.ROOT / "reports" / f"cxr3_distill_{stamp}.json"
    js.write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    d = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    te_ = tinfo["extractors"][tinfo["chosen"]]
    L = ["# Distillation on the three-dataset training set, Kermany + VinDr-PCXR + all NIH (D-085)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr3_distill.py report`. Rules: the script's docstring, "
         f"fixed before training. Teacher: frozen {fm.NAME[tinfo['chosen']]} + linear probe (C = {te_['C']}), chosen on "
         f"validation (mean Kermany / VinDr-PCXR validation AUC {100 * te_['val_mean_auc']:.1f}; "
         + "; ".join(f"{fm.NAME[k]} {100 * x['val_mean_auc']:.1f}" for k, x in tinfo["extractors"].items()) +
         "). 3-seed ensembles; 95% CIs from 2,000 bootstrap resamples (NIH by patient). NIH results of distilled students "
         "are not independent: both foundation models were trained on NIH images (D-083).", "",
         "## Primary", "", "| Question | Result | Verdict |", "| --- | --- | --- |"]
    for e in STUDENTS:
        for g, gn in (("vindr", "VinDr-PCXR"), ("kermany", "Kermany")):
            L.append(f"| Q1 {SNAME[e]}, distilled minus plain, {gn} | {d(R['paired'][f'kd-plain/{e}/{g}'])} | **{R['primary'][f'Q1 {SNAME[e]} {g}']}** |")
    L.append(f"| Q2 distilled ResNet-18 minus plain ConvNeXt-Tiny, VinDr-PCXR | {d(R['paired']['kd resnet18 - plain convnext/vindr'])} | "
             f"**{R['primary']['Q2 distilled ResNet-18 minus plain ConvNeXt-Tiny, VinDr-PCXR']}** |")
    L += ["", "## Test AUC", "", "| Model | Kermany | VinDr-PCXR | NIH children * | NIH adults * | Selected epochs |",
          "| --- | --- | --- | --- | --- | --- |"]
    for e in STUDENTS:
        for kind in ("plain", "kd"):
            m_ = R["models"][f"{kind}/{e}"]
            L.append(f"| {SNAME[e]}, {'distilled' if kind == 'kd' else 'plain'} | " + " | ".join(c(m_[g][0]) for g in groups) +
                     f" | {', '.join(map(str, m_['selected_epochs']))} |")
    L.append(f"| Teacher probe | {c(R['models']['teacher/kermany'])} | {c(R['models']['teacher/vindr'])} | - | - | - |")
    L += ["", "\\* not independent (the teacher's foundation model was trained on NIH images).", "",
          "## Distilled minus plain, all test sets", "", "| Student | Kermany | VinDr-PCXR | NIH children * | NIH adults * |",
          "| --- | --- | --- | --- | --- |"]
    L += [f"| {SNAME[e]} | " + " | ".join(d(R['paired'][f'kd-plain/{e}/{g}']) for g in groups) + " |" for e in STUDENTS]
    L += ["", "## Distilled student minus teacher probe", "", "| Student | Kermany | VinDr-PCXR |", "| --- | --- | --- |"]
    L += [f"| {SNAME[e]} | {d(R['paired'][f'kd-teacher/{e}/kermany'])} | {d(R['paired'][f'kd-teacher/{e}/vindr'])} |" for e in STUDENTS]
    L += ["", "## Pooled 99%-sensitivity validation threshold: test sensitivity / specificity", "",
          "| Model | Kermany | VinDr-PCXR | NIH children * | NIH adults * |", "| --- | --- | --- | --- | --- |"]
    for e in STUDENTS:
        for kind in ("plain", "kd"):
            m_ = R["models"][f"{kind}/{e}"]
            L.append(f"| {SNAME[e]}, {'distilled' if kind == 'kd' else 'plain'} | " +
                     " | ".join(f"{100 * m_[g][1][0]:.1f} / {100 * m_[g][2][0]:.1f}" for g in groups) + " |")
    md = js.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "raddino", "teacher", "train", "report"])
    ap.add_argument("--exps", default=",".join(STUDENTS))
    a = ap.parse_args()
    {"prep": cmd_prep, "raddino": cmd_raddino, "teacher": cmd_teacher, "train": cmd_train, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Chest X-ray follow-ups to the three-dataset distillation (D-087): validation check, operating points, INT8 (D-089).

Owner's request 2026-12-23: "Do 1-3". Rules fixed here before any of these numbers were computed.

Models    The four D-087 distilled students (runs/cxr3/kd/<exp>/s{0,1,2}), their plain counterparts in the D-076 'all'
          arm (runs/cxr3/all/<exp>/s{0,1,2}) and the RAD-DINO teacher probe (runs/cxr3/kd/teacher.npz). Student scores are
          3-seed ensembles of the pneumonia probability (1 - P(normal)); the teacher score is its logit.
Teacher   Its validation scores are not saved, so the probe is refitted exactly as `cxr3_distill.py teacher` did (chosen
          extractor and C from teacher.json, same rows and site-share weights) and checked against the saved training
          logits (max absolute difference < 1e-3) before use.
1 valcheck  As D-050. Distilled minus plain AUC on the Kermany validation split (patient-grouped split, 572 images)
          and on the VinDr-PCXR validation split, separately; paired bootstrap, 2,000 resamples stratified by label;
          also the mean of the three single-seed differences (seed s distilled minus seed s plain). Verdict per student
          and site: holds (95% CI lower bound > 0), not seen (CI includes 0), reversed (upper bound < 0). Stated in
          advance: every run's epoch was chosen on these validation sets (mean of the two site AUCs), in both arms, so
          both are optimistic there. Secondary: each student minus the teacher on validation.
2 oppoints  Descriptive, no verdicts. Sensitivity targets 0.99, 0.97, 0.95, 0.90. Threshold rules: P = one threshold
          from pooled Kermany + VinDr-PCXR validation; S = each site's own validation threshold, applied to that site's
          test. Test sensitivity and specificity (95% CIs from 2,000 bootstrap resamples of positives and negatives) on
          Kermany and VinDr-PCXR. NIH not included (not independent of the teacher, D-083).
3 int8    As D-045. ResNets: post-training static INT8 (PyTorch FX, x86 backend, per-channel weights, 256 calibration
          images drawn with seed 0 from the Kermany + VinDr-PCXR training rows). ConvNeXt-Tiny: dynamic INT8 of every
          nn.Linear. A quantization error is recorded as a failure. All three seeds of each distilled student, scored on
          CPU on the Kermany and VinDr-PCXR validation and test images, against the same checkpoint in FP32 on CPU.
          Metrics: 3-seed INT8 ensemble test AUC; INT8 minus FP32 paired difference (bootstrap as above); agreement of
          the test decisions at the pooled 99%-sensitivity validation threshold (chosen separately for INT8 and FP32);
          serialized state-dict size; single-image CPU latency (seed 0, 448 px input, 4 threads, median of 30 passes).
          Verdict: INT8 keeps accuracy if the INT8 minus FP32 95% CI lower bound is above -1 point on both test sets.
          NIH not scored.

    python scripts/cxr3_followup.py int8      # runs/cxr3/kd_int8/<exp>-s<seed>.json, latency.json (skips finished)
    python scripts/cxr3_followup.py report    # reports/cxr3_followup_<stamp>.md (+ .json)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cxr3_distill as kd  # noqa: E402
import cxr_threesite as c3  # noqa: E402
import fm_probe as fm  # noqa: E402
import pcxr_distill as d  # noqa: E402
import pcxr_external_vindr as v  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402
import pcxr_twosite as t2  # noqa: E402
import torch  # noqa: E402

OUT8 = c3.OUT / "kd_int8"
STUDENTS, SNAME = kd.STUDENTS, kd.SNAME
TARGETS = (0.99, 0.97, 0.95, 0.90)
NB = 2000
SITES = {0: "Kermany", 1: "VinDr-PCXR"}


def load_G():
    """Kermany + VinDr-PCXR images (448 px) in the three-site index space (the first nG rows), as c3.load()."""
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    K = [r for r in rows if r["site"] == "kermany"]
    krows, _, _, _ = f.load_split()
    assert [r["key"] for r in K] == [r["path"] for r in krows]
    XK = f.get_cache(krows)
    M = json.loads((t2.OUT / "meta_train.json").read_text())["images"]
    vt = [r for r in rows if r["site"] == "vindr_train"]
    assert [r["key"] for r in vt] == [m["image_id"] for m in M]
    XV = np.load(c3.VCACHE)
    tmeta, _ = v.load_meta()
    XT = np.load(v.OUT / "cache_stretch448.npy")
    tix = {m["image_id"]: i for i, m in enumerate(tmeta)}
    te = [r for r in rows if r["site"] == "vindr_test"]
    return np.concatenate([XK, XV, XT[[tix[r["key"]] for r in te]]])


def index_sets(site, split):
    va = np.nonzero((split == "val") & (site < 2))[0]
    te = np.nonzero((split == "test") & (site < 2))[0]
    return va, te


# ------------------------------------------------------------------------------------------------------------ int8
def make_int8(exp, fp, Xcal):
    if exp.startswith("convnext"):
        torch.backends.quantized.engine = "x86"
        return torch.ao.quantization.quantize_dynamic(fp, {torch.nn.Linear}, dtype=torch.qint8)
    return d.quantize(fp, Xcal)


def cmd_int8(a):
    torch.set_num_threads(a.threads)
    _, _, tgt, site, split, _, _ = c3.load_light()
    va, te = index_sets(site, split)
    X = torch.from_numpy(load_G()).unsqueeze(1)
    tr = np.nonzero((split == "train") & (site < 2))[0]
    Xcal = X[np.random.default_rng(0).choice(tr, d.N_CALIB, replace=False)]
    ix = np.r_[va, te]
    OUT8.mkdir(parents=True, exist_ok=True)
    for exp in STUDENTS:
        for s in kd.c3.SEEDS:
            out = OUT8 / f"{exp}-s{s}.json"
            if out.exists():
                continue
            t0 = time.time()
            rec = {"exp": exp, "seed": s, "method": "dynamic" if exp.startswith("convnext") else "static", "val_idx": va.tolist(),
                   "test_idx": te.tolist()}
            try:
                fp = d.load(exp, kd.OUT / exp / f"s{s}.pt", device="cpu")
                q = make_int8(exp, fp, Xcal)
                Pq, Pf = d.cpu_probs(q, X, ix), d.cpu_probs(fp, X, ix)
                rec.update({"ok": True, "int8_probs": Pq.tolist(), "fp32_probs": Pf.tolist(), "size_mb_fp32": d.size_mb(fp),
                            "size_mb_int8": d.size_mb(q)})
            except Exception as e:  # recorded, not hidden
                rec.update({"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]})
            rec["time_s"] = time.time() - t0
            out.write_text(json.dumps(rec))
            print(out.name, "ok" if rec["ok"] else "FAILED " + rec["error"][:150], f"{rec['time_s']:.0f} s", flush=True)
    lp = OUT8 / "latency.json"
    L = json.loads(lp.read_text()) if lp.exists() else {}
    for exp in STUDENTS:
        if exp in L or not json.loads((OUT8 / f"{exp}-s0.json").read_text())["ok"]:
            continue
        fp = d.load(exp, kd.OUT / exp / "s0.pt", device="cpu")
        q = make_int8(exp, fp, Xcal)
        L[exp] = {"cpu_ms_fp32": d.latency(fp), "cpu_ms_int8": d.latency(q)}
        torch.set_num_threads(a.threads)
        print(exp, L[exp], flush=True)
        lp.write_text(json.dumps(L, indent=1))
    print("INT8 DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def teacher_scores(tgt, site, split, va):
    tinfo = json.loads((kd.OUT / "teacher.json").read_text())
    e = tinfo["chosen"]
    C = tinfo["extractors"][e]["C"]
    tr = np.nonzero(split == "train")[0]
    w = c3.weights(tgt, site, tr)
    Z, have = kd.global_feats(e, site, split)
    assert have[tr].all() and have[va].all()
    m = fm.fit(Z[tr], tgt[tr] != 0, C, w)
    z_saved = np.load(kd.OUT / "teacher.npz")["z"][tr]
    gap = float(np.abs(m.decision_function(Z[tr]) - z_saved).max())
    assert gap < 1e-3, f"refitted teacher differs from the saved one by {gap}"
    TD = np.load(kd.OUT / "teacher.npz")
    return m.decision_function(Z[va]), TD, gap


def cmd_report(a):
    _, _, tgt, site, split, _, _ = c3.load_light()
    va, te = index_sets(site, split)
    yv, yt = tgt[va] != 0, tgt[te] != 0
    sv_, st_ = site[va], site[te]
    rng0 = lambda: np.random.default_rng(0)

    def runs(d_, exp):
        rs = [json.loads((d_ / exp / f"s{s}.json").read_text()) for s in c3.SEEDS]
        return rs

    def align(r, key_idx, key_p, want):
        pos = {g: i for i, g in enumerate(r[key_idx])}
        P = np.array(r[key_p])
        return 1 - P[[pos[g] for g in want]][:, 0]

    # scores: val and test (Kermany + VinDr-PCXR only), single seeds and ensembles
    SV, ST, SVs = {}, {}, {}
    for exp in STUDENTS:
        for kind, d_ in (("kd", kd.OUT), ("plain", c3.OUT / "all")):
            rs = runs(d_, exp)
            SVs[f"{kind}/{exp}"] = [align(r, "val_idx", "val_probs", va) for r in rs]
            SV[f"{kind}/{exp}"] = np.mean(SVs[f"{kind}/{exp}"], 0)
            ST[f"{kind}/{exp}"] = np.mean([align(r, "test_idx", "test_probs", te) for r in rs], 0)
    tv, TD, gap = teacher_scores(tgt, site, split, va)
    SV["teacher"] = tv
    tt = np.full(len(te), np.nan)
    pos = {g: i for i, g in enumerate(te)}
    for key in ("kermany", "vindr"):
        tt[[pos[g] for g in TD[f"{key}_test_idx"]]] = TD[f"{key}_test"]
    assert np.isfinite(tt).all()
    ST["teacher"] = tt

    def boot_pair(a_, b_, y, k):
        ix = np.nonzero(k)[0]
        p, n = ix[y[ix]], ix[~y[ix]]
        rng, out = rng0(), []
        for _ in range(NB):
            i = np.r_[p[rng.integers(0, len(p), len(p))], n[rng.integers(0, len(n), len(n))]]
            out.append(f.auc(y[i], a_[i]) - (f.auc(y[i], b_[i]) if b_ is not None else 0))
        p0 = f.auc(y[ix], a_[ix]) - (f.auc(y[ix], b_[ix]) if b_ is not None else 0)
        lo, hi = np.percentile(out, (2.5, 97.5))
        return [float(p0), float(lo), float(hi)]

    def verdict(x):
        return "holds" if x[1] > 0 else "reversed" if x[2] < 0 else "not seen"

    R = {"teacher_refit_max_abs_diff": gap, "valcheck": {}, "oppoints": {}, "int8": {}}
    # ---- 1 validation check
    for exp in STUDENTS:
        for s_, sn in SITES.items():
            k = sv_ == s_
            dd = boot_pair(SV[f"kd/{exp}"], SV[f"plain/{exp}"], yv, k)
            single = [f.auc(yv[k], a_[k]) - f.auc(yv[k], b_[k]) for a_, b_ in zip(SVs[f"kd/{exp}"], SVs[f"plain/{exp}"])]
            R["valcheck"][f"{exp}/{s_}"] = {
                "kd_auc": boot_pair(SV[f"kd/{exp}"], None, yv, k), "plain_auc": boot_pair(SV[f"plain/{exp}"], None, yv, k),
                "kd_minus_plain": dd, "verdict": verdict(dd), "single_seed_diffs": single,
                "kd_minus_teacher": boot_pair(SV[f"kd/{exp}"], SV["teacher"], yv, k)}
        R["valcheck"]["teacher/0"] = boot_pair(SV["teacher"], None, yv, sv_ == 0)
        R["valcheck"]["teacher/1"] = boot_pair(SV["teacher"], None, yv, sv_ == 1)

    # ---- 2 operating points
    def sens_spec(s, thr, y, k):
        ix = np.nonzero(k)[0]
        p, n = ix[y[ix]], ix[~y[ix]]
        rng = rng0()
        se = [(s[p[rng.integers(0, len(p), len(p))]] >= thr).mean() for _ in range(NB)]
        sp = [(s[n[rng.integers(0, len(n), len(n))]] < thr).mean() for _ in range(NB)]
        c = lambda x0, xs: [float(x0), *map(float, np.percentile(xs, (2.5, 97.5)))]
        return {"sens": c((s[p] >= thr).mean(), se), "spec": c((s[n] < thr).mean(), sp),
                "missed": int((s[p] < thr).sum()), "n_pos": int(len(p)), "flagged_normal": int((s[n] >= thr).sum()),
                "n_neg": int(len(n))}

    models = [f"kd/{e}" for e in STUDENTS] + [f"plain/{e}" for e in STUDENTS] + ["teacher"]
    for m_ in models:
        for t in TARGETS:
            thrP = op.thr_for_sens(SV[m_], yv, t)
            for s_ in SITES:
                k_v = sv_ == s_
                thrS = op.thr_for_sens(SV[m_][k_v], yv[k_v], t)
                R["oppoints"][f"{m_}/{t}/{s_}/P"] = sens_spec(ST[m_], thrP, yt, st_ == s_)
                R["oppoints"][f"{m_}/{t}/{s_}/S"] = sens_spec(ST[m_], thrS, yt, st_ == s_)

    # ---- 3 INT8
    L = json.loads((OUT8 / "latency.json").read_text()) if (OUT8 / "latency.json").exists() else {}
    for exp in STUDENTS:
        rs = [json.loads((OUT8 / f"{exp}-s{s}.json").read_text()) for s in c3.SEEDS]
        if not all(r["ok"] for r in rs):
            R["int8"][exp] = {"ok": False, "errors": [r.get("error") for r in rs]}
            continue
        assert all(r["val_idx"] == va.tolist() and r["test_idx"] == te.tolist() for r in rs)
        nv = len(va)
        q = np.mean([1 - np.array(r["int8_probs"])[:, 0] for r in rs], 0)
        fp_ = np.mean([1 - np.array(r["fp32_probs"])[:, 0] for r in rs], 0)
        qv, qt, fv, ft = q[:nv], q[nv:], fp_[:nv], fp_[nv:]
        tq, tf = op.thr_for_sens(qv, yv, 0.99), op.thr_for_sens(fv, yv, 0.99)
        rec = {"ok": True, "method": rs[0]["method"], "size_mb_fp32": rs[0]["size_mb_fp32"], "size_mb_int8": rs[0]["size_mb_int8"],
               **L.get(exp, {})}
        for s_ in SITES:
            k = st_ == s_
            rec[f"auc_int8/{s_}"] = boot_pair(qt, None, yt, k)
            rec[f"auc_fp32/{s_}"] = boot_pair(ft, None, yt, k)
            rec[f"int8_minus_fp32/{s_}"] = boot_pair(qt, ft, yt, k)
            rec[f"decision_agreement/{s_}"] = float(((qt[k] >= tq) == (ft[k] >= tf)).mean())
            rec[f"int8_at99/{s_}"] = sens_spec(qt, tq, yt, k)
        rec["keeps_accuracy"] = all(rec[f"int8_minus_fp32/{s_}"][1] > -0.01 for s_ in SITES)
        R["int8"][exp] = rec

    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = f.ROOT / "reports" / f"cxr3_followup_{stamp}.json"
    js.write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    dl = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    nvk, nvv = int((sv_ == 0).sum()), int((sv_ == 1).sum())
    L_ = ["# Chest X-ray follow-ups to the three-dataset distillation: validation check, operating points, INT8 (D-089)", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr3_followup.py report`. Rules: the script's "
          "docstring, fixed before scoring. 3-seed ensembles; 95% CIs from 2,000 bootstrap resamples stratified by label. "
          f"Validation sets: Kermany {nvk} images ({int(yv[sv_ == 0].sum())} pneumonia), VinDr-PCXR {nvv} "
          f"({int(yv[sv_ == 1].sum())} pneumonia). Refitted teacher matches the saved one (max logit difference {gap:.1e}).", "",
          "## 1. Validation check of the distillation gains (as D-050)", "",
          "Every run's epoch was chosen on these validation sets, in both arms, so absolute values are optimistic.", "",
          "| Student | Site | Plain | Distilled | Distilled minus plain | Single-seed differences | Verdict | Distilled minus teacher |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for exp in STUDENTS:
        for s_, sn in SITES.items():
            r = R["valcheck"][f"{exp}/{s_}"]
            L_.append(f"| {SNAME[exp]} | {sn} | {c(r['plain_auc'])} | {c(r['kd_auc'])} | {dl(r['kd_minus_plain'])} | "
                      + ", ".join(f"{100 * x:+.1f}" for x in r["single_seed_diffs"]) + f" | **{r['verdict']}** | {dl(r['kd_minus_teacher'])} |")
    L_ += [f"| Teacher probe | Kermany / VinDr-PCXR | - | {c(R['valcheck']['teacher/0'])} / {c(R['valcheck']['teacher/1'])} | - | - | - | - |", "",
           "## 2. Test sensitivity / specificity (%) at validation thresholds", "",
           "P = one threshold from pooled Kermany + VinDr-PCXR validation; S = each site's own validation threshold. "
           "Missed = pneumonia images below the threshold; flagged = normal images above it.", ""]
    for s_, sn in SITES.items():
        L_ += [f"### {sn} test", "", "| Model | Target | P: sens / spec | P: missed / flagged | S: sens / spec | S: missed / flagged |",
               "| --- | --- | --- | --- | --- | --- |"]
        for m_ in models:
            nm = "RAD-DINO teacher probe" if m_ == "teacher" else f"{SNAME[m_.split('/')[1]]}, {'distilled' if m_.startswith('kd') else 'plain'}"
            for t in TARGETS:
                P_, S_ = R["oppoints"][f"{m_}/{t}/{s_}/P"], R["oppoints"][f"{m_}/{t}/{s_}/S"]
                ss = lambda x: f"{100 * x['sens'][0]:.1f} / {100 * x['spec'][0]:.1f} ({100 * x['spec'][1]:.1f}-{100 * x['spec'][2]:.1f})"
                mf = lambda x: f"{x['missed']}/{x['n_pos']} / {x['flagged_normal']}/{x['n_neg']}"
                L_.append(f"| {nm} | {int(100 * t)}% | {ss(P_)} | {mf(P_)} | {ss(S_)} | {mf(S_)} |")
        L_.append("")
    L_ += ["## 3. INT8 (distilled students; CPU)", "",
           "| Student | Method | Size FP32 / INT8 (MB) | CPU ms FP32 / INT8 | Kermany AUC INT8 | INT8 minus FP32 | VinDr-PCXR AUC INT8 | "
           "INT8 minus FP32 | Decision agreement K / V (%) | Keeps accuracy |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for exp in STUDENTS:
        r = R["int8"][exp]
        if not r["ok"]:
            L_.append(f"| {SNAME[exp]} | failed: {r['errors'][0][:80]} | | | | | | | | |")
            continue
        lat = f"{r.get('cpu_ms_fp32', float('nan')):.1f} / {r.get('cpu_ms_int8', float('nan')):.1f}"
        L_.append(f"| {SNAME[exp]} | {r['method']} | {r['size_mb_fp32']:.1f} / {r['size_mb_int8']:.1f} | {lat} | {c(r['auc_int8/0'])} | "
                  f"{dl(r['int8_minus_fp32/0'])} | {c(r['auc_int8/1'])} | {dl(r['int8_minus_fp32/1'])} | "
                  f"{100 * r['decision_agreement/0']:.1f} / {100 * r['decision_agreement/1']:.1f} | **{'yes' if r['keeps_accuracy'] else 'no'}** |")
    L_ += ["", "INT8 at the pooled 99%-sensitivity validation threshold (re-chosen for INT8), test sensitivity / specificity:", "",
           "| Student | Kermany | VinDr-PCXR |", "| --- | --- | --- |"]
    for exp in STUDENTS:
        r = R["int8"][exp]
        if r["ok"]:
            L_.append(f"| {SNAME[exp]} | " + " | ".join(
                f"{100 * r[f'int8_at99/{s_}']['sens'][0]:.1f} / {100 * r[f'int8_at99/{s_}']['spec'][0]:.1f}" for s_ in SITES) + " |")
    md = js.with_suffix(".md")
    md.write_text("\n".join(L_) + "\n", encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["int8", "report"])
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    {"int8": cmd_int8, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

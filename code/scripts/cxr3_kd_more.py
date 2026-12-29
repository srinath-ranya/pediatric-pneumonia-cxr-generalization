"""Three-dataset distillation: six new seeds (replication) and a two-model teacher (D-099).

Owner's request 2026-12-23 ("do 1, 2, 3, 4, and 7"): (3) new seeds for the three-dataset distillation, to settle the
size of the gain; (7) a teacher that averages RAD-DINO and EmbeddingGemma. Rules fixed here before any new run.

Everything not stated here is as D-085 (scripts/cxr3_distill.py): split, data, site shares, per-epoch NIH draw, recipe,
loss (0.7 T^2 KL at T = 4 + 0.3 hard), epoch rule (mean Kermany / VinDr-PCXR validation AUC), students ConvNeXt-Tiny,
ResNet-50, ResNet-34, ResNet-18 (224 px).

(3) Replication  Six new seeds (3-8) per student in both arms: plain ('all' arm, scripts/cxr_threesite.py train
      --arms all --seeds 3,...,8; new files runs/cxr3/all/<exp>/s3-8) and distilled from the D-085 RAD-DINO teacher
      (unchanged teacher.npz; new files runs/cxr3/kd/<exp>/s3-8). Earlier seeds 0-2 and their reports are untouched.
      Primary (as D-048): two independent replications, R1 = seeds 3-5 and R2 = seeds 6-8; each compares 3-seed
      ensembles, distilled minus plain, pneumonia-vs-normal AUC on the VinDr-PCXR test and on the Kermany test
      (paired bootstrap, 2,000, images by label). Per student and test set: 'replicated' if the CI lower bound > 0 in
      both; 'partly' if both point estimates > 0; otherwise 'not replicated'. The same on the validation sets
      (Kermany 572, VinDr-PCXR 908; epochs were chosen there, in both arms).
      Secondary: 9-seed ensembles (seeds 0-8) distilled minus plain with CIs; mean single-seed difference over seeds
      0-8 with a t interval; NIH (not independent).
(7) Two-model teacher  Both D-085 probes refitted exactly (StandardScaler + logistic regression, C = 0.001 each - the
      value each extractor chose under the D-085 rule - site-share weights, all training images of the three sites).
      Teacher logit = mean of the two probes' logits (decision_function). Students as above, seeds 0-2, new folder
      runs/cxr3/kd_ens. Primary: two-model-distilled minus RAD-DINO-distilled (D-087 students, seeds 0-2), 3-seed
      ensembles, VinDr-PCXR and Kermany test AUC, paired bootstrap; better / worse / no clear difference by whether
      the CI excludes 0. Also reported: the same on validation; two-model-distilled minus plain; teacher validation AUC
      (mean of Kermany and VinDr-PCXR) for RAD-DINO, EmbeddingGemma and the average.
NIH results of distilled students are not independent (D-083).

    python scripts/cxr3_kd_more.py teacher-ens
    python scripts/cxr3_kd_more.py train-ens
    python scripts/cxr_threesite.py train --arms all --exps <4 students> --seeds 3,4,5,6,7,8
    python scripts/cxr3_kd_more.py train-seeds
    python scripts/cxr3_kd_more.py report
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
import cxr_threesite as c3  # noqa: E402
import fm_probe as fm  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import torch  # noqa: E402

ENS = c3.OUT / "kd_ens"
NEW = (3, 4, 5, 6, 7, 8)
R1, R2, OLD = (3, 4, 5), (6, 7, 8), (0, 1, 2)
NB = 2000


def cmd_teacher_ens(a):
    p = ENS / "teacher.npz"
    if p.exists():
        sys.exit(f"{p} exists")
    _, _, tgt, site, split, child, pid = c3.load_light()
    y = tgt != 0
    tr = np.nonzero(split == "train")[0]
    va = np.nonzero((split == "val") & (site < 2))[0]
    te = np.nonzero(split == "test")[0]
    kt, vt = te[site[te] == 0], te[site[te] == 1]
    w = c3.weights(tgt, site, tr)
    z, zva, zk, zv, info = {}, {}, {}, {}, {}
    for e in ("raddino", "gemma"):
        Z, have = kd.global_feats(e, site, split)
        assert have[tr].all() and have[va].all()
        m = fm.fit(Z[tr], y[tr], 0.001, w)
        z[e], zva[e], zk[e] = m.decision_function(Z[tr]), m.decision_function(Z[va]), m.decision_function(Z[kt])
        zv[e] = m.decision_function(fm.feats(e, "vindr_test"))
    vauc = lambda s: float(np.mean([f.auc(y[va][site[va] == k], s[site[va] == k]) for k in (0, 1)]))
    zt = np.full(len(site), np.nan, np.float32)
    zt[tr] = (z["raddino"] + z["gemma"]) / 2
    for k, s in (("raddino", zva["raddino"]), ("gemma", zva["gemma"]), ("average", (zva["raddino"] + zva["gemma"]) / 2)):
        info[k] = vauc(s)
    ENS.mkdir(parents=True, exist_ok=True)
    np.savez(p, z=zt, kermany_test_idx=kt, kermany_test=(zk["raddino"] + zk["gemma"]) / 2, vindr_test_idx=vt,
             vindr_test=(zv["raddino"] + zv["gemma"]) / 2, val_idx=va, val=(zva["raddino"] + zva["gemma"]) / 2)
    (ENS / "teacher.json").write_text(json.dumps({"val_mean_auc": info, "C": 0.001}, indent=1))
    print("teacher validation mean AUC", info, flush=True)


def train(out, z, seeds, exps):
    XG, XN, tgt, site, split, child, _ = c3.load()
    fetch = c3.Fetch(XG, XN)
    del XG, XN
    torch.backends.cudnn.benchmark = True
    kd.OUT = out
    for exp in exps:
        for s in seeds:
            kd.train_one(exp, s, fetch, tgt, site, split, child, z)


def cmd_train_ens(a):
    train(ENS, np.load(ENS / "teacher.npz")["z"], OLD, a.exps.split(","))
    print("ENS TRAIN DONE", flush=True)


def cmd_train_seeds(a):
    train(kd.OUT, np.load(kd.OUT / "teacher.npz")["z"], NEW, a.exps.split(","))
    print("KD SEEDS TRAIN DONE", flush=True)


def cmd_report(a):
    _, _, tgt, site, split, child, pid = c3.load_light()
    y = tgt != 0
    te = np.nonzero(split == "test")[0]
    va = np.nonzero((split == "val") & (site < 2))[0]
    ts = site[te]
    G = {"vindr": (te, ts == 1), "kermany": (te, ts == 0), "vindr_val": (va, site[va] == 1), "kermany_val": (va, site[va] == 0),
         "nih_child": (te, (ts == 2) & child[te]), "nih_adult": (te, (ts == 2) & ~child[te])}

    def scores(d, exp, seeds):
        t, v_ = [], []
        for s in seeds:
            r = json.loads((d / exp / f"s{s}.json").read_text())
            assert r["test_idx"] == te.tolist() and r["val_idx"] == va.tolist()
            t.append(1 - np.array(r["test_probs"])[:, 0])
            v_.append(1 - np.array(r["val_probs"])[:, 0])
        return np.array(t), np.array(v_)

    boots = {}
    for g, (ix, k) in G.items():
        rng = np.random.default_rng(0)
        loc = np.nonzero(k)[0]
        if g.startswith("nih"):
            pp = pid[ix][loc]
            up, inv = np.unique(pp, return_inverse=True)
            mem = [loc[inv == i] for i in range(len(up))]
            boots[g] = [np.concatenate([mem[j] for j in rng.integers(0, len(mem), len(mem))]) for _ in range(NB)]
        else:
            yy = y[ix][loc]
            p_, n_ = loc[yy], loc[~yy]
            boots[g] = [np.r_[rng.choice(p_, len(p_)), rng.choice(n_, len(n_))] for _ in range(NB)]

    def diff(a_, b_, g):
        ix, k = G[g]
        yy = y[ix]
        loc = np.nonzero(k)[0]
        x0 = f.auc(yy[loc], a_[loc]) - f.auc(yy[loc], b_[loc])
        vals = [f.auc(yy[b], a_[b]) - f.auc(yy[b], b_[b]) for b in boots[g]]
        return [float(x0), *map(float, np.percentile(vals, (2.5, 97.5)))]

    def single(a_, g):
        ix, k = G[g]
        loc = np.nonzero(k)[0]
        x0 = f.auc(y[ix][loc], a_[loc])
        vals = [f.auc(y[ix][b], a_[b]) for b in boots[g]]
        return [float(x0), *map(float, np.percentile(vals, (2.5, 97.5)))]

    R = {"teacher_ens": json.loads((ENS / "teacher.json").read_text()), "rep": {}, "ens": {}, "auc": {}}
    pick = lambda T, V, g: (T if not g.endswith("_val") else V)
    for exp in kd.STUDENTS:
        Tk, Vk = scores(kd.OUT, exp, OLD + NEW)
        Tp, Vp = scores(c3.OUT / "all", exp, OLD + NEW)
        Te, Ve = scores(ENS, exp, OLD)
        sl = {s: i for i, s in enumerate(OLD + NEW)}
        m_ = lambda A, ss: A[[sl[s] for s in ss]].mean(0)
        for g in G:
            K_, P_ = pick(Tk, Vk, g), pick(Tp, Vp, g)
            E_ = pick(Te, Ve, g)
            rec = {f"{nm}": diff(m_(K_, ss), m_(P_, ss), g) for nm, ss in (("R1", R1), ("R2", R2), ("orig", OLD), ("all9", OLD + NEW))}
            ix, k = G[g]
            loc = np.nonzero(k)[0]
            sd = [f.auc(y[ix][loc], K_[i][loc]) - f.auc(y[ix][loc], P_[i][loc]) for i in range(9)]
            mu, se = float(np.mean(sd)), float(np.std(sd, ddof=1) / 3)
            rec["single_mean"] = [mu, mu - 2.306 * se, mu + 2.306 * se]
            rec["single_diffs"] = [float(x) for x in sd]
            okR = lambda x: x[1] > 0
            rec["verdict"] = ("replicated" if okR(rec["R1"]) and okR(rec["R2"]) else
                              "partly" if rec["R1"][0] > 0 and rec["R2"][0] > 0 else "not replicated")
            R["rep"][f"{exp}/{g}"] = rec
            e_rd = diff(E_.mean(0), K_[:3].mean(0), g)
            e_pl = diff(E_.mean(0), P_[:3].mean(0), g)
            vv = lambda x: "better" if x[1] > 0 else "worse" if x[2] < 0 else "no clear difference"
            R["ens"][f"{exp}/{g}"] = {"ens_minus_rad": e_rd, "ens_minus_plain": e_pl, "verdict": vv(e_rd)}
            R["auc"][f"{exp}/{g}"] = {"plain9": single(P_.mean(0), g), "kd9": single(K_.mean(0), g),
                                     "ens3": single(E_.mean(0), g), "plain_R1": single(m_(P_, R1), g), "kd_R1": single(m_(K_, R1), g),
                                     "plain_R2": single(m_(P_, R2), g), "kd_R2": single(m_(K_, R2), g)}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = f.ROOT / "reports" / f"cxr3_kd_more_{stamp}.json"
    js.write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    d = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    GN = {"vindr": "VinDr-PCXR test", "kermany": "Kermany test", "vindr_val": "VinDr-PCXR validation",
          "kermany_val": "Kermany validation", "nih_child": "NIH children *", "nih_adult": "NIH adults *"}
    tv = R["teacher_ens"]["val_mean_auc"]
    L = ["# Three-dataset distillation: six new seeds and a two-model teacher (D-099)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr3_kd_more.py report`. Rules: the script's "
         "docstring, fixed before the new runs. AUC differences in points with 95% CIs (2,000 paired bootstrap resamples; "
         "patients for NIH). \\* not independent on NIH (D-083).", "",
         "## (3) Replication: distilled (RAD-DINO teacher) minus plain", "",
         "| Student | Set | R1 (seeds 3-5) | R2 (seeds 6-8) | Verdict | Original (0-2) | 9-seed ensembles | Mean single-seed |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for exp in kd.STUDENTS:
        for g in G:
            r = R["rep"][f"{exp}/{g}"]
            L.append(f"| {kd.SNAME[exp]} | {GN[g]} | {d(r['R1'])} | {d(r['R2'])} | **{r['verdict']}** | {d(r['orig'])} | "
                     f"{d(r['all9'])} | {d(r['single_mean'])} |")
    L += ["", "## 9-seed ensemble AUC", "", "| Student | Set | Plain | Distilled |", "| --- | --- | --- | --- |"]
    for exp in kd.STUDENTS:
        for g in G:
            r = R["auc"][f"{exp}/{g}"]
            L.append(f"| {kd.SNAME[exp]} | {GN[g]} | {c(r['plain9'])} | {c(r['kd9'])} |")
    L += ["", "## (7) Two-model teacher (mean of RAD-DINO and EmbeddingGemma probe logits)", "",
          f"Teacher validation AUC (mean of Kermany and VinDr-PCXR): RAD-DINO {100 * tv['raddino']:.1f}, EmbeddingGemma "
          f"{100 * tv['gemma']:.1f}, average {100 * tv['average']:.1f}.", "",
          "| Student | Set | Two-model distilled AUC | minus RAD-DINO distilled | Verdict | minus plain |",
          "| --- | --- | --- | --- | --- | --- |"]
    for exp in kd.STUDENTS:
        for g in G:
            r = R["ens"][f"{exp}/{g}"]
            L.append(f"| {kd.SNAME[exp]} | {GN[g]} | {c(R['auc'][f'{exp}/{g}']['ens3'])} | {d(r['ens_minus_rad'])} | "
                     f"**{r['verdict']}** | {d(r['ens_minus_plain'])} |")
    md = js.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["teacher-ens", "train-ens", "train-seeds", "report"])
    ap.add_argument("--exps", default=",".join(kd.STUDENTS))
    a = ap.parse_args()
    {"teacher-ens": cmd_teacher_ens, "train-ens": cmd_train_ens, "train-seeds": cmd_train_seeds, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

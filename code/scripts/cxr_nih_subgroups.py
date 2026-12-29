"""NIH ChestX-ray14 subgroups: view position (PA / AP), sex and age, for every D-094 model (D-100).

Owner's request 2026-12-23 ("do 1, 2, 3, 4, and 7"), item 4: do the adult-only and adult + child models lean on view
position, a known shortcut (AP films come mostly from sicker, bed-bound patients)? Rules fixed here before scoring.
No training; uses the saved scores of the 37 D-094 models (scripts/cxr_adult_child.py model_scores).

Population  NIH official test. Adults (age >= 18) are primary; children (< 18) secondary (small).
Metadata    View Position, Patient Sex, Patient Age from Data_Entry_2017_v2020.csv (via nih_row in split_v1.csv).
Subgroups   view PA / AP; sex M / F; age 18-39 / 40-59 / 60+ (adults).
Measures    V0  pneumonia prevalence by view; AUC of view alone (AP = 1) for pneumonia.
            V1  per model: overall AUC minus within-view AUC (only pneumonia-normal pairs of the same view count;
                pair-weighted over PA and AP). 95% CI from 2,000 patient bootstrap resamples (stratified by any pneumonia
                image). 'view contributes' if the CI lower bound > 0; 'no sign' if the CI includes 0; 'within-view higher'
                if the upper bound < 0.
            V2  per model: AUC of the score for AP vs PA among normal images (how much the score encodes view without
                disease), with CI. Descriptive.
            Sub per model and subgroup: AUC with CI; sensitivity / specificity at the 90% target with the D-094 cut-offs
                (two-half patient split of the official test, seed 0, recomputed identically). Descriptive.
Not independent on NIH: models built on RAD-DINO or EmbeddingGemma (D-083), marked *.

    python scripts/cxr_nih_subgroups.py      # reports/cxr_nih_subgroups_<stamp>.md (+ .json)
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cxr_adult_child as ac  # noqa: E402
import cxr_threesite as c3  # noqa: E402
import nih_cxr14 as nh  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import pcxr_operating_points as op  # noqa: E402

NB = 2000
AGES = ((18, 40, "18-39"), (40, 60, "40-59"), (60, 200, "60+"))


def within_auc(y, s, strata):
    num = den = 0.0
    for k in np.unique(strata):
        m = strata == k
        npos, nneg = y[m].sum(), (~y[m]).sum()
        if npos and nneg:
            num += f.auc(y[m], s[m]) * npos * nneg
            den += npos * nneg
    return num / den


def main():
    tgt, site, split, child, pid = ac.light()
    n = len(tgt)
    y = tgt != 0
    rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    nr = [r for r in rows if r["site"] == "nih"]
    n0 = int(np.nonzero(site == 2)[0][0])
    assert len(nr) == (site == 2).sum()
    D = list(csv.DictReader(open(nh.NIH / "Data_Entry_2017_v2020.csv", newline="")))
    view = np.full(n, "", object)
    sex = np.full(n, "", object)
    age = np.full(n, -1)
    for i, r in enumerate(nr):
        d = D[int(r["nih_row"])]
        assert str(int(d["Patient ID"])) == str(int(r["patient"]))
        view[n0 + i], sex[n0 + i], age[n0 + i] = d["View Position"], d["Patient Sex"], int(d["Patient Age"])
    te = np.nonzero(split == "test")[0]
    groups = {"nih_adult": te[(site[te] == 2) & ~child[te]], "nih_child": te[(site[te] == 2) & child[te]]}
    S, META = ac.model_scores(site, split, n)

    # D-094 cut-offs: two-half patient split, identical to cxr_adult_child.cmd_report
    half = {}
    for g, ix in groups.items():
        up = np.unique(pid[ix])
        anyp = {u: y[ix][pid[ix] == u].any() for u in up}
        rng = np.random.default_rng(0)
        hp = {}
        for grp in ([u for u in up if anyp[u]], [u for u in up if not anyp[u]]):
            for k, u in enumerate(rng.permutation(np.array(grp, dtype=object))):
                hp[u] = k % 2
        half[g] = np.array([hp[pid[i]] for i in ix])

    def boots(ix):
        rng = np.random.default_rng(0)
        up, inv = np.unique(pid[ix], return_inverse=True)
        mem = [np.nonzero(inv == i)[0] for i in range(len(up))]
        anyp = np.array([y[ix][m].any() for m in mem])
        st = [np.nonzero(anyp)[0], np.nonzero(~anyp)[0]]
        return [np.concatenate([mem[j] for s_ in st for j in s_[rng.integers(0, len(s_), len(s_))]]) for _ in range(NB)]

    ci = lambda vals, x0: [float(x0), *map(float, np.nanpercentile(vals, (2.5, 97.5)))]
    R = {"n": {}, "V0": {}, "models": META, "V1": {}, "V2": {}, "sub": {}}
    for g, ix in groups.items():
        B = boots(ix)
        yy, vv, ss, aa = y[ix], view[ix], sex[ix], age[ix]
        ap = vv == "AP"
        R["n"][g] = {"images": int(len(ix)), "pneumonia": int(yy.sum()), "AP": int(ap.sum()), "PA": int((vv == "PA").sum()),
                     "AP_pneumonia": int((ap & yy).sum()), "PA_pneumonia": int((~ap & yy).sum())}
        R["V0"][g] = {"prev_AP": float(yy[ap].mean()), "prev_PA": float(yy[~ap].mean()),
                      "view_auc": ci([f.auc(yy[b], ap[b].astype(float)) for b in B], f.auc(yy, ap.astype(float)))}
        sub = {"view PA": vv == "PA", "view AP": ap, "sex M": ss == "M", "sex F": ss == "F"}
        if g == "nih_adult":
            sub |= {f"age {nm}": (aa >= lo) & (aa < hi) for lo, hi, nm in AGES}
        for key, s in S.items():
            st = s[ix]
            assert np.isfinite(st).all()
            ov = lambda b: f.auc(yy[b], st[b]) - within_auc(yy[b], st[b], vv[b])
            x = ci([ov(b) for b in B], ov(np.arange(len(ix))))
            R["V1"][f"{key}/{g}"] = {"overall": float(f.auc(yy, st)), "within": float(within_auc(yy, st, vv)), "diff": x,
                                     "verdict": "view contributes" if x[1] > 0 else "within-view higher" if x[2] < 0 else "no sign"}
            nm_ = ~yy
            R["V2"][f"{key}/{g}"] = ci([f.auc(ap[b][nm_[b]], st[b][nm_[b]]) for b in B], f.auc(ap[nm_], st[nm_]))
            flag = np.zeros(len(ix), bool)
            h = half[g]
            for k in (0, 1):
                flag[h != k] = st[h != k] >= op.thr_for_sens(st[h == k], yy[h == k], 0.90)
            for sn, m in sub.items():
                loc = np.nonzero(m)[0]
                if yy[loc].sum() < 5:
                    continue
                Bs = [b[m[b]] for b in B[:500]]
                R["sub"][f"{key}/{g}/{sn}"] = {
                    "n_pos": int(yy[loc].sum()), "n_neg": int((~yy[loc]).sum()),
                    "auc": ci([f.auc(yy[b], st[b]) if 0 < yy[b].sum() < len(b) else np.nan for b in Bs], f.auc(yy[loc], st[loc])),
                    "sens": float(flag[loc][yy[loc]].mean()), "spec": float((~flag[loc][~yy[loc]]).mean())}
            print("scored", key, g, flush=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    js = f.ROOT / "reports" / f"cxr_nih_subgroups_{stamp}.json"
    js.write_text(json.dumps(R, indent=1))
    c = lambda x: f"{100 * x[0]:.1f} ({100 * x[1]:.1f}-{100 * x[2]:.1f})"
    d = lambda x: f"{100 * x[0]:+.1f} [{100 * x[1]:+.1f}, {100 * x[2]:+.1f}]"
    TR = {"adult": "Adults", "both": "Adults + children", "none": "None"}
    star = lambda k: "" if META[k]["indep_nih"] else " *"
    lab = lambda k: f"{TR[META[k]['train']]} | {META[k]['family']} | {META[k]['name']}{star(k)}"
    L = ["# NIH ChestX-ray14 subgroups: view position, sex and age (D-100)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr_nih_subgroups.py`. Rules: the script's docstring, "
         "fixed before scoring. Official NIH test; 95% CIs from 2,000 patient bootstrap resamples. \\* not independent (D-083).", ""]
    for g, gn in (("nih_adult", "NIH adults"), ("nih_child", "NIH children")):
        nn = R["n"][g]
        v0 = R["V0"][g]
        L += [f"## {gn}", "",
              f"{nn['images']} images, {nn['pneumonia']} pneumonia. AP {nn['AP']} ({nn['AP_pneumonia']} pneumonia), PA {nn['PA']} "
              f"({nn['PA_pneumonia']} pneumonia). Pneumonia prevalence AP {100 * v0['prev_AP']:.1f}% vs PA {100 * v0['prev_PA']:.1f}%; "
              f"view alone predicts pneumonia with AUC {c(v0['view_auc'])}.", "",
              "| Trained on | Model type | Backbone | Overall AUC | Within-view AUC | Overall minus within (V1) | Verdict | Score: AP vs PA among normals (V2) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for k in S:
            r = R["V1"][f"{k}/{g}"]
            L.append(f"| {lab(k)} | {100 * r['overall']:.1f} | {100 * r['within']:.1f} | {d(r['diff'])} | **{r['verdict']}** | {c(R['V2'][f'{k}/{g}'])} |")
        sns = [s_ for s_ in ("view PA", "view AP", "sex M", "sex F", "age 18-39", "age 40-59", "age 60+") if any(f"/{g}/{s_}" in x for x in R["sub"])]
        L += ["", f"### {gn}: AUC by subgroup", "", "| Trained on | Model type | Backbone | " + " | ".join(sns) + " |",
              "| --- | --- | --- | " + " | ".join("---" for _ in sns) + " |"]
        for k in S:
            L.append(f"| {lab(k)} | " + " | ".join(c(R['sub'][f'{k}/{g}/{s_}']['auc']) if f'{k}/{g}/{s_}' in R['sub'] else '-' for s_ in sns) + " |")
        L += ["", f"### {gn}: sensitivity / specificity (%) by subgroup at the 90% target (D-094 cut-offs)", "",
              "| Trained on | Model type | Backbone | " + " | ".join(sns) + " |", "| --- | --- | --- | " + " | ".join("---" for _ in sns) + " |"]
        for k in S:
            L.append(f"| {lab(k)} | " + " | ".join(
                f"{100 * R['sub'][f'{k}/{g}/{s_}']['sens']:.0f} / {100 * R['sub'][f'{k}/{g}/{s_}']['spec']:.0f}" if f'{k}/{g}/{s_}' in R['sub'] else '-'
                for s_ in sns) + " |")
        L.append("")
    md = js.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

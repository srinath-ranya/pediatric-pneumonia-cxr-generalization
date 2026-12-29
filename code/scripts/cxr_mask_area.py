"""Do the lung masks under-segment pneumonia? (owner's request 2026-12-25; D-110)

Reads only saved outputs: `runs/lungcrop3/boxes.npz` (D-105: box, QC flag and lung area for every image of the
three-site index space) and, for Kermany and the VinDr-PCXR test set, the full D-098 masks. No images, no GPU.

Per dataset (Kermany, VinDr-PCXR train+val+test, NIH adults, NIH children), pneumonia vs normal:
  - QC failure rate (both lungs found and >= 5% of the image);
  - lung area (fraction of the 448 x 448 image) and fill ratio (lung area / crop-box area), QC-passing images;
  - AUC of 'smaller mask -> pneumonia' (AUC of minus the measure) with a 95% bootstrap CI (2,000 resamples;
    patients for NIH, images otherwise);
  - Kermany and VinDr-PCXR test only: left/right asymmetry |L - R| / (L + R), with the two lungs split at the box's
    centre column, AUC of 'more asymmetric -> pneumonia'.
Reading: AUC near 50 = masks do not depend on the label; well above 50 = pneumonia masks are smaller / more
lopsided, consistent with the segmenter leaving out diseased lung. Area also depends on framing and age (Kermany
pneumonia and normal films differ in size and patient age), so area alone cannot prove under-segmentation;
asymmetry is less sensitive to framing.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cxr_threesite as c3  # noqa: E402
import cxr_shortcut as cs  # noqa: E402
import cxr3_lungcrop as lc  # noqa: E402

NB = 2000


def auc_ci(y, s, groups=None):
    a = roc_auc_score(y, s)
    rng = np.random.default_rng(0)
    if groups is None:
        groups = np.arange(len(y))
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.nonzero(inv == g)[0] for g in range(len(ug))]
    bs = []
    for _ in range(NB):
        ix = np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))])
        if y[ix].min() != y[ix].max():
            bs.append(roc_auc_score(y[ix], s[ix]))
    return [float(a), *map(float, np.percentile(bs, (2.5, 97.5)))]


def asym(M, B, Q):
    out = np.full(len(M), np.nan)
    for i in range(len(M)):
        if not Q[i]:
            continue
        mid = (B[i, 2] + B[i, 3]) // 2
        l, r = M[i][:, :mid].sum(), M[i][:, mid:].sum()
        out[i] = abs(l - r) / max(l + r, 1)
    return out


def main():
    _, _, tgt, site, split, child, pid = c3.load_light()
    Z = np.load(lc.OUT / "boxes.npz")
    B, Q, A = Z["boxes"].astype(np.int64), Z["qc"].astype(bool), Z["area"]  # int16 boxes overflow when multiplied
    box = ((B[:, 1] - B[:, 0]) * (B[:, 3] - B[:, 2])) / 448 ** 2
    fill = A / np.maximum(box, 1e-6)
    y = tgt != 0
    nK = int((site == 0).sum())
    G = {"Kermany": site == 0, "VinDr-PCXR": site == 1, "NIH adults": (site == 2) & ~child,
         "NIH children": (site == 2) & child}
    R = {}
    for g, k in G.items():
        grp = pid[k] if g.startswith("NIH") else None
        yk, qk = y[k], Q[k]
        r = {"n_pneu": int(yk.sum()), "n_norm": int((~yk).sum()),
             "qc_fail_pneu": float(1 - qk[yk].mean()), "qc_fail_norm": float(1 - qk[~yk].mean())}
        ok = qk
        gq = None if grp is None else grp[ok]
        for nm, x in (("area", A[k]), ("fill", fill[k])):
            r[nm] = {"pneu": float(np.median(x[ok & yk])), "norm": float(np.median(x[ok & ~yk])),
                     "auc_smaller": auc_ci(yk[ok], -x[ok], gq)}
        R[g] = r
        print(g, json.dumps(r), flush=True)
    # asymmetry from the full D-098 masks
    Mk, Qk = cs.lung("kermany")
    ak = asym(Mk, B[:nK], Q[:nK])
    Mt, _ = cs.lung("vindr_test")
    Mt = Mt[lc.vindr_test_order()]
    vt = np.nonzero((site == 1) & (split == "test"))[0]
    at = asym(Mt, B[vt], Q[vt])
    for g, a_, yy in (("Kermany", ak, y[:nK]), ("VinDr-PCXR test", at, y[vt])):
        ok = ~np.isnan(a_)
        R.setdefault(g, {})["asym"] = {"pneu": float(np.median(a_[ok & yy])), "norm": float(np.median(a_[ok & ~yy])),
                                       "auc_more": auc_ci(yy[ok], a_[ok])}
        print(g, "asym", R[g]["asym"], flush=True)
    # Kermany bacterial vs viral (tgt 1 = bacterial, 2 = viral in pcxr_finetune labels)
    kb = (site == 0) & (tgt > 0) & Q
    R["Kermany"]["bact_vs_viral_area"] = auc_ci(tgt[kb] == 1, -A[kb])

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "reports" / f"cxr_mask_area_{stamp}"
    out.with_suffix(".json").write_text(json.dumps(R, indent=1))
    pc = lambda v: f"{100 * v:.1f}"
    ci = lambda v: f"{100 * v[0]:.1f} ({100 * v[1]:.1f}-{100 * v[2]:.1f})"
    L = [f"# Do the lung masks under-segment pneumonia? (D-110)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/cxr_mask_area.py`. Masks: TorchXRayVision "
         "PSPNet (adult-trained), left + right lung, probability > 0.5 (D-098, D-105). AUC (%) of 'smaller mask -> "
         "pneumonia' with 95% bootstrap CI (patients for NIH). 50 = masks unrelated to the label.", "",
         "| Dataset | Pneumonia / normal | QC fail, pneumonia / normal (%) | Median lung area, pneumonia / normal (% of image) | AUC: smaller area | Median fill of crop box, pneumonia / normal (%) | AUC: smaller fill |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for g in G:
        r = R[g]
        L.append(f"| {g} | {r['n_pneu']:,} / {r['n_norm']:,} | {pc(r['qc_fail_pneu'])} / {pc(r['qc_fail_norm'])} | "
                 f"{pc(r['area']['pneu'])} / {pc(r['area']['norm'])} | {ci(r['area']['auc_smaller'])} | "
                 f"{pc(r['fill']['pneu'])} / {pc(r['fill']['norm'])} | {ci(r['fill']['auc_smaller'])} |")
    L += ["", "Left/right asymmetry |L - R| / (L + R), split at the crop box's centre column (full masks available for "
          "these two sets only):", "", "| Dataset | Median asymmetry, pneumonia / normal (%) | AUC: more asymmetric |",
          "| --- | --- | --- |"]
    for g in ("Kermany", "VinDr-PCXR test"):
        s_ = R[g]["asym"]
        L.append(f"| {g} | {pc(s_['pneu'])} / {pc(s_['norm'])} | {ci(s_['auc_more'])} |")
    L += ["", f"Kermany, bacterial vs viral, AUC of smaller area -> bacterial: {ci(R['Kermany']['bact_vs_viral_area'])}.",
          "", "Caveat: lung area also depends on framing and age, which differ between pneumonia and normal films on "
          "Kermany (D-038 audit), so a smaller pneumonia mask there is not by itself proof of under-segmentation."]
    out.with_suffix(".md").write_text("\n".join(L), encoding="utf-8")
    print(out.with_suffix(".md"))


if __name__ == "__main__":
    main()

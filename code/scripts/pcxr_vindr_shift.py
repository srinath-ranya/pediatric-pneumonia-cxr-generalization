"""Why do the pediatric CXR models fail on VinDr-PCXR? (D-056 follow-up; exploratory, owner's request 2026-12-21.)

Exploratory analysis after the external test. None of it changes the D-053 verdicts. It reuses the saved caches and
scores in runs/pcxr/external_vindr/ (with the owner's 4-image polarity fix). Nothing here is tuned on VinDr-PCXR except
where stated: the linear probes in C use VinDr labels with 5-fold cross-validation, only to ask whether the features
contain the information.

A  Scores: where do VinDr normal and pneumonia images fall on P(pneumonia), compared with Kermany's test images?
B  Appearance: simple image statistics in each dataset, and how well each one alone predicts pneumonia in each dataset
   (a cue the models could have learned on Kermany that does not hold on VinDr). Domain classifier, Kermany vs VinDr.
C  Representation: 5-fold linear probes on VinDr with ConvNeXt-Tiny features, fine-tuned on Kermany (3 seeds) and
   ImageNet-only. If the probe works, the information is in the features and the Kermany head does not transfer; if
   not, the features do not see VinDr pneumonia.
D  Subgroups of the primary set: radiologist, age band, framing (correlation with the mean Kermany image).
E  Label-free appearance matching at test time: VinDr intensities mapped to the Kermany histogram, and centre crops
   (tighter framing). Uses no VinDr labels, so it is not tuning, but it is post hoc.

Images, per-image values and features stay under runs/ (git-ignored); the report holds aggregates only.

    python scripts/pcxr_vindr_shift.py     # reports/pcxr_vindr_shift_<stamp>.md (+ .json)
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_distill as d  # noqa: E402
import pcxr_external_vindr as v  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HEAD, SEEDS, OUT = v.HEAD, d.SEEDS, v.OUT / "shift"
auc = f.auc


def ci_auc(pos, s, n=2000):
    rng, b = np.random.default_rng(0), []
    while len(b) < n:
        i = rng.integers(0, len(pos), len(pos))
        if 0 < pos[i].sum() < len(i):
            b.append(auc(pos[i], s[i]))
    return [float(auc(pos, s)), *map(float, np.percentile(b, (2.5, 97.5)))]


def best(pos, s):
    a = auc(pos, s)
    return max(a, 1 - a)


def img_stats(X):
    """Per-image statistics on 448 x 448 uint8 images (computed on a 224 x 224 copy)."""
    x = torch.from_numpy(np.asarray(X)).float().unsqueeze(1)
    out = []
    for i in range(0, len(x), 256):
        b = F.avg_pool2d(x[i:i + 256].cuda(), 2) / 255
        flat = b.flatten(1)
        q = torch.quantile(flat, torch.tensor([0.05, 0.5, 0.95], device=b.device), dim=1).T
        lap = (b[:, :, 1:-1, 1:-1] * 4 - b[:, :, :-2, 1:-1] - b[:, :, 2:, 1:-1] - b[:, :, 1:-1, :-2] - b[:, :, 1:-1, 2:])
        h, w = b.shape[-2:]
        centre = b[:, :, h // 4:3 * h // 4, w // 4:3 * w // 4].flatten(1).mean(1)
        border = (flat.sum(1) - b[:, :, h // 4:3 * h // 4, w // 4:3 * w // 4].flatten(1).sum(1)) / (h * w * 3 / 4)
        out.append(torch.stack([flat.mean(1), flat.std(1), q[:, 0], q[:, 1], q[:, 2], (flat < 0.05).float().mean(1),
                                (flat > 0.95).float().mean(1), lap.flatten(1).std(1), centre - border], 1).cpu())
    return torch.cat(out).numpy()


STAT_NAMES = ("mean", "std", "p05", "median", "p95", "share black", "share white", "sharpness", "centre minus border")


def template_corr(X, ref):
    from PIL import Image
    small = lambda a: np.asarray(Image.fromarray(np.asarray(a, np.uint8)).resize((64, 64), Image.BILINEAR), np.float32)
    z = lambda a: (a - a.mean()) / (a.std() + 1e-6)
    return np.array([z(small(x)).ravel() @ ref / ref.size for x in X])


@torch.no_grad()
def features(net, X, bs=64):
    """Penultimate features (input of the last Linear layer) and probabilities."""
    lin = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-1]
    store = []
    h = lin.register_forward_hook(lambda m, i, o: store.append(i[0].float().cpu()))
    P = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            P.append(net(X[i:i + bs].cuda().float().div_(255)).float().softmax(1).cpu())
    h.remove()
    return torch.cat(store).numpy(), torch.cat(P).numpy()


def probe(Z, pos, seed=0):
    """5-fold cross-validated logistic regression AUC (out-of-fold scores pooled)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s = np.zeros(len(pos))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Z, pos):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(Z[tr], pos[tr])
        s[te] = m.predict_proba(Z[te])[:, 1]
    return s


def hist_match(X, ref_cdf):
    out = np.empty_like(X)
    for i, x in enumerate(X):
        cdf = np.cumsum(np.bincount(x.ravel(), minlength=256)) / x.size
        out[i] = np.searchsorted(ref_cdf, cdf).clip(0, 255).astype(np.uint8)[x]
    return out


def crop(X, frac):
    x = torch.from_numpy(np.asarray(X)).unsqueeze(1).float()
    n = int(round(448 * frac))
    o = (448 - n) // 2
    return F.interpolate(x[:, :, o:o + n, o:o + n], size=(448, 448), mode="bilinear", align_corners=False).round().byte()


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    meta, _ = v.load_meta()
    M = v.masks(meta)
    main_ = M["pos"] | M["normal"]
    pos = M["pos"][main_]
    XV = np.load(v.OUT / "cache_stretch448.npy")
    _, yk, split, _, XK = d.get_X()
    XKn = XK[:, 0].numpy()
    te, trn = split == "test", split == "train"
    kpos = yk[te] != 0
    R = {"n": {"vindr_pos": int(pos.sum()), "vindr_neg": int((~pos).sum()), "kermany_test_pos": int(kpos.sum()),
               "kermany_test_neg": int((~kpos).sum())}}

    # A. score distributions (3-seed ensemble, already saved)
    PV = np.mean([np.load(v.OUT / "scores" / "ft" / HEAD / f"s{s}.npy") for s in SEEDS], 0)
    PK = np.mean([json.loads((f.RUNS / HEAD / f"s{s}.json").read_text())["test_probs"] for s in SEEDS], 0)
    SV, SK = 1 - PV[:, 0], 1 - PK[:, 0]
    q = lambda s: [float(x) for x in np.percentile(s, (25, 50, 75))] + [float((s >= 0.5).mean())]
    R["A"] = {"vindr_normal": q(SV[M["normal"]]), "vindr_pneumonia": q(SV[M["pos"]]),
              "kermany_normal": q(SK[~kpos]), "kermany_pneumonia": q(SK[kpos]),
              "vindr_pneumonia_bacterial_share": float((PV[M["pos"], 1] > PV[M["pos"], 2]).mean())}
    print("A done", flush=True)

    # B. appearance
    ref = XKn[trn][:: max(1, trn.sum() // 1000)]
    from PIL import Image
    small = lambda a: np.asarray(Image.fromarray(np.asarray(a, np.uint8)).resize((64, 64), Image.BILINEAR), np.float32)
    z = lambda a: (a - a.mean()) / (a.std() + 1e-6)
    tmpl = z(np.mean([small(x) for x in ref], 0)).ravel()
    stV, stK = img_stats(XV), img_stats(XKn[te])
    R["B"] = {"stats": {n: {"kermany_median": float(np.median(stK[:, j])), "vindr_median": float(np.median(stV[:, j])),
                            "domain_auc": best(np.r_[np.zeros(len(stK)), np.ones(len(stV))].astype(bool), np.r_[stK[:, j], stV[:, j]]),
                            "kermany_pneumonia_auc": best(kpos, stK[:, j]),
                            "vindr_pneumonia_auc": best(pos, stV[main_][:, j])} for j, n in enumerate(STAT_NAMES)}}
    cV, cK = template_corr(XV, tmpl), template_corr(XKn[te], tmpl)
    R["B"]["framing"] = {"kermany_median": float(np.median(cK)), "vindr_median": float(np.median(cV)),
                         "kermany_pneumonia_auc": best(kpos, cK), "vindr_pneumonia_auc": best(pos, cV[main_])}
    thumbs = lambda X: np.stack([small(x)[::2, ::2].ravel() for x in X]) / 255
    TK, TV = thumbs(XKn[te]), thumbs(XV)
    dom = np.r_[np.zeros(len(TK)), np.ones(len(TV))].astype(bool)
    R["B"]["domain_classifier_thumbnail_auc"] = float(auc(dom, probe(np.r_[TK, TV], dom)))
    R["B"]["stats_only_pneumonia_probe"] = {"kermany": ci_auc(kpos, probe(stK, kpos)),
                                            "vindr": ci_auc(pos, probe(stV[main_], pos))}
    print("B done", flush=True)

    # C. representation probes
    XVt = torch.from_numpy(XV).unsqueeze(1)
    XKt = XK[torch.from_numpy(te)]
    C = {}
    for s in SEEDS:
        net = d.load(HEAD, (f.RUNS / HEAD / f"s{s}.json").with_suffix(".pt"))
        ZV, _ = features(net, XVt)
        ZK, _ = features(net, XKt)
        C[f"finetuned_s{s}"] = {"vindr_probe": ci_auc(pos, probe(ZV[main_], pos)),
                               "kermany_test_probe": ci_auc(kpos, probe(ZK, kpos)),
                               "domain_auc": float(auc(dom, probe(np.r_[ZK, ZV], dom)))}
        del net
        torch.cuda.empty_cache()
        print("C seed", s, flush=True)
    net, _ = f.build(HEAD)
    net = net.cuda().eval()
    ZV, _ = features(net, XVt)
    ZK, _ = features(net, XKt)
    C["imagenet_only"] = {"vindr_probe": ci_auc(pos, probe(ZV[main_], pos)), "kermany_test_probe": ci_auc(kpos, probe(ZK, kpos)),
                          "domain_auc": float(auc(dom, probe(np.r_[ZK, ZV], dom)))}
    R["C"] = C
    R["C"]["ensemble_zero_shot"] = ci_auc(pos, SV[main_])
    print("C done", flush=True)

    # D. subgroups
    rad = {}
    with open(v.OUT.parents[2] / "datasets" / "VinDr-PCXR" / "image_labels_test.csv", newline="") as fh:
        for x in csv.DictReader(fh):
            rad[x["image_id"]] = x["rad_ID"]
    rid = np.array([rad[m["image_id"]] for m in meta])
    age = np.array([np.nan if m["age"] is None else m["age"] for m in meta])
    D = {"radiologist": {}, "age": {}, "framing": {}}
    for r_ in sorted(set(rid)):
        sel = main_ & (rid == r_)
        D["radiologist"][r_] = {"n_images": int((rid == r_).sum()), "pos": int(M["pos"][sel].sum()), "neg": int(M["normal"][sel].sum()),
                                "pneumonia_share_of_all": float(M["pos"][rid == r_].mean()),
                                "auc": ci_auc(M["pos"][sel], SV[sel]) if 5 <= M["pos"][sel].sum() < sel.sum() - 5 else None}
    for lo, hi, n in ((0, 1, "under 1"), (1, 6, "1-5"), (6, 11, "6-10"), (11, 99, "over 10")):
        sel = main_ & (age >= lo) & (age < hi)
        D["age"][n] = {"pos": int(M["pos"][sel].sum()), "neg": int(M["normal"][sel].sum()),
                       "auc": ci_auc(M["pos"][sel], SV[sel]) if 5 <= M["pos"][sel].sum() < sel.sum() - 5 else None}
    D["age"]["missing"] = int((main_ & np.isnan(age)).sum())
    D["age"]["pneumonia_vs_age_auc"] = best(pos, np.nan_to_num(age[main_], nan=np.nanmedian(age)))
    cut = np.percentile(cV[main_], (33.3, 66.7))
    for k, (lo, hi) in enumerate(((-9, cut[0]), (cut[0], cut[1]), (cut[1], 9))):
        sel = main_ & (cV >= lo) & (cV < hi)
        D["framing"][["least Kermany-like", "middle", "most Kermany-like"][k]] = {
            "pos": int(M["pos"][sel].sum()), "neg": int(M["normal"][sel].sum()), "auc": ci_auc(M["pos"][sel], SV[sel])}
    R["D"] = D
    print("D done", flush=True)

    # E. label-free appearance matching (ConvNeXt-Tiny 3-seed ensemble)
    ref_cdf = np.cumsum(np.bincount(XKn[trn][::4].ravel(), minlength=256)).astype(np.float64)
    ref_cdf /= ref_cdf[-1]
    variants = {"as tested": XVt, "histogram matched to Kermany": torch.from_numpy(hist_match(XV, ref_cdf)).unsqueeze(1),
                "centre crop 85%": crop(XV, 0.85), "centre crop 70%": crop(XV, 0.70)}
    variants["histogram matched + crop 85%"] = crop(variants["histogram matched to Kermany"][:, 0].numpy(), 0.85)
    nets = [d.load(HEAD, (f.RUNS / HEAD / f"s{s}.json").with_suffix(".pt")) for s in SEEDS]
    E = {}
    for name, X in variants.items():
        P = np.mean([f.predict(n_, X.cuda(), np.arange(len(X))) for n_ in nets], 0)
        S = 1 - P[:, 0]
        E[name] = {"auc": ci_auc(pos, S[main_]), "share_called_pneumonia_argmax": [float((P[M["pos"]].argmax(1) != 0).mean()),
                                                                                   float((P[M["normal"]].argmax(1) != 0).mean())]}
        print("E", name, flush=True)
    R["E"] = E

    stamp = time.strftime("%Y%m%d-%H%M%S")
    (v.REPORTS / f"pcxr_vindr_shift_{stamp}.json").write_text(json.dumps(R, indent=1))
    p = lambda x: f"{100 * x:.1f}"
    c = lambda x: f"{p(x[0])} ({p(x[1])}-{p(x[2])})"
    L = ["# Pediatric CXR: why the models fail on VinDr-PCXR (exploratory)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_vindr_shift.py`. Follow-up to D-056; does not change "
         f"its verdicts. Model: {HEAD}, 3-seed ensemble unless stated. VinDr primary set {R['n']['vindr_pos']} pneumonia / "
         f"{R['n']['vindr_neg']} normal; Kermany clean test {R['n']['kermany_test_pos']} pneumonia / {R['n']['kermany_test_neg']} normal. "
         "AUCs in % with 95% bootstrap CIs over images.", "",
         "## A. Where the scores fall", "", "| Group | P(pneumonia) 25th / median / 75th percentile | Share >= 0.5 |", "| --- | --- | --- |"]
    for k, n in (("kermany_normal", "Kermany normal"), ("kermany_pneumonia", "Kermany pneumonia"),
                 ("vindr_normal", "VinDr normal"), ("vindr_pneumonia", "VinDr pneumonia")):
        a = R["A"][k]
        L.append(f"| {n} | {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f} | {p(a[3])}% |")
    L += ["", f"VinDr pneumonia images given more bacterial than viral probability: {p(R['A']['vindr_pneumonia_bacterial_share'])}%.", "",
          "## B. Image appearance", "",
          "| Statistic | Kermany median | VinDr median | Separates the datasets (AUC) | Predicts pneumonia on Kermany (AUC) | Predicts pneumonia on VinDr (AUC) |",
          "| --- | --- | --- | --- | --- | --- |"]
    for n, s in R["B"]["stats"].items():
        L.append(f"| {n} | {s['kermany_median']:.3f} | {s['vindr_median']:.3f} | {p(s['domain_auc'])} | {p(s['kermany_pneumonia_auc'])} | {p(s['vindr_pneumonia_auc'])} |")
    fr = R["B"]["framing"]
    L += [f"| framing (correlation with the mean Kermany image) | {fr['kermany_median']:.2f} | {fr['vindr_median']:.2f} | - | {p(fr['kermany_pneumonia_auc'])} | {p(fr['vindr_pneumonia_auc'])} |", "",
          "Single-statistic AUCs are in the best direction, so they are optimistic.", "",
          f"- Kermany vs VinDr from 32 x 32 thumbnails (5-fold logistic regression): AUC {p(R['B']['domain_classifier_thumbnail_auc'])}.",
          f"- Pneumonia from the nine statistics together (5-fold logistic regression): Kermany {c(R['B']['stats_only_pneumonia_probe']['kermany'])}, "
          f"VinDr {c(R['B']['stats_only_pneumonia_probe']['vindr'])}.", "",
          "## C. Do the features contain VinDr pneumonia?", "",
          "5-fold cross-validated logistic regression on the penultimate features (uses VinDr labels; diagnostic only).", "",
          "| Features | VinDr probe AUC | Kermany test probe AUC | Kermany vs VinDr from features (AUC) |", "| --- | --- | --- | --- |"]
    for k, x in R["C"].items():
        if k != "ensemble_zero_shot":
            L.append(f"| ConvNeXt-Tiny {k.replace('_', ' ')} | {c(x['vindr_probe'])} | {c(x['kermany_test_probe'])} | {p(x['domain_auc'])} |")
    L += ["", f"For comparison, the Kermany-trained ensemble as tested on VinDr: AUC {c(R['C']['ensemble_zero_shot'])}.", "",
          "## D. Subgroups of the primary set", "", "| Subgroup | Pneumonia / normal | AUC |", "| --- | --- | --- |"]
    for r_, x in R["D"]["radiologist"].items():
        L.append(f"| Radiologist {r_} ({x['n_images']} images, {p(x['pneumonia_share_of_all'])}% pneumonia) | {x['pos']} / {x['neg']} | {c(x['auc']) if x['auc'] else 'too few'} |")
    for n, x in R["D"]["age"].items():
        if isinstance(x, dict):
            L.append(f"| Age {n} | {x['pos']} / {x['neg']} | {c(x['auc']) if x['auc'] else 'too few'} |")
    for n, x in R["D"]["framing"].items():
        L.append(f"| Framing: {n} third | {x['pos']} / {x['neg']} | {c(x['auc'])} |")
    L += ["", f"Age missing for {R['D']['age']['missing']} images. Age alone predicts pneumonia with AUC {p(R['D']['age']['pneumonia_vs_age_auc'])} (best direction).", "",
          "## E. Label-free appearance matching at test time", "",
          "| VinDr images | AUC | Called pneumonia (argmax): pneumonia / normal images |", "| --- | --- | --- |"]
    for n, x in R["E"].items():
        L.append(f"| {n} | {c(x['auc'])} | {p(x['share_called_pneumonia_argmax'][0])}% / {p(x['share_called_pneumonia_argmax'][1])}% |")
    (v.REPORTS / f"pcxr_vindr_shift_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(v.REPORTS / f"pcxr_vindr_shift_{stamp}.md", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

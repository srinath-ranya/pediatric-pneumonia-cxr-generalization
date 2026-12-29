"""One report for the automatic rib / lung / chest-box work (D-119 to D-122).

Reads (never recomputes): runs/ribct/v4/index.csv + drr/*.json (CT DRR labels), the latest
reports/rib_probe_v2_drr_*.json, runs/lungseg/{test,apply}.json, runs/ribseg/test.json + real.json (v1) and
runs/ribseg/v2_run2/test.json + real.json (v2).
(added 2026-12-26) Also runs/ribseg/v3 (FDA), runs/autobox/autobox.json, runs/baselines/kermany_test.json (HybridGNet,
MedSAM; D-123), runs/pedlung_release/{parity,cost}.json, runs/error_map/error_map.json and the latest
reports/cxr3_lungcrop_ours_*.json (D-124), each only if present.
Writes reports/autoseg_<stamp>.md and .json.
"""
import csv
import glob
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def jl(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def f3(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def ci(v):
    return f"{v[0]:.3f} ({v[1]:.3f}-{v[2]:.3f})"


def pct(v):
    return f"{100 * v[0]:.1f} ({100 * v[1]:.1f}-{100 * v[2]:.1f})"


def main():
    J, L = {}, []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    L += ["# Automatic ribs, lungs and chest box (D-119 to D-124)", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/autoseg_report.py`. Research only, not for clinical use.", ""]
    # ---------------------------------------------------------------- 1. CT DRR labels
    rows = [r for r in csv.DictReader(open(ROOT / "runs/ribct/v4/index.csv")) if r["view"] == "0"]
    for r in rows:
        r["thin"] = float(json.loads((ROOT / "runs/ribct/v4/drr" / (r["png"][:-4] + ".json")).read_text())["thick"]) <= 3
    D = {}
    for name, sel in (("thin (<= 3 mm)", True), ("thick (5 mm)", False)):
        s = [r for r in rows if r["thin"] == sel]
        nr = np.array([int(r["n_ribs_right"]) for r in s]); nl = np.array([int(r["n_ribs_left"]) for r in s])
        D[name] = dict(n=len(s), ribs_right_median=float(np.median(nr)), ribs_left_median=float(np.median(nl)),
                       ribs_p10_p90=[float(np.percentile(np.r_[nr, nl], 10)), float(np.percentile(np.r_[nr, nl], 90))],
                       qc_ribs=float(np.mean([r["qc_ribs"] == "1" for r in s])), qc_lungs=float(np.mean([r["qc_lungs"] == "1" for r in s])))
    sp = {}
    for r in rows:
        k = (r["split"], bool(r["thin"] and r["qc_ribs"] == "1"))
        sp[k] = sp.get(k, 0) + 1
    J["drr"] = D
    L += ["## 1. CT-derived radiographs (DRRs) with exact rib and lung masks (D-120)", "",
          f"{len(rows)} Lung-PET-CT-Dx CT series (one per patient), two views each ({2 * len(rows)} images); none failed. "
          "Rule revisions (v1 lung-distance, v2 shape, v3 erosion-everywhere) are kept in the `ct_drr.py` docstring; v4 is the rule of record.", "",
          "| Series | CTs | Ribs per side found, median R / L | 10th-90th pct | Rib QC pass | Lung QC pass |", "| --- | --- | --- | --- | --- | --- |"]
    for k, v in D.items():
        L.append(f"| {k} | {v['n']} | {v['ribs_right_median']:.0f} / {v['ribs_left_median']:.0f} | {v['ribs_p10_p90'][0]:.0f}-{v['ribs_p10_p90'][1]:.0f} | "
                 f"{100 * v['qc_ribs']:.0f}% | {100 * v['qc_lungs']:.0f}% |")
    L += ["", f"Rib labels are used only from thin-slice CTs passing rib QC: train {sp.get(('train', True), 0)}, val {sp.get(('val', True), 0)}, "
          f"test {sp.get(('test', True), 0)} patients. 5 mm CT fuses neighbouring ribs, so those series give lung labels only.", ""]
    # ---------------------------------------------------------------- 2. rib probe v2 vs CT
    pf = sorted(glob.glob(str(ROOT / "reports/rib_probe_v2_drr_*.json")))
    if pf:
        P = jl(pf[-1]); J["probe_drr"] = {g: {k: v for k, v in e.items() if not isinstance(v, list)} for g, e in P["groups"].items()}
        L += ["## 2. Spine-profile wavelet probe (D-119) scored against CT rib positions", "",
              f"Source `{Path(pf[-1]).name}` (the probe is untrained, so all rib-labelled DRRs are a fair test).", "",
              "| Split | Images | Ribs per side found, median | Recall | Precision | Count within ±1 |", "| --- | --- | --- | --- | --- | --- |"]
        for g, e in P["groups"].items():
            L.append(f"| {g} | {e.get('n', '–')} | {e.get('count_median', '–')} | {f3(e.get('recall'))} | {f3(e.get('precision'))} | "
                     f"{f3(e.get('count_exact_or_1'))} |")
        L.append("")
    # ---------------------------------------------------------------- 3. lung segmenter
    T, A = jl(ROOT / "runs/lungseg/test.json"), jl(ROOT / "runs/lungseg/apply.json")
    if T:
        J["lungseg_test"] = T
        seeds = T["seeds"]
        L += ["## 3. Pediatric lung-field segmenter trained on the V7 Kermany outlines (D-121)", "",
              f"U-Net (resnet34), seeds {seeds}; val Dice " + ", ".join("%.3f" % T["val_dice"][str(s)] for s in seeds) + ". "
              f"Held-out Kermany test: {T['n_test']} images (patient-grouped split). Medians with bootstrap 95% CIs.", "",
              "| Group | n | PSPNet lungs | PSPNet lungs+heart | Ours seed 0 | Ours seed 1 | Ours seed 2 | Ours recall (s0) | PSPNet recall |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for g, e in T["groups"].items():
            L.append(f"| {g} | {e['n']} | {ci(e['psp_dice'])} | {ci(e['psph_dice'])} | " +
                     " | ".join(ci(e[f's{s}_dice']) if f"s{s}_dice" in e else "–" for s in (0, 1, 2)) +
                     f" | {ci(e['s0_recall'])} | {ci(e['psp_recall'])} |")
        L += ["", "Paired per-image Dice difference, ours (seed 0) minus PSPNet (median and mean, bootstrap 95% CI):", "",
              "| Group | vs PSPNet lungs, median | mean | vs PSPNet lungs+heart, median | mean |", "| --- | --- | --- | --- | --- |"]
        for g in T["groups"]:
            a, b = T["paired"][g]["s0_minus_psp"], T["paired"][g]["s0_minus_psph"]
            L.append(f"| {g} | {ci(a['median'])} | {ci(a['mean'])} | {ci(b['median'])} | {ci(b['mean'])} |")
        au = T["auc_low_recall"]
        L += ["", "Does the outline depend on the diagnosis? AUC of 'lower recall of the V7 lung -> pneumonia' (0.5 = no dependence): "
              f"PSPNet {au['psp']:.3f}; ours " + ", ".join(f"seed {k[1:]} {v:.3f}" for k, v in au.items() if k != "psp") + ".", ""]
    if A:
        J["lungseg_apply"] = A
        L += ["### 3b. Plausibility on other sites (no reference outlines there)", "",
              "Same checks for both models, Wilson 95% CIs, % of images. C1 both lungs present; C2 each lung one piece; C3 right lung on the image left; "
              "C4 total lung area 10-55%; C5 16-px shift consistency (Dice >= 0.9); C6 gamma 0.7/1.4 consistency; C1-4 all of C1-C4.", "",
              "| Group | n | C1-4 ours | C1-4 PSPNet | C2 ours | C2 PSPNet | C5 ours | C5 PSPNet | C6 ours | C6 PSPNet | Lung area ours / PSPNet |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for g, e in A["groups"].items():
            L.append(f"| {g} | {e['n']} | {pct(e['ours_C1-4'])} | {pct(e['psp_C1-4'])} | {pct(e['ours_C2'])} | {pct(e['psp_C2'])} | "
                     f"{pct(e['ours_C5'])} | {pct(e['psp_C5'])} | {pct(e['ours_C6'])} | {pct(e['psp_C6'])} | "
                     f"{e['ours_area_median']:.3f} / {e['psp_area_median']:.3f} |")
        L.append("")
    BL = jl(ROOT / "runs/baselines/kermany_test.json")
    if BL:
        J["baselines"] = BL
        ms = [k for k, v in BL["groups"]["all"].items() if isinstance(v, dict)]
        L += ["### 3c. Published models on the same Kermany test (D-123)", "",
              "Median Dice (bootstrap 95% CI) against V7; HybridGNet = CheXmask graph model (lungs; + heart); MedSAM ViT-B with a box "
              "per lung from PSPNet (auto) or from V7 (oracle), + 5%. V7's lung includes most of the heart, which favours a model "
              "trained on V7.", "",
              "| Model | " + " | ".join(BL["groups"]) + " | Share Dice < 0.85 (all) | Low recall -> pneumonia AUC | Paired mean, ours minus model |",
              "| --- |" + " --- |" * (len(BL["groups"]) + 3)]
        for m in ms:
            pm = BL["paired_ours_minus"]["all"].get(m)
            L.append(f"| {m} | " + " | ".join(ci(BL["groups"][g][m]["dice"]) for g in BL["groups"]) +
                     f" | {100 * BL['groups']['all'][m]['share_dice_lt_0.85']:.1f}% | {f3(BL['auc_low_recall_pneumonia'].get(m))} | "
                     f"{ci(pm) if pm else '–'} |")
        L.append("")
    PR, CO, EM = jl(ROOT / "runs/pedlung_release/parity.json"), jl(ROOT / "runs/pedlung_release/cost.json"), jl(ROOT / "runs/error_map/error_map.json")
    if PR:
        J["release_parity"] = PR
        L += ["### 3d. Release package check, QC score and cost (D-124)", "",
              f"Packaged model (`release/pedlung-v0.1`) from the raw public files on CPU vs the research test: median per-image |Dice "
              f"difference| {PR['median_abs_diff']:.4f} (95th pct {PR['p95_abs_diff']:.4f}, max {PR['max_abs_diff']:.4f}); median Dice "
              f"{PR['median_dice_package']:.4f} vs {PR['median_dice_research']:.4f}; parity {'passed' if PR['parity_pass'] else 'FAILED'}.", "",
              f"QC on the Kermany test: qc ok for {100 * PR['qc_pass_share']:.1f}% of images; consistency score (min Dice under a 7% shift "
              f"and gamma 0.7 / 1.4) median {PR['consistency_median']:.3f} (5th pct {PR['consistency_p5']:.3f}); Spearman with Dice "
              f"{PR['spearman_consistency_dice']:.2f}; AUC for the {100 * PR['dice_lt_0.9_share']:.1f}% of images with Dice < 0.9: "
              f"{PR['auc_inconsistency_for_dice_lt_0.9']:.2f}.", ""]
    if CO:
        J["release_cost"] = CO
        L += [f"Cost: {CO['params'] / 1e6:.1f} M parameters, weights {CO['weights_bytes'] / 1e6:.1f} MB. CPU ({CO['cpu']}, torch {CO['torch']}), "
              "median seconds per image: " + "; ".join(f"{k.replace('cpu_', '').replace('_s', '')} {v:.3f}" for k, v in CO.items()
                                                      if k.startswith("cpu_") and k.endswith("_s")) + ".", ""]
    if EM:
        J["error_map"] = EM
        L += ["### 3e. Where the models miss V7 lung (B1, D-124)", "",
              "Mean zone recall, pneumonia minus normal (95% CI); zones = thirds x medial / lateral per side. Full table and maps: "
              "the latest `reports/seg_error_map_*.md`.", "",
              "| Zone | pedlung | PSPNet lungs | PSPNet lungs+heart |", "| --- | --- | --- | --- |"]
        zn = sorted({k.split("/")[1] for k in EM["zones"]}, key=lambda z: list(dict.fromkeys(k.split("/")[1] for k in EM["zones"])).index(z))
        for z in zn:
            L.append(f"| {z.replace('_', ' ')} | " + " | ".join(
                "{:+.3f} [{:+.3f}, {:+.3f}]".format(*EM["zones"][f"{m}/{z}"]["diff"]) for m in ("pedlung", "psp", "psph")) + " |")
        L.append("")
    lc = sorted(glob.glob(str(ROOT / "reports/cxr3_lungcrop_ours_*.json")))
    if lc:
        L += ["### 3f. Downstream: classifiers trained on pedlung crops vs PSPNet crops (B2, D-124)", "",
              f"See `reports/{Path(lc[-1]).with_suffix('.md').name}`.", ""]
    # ---------------------------------------------------------------- 4. rib segmenter
    L += ["## 4. Rib segmenter trained on DRRs (D-122) and the automatic chest box (Track 4)", ""]
    for ver, d in (("v1", ROOT / "runs/ribseg"), ("v2", ROOT / "runs/ribseg/v2_run2"), ("v3", ROOT / "runs/ribseg/v3")):
        Tt, Rr = jl(d / "test.json"), jl(d / "real.json")
        if not Tt:
            continue
        J[f"ribseg_{ver}"] = {"test": Tt, "real": Rr}
        c = Tt["count"]
        L += [f"### {ver}: held-out CT patients ({Tt['n_test_patients']} patients, {Tt['n_test']} DRRs; {Tt['n_test_rib_ok']} with rib labels)", "",
              "| Measure | Value |", "| --- | --- |"]
        for k, v in Tt["dice"].items():
            L.append(f"| Dice {k} (mean / median, n={v['n']}) | {v['mean']:.3f} / {v['median']:.3f} |")
        for s in ("right", "left"):
            L.append(f"| {s}: ribs in band ref / found (median) | {c[s]['ref_median']:.1f} / {c[s]['pred_median']:.1f} |")
            L.append(f"| {s}: count exact / within ±1 / MAE | {100 * c[s]['exact']:.0f}% / {100 * c[s]['within1']:.0f}% / {c[s]['mae']:.2f} |")
            L.append(f"| {s}: position recall / precision | {c[s]['recall']:.3f} / {c[s]['precision']:.3f} |")
        cb = Tt["chest_box"]
        L.append(f"| Chest box, rule fixed before the test: IoU median (10th pct), share >= 0.9 | {cb['iou_median']:.3f} ({cb['iou_p10']:.3f}), {100 * cb['share_iou_ge_0_9']:.0f}% |")
        if "chest_box_rule_drr_posthoc" in Tt:
            cb = Tt["chest_box_rule_drr_posthoc"]
            L.append(f"| Chest box, revised rule (post hoc): IoU median (10th pct), share >= 0.9 | {cb['iou_median']:.3f} ({cb['iou_p10']:.3f}), {100 * cb['share_iou_ge_0_9']:.0f}% |")
        L.append("")
        if Rr:
            L += [f"{ver} on real films (no rib reference; plausibility only). Ribs counted in the paravertebral band.", "",
                  "| Group | n | Ribs R median (IQR) | Ribs L median (IQR) | Share of sides with 6-12 ribs R / L | L-R within 1 | Chest box touches image edge |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
            items = [("outline sample", Rr.get("outline_sample", {}))] + list(Rr["groups"].items())
            for g, e in items:
                if "right_count_median" not in e:
                    continue
                L.append(f"| {g} | {e['n']} | {e['right_count_median']:.0f} ({e['right_count_iqr'][0]:.0f}-{e['right_count_iqr'][1]:.0f}) | "
                         f"{e['left_count_median']:.0f} ({e['left_count_iqr'][0]:.0f}-{e['left_count_iqr'][1]:.0f}) | "
                         f"{100 * e['right_share_6_12']:.0f}% / {100 * e['left_share_6_12']:.0f}% | {100 * e['lr_within1']:.0f}% | "
                         f"{100 * e.get('chestbox_touches_edge', float('nan')):.0f}% |")
            L.append("")
    AB = jl(ROOT / "runs/autobox/autobox.json")
    if AB:
        J["autobox"] = AB
        mg = AB["margins_lrtb"]
        L += ["### Automatic chest box = lung box + margins calibrated on DRRs (Track 4)", "",
              f"Margins (median offset of the CT rib-cage box from the lung box, share of lung-box size; {AB['n_calib']} train DRRs): "
              + ", ".join(f"{k} {v:.4f}" for k, v in mg.items()) + ".", "",
              "| Box on held-out DRRs (n=%d) | IoU median | 10th pct | Share >= 0.9 |" % AB["test_n"], "| --- | --- | --- | --- |"]
        for k, nm in (("test_lungbox_no_margin", "Lung box, no margin"), ("test_exact_lungs_plus_margin", "Exact lungs + margins"),
                      ("test_predicted_lungs_plus_margin", "Predicted lungs (rib_seg v2) + margins")):
            e = AB[k]
            L.append(f"| {nm} | {e['median']:.3f} | {e['p10']:.3f} | {100 * e['share_ge_0_9']:.0f}% |")
        L += ["", f"Real outlining sample with the pediatric segmenter: box found on {AB['sample_found']}/{AB['sample_n']}, touches the image edge "
              f"{100 * AB['sample_touches_edge']:.1f}%, median area {AB['sample_box_area_median']:.3f} of the image; owner boxes scored: "
              f"{AB['owner_boxes_scored']}.", ""]
    L += ["## 5. Files", "",
          "- `scripts/ct_drr.py`, `runs/ribct/v4/` (DRRs, masks, index); `scripts/rib_probe_v2.py`.",
          "- `scripts/cxr_lungseg.py`, `runs/lungseg/` (models, per-image test CSV, apply_checks.npz).",
          "- `scripts/rib_seg.py`, `runs/ribseg/` (v1) and `runs/ribseg/v2_run2/` (v2; the cut-off first attempt is `runs/ribseg/v2/`); contact sheets in `sheets/` for the owner's eye check "
          "(posterior ribs red, anterior ribs yellow, spine blue, lung field green outline).", ""]
    (ROOT / "reports" / f"autoseg_{stamp}.json").write_text(json.dumps(J, indent=1))
    (ROOT / "reports" / f"autoseg_{stamp}.md").write_text("\n".join(L), encoding="utf-8")
    print(f"reports/autoseg_{stamp}.md")


if __name__ == "__main__":
    main()

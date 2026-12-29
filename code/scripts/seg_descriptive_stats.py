"""Descriptive statistics of the data used by the pediatric lung-segmenter paper (version b, PadChest-style overview).

Owner's go-ahead 2026-12-29 ("yes, run the descriptive stats script and build version b"). Reads only data already on
disk; no model is run and nothing is downloaded. Rules (fixed before the run):
  Cohorts   exactly those of the paper: Kermany clean split v2 (splits/pcxr_manifest_v2.csv, runs/cxr3/split_v1.csv) and
            its V7-matched subset (cxr_v7_lung_check.match: 5,366 films); VinDr-PCXR rows of runs/cxr3/split_v1.csv
            (training primary set 6,058 + test primary set 1,077 = 7,135); NIH ChestX-ray14 rows of split_v1
            (pneumonia or No Finding, 61,792).
  Kermany   inclusion flow from the manifest (status, reason); per split x class: films, patients (manifest group =
            patient), films per patient; native width, height, aspect, file size, colour mode, mean grey level.
            Kermany provides no age or sex per film; none is estimated.
  V7        inclusion flow (all JSONs -> name+size match -> in the clean set -> with Lung polygons); per matched film:
            number of Lung polygons and vertices, lung area as % of the image (polygons rasterised at 448 x 448 after
            scaling to the image, union), right/left lung area ratio (polygon centroid on the image left = patient's
            right), lung-box height and width as % of the image, Ignore polygons and their area; V7's own diagnosis tag
            vs our label (agreement table); mean lung masks at 224 x 224 by class.
            Added 2026-12-29 (owner: "yes, fix the ratio and rerun"; the ratio was already a union per side, so it is
            unchanged): per side, outline height and width and lowest point (% of the image), and the medial gap
            between the two outlines (% of image width) at 30%, 50%, 70% and 90% of the lung-box height, for films
            with exactly one polygon per side.
  VinDr     age (DICOM header, from the cached metadata), sex (DICOM PatientSex, read with stop_before_pixels), image
            size, photometric interpretation, transfer syntax, polarity corrections, labelling radiologist (training
            set pseudonyms R1...), label. **Aggregates only; any count below 5 is shown as "<5"** (D-133).
  NIH       Data_Entry_2017_v2020.csv: age, sex, view position, original size, pixel spacing, patients, films per
            patient, by split x child/adult x label.
  Summaries median (IQR) for continuous values, counts and % for categories.
Writes reports/seg_descriptive_<stamp>.json/.md and reports/figures/seg_descriptive_<stamp>/ (4 charts drawn only from
aggregates and V7 outlines; no radiograph pixels).

    python scripts/seg_descriptive_stats.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import cxr_threesite as c3  # noqa: E402
import cxr_v7_lung_check as V7  # noqa: E402

STAMP = time.strftime("%Y%m%d-%H%M%S")
FIGD = ROOT / "reports" / "figures" / f"seg_descriptive_{STAMP}"
VROOT = ROOT / "datasets" / "VinDr-PCXR"
NIH = ROOT / "datasets" / "ChestX-ray14"
C1, C2, C3, INK, MUTED, GRID = "#0072B2", "#D55E00", "#009E73", "#1f2937", "#6b7280", "#e5e7eb"
KCLS = {"0": "normal", "1": "bacterial", "2": "viral"}


def q(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return None
    return [float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75)), float(x.min()),
            float(x.max()), int(len(x))]


def supp(c):
    """VinDr-PCXR small-cell suppression: counts below 5 become '<5'."""
    return {str(k): (v if v >= 5 else "<5") for k, v in c.items()}


# ------------------------------------------------------------------------------------------------------- Kermany
def kermany(split_rows):
    man = list(csv.DictReader(open(ROOT / "splits" / "pcxr_manifest_v2.csv", newline="")))
    flow = {"distributed files": len(man), "kept": sum(r["status"] == "keep" for r in man)}
    reasons = Counter("exact duplicate" if r["reason"].startswith("exact duplicate") else r["reason"]
                      for r in man if r["status"] != "keep")
    flow["dropped"] = dict(reasons)
    keep = {r["clean_path"]: r for r in man if r["status"] == "keep"}
    K = [r for r in split_rows if r["site"] == "kermany"]
    assert len(K) == len(keep) == 5371
    out = {"flow": flow, "groups": {}}
    for sp in ("train", "val", "test", "all"):
        for cl in ("normal", "bacterial", "viral", "all"):
            rs = [keep[r["key"]] for r in K if (sp == "all" or r["split"] == sp) and (cl == "all" or KCLS[r["label"]] == cl)]
            pts = Counter(r["group"] for r in rs)
            out["groups"][f"{sp}/{cl}"] = {
                "films": len(rs), "patients": len(pts), "films_per_patient": q(list(pts.values())),
                "width": q([int(r["w"]) for r in rs]), "height": q([int(r["h"]) for r in rs]),
                "aspect": q([int(r["w"]) / int(r["h"]) for r in rs]), "kbytes": q([int(r["bytes"]) / 1e3 for r in rs]),
                "mean_grey": q([float(r["mean"]) for r in rs]), "mode": dict(Counter(r["mode"] for r in rs))}
    out["size_points"] = {cl: [(int(keep[r["key"]]["w"]), int(keep[r["key"]]["h"])) for r in K if KCLS[r["label"]] == cl]
                          for cl in ("normal", "bacterial", "viral")}
    return out


# ------------------------------------------------------------------------------------------------------- V7
def v7(split_rows):
    import glob
    fs = sorted(glob.glob(str(V7.V7 / "*.json")))
    man = {(r["fname"], int(r["w"]), int(r["h"])): r for r in csv.DictReader(open(ROOT / "splits/pcxr_manifest_v2.csv"))}
    clean = {r["key"] for r in split_rows if r["site"] == "kermany"}
    n_name = n_clean = 0
    tagmap = {"Bacterial Pneumonia": "bacterial", "Viral Pneumonia": "viral", "No Pneumonia (healthy)": "normal"}
    tags = {}
    for f in fs:
        J = json.load(open(f, encoding="utf-8"))
        im = J["image"]
        r = man.get((im["original_filename"], im["width"], im["height"]))
        if r is None:
            continue
        n_name += 1
        if r["clean_path"] not in clean:
            continue
        n_clean += 1
        t = sorted({tagmap[a["name"]] for a in J["annotations"] if a["name"] in tagmap})
        tags[r["clean_path"]] = "/".join(t) if t else "none"
    M = V7.match()
    flow = {"V7 JSON files": len(fs), "matched to a distributed Kermany file (name and size)": n_name,
            "in the clean split": n_clean, "with Lung polygons (used)": len(M)}
    split_of = {r["key"]: r["split"] for r in split_rows if r["site"] == "kermany"}
    per, maps = [], {c: np.zeros((224, 224)) for c in ("normal", "bacterial", "viral")}
    nmap = Counter()
    for m in M:
        w, h = m["w"], m["h"]
        area = lambda ps, R=448: np.array(_rast(ps, w, h, R), bool)
        U = area(m["lungs"])
        cents = [np.mean([x for x, _ in p]) for p in m["lungs"]]
        right = [p for p, cx in zip(m["lungs"], cents) if cx < w / 2]
        left = [p for p, cx in zip(m["lungs"], cents) if cx >= w / 2]
        ar, al = area(right).mean(), area(left).mean()
        side = {}
        if len(right) == 1 and len(left) == 1:
            mr, ml = area(right), area(left)
            for k, mk in (("r", mr), ("l", ml)):
                yy, xx = np.nonzero(mk)
                side[f"h_{k}"] = 100 * (np.ptp(yy) + 1) / 448
                side[f"w_{k}"] = 100 * (np.ptp(xx) + 1) / 448
                side[f"bot_{k}"] = 100 * (yy.max() + 1) / 448
            yy, _ = np.nonzero(mr | ml)
            for f in (30, 50, 70, 90):
                y = int(yy.min() + f / 100 * (yy.max() - yy.min()))
                a_, b_ = np.nonzero(mr[y])[0], np.nonzero(ml[y])[0]
                side[f"gap{f}"] = 100 * (b_.min() - a_.max()) / 448 if len(a_) and len(b_) else np.nan
        ys, xs = np.nonzero(U)
        ig = area(m["ignore"]).mean() if m["ignore"] else 0.0
        cl = KCLS.get(str(m["label"]), str(m["label"]))
        per.append(dict(cls=cl, split=split_of[m["key"]], n_poly=len(m["lungs"]),
                        verts=[len(p) for p in m["lungs"]], area=100 * U.mean(),
                        rl=(ar / al) if al > 0 else np.nan, n_sides=int(bool(right)) + int(bool(left)),
                        box_h=100 * (ys.max() - ys.min() + 1) / 448 if len(ys) else np.nan,
                        box_w=100 * (xs.max() - xs.min() + 1) / 448 if len(xs) else np.nan,
                        n_ignore=len(m["ignore"]), ignore_area=100 * ig, tag=tags.get(m["key"], "none"), side=side))
        maps[cl] += np.array(_rast(m["lungs"], w, h, 224), float)
        nmap[cl] += 1
    out = {"flow": flow, "groups": {}, "tag_vs_label": {}}
    for sp in ("train", "val", "test", "all"):
        for cl in ("normal", "bacterial", "viral", "pneumonia", "all"):
            P = [p for p in per if (sp == "all" or p["split"] == sp) and
                 (cl == "all" or p["cls"] == cl or (cl == "pneumonia" and p["cls"] != "normal"))]
            out["groups"][f"{sp}/{cl}"] = {
                "films": len(P), "lung_polygons": dict(Counter(p["n_poly"] for p in P)),
                "both_sides": sum(p["n_sides"] == 2 for p in P),
                "vertices_per_polygon": q([v for p in P for v in p["verts"]]),
                "lung_area_pct": q([p["area"] for p in P]), "right_left_ratio": q([p["rl"] for p in P]),
                "box_height_pct": q([p["box_h"] for p in P]), "box_width_pct": q([p["box_w"] for p in P]),
                "films_with_ignore": sum(p["n_ignore"] > 0 for p in P),
                "per_side": {k: q([p["side"][k] for p in P if k in p["side"]]) for k in
                             ("h_r", "h_l", "w_r", "w_l", "bot_r", "bot_l", "gap30", "gap50", "gap70", "gap90")},
                "per_side_films": sum(bool(p["side"]) for p in P),
                "ignore_area_pct_when_present": q([p["ignore_area"] for p in P if p["n_ignore"] > 0])}
    for p in per:
        k = f"{p['cls']}|{p['tag']}"
        out["tag_vs_label"][k] = out["tag_vs_label"].get(k, 0) + 1
    out["area_points"] = {c: [p["area"] for p in per if p["cls"] == c] for c in ("normal", "bacterial", "viral")}
    out["rl_points"] = {c: [p["rl"] for p in per if p["cls"] == c and np.isfinite(p["rl"])]
                        for c in ("normal", "bacterial", "viral")}
    mean_maps = {c: (maps[c] / max(nmap[c], 1)) for c in maps}
    return out, mean_maps


def _rast(ps, w, h, R):
    im = Image.new("L", (R, R), 0)
    d = ImageDraw.Draw(im)
    for p in ps:
        if len(p) >= 3:
            d.polygon([(x * R / w, y * R / h) for x, y in p], fill=1)
    return im


# ------------------------------------------------------------------------------------------------------- VinDr
def vindr(split_rows):
    import pydicom
    tr = json.loads((ROOT / "runs/pcxr/twosite/meta_train.json").read_text())["images"]
    te = json.loads((ROOT / "runs/pcxr/external_vindr/meta.json").read_text())["images"]
    meta = {m["image_id"]: (m, "train_file") for m in tr}
    meta.update({m["image_id"]: (m, "test_file") for m in te})
    rows = [r for r in split_rows if r["site"] in ("vindr_train", "vindr_test")]
    assert len(rows) == 7135
    base = VROOT / "physionet.org" / "files" / "vindr-pcxr" / "1.0.0"
    per = []
    for r in rows:
        m, folder = meta[r["key"]]
        sub = "train" if folder == "train_file" else "test"
        p = base / sub / f"{r['key']}.dicom"
        if not p.exists():
            p = VROOT / sub / f"{r['key']}.dicom"
        d = pydicom.dcmread(p, stop_before_pixels=True, specific_tags=["PatientSex", "ViewPosition"])
        sex = str(getattr(d, "PatientSex", "") or "").strip().upper() or "missing"
        view = str(getattr(d, "ViewPosition", "") or "").strip().upper() or "missing"
        age = m.get("age")
        per.append(dict(split="test" if r["site"] == "vindr_test" else r["split"], label=r["label"],
                        age=age if age is not None and np.isfinite(age) else None, sex=sex, view=view,
                        rows=m["rows"], cols=m["cols"], photo=m["photometric"], syntax=m["syntax"],
                        polfix=bool(m.get("polarity_auto_fixed") or m.get("polarity_fixed")), rad=m.get("rad")))
    band = lambda a: "missing" if a is None else "<1" if a < 1 else "1-2" if a < 3 else "3-5" if a < 6 else "6-10" if a < 11 else "11-15"
    out = {"groups": {}}
    for sp in ("train", "val", "test", "all"):
        for lb in ("normal", "pneumonia", "all"):
            P = [p for p in per if (sp == "all" or p["split"] == sp) and (lb == "all" or p["label"] == lb)]
            out["groups"][f"{sp}/{lb}"] = {
                "films": len(P), "age_years": q([p["age"] for p in P]), "age_band": supp(Counter(band(p["age"]) for p in P)),
                "sex": supp(Counter(p["sex"] for p in P)), "view": supp(Counter(p["view"] for p in P)),
                "rows": q([p["rows"] for p in P]), "cols": q([p["cols"] for p in P]),
                "photometric": supp(Counter(p["photo"] for p in P)), "syntax": supp(Counter(p["syntax"] for p in P)),
                "polarity_corrected": supp(Counter(str(p["polfix"]) for p in P)),
                "radiologist": supp(Counter(p["rad"] or "test (not recorded here)" for p in P))}
    # age histogram by sex, 1-year bins, suppressed
    hist = {}
    for s in ("F", "M"):
        c = Counter(int(min(p["age"], 15)) for p in per if p["sex"] == s and p["age"] is not None)
        hist[s] = {a: (c.get(a, 0) if c.get(a, 0) >= 5 else None) for a in range(16)}
    out["age_hist"] = hist
    return out


# ------------------------------------------------------------------------------------------------------- NIH
def nih(split_rows):
    ent = {r["Image Index"]: r for r in csv.DictReader(open(NIH / "Data_Entry_2017_v2020.csv", newline=""))}
    rows = [r for r in split_rows if r["site"] == "nih"]
    assert len(rows) == 61792
    per = []
    for r in rows:
        e = ent[r["key"]]
        per.append(dict(split=r["split"], label=r["label"], age=int(e["Patient Age"]), sex=e["Patient Sex"],
                        view=e["View Position"], pid=e["Patient ID"], w=int(e["OriginalImage[Width"]),
                        h=int(e["Height]"]), sp=float(e["OriginalImagePixelSpacing[x"])))
    out = {"groups": {}}
    for sp in ("train", "test", "all"):
        for ag in ("child", "adult", "all"):
            for lb in ("normal", "pneumonia", "all"):
                P = [p for p in per if (sp == "all" or p["split"] == sp) and (lb == "all" or p["label"] == lb) and
                     (ag == "all" or (p["age"] < 18) == (ag == "child"))]
                pts = Counter(p["pid"] for p in P)
                out["groups"][f"{sp}/{ag}/{lb}"] = {
                    "films": len(P), "patients": len(pts), "films_per_patient": q(list(pts.values())),
                    "age_years": q([p["age"] for p in P]), "sex": dict(Counter(p["sex"] for p in P)),
                    "view": dict(Counter(p["view"] for p in P)), "width": q([p["w"] for p in P]),
                    "height": q([p["h"] for p in P]), "pixel_mm": q([p["sp"] for p in P])}
    hist = {}
    for s in ("F", "M"):
        c = Counter(p["age"] for p in per if p["sex"] == s and p["age"] < 18)
        hist[s] = {a: c.get(a, 0) for a in range(18)}
    out["child_age_hist"] = hist
    return out


# ------------------------------------------------------------------------------------------------------- charts
def _axes(ax):
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def charts(K, V, VD, N, maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGD.mkdir(parents=True, exist_ok=True)
    # Fig A: age by sex, VinDr-PCXR and NIH children
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), dpi=200)
    for ax, (hist, n, ttl) in zip(axs, ((VD["age_hist"], 16, "VinDr-PCXR (cells < 5 suppressed)"),
                                        (N["child_age_hist"], 18, "NIH ChestX-ray14, under 18"))):
        x = np.arange(n)
        for j, (s, col, lab) in enumerate((("F", C2, "Female"), ("M", C1, "Male"))):
            y = [hist[s].get(a) or hist[s].get(str(a)) or 0 for a in range(n)]
            ax.bar(x + (j - 0.5) * 0.4, y, width=0.38, color=col, label=lab)
        ax.set_title(ttl, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Age (years)" + (" (15 = 15+)" if n == 16 else ""), fontsize=8.5, color=INK)
        _axes(ax)
    axs[0].set_ylabel("Films", fontsize=8.5, color=INK)
    axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGD / "age_sex.png")
    plt.close(fig)
    # Fig B: Kermany image size by class
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    for cl, col, lab in (("normal", C1, "Normal"), ("bacterial", C2, "Bacterial pneumonia"), ("viral", C3, "Viral pneumonia")):
        pts = np.array(K["size_points"][cl])
        ax.scatter(pts[:, 0], pts[:, 1], s=4, alpha=0.45, color=col, label=f"{lab} (n = {len(pts):,})", linewidths=0)
    ax.set_xlabel("Width (pixels)", fontsize=8.5, color=INK)
    ax.set_ylabel("Height (pixels)", fontsize=8.5, color=INK)
    ax.grid(color=GRID, linewidth=0.8)
    _axes(ax)
    ax.legend(fontsize=7.5, frameon=False, markerscale=3)
    fig.tight_layout()
    fig.savefig(FIGD / "kermany_size.png")
    plt.close(fig)
    # Fig C: V7 lung area and right/left ratio by class
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), dpi=200)
    for ax, (key, yl) in zip(axs, (("area_points", "Lung area (% of image)"), ("rl_points", "Right / left lung area"))):
        data = [V[key][c] for c in ("normal", "bacterial", "viral")]
        bp = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True,
                        medianprops=dict(color=INK, linewidth=1.5), whiskerprops=dict(color=MUTED),
                        capprops=dict(color=MUTED))
        for b, col in zip(bp["boxes"], (C1, C2, C3)):
            b.set_facecolor(col); b.set_alpha(0.55); b.set_edgecolor(col)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["Normal", "Bacterial", "Viral"], fontsize=8.5, color=INK)
        ax.set_ylabel(yl, fontsize=8.5, color=INK)
        _axes(ax)
    fig.tight_layout()
    fig.savefig(FIGD / "v7_lung_area.png")
    plt.close(fig)
    # Fig D: mean V7 lung masks, normal vs pneumonia, and the difference
    pn = (maps["bacterial"] * len(V["area_points"]["bacterial"]) + maps["viral"] * len(V["area_points"]["viral"])) / \
         (len(V["area_points"]["bacterial"]) + len(V["area_points"]["viral"]))
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7), dpi=200)
    for ax, (img, ttl, cm, lim) in zip(axs, ((maps["normal"], "Normal", "Blues", (0, 1)), (pn, "Pneumonia", "Blues", (0, 1)),
                                            (pn - maps["normal"], "Pneumonia minus normal", "RdBu_r", (-0.25, 0.25)))):
        h = ax.imshow(img, cmap=cm, vmin=lim[0], vmax=lim[1])
        ax.set_title(ttl, fontsize=9, color=INK)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(h, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7, colors=MUTED)
    fig.tight_layout()
    fig.savefig(FIGD / "v7_mean_masks.png")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------- report
def main():
    t0 = time.time()
    split_rows = list(csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")))
    K = kermany(split_rows); print("kermany", round(time.time() - t0), flush=True)
    V, maps = v7(split_rows); print("v7", round(time.time() - t0), flush=True)
    VD = vindr(split_rows); print("vindr", round(time.time() - t0), flush=True)
    N = nih(split_rows); print("nih", round(time.time() - t0), flush=True)
    charts(K, V, VD, N, maps)
    R = {"kermany": {k: v for k, v in K.items() if k != "size_points"},
         "v7": {k: v for k, v in V.items() if k not in ("area_points", "rl_points")},
         "vindr": VD, "nih": N, "figures": str(FIGD.relative_to(ROOT)).replace("\\", "/")}
    (ROOT / "reports" / f"seg_descriptive_{STAMP}.json").write_text(json.dumps(R, indent=1))
    md = lambda v: "-" if v is None else f"{v[0]:.3g} ({v[1]:.3g}-{v[2]:.3g})"
    L = [f"# Descriptive statistics for the pediatric lung-segmenter paper ({STAMP})", "",
         "Rules in the docstring of `scripts/seg_descriptive_stats.py`. Median (IQR). VinDr-PCXR counts below 5 are "
         "shown as <5.", "", "## Kermany", "", f"Flow: {json.dumps(K['flow'])}", "",
         "| Split / class | Films | Patients | Films per patient | Width | Height | Mean grey |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, g in K["groups"].items():
        L.append(f"| {k} | {g['films']} | {g['patients']} | {md(g['films_per_patient'])} | {md(g['width'])} | "
                 f"{md(g['height'])} | {md(g['mean_grey'])} |")
    L += ["", "## V7 outlines", "", f"Flow: {json.dumps(V['flow'])}", "",
          "| Split / class | Films | Both sides | Lung area % | Right/left | Box height % | Films with Ignore |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, g in V["groups"].items():
        L.append(f"| {k} | {g['films']} | {g['both_sides']} | {md(g['lung_area_pct'])} | {md(g['right_left_ratio'])} | "
                 f"{md(g['box_height_pct'])} | {g['films_with_ignore']} |")
    L += ["", "Per side (patient right r / left l; % of image; median (IQR); films with one polygon per side):", "",
          "| Split / class | Films | Height r | Height l | Width r | Width l | Lowest r | Lowest l | Gap 30% | Gap 50% | "
          "Gap 70% | Gap 90% |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, g in V["groups"].items():
        ps_ = g["per_side"]
        L.append(f"| {k} | {g['per_side_films']} | " + " | ".join(md(ps_[c]) for c in
                 ("h_r", "h_l", "w_r", "w_l", "bot_r", "bot_l", "gap30", "gap50", "gap70", "gap90")) + " |")
    L += ["", f"V7 tag vs our label: {json.dumps(V['tag_vs_label'])}", "", "## VinDr-PCXR", "",
          "| Split / label | Films | Age | Age bands | Sex | Photometric |", "| --- | --- | --- | --- | --- | --- |"]
    for k, g in VD["groups"].items():
        L.append(f"| {k} | {g['films']} | {md(g['age_years'])} | {g['age_band']} | {g['sex']} | {g['photometric']} |")
    L += ["", "## NIH ChestX-ray14", "", "| Split / age / label | Films | Patients | Age | Sex | View |",
          "| --- | --- | --- | --- | --- | --- |"]
    for k, g in N["groups"].items():
        L.append(f"| {k} | {g['films']} | {g['patients']} | {md(g['age_years'])} | {g['sex']} | {g['view']} |")
    (ROOT / "reports" / f"seg_descriptive_{STAMP}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote reports/seg_descriptive_{STAMP}.md in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

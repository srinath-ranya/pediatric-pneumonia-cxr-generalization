"""Build the pediatric lung-segmenter manuscript as a Word document (reports/pedlung_paper_<date><ver>.docx), D-127.

Framing (a), D-125: diagnosis-dependent lung segmentation error in pediatric chest radiographs, and an open pediatric
model that reduces it. Text follows reports/pedlung_paper_draft_20261226.md (Part B). Every number in the tables and
the computed values in the text are read from the result files:
  runs/lungseg/test.json, runs/lungseg/apply.json          (D-121)
  runs/baselines/kermany_test.json                         (D-123)
  runs/error_map/error_map.json                            (B1, D-124)
  latest reports/cxr3_lungcrop_ours_*.json                 (B2, D-124)
  runs/pedlung_release/parity.json, cost.json              (B4, B5, release package, D-124)
  latest reports/cxr_seg_audit_*.json                      (PSPNet audit by diagnosis, D-113)
  latest reports/seg_descriptive_*.json and its figures    (descriptive statistics, version b, D-135)
Only aggregate numbers are used; no VinDr-PCXR images or per-image values.

    python scripts/build_pedlung_paper_docx.py
"""
from __future__ import annotations

import glob
import json
import re
import time
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
VER = "b"  # version b (2026-12-29): PadChest-style Materials and Dataset overview sections from seg_descriptive_stats
OUT = ROOT / "reports" / f"pedlung_paper_{time.strftime('%Y%m%d')}{VER}.docx"
latest = lambda pat: Path(sorted(glob.glob(str(ROOT / pat)))[-1])
jl = lambda p: json.loads(Path(p).read_text())

TS = jl(ROOT / "runs/lungseg/test.json")
AP = jl(ROOT / "runs/lungseg/apply.json")["groups"]
BL = jl(ROOT / "runs/baselines/kermany_test.json")
EM = jl(ROOT / "runs/error_map/error_map.json")
LO_PATH = latest("reports/cxr3_lungcrop_ours_2*.json")
LO = jl(LO_PATH)
PR = jl(ROOT / "runs/pedlung_release/parity.json")
CO = jl(ROOT / "runs/pedlung_release/cost.json")
SA_PATH = latest("reports/cxr_seg_audit_2*.json")
SA = jl(SA_PATH)
FIG = ROOT / "reports" / "figures" / "seg_error_map_20261226-135818.png"
DS_PATH = latest("reports/seg_descriptive_2*.json")
DS = jl(DS_PATH)
DSF = ROOT / DS["figures"]

OURS = "ours (seed 0)"
MOD = {OURS: "pedlung (ours)", "PSPNet lungs": "PSPNet, lungs", "PSPNet lungs+heart": "PSPNet, lungs + heart",
       "HybridGNet lungs": "HybridGNet, lungs", "HybridGNet lungs+heart": "HybridGNet, lungs + heart",
       "MedSAM auto boxes": "MedSAM, automatic boxes", "MedSAM oracle boxes": "MedSAM, oracle boxes"}
g = lambda m, grp, k="dice": BL["groups"][grp][m].get(k)
g0 = lambda m, grp, k="dice": (lambda v: None if v is None else v[0] if isinstance(v, list) else v)(g(m, grp, k))
AUC = BL["auc_low_recall_pneumonia"]
PAIR = BL["paired_ours_minus"]["all"]
zone = lambda m, z: EM["zones"][f"{m}/{z}"]
ZONES = [f"{s}_{h}_{p}" for s in ("right", "left") for h in ("upper", "middle", "lower") for p in ("medial", "lateral")]
ped_max_drop = min(zone("pedlung", z)["diff"][0] for z in ZONES)
STU = {"resnet18-img224": "ResNet-18", "convnext_tiny-img224": "ConvNeXt-Tiny"}
ARM = {"plain": "plain", "kd": "distilled"}
lo_v = [LO["ours_minus_psp"][f"{a}/{e}/vindr"]["diff"] for e in STU for a in ARM]
lo_all = [v for k, v in LO["ours_minus_psp"].items()]
lo_full = [LO["ours_minus_full"][f"{a}/{e}/vindr"]["diff"][0] for e in STU for a in ARM]
gc = LO["gradcam"]
SAG, SSC = SA["groups"], SA["shortcut"]
sa_all = lambda grp: SAG[grp]["checks"]["ALL"]
apr = lambda grp, who, c="C1-4": AP[grp][f"{who}_{c}"]
seeds_dice = [TS["groups"]["all"][f"s{s}_dice"][0] for s in (0, 1, 2)]
n_te = TS["groups"]["all"]["n"]
n_norm, n_bac, n_vir = (TS["groups"][k]["n"] for k in ("normal", "bacterial", "viral"))
assert n_te == 618 and PR["parity_pass"]

f3 = lambda x: f"{x:.3f}"
pc = lambda x, d=1: f"{100 * x:.{d}f}"
ci3 = lambda v: f"{v[0]:.3f} ({v[1]:.3f}-{v[2]:.3f})"
cip = lambda v: f"{100 * v[0]:.1f} ({100 * v[1]:.1f}-{100 * v[2]:.1f})"
dp = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]".replace("-", "\u2011")
d3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]".replace("-", "\u2011")

# --------------------------------------------------------------------------------------------- document helpers
doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(1.0)
sec.top_margin = sec.bottom_margin = Inches(0.9)
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)
for lvl, size in ((0, 17), (1, 14), (2, 12), (3, 11)):
    hs = doc.styles["Title" if lvl == 0 else f"Heading {lvl}"]
    hs.font.size = Pt(size)
_tab, _fig = [0], [0]


def runs(p, text, size=None, bold=False):
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not tok:
            continue
        if tok.startswith("**"):
            r = p.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
        elif tok.startswith("*") and len(tok) > 2:
            r = p.add_run(tok[1:-1])
            r.italic = True
            r.bold = bold
        else:
            r = p.add_run(tok)
            r.bold = bold
        if size:
            r.font.size = Pt(size)
    return p


def H(level, text):
    doc.add_heading(text, level)


def P(text, after=6, size=None):
    p = runs(doc.add_paragraph(), text, size)
    p.paragraph_format.space_after = Pt(after)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def B(items, style="List Bullet"):
    for t in items:
        runs(doc.add_paragraph(style=style), t).paragraph_format.space_after = Pt(2)


def shade(cell, hexcolor):
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hexcolor)
    cell._tc.get_or_add_tcPr().append(sh)


def T(header, rows, widths, caption, size=8, note=None, label="Table"):
    _tab[0] += 1
    cp = doc.add_paragraph()
    r = cp.add_run(f"{label} {_tab[0] if label == 'Table' else ''}. ".replace(" .", "."))
    r.bold = True
    r.font.size = Pt(9.5)
    runs(cp, caption, 9.5)
    cp.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        runs(c.paragraphs[0], h, size, bold=True)
        shade(c, "DCE8F7")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            runs(cells[i].paragraphs[0], str(v), size)
    assert sum(widths) <= 6.5, (caption[:40], sum(widths))
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    t.rows[0]._tr.get_or_add_trPr().append(th)
    if note:
        runs(doc.add_paragraph(), note, 8.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def Fg(path, caption, width=6.3):
    _fig[0] += 1
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    cp = doc.add_paragraph()
    r = cp.add_run(f"Figure {_fig[0]}. ")
    r.bold = True
    r.font.size = Pt(9.5)
    runs(cp, caption, 9.5)
    return _fig[0]


def page_numbers():
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        r = p.add_run()
        r.font.size = Pt(9)
        if kind:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
        else:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = text
        r._r.append(e)


page_numbers()
psp_bac = g0("PSPNet lungs", "bacterial", "share_dice_lt_0.85")
ped_bac = g0(OURS, "bacterial", "share_dice_lt_0.85")
rec = lambda m, grp: g0(m, grp, "recall")
gap_psp = rec("PSPNet lungs", "normal") - rec("PSPNet lungs", "bacterial")
gap_ped = rec(OURS, "normal") - rec(OURS, "bacterial")
llm_p, llm_o = zone("psp", "left_lower_medial"), zone("pedlung", "left_lower_medial")
lll_p = zone("psp", "left_lower_lateral")
llm_h = zone("psph", "left_lower_medial")
geo = lambda s, site: LO["leak"][f"{s}/{site}"]["geometry_auc"]
area = lambda s, site: LO["leak"][f"{s}/{site}"]["area_auc"]
base_auc = [v for k, v in AUC.items() if k != OURS]

# ============================================================================================= title page
doc.add_heading("Adult lung segmenters fail where pneumonia is: diagnosis-dependent segmentation error in pediatric "
                "chest radiographs, and an open pediatric model that reduces it", 0)
P("[Author names and affiliations]", after=2)
P("*Short title:* Diagnosis-dependent lung segmentation error in children", after=2)
P(f"Manuscript draft {VER}, generated {time.strftime('%d %B %Y')} from the result files listed in Appendix S5. "
  "Research use only; not a medical device.", after=12)

H(1, "Abstract")
P("**Background.** Lung masks and lung crops are widely used to make pediatric pneumonia classifiers attend to the "
  "lungs. The segmenters behind them are mostly trained on adult films. If a segmenter misses more lung on pneumonia "
  "films than on normal ones, its output carries the diagnosis, and a step meant to remove shortcuts adds one.")
P(f"**Methods.** We scored three published segmenters (TorchXRayVision PSPNet, CheXmask HybridGNet, MedSAM with two kinds of box prompt) and a U-Net we trained on {4176:,} outlined pediatric films "
  f"(pedlung) against human-reviewed outlines on {n_te} held-out pediatric films (Kermany; V7 outlines; {n_norm} "
  f"normal, {n_bac + n_vir} pneumonia). We measured whether error depends on the diagnosis by failure rates, zone "
  "recall and a ranking AUC; checked plausibility by age on 7,135 VinDr-PCXR and 61,792 NIH ChestX-ray14 films; and "
  "retrained pneumonia classifiers on crops from each segmenter.")
P(f"**Results.** pedlung reached median Dice {f3(g0(OURS, 'all'))}, against {f3(min(g0(m, 'all') for m in MOD if m != OURS))}-"
  f"{f3(max(g0(m, 'all') for m in MOD if m != OURS))} for the published models (paired difference vs PSPNet "
  f"{d3(PAIR['PSPNet lungs'])}). Every segmenter's error depended on the diagnosis (ranking AUC "
  f"{min(AUC.values()):.2f}-{max(AUC.values()):.2f}). The PSPNet failed (Dice < 0.85) on {pc(psp_bac)}% of "
  f"bacterial-pneumonia films and on no normal film, and its recall behind the heart fell from {llm_p['normal']:.2f} "
  f"to {llm_p['pneumonia']:.2f} on pneumonia films; pedlung failed on {pc(ped_bac)}% and its largest zone drop was "
  f"{-ped_max_drop:.3f}. At the other sites, PSPNet outputs alone predicted pneumonia with AUC "
  f"{pc(SSC['VinDr-PCXR'][0])} (VinDr-PCXR) and {pc(SSC['NIH children'][0])} (NIH children). Classifiers trained on "
  "pedlung crops performed no differently from those trained on PSPNet crops (VinDr-PCXR AUC difference "
  f"{100 * min(d[0] for d in lo_v):+.1f} to {100 * max(d[0] for d in lo_v):+.1f} points, all intervals including "
  f"zero); crop-box geometry alone predicted pneumonia equally well whichever segmenter drew it (Kermany AUC "
  f"{pc(geo('pspnet', 'kermany')[0])} vs {pc(geo('pedlung', 'kermany')[0])}).")
P("**Conclusions.** Adult segmenters under-segment consolidated pediatric lung, mostly in the left lower zone. A "
  "pediatric model shrinks this error but does not remove it, and a better mask does not stop the crop box from "
  "carrying the diagnosis. We provide the model, a quality-control score, an offline outlining tool and an "
  "evaluation script. [Release URL after the authors' publishing decision.]")
P("**Keywords:** pediatric chest radiograph; lung segmentation; pneumonia; shortcut learning; label leakage; "
  "domain shift; quality control; open-source software", after=10)

H(1, "Key points")
B([f"**Adult segmenters fail selectively on children with pneumonia.** The PSPNet badly outlines {pc(psp_bac)}% of "
   "bacterial-pneumonia films and none of the normal films, so its masks carry the diagnosis.",
   f"**The error sits behind the heart.** Left lower medial recall drops by {-llm_p['diff'][0]:.2f} on pneumonia films "
   f"for the PSPNet; for our pediatric model the largest drop in any zone is {-ped_max_drop:.3f}.",
   f"**A pediatric model fixes the masks.** Median Dice {f3(g0(OURS, 'all'))} against {f3(g0('PSPNet lungs', 'all'))}, "
   "with no failures by diagnosis; its consistency score flags its own rare failures (AUC "
   f"{PR['auc_inconsistency_for_dice_lt_0.9']:.2f}).",
   "**But not the crops.** Classifiers trained on its crops are no better, probably because the crop box's shape still "
   "predicts pneumonia whichever segmenter drew it.",
   "**A cheap control for every masking study:** report how well mask or box geometry alone predicts the label."])
H(1, "Summary")
P("Many pneumonia classifiers for children first outline the lungs, so that they look only at lung tissue. We found "
  "that the outlining tools, trained on adults, miss more of the lung exactly when the child has pneumonia, mostly "
  "behind the heart. That turns the outline into a hint about the diagnosis. A model trained on children's outlines "
  "fixes most of this, and we release it with a built-in warning for unreliable outlines. But even a good outline "
  "does not make the classifier better: the box drawn around the lungs still differs between sick and well children. "
  "The sections below give the methods and results in full.")

# ============================================================================================= 1 introduction
H(1, "1. Introduction")
P("Deep-learning classifiers for pediatric pneumonia reach near-perfect accuracy on the Guangzhou (Kermany) films "
  "[1] but transfer poorly to other hospitals [2]. Part of the gap is shortcut learning: models use markers, "
  "positioning and acquisition differences rather than lung findings [2, 3]. A common remedy is to segment the lungs "
  "first, then mask or crop the image so that the classifier sees only lung [4-6].")
P("That remedy assumes the segmenter is neutral. Most openly available chest segmenters were trained on adult films, "
  "and adult-trained segmenters are known to lose accuracy on children, most below two years [7-9]. A less obvious "
  "problem is that the loss may not be spread evenly. Consolidation, effusion and the pediatric retrocardiac region "
  "look like soft tissue to a model that has learned adult lung texture. If a segmenter misses more lung on pneumonia "
  "films, the mask's shape and the crop's box encode the diagnosis, and a classifier can learn that missing lung "
  "means pneumonia. Earlier work warned of this possibility [10] or described label-dependent overlap in adults [11], "
  "but we found no study that measured it in children. Separately, standard lung-field definitions omit a "
  "substantial share of lung volume behind the heart and the diaphragm [12], the regions where pediatric lower-lobe "
  "pneumonia occurs.")
P("We make five contributions:")
B(["simple measures of diagnosis-dependent segmentation error (failure rate by diagnosis, zone-recall difference, "
   "ranking AUC), reported for three published segmenters on pediatric films with reference outlines;",
   "the location of the error: the left lower lung, behind and beside the heart;",
   "an open pediatric lung segmenter that reduces the error, with three seeds, published baselines and plausibility "
   "checks by age at two further sites;",
   "a test of whether better masks change a downstream pneumonia classifier: they do not, probably because the crop box itself "
   "carries the label;",
   "the model with a quality-control score, an offline outlining tool and an evaluation script, so that others can "
   "build and test pediatric reference sets."], style="List Number")

# ============================================================================================= 2 methods
# ============================================================================================= 2 materials (version b)
KG, VG, VD, NG = DS["kermany"]["groups"], DS["v7"]["groups"], DS["vindr"]["groups"], DS["nih"]["groups"]
KF, VF = DS["kermany"]["flow"], DS["v7"]["flow"]
num = lambda c: c if isinstance(c, int) else 0  # suppressed "<5" cells count as 0 in sums
cnt = lambda d, k: d.get(k, 0)
mq = lambda v, d=0: "–" if v is None else f"{v[0]:.{d}f} ({v[1]:.{d}f}-{v[2]:.{d}f})"
pct = lambda a, b: f"{100 * a / b:.1f}" if b else "–"
fem = lambda sx: pct(num(cnt(sx, "F")), sum(num(v) for k, v in sx.items() if k in ("F", "M")))
kpn = lambda sp: KG[f"{sp}/bacterial"]["films"] + KG[f"{sp}/viral"]["films"]
vpn = lambda sp: VD[f"{sp}/pneumonia"]["films"]
npn = lambda key: NG[key.replace("/all", "/pneumonia") if key.endswith("/all") else key]["films"]
TAG = DS["v7"]["tag_vs_label"]
tag_n = sum(TAG.values())
tag_agree = sum(v for k, v in TAG.items() if k.split("|")[0] == k.split("|")[1])
tag_none = sum(v for k, v in TAG.items() if k.endswith("|none"))
tag_conf = {k: v for k, v in TAG.items() if k.split("|")[1] not in ("none", k.split("|")[0])}
polfix = num(cnt(VD["all/all"]["polarity_corrected"], "True"))
kmode = KG["all/all"]["mode"]
H(1, "2. Materials")
H(2, "2.1 Sources and terms")
P("Four sources were used (Table 1). Each was obtained from its distributor under its own terms; no data were "
  "collected for this study and none are redistributed. VinDr-CXR, the adult dataset of the VinBigData challenge, was "
  "not used. For VinDr-PCXR, which is under a data-use agreement, this paper reports aggregates only, and any count "
  "below five is shown as \"<5\".")
T(["Source", "Origin", "Access and terms", "Used for", "Reported here"],
  [("Kermany pediatric chest radiographs [1]", "Guangzhou Women and Children's Medical Center, China",
    "Mendeley Data; CC BY 4.0", "training, validation, test", "aggregates; file list released"),
   ("V7 lung outlines [13]", "V7 Labs; polygons drawn on the Kermany films (and adult COVID-19 films, not used)",
    "GitHub; CC BY 4.0", "reference standard", "aggregates; derived masks reproducible"),
   ("VinDr-PCXR v1.0.0 [14]", "Pediatric hospital, Vietnam", "PhysioNet; Restricted Health Data License 1.5.0",
    "plausibility by age; downstream test", "aggregates only; cells < 5 suppressed"),
   ("NIH ChestX-ray14 [15]", "NIH Clinical Center, USA", "Public; acknowledgement required",
    "plausibility by age; downstream training and test", "aggregates")],
  [1.35, 1.45, 1.3, 1.2, 1.2], "Data sources and terms.", size=8)

H(2, "2.2 Image processing")
P(f"**Kermany.** The distributed JPEG files ({kmode.get('L', 0):,} grey-scale, {kmode.get('RGB', 0):,} stored as "
  "RGB) were converted to 8-bit grey and resized bilinearly to 448 x 448 pixels, without preserving the aspect "
  "ratio. **VinDr-PCXR.** DICOM files were decoded, MONOCHROME1 images inverted, intensities stretched between the "
  "0.5th and 99.5th percentiles and resized to 448 x 448. A film was also inverted if its correlation with the mean "
  f"Kermany training image was negative; {polfix} films were inverted by this rule or by visual review. "
  "**NIH ChestX-ray14.** The 8-bit PNG files received the same stretch and were resized to 224 x 224 (children also "
  "448 x 448). Each segmentation model resized these images to its own input size. V7 polygons were scaled to the "
  "same square grid, so outlines and predictions are compared on identical geometry.")

H(2, "2.3 Inclusion")
P(f"Of the {KF['distributed files']:,} distributed Kermany files, "
  f"{KF['dropped'].get('patient group also in the test split (leakage)', 0)} were removed because the same patient "
  f"appeared in both the training and test folders and {KF['dropped'].get('exact duplicate', 0)} as exact "
  f"duplicates, leaving {KF['kept']:,} films (Table 2). Of the {VF['V7 JSON files']:,} V7 annotation files, "
  f"{VF['matched to a distributed Kermany file (name and size)']:,} matched a distributed Kermany file by name and "
  f"image size, {VF['in the clean split']:,} of them a film kept after cleaning, and "
  f"{VF['with Lung polygons (used)']:,} had lung polygons; these form the outlined cohort. VinDr-PCXR contributed its "
  f"training and test films labelled pneumonia (including bronchopneumonia) or no finding "
  f"({VD['train/all']['films'] + VD['val/all']['films']:,} and {VD['test/all']['films']:,}); NIH contributed every film "
  f"labelled pneumonia or No Finding ({NG['all/all/all']['films']:,}).")
T(["Step", "Kermany", "V7 outlines", "VinDr-PCXR", "NIH ChestX-ray14"],
  [("Distributed", f"{KF['distributed files']:,} films", f"{VF['V7 JSON files']:,} files", "9,125 films", "112,120 films"),
   ("Removed", f"{KF['distributed files'] - KF['kept']:,} (patient overlap, duplicates)",
    f"{VF['V7 JSON files'] - VF['matched to a distributed Kermany file (name and size)']:,} not Kermany films",
    "other diagnoses", "other findings"),
   ("Matched / kept", f"{KF['kept']:,}", f"{VF['in the clean split']:,} on clean films", "–", "–"),
   ("Used", f"{KF['kept']:,} (classification); {VF['with Lung polygons (used)']:,} outlined",
    f"{VF['with Lung polygons (used)']:,} with lung polygons", f"{VD['all/all']['films']:,}",
    f"{NG['all/all/all']['films']:,}")],
  [1.0, 1.6, 1.45, 1.15, 1.25], "Inclusion of films.", size=8)

H(2, "2.4 Reference outlines")
P("V7 Labs drew the outlines with its Auto-Annotate tool, then adjusted and reviewed them; the annotators are not "
  "stated to be radiologists, and each film has one outline. The lung class covers most of the cardiac silhouette and "
  "the retrocardiac lung. A lung "
  "polygon whose centroid lies on the left half of the image is the patient's right lung; Ignore regions would be "
  "excluded from every count but occur on none of the outlined Kermany films. Polygons were rasterised "
  f"after scaling to the image grid; {DS['v7']['groups']['all/all']['both_sides']:,} of "
  f"{DS['v7']['groups']['all/all']['films']:,} outlined films have a polygon on each side. V7 also tagged each film "
  f"with a diagnosis. Its tag agreed with the Kermany label on {tag_agree:,} of {tag_n:,} films "
  f"({pct(tag_agree, tag_n)}%); {tag_none:,} had no tag"
  + (f", and {sum(tag_conf.values())} disagreed" if tag_conf else "") + ". There is no second reader, so "
  "inter-reader agreement cannot be computed (Section 4.3).")

H(2, "2.5 Splits")
P(f"Kermany films were split by patient into training ({KG['train/all']['films']:,} films, "
  f"{KG['train/all']['patients']:,} patients), validation ({KG['val/all']['films']:,}, {KG['val/all']['patients']:,}) "
  f"and test ({KG['test/all']['films']:,}, {KG['test/all']['patients']:,}); no patient appears in two splits. The "
  f"outlined cohort follows the same split ({VG['train/all']['films']:,} / {VG['val/all']['films']:,} / "
  f"{VG['test/all']['films']:,}). VinDr-PCXR's official training split was divided into training and validation "
  "for the downstream classifiers, and its official test split kept as test; NIH's official train-validation and "
  "test lists were kept.")

# ============================================================================================= 3 dataset overview
H(1, "3. Dataset overview")
H(2, "3.1 Patient and image characteristics")
kfirst = lambda sp: KG[f"{sp}/all"]
rows_d = []
for sp, lab in (("train", "training"), ("val", "validation"), ("test", "test")):
    g_ = kfirst(sp)
    rows_d.append((f"Kermany, {lab}", f"{g_['films']:,}", f"{g_['patients']:,}", "not provided", "not provided",
                   pct(kpn(sp), g_["films"]), "AP *", f"{g_['width'][0]:.0f} x {g_['height'][0]:.0f}"))
for sp, lab in (("train", "training"), ("val", "validation"), ("test", "test")):
    g_ = VD[f"{sp}/all"]
    rows_d.append((f"VinDr-PCXR, {lab}", f"{g_['films']:,}", "not provided", mq(g_["age_years"], 1), fem(g_["sex"]),
                   pct(vpn(sp), g_["films"]), "not recorded †", f"{g_['cols'][0]:.0f} x {g_['rows'][0]:.0f}"))
for sp, lab in (("train", "train-val"), ("test", "test")):
    for ag, al in (("child", "under 18"), ("adult", "18+")):
        g_ = NG[f"{sp}/{ag}/all"]
        v = g_["view"]
        rows_d.append((f"NIH {lab}, {al}", f"{g_['films']:,}", f"{g_['patients']:,}", mq(g_["age_years"]),
                       fem(g_["sex"]), pct(NG[f"{sp}/{ag}/pneumonia"]["films"], g_["films"]),
                       f"PA {pct(v.get('PA', 0), g_['films'])}%", f"{g_['width'][0]:.0f} x {g_['height'][0]:.0f}"))
T(["Cohort", "Films", "Patients", "Age, years, median (IQR)", "Female (%)", "Pneumonia (%)", "View",
   "Median size (w x h, px)"], rows_d, [1.35, 0.55, 0.6, 1.0, 0.6, 0.7, 0.75, 0.95],
  "Patient and image characteristics by cohort and split. Kermany provides no age or sex per film; its source "
  "describes children aged one to five years.", size=7.5,
  note="* As described by the source; not recorded per film. † The DICOM headers carry no view position.")
va, na = VD["all/all"]["age_years"], NG["all/child/all"]["age_years"]
kn, kb = KG["all/normal"], KG["all/bacterial"]
P(f"Table {_tab[0]} summarises the cohorts. VinDr-PCXR children were younger than NIH children (median age "
  f"{va[0]:.1f} vs {na[0]:.0f} years; Figure {_fig[0] + 1}), and most NIH films were of adults. Kermany film size "
  f"differs by class: normal films had a median of {kn['width'][0]:,.0f} x {kn['height'][0]:,.0f} pixels and "
  f"bacterial-pneumonia films {kb['width'][0]:,.0f} x {kb['height'][0]:,.0f} (Figure {_fig[0] + 2}), a property "
  "that a classifier, or a crop box, can exploit. In the Kermany test split, bacterial-pneumonia films came from "
  f"fewer patients ({KG['test/bacterial']['patients']} patients for {KG['test/bacterial']['films']} films) than "
  f"normal films ({KG['test/normal']['patients']} for {KG['test/normal']['films']}), so test results for that class "
  "rest on fewer children than the film count suggests.")
Fg(DSF / "age_sex.png", "Age by sex. Left: VinDr-PCXR (films in the cohort; bins with fewer than five films "
   "suppressed). Right: NIH ChestX-ray14 films under 18 years.")
Fg(DSF / "kermany_size.png", "Kermany image size by class (every cleaned film; native pixels).", width=4.8)

H(2, "3.2 Reference-outline characteristics")
oc = lambda cl: VG[f"all/{cl}"]
_ps = VG["all/all"]["per_side"]
P(f"Median lung area was {oc('normal')['lung_area_pct'][0]:.1f}% of the image on normal films and "
  f"{oc('bacterial')['lung_area_pct'][0]:.1f}% and {oc('viral')['lung_area_pct'][0]:.1f}% on bacterial and viral "
  f"pneumonia films (Table {_tab[0] + 1}, Figure {_fig[0] + 1}). The patient's left outline was larger than the right "
  f"(median right/left area ratio {oc('all')['right_left_ratio'][0]:.2f}). The two sides were equally wide "
  f"({_ps['w_r'][0]:.1f}% and {_ps['w_l'][0]:.1f}% of the image width), but the left outline was taller "
  f"({_ps['h_l'][0]:.1f}% vs {_ps['h_r'][0]:.1f}% of the image height) and reached lower ({_ps['bot_l'][0]:.1f}% vs "
  f"{_ps['bot_r'][0]:.1f}%), as expected from the lower left hemidiaphragm. The gap between the two outlines stayed "
  f"about the same from the upper to the lower chest ({_ps['gap30'][0]:.1f}%, {_ps['gap50'][0]:.1f}% and "
  f"{_ps['gap70'][0]:.1f}% of the image width at 30%, 50% and 70% of the lung height), so the outlines do not appear "
  "to exclude the part of the left lung behind the heart; lung masks that exclude it usually make the right lung the "
  "larger. Readers comparing these outlines with masks drawn under a different convention should expect a "
  f"systematic difference there. Figure {_fig[0] + 2} shows the averaged outlines and their difference. The "
  "reference outlines themselves differ "
  f"in extent by class: the lung box spans a median {oc('normal')['box_height_pct'][0]:.0f}% of the image height on "
  f"normal films and {oc('pneumonia')['box_height_pct'][0]:.0f}% on pneumonia films "
  f"({VG['test/normal']['box_height_pct'][0]:.0f}% vs {VG['test/pneumonia']['box_height_pct'][0]:.0f}% in the test "
  "split), because normal films include more of the body. A crop box can therefore carry the diagnosis even when "
  "the outline is perfect (Section 5.4). "
  + ("None of the outlined films has an 'Ignore' region (V7's Ignore polygons are on its adult COVID-19 films)."
     if oc("all")["films_with_ignore"] == 0 else f"'Ignore' regions were drawn on {oc('all')['films_with_ignore']} films."))
T(["Class", "Films", "Both lungs drawn (%)", "Vertices per polygon", "Lung area, % of image", "Right / left area",
   "Lung box height (%)", "Lung box width (%)", "Films with Ignore"],
  [(cl.capitalize(), f"{oc(cl)['films']:,}", pct(oc(cl)["both_sides"], oc(cl)["films"]),
    mq(oc(cl)["vertices_per_polygon"]), mq(oc(cl)["lung_area_pct"], 1), mq(oc(cl)["right_left_ratio"], 2),
    mq(oc(cl)["box_height_pct"], 1), mq(oc(cl)["box_width_pct"], 1), str(oc(cl)["films_with_ignore"]))
   for cl in ("normal", "bacterial", "viral", "all")],
  [0.7, 0.5, 0.6, 0.75, 0.9, 0.8, 0.75, 0.75, 0.6],
  "V7 outline characteristics by class (all splits; median (IQR)).", size=7.5)
Fg(DSF / "v7_lung_area.png", "V7 lung area and right/left area ratio by class (boxes: IQR; whiskers: 1.5 IQR).")
Fg(DSF / "v7_mean_masks.png", "Mean V7 lung outline (share of films with lung at each pixel, 224 x 224 grid): "
   "normal, pneumonia, and the difference. Blue in the difference map means less lung outlined on pneumonia films.")

H(2, "3.3 Acquisition properties at VinDr-PCXR")
vall = VD["all/all"]
show = lambda d: "; ".join(f"{k} {v:,}" if isinstance(v, int) else f"{k} {v}" for k, v in
                           sorted(d.items(), key=lambda kv: -num(kv[1])))
P(f"Photometric interpretation: {show(vall['photometric'])}. Transfer syntax: {show(vall['syntax'])}. View position "
  f"in the header: {show(vall['view'])}. Median image size {vall['cols'][0]:.0f} x {vall['rows'][0]:.0f} pixels "
  f"(IQR of height {vall['rows'][1]:.0f}-{vall['rows'][2]:.0f}). Training films were labelled by "
  f"{len([k for k in VD['train/all']['radiologist'] if k.startswith('R')])} radiologists (pseudonyms in the "
  "distribution); counts per radiologist are in the descriptive-statistics report (Appendix S5).")

# ============================================================================================= 4 methods
H(1, "4. Methods")
H(2, "4.1 Segmentation models")
P("**pedlung.** A U-Net [16] with a ResNet-34 encoder [17] (24.4 million parameters) takes a 256 x 256 grey-scale "
  "image scaled to [0, 1] and outputs two sigmoid maps, one for each lung. It was trained for 40 epochs with a summed "
  "binary cross-entropy and Dice loss; augmentation was intensity, scale, rotation and shift, with no horizontal "
  "flips so that laterality is preserved. The epoch with the best validation Dice was kept. We trained three seeds "
  "and report seed 0, the released model; seeds 1 and 2 check stability. All rules were written in the training "
  "script before the run.")
P("**Published baselines**, run unchanged as released: the TorchXRayVision PSPNet [18], lungs only and lungs plus "
  "heart; the CheXmask HybridGNet [19, 20], lungs only and lungs plus heart; and MedSAM ViT-B [21], prompted with one "
  "box per lung enlarged by 5%, taken from the PSPNet (automatic) or from the reference outline (oracle, an upper "
  "bound for box prompting). Models trained only on Montgomery, Shenzhen or JSRT masks could not be included because "
  "no released weights were available under our data-handling rules.")

H(2, "4.2 Measures")
P("**Overlap.** Dice, recall and precision against V7 on a 224 x 224 grid, with Ignore regions excluded; medians "
  "with 2,000-resample bootstrap 95% CIs, the share of films with Dice < 0.85, and paired mean differences against "
  "pedlung.")
P("**Diagnosis dependence.** (i) The failure rate (Dice < 0.85) by diagnosis. (ii) Zone recall: each lung divided "
  "into thirds by height and medial and lateral halves (12 zones), pneumonia minus normal, with bootstrap CIs. "
  "(iii) A ranking AUC that treats each film's negative recall as a score for pneumonia; 0.5 means no dependence. The "
  "first two give the size of the effect, the third its consistency.")
P("**Plausibility at external sites.** C1 both lungs present (each at least 2% of the image); C2 each lung "
  "essentially one piece (largest component at least 90%); C3 lungs on the correct sides; C4 total lung area 10-55%; "
  "C5 stability under an 18-pixel shift; C6 stability under gamma 0.7 and 1.4. Pass rates with Wilson 95% CIs by age "
  "band. For the PSPNet, eleven anatomical checks over its 14 outputs and a five-fold logistic regression of "
  "pneumonia on its per-image outputs were taken from a separate audit.")
P("**Downstream classifiers.** A previously fixed lung-crop recipe (lung box + 5%, resized to 448 px, histogram "
  "equalised) was repeated for ResNet-18 and ConvNeXt-Tiny, each trained plainly and by distillation from a "
  "foundation-model teacher, three seeds each, on Kermany, VinDr-PCXR and NIH training films. Only the segmenter that "
  "drew the crop changed. Primary outcome: the VinDr-PCXR test AUC, pedlung crop minus PSPNet crop, for the four "
  "student-arm combinations. Secondary: other test sets, comparison with the full image, Grad-CAM share inside the "
  "lungs, and how well crop-box geometry alone predicts the label (logistic regression).")
P("**Quality-control score.** For each film, the minimum Dice between the prediction on the original image and "
  "predictions after a shift of about 7% and two gamma changes. We report its Spearman correlation with the true Dice "
  "and its AUC for detecting films with Dice < 0.9.")
P("**Pre-specification.** For each analysis the outcomes, thresholds and comparisons were written in the analysis "
  "script before it ran; the decision log is summarised in Appendix S5.")

H(2, "4.3 Reference standard")
P("Accuracy is measured as agreement with V7, the only available pediatric reference. With one outline per film, the "
  "reference's own error cannot be separated from a model's. An independent reader will outline a random sample of "
  "test films with the tool below (88 films prepared); until then every Dice and recall in this paper is agreement "
  "with V7, and pedlung, trained on V7's convention, is favoured by construction.")
H(2, "4.4 Outlining tool")
P("To create new reference outlines, we built a single-file offline HTML tool. An annotator loads local images, "
  "draws a chest box (required), lung, heart and mediastinum outlines and rib points (optional), and labels the "
  "confidence of each. Nothing leaves the annotator's computer. The protocol is in Appendix S4.")

# ============================================================================================= 3 results
H(1, "5. Results")
H(2, "5.1 Accuracy on the pediatric test set")
P(f"pedlung reached a median Dice of {ci3(g(OURS, 'all'))}; {pc(g0(OURS, 'all', 'share_dice_lt_0.85'))}% of films "
  f"scored below 0.85 (Table {_tab[0] + 1}). The three seeds gave {', '.join(f3(x) for x in seeds_dice)}. Adding each baseline's "
  f"heart output did not close the gap (PSPNet {f3(g0('PSPNet lungs+heart', 'all'))}, HybridGNet "
  f"{f3(g0('HybridGNet lungs+heart', 'all'))}). HybridGNet and MedSAM drew tight outlines, with recall of only "
  f"{f3(min(rec(m, 'all') for m in ('HybridGNet lungs', 'MedSAM auto boxes', 'MedSAM oracle boxes')))}-"
  f"{f3(max(rec(m, 'all') for m in ('HybridGNet lungs', 'MedSAM auto boxes', 'MedSAM oracle boxes')))}: this mostly "
  "reflects a lung-field definition different from V7's rather than random error. Because pedlung was trained on V7's "
  "convention, part of its advantage is the convention itself (Sections 4.3 and 6).")
T(["Model", "Dice, all (95% CI)", "Normal", "Bacterial", "Viral", "Dice < 0.85 (%)", "Paired difference, pedlung minus model"],
  [(MOD[m], ci3(g(m, "all")), f3(g0(m, "normal")), f3(g0(m, "bacterial")), f3(g0(m, "viral")),
    pc(g0(m, "all", "share_dice_lt_0.85")), "–" if m == OURS else d3(PAIR[m])) for m in MOD],
  [1.45, 1.15, 0.55, 0.6, 0.5, 0.7, 1.5],
  f"Lung segmentation on the Kermany test set ({n_te} films; median Dice against V7; Ignore regions excluded). "
  "pedlung was trained on V7's convention, which includes most of the heart; the lungs + heart rows match it for the "
  "baselines.")

H(2, "5.2 Segmentation error depends on the diagnosis")
P(f"Every model missed more lung on pneumonia films than on normal films (Table {_tab[0] + 1}). With low recall as a score for "
  f"pneumonia, the AUC was {AUC['PSPNet lungs']:.2f} for the PSPNet, {AUC['HybridGNet lungs']:.2f} for HybridGNet, "
  f"{AUC['MedSAM auto boxes']:.2f} for MedSAM and {AUC[OURS]:.2f} for pedlung. The models differed most in the size "
  f"of the effect: the PSPNet failed on {pc(psp_bac)}% of bacterial-pneumonia films and on none of the normal films; "
  f"HybridGNet with heart on {pc(g0('HybridGNet lungs+heart', 'bacterial', 'share_dice_lt_0.85'))}% vs "
  f"{pc(g0('HybridGNet lungs+heart', 'normal', 'share_dice_lt_0.85'))}%; pedlung on none in either group. "
  f"The median recall gap between normal and bacterial films was {gap_psp:.3f} for the PSPNet and {gap_ped:.3f} for "
  "pedlung. MedSAM's lower AUC does not mean a better outline: it misses so much lung on every film that the extra "
  "miss on pneumonia films ranks less clearly.")
T(["Model", "Dice < 0.85, normal (%)", "Dice < 0.85, bacterial (%)", "Recall, normal", "Recall, bacterial",
   "Recall, viral", "Low recall → pneumonia, AUC"],
  [(MOD[m], pc(g0(m, "normal", "share_dice_lt_0.85")), pc(g0(m, "bacterial", "share_dice_lt_0.85")),
    f3(rec(m, "normal")) if rec(m, "normal") else "–", f3(rec(m, "bacterial")) if rec(m, "bacterial") else "–",
    f3(rec(m, "viral")) if rec(m, "viral") else "–", f"{AUC[m]:.3f}" if m in AUC else "–") for m in MOD],
  [1.55, 0.8, 0.85, 0.65, 0.7, 0.6, 1.0], "Diagnosis dependence on the Kermany test set (medians).")
P(f"The error was concentrated in the left lower lung (Figure {_fig[0] + 1}, Table {_tab[0] + 1}). The PSPNet's mean recall in the left "
  f"lower medial zone, behind the heart, fell from {llm_p['normal']:.3f} on normal films to {llm_p['pneumonia']:.3f} "
  f"on pneumonia films ({d3(llm_p['diff'])}); the adjacent lateral zone fell by {lll_p['diff'][0]:+.3f}. Adding the "
  f"PSPNet's heart output reduced the medial drop only to {llm_h['diff'][0]:+.3f}, so the miss is not only a "
  f"heart-versus-lung boundary choice. pedlung dropped by {llm_o['diff'][0]:+.3f} in the same zone, and by at most "
  f"{ped_max_drop:+.3f} in any zone; many of its drops are statistically clear, but small.")
_fig[0] += 1
doc.add_picture(str(FIG), width=Inches(6.3))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
cp = doc.add_paragraph()
r = cp.add_run(f"Figure {_fig[0]}. ")
r.bold = True
r.font.size = Pt(9.5)
runs(cp, "Where the segmenters miss V7 lung on the Kermany test set: zone recall and miss frequency, normal vs "
     "pneumonia, for pedlung, the PSPNet and the PSPNet with heart.", 9.5)
KZ = ["left_lower_medial", "left_lower_lateral", "left_middle_lateral", "right_lower_medial"]
T(["Zone (patient side)", "PSPNet, normal → pneumonia", "PSPNet difference", "pedlung, normal → pneumonia", "pedlung difference"],
  [(z.replace("_", " "), f"{zone('psp', z)['normal']:.3f} → {zone('psp', z)['pneumonia']:.3f}", d3(zone("psp", z)["diff"]),
    f"{zone('pedlung', z)['normal']:.3f} → {zone('pedlung', z)['pneumonia']:.3f}", d3(zone("pedlung", z)["diff"]))
   for z in KZ],
  [1.35, 1.25, 1.35, 1.25, 1.3], "Mean zone recall in the four zones with the largest PSPNet drops (all twelve zones: "
  "Table S1). Differences with bootstrap 95% CIs.")
P(f"The same signature appeared at the sites without outlines (Table {_tab[0] + 1}). Films where all eleven of the PSPNet's "
  "anatomical checks passed were rarer among pneumonia than normal films at every pediatric site, and the PSPNet's "
  f"outputs alone predicted pneumonia with AUC {pc(SSC['VinDr-PCXR'][0])} on VinDr-PCXR and "
  f"{pc(SSC['NIH children'][0])} on NIH children. On Kermany the corresponding AUC, {pc(SSC['Kermany'][0])}, also "
  "includes known acquisition differences between its classes and should not be read as a pure segmentation effect.")
T(["Population", "All checks pass, pneumonia (%)", "All checks pass, normal (%)", "Outputs alone → pneumonia, AUC (%)"],
  [(lab, cip(sa_all(f"{k}, pneumonia")), cip(sa_all(f"{k}, normal")), cip(SSC[k]) + (" *" if k == "Kermany" else ""))
   for lab, k in (("Kermany", "Kermany"), ("VinDr-PCXR", "VinDr-PCXR"), ("NIH children", "NIH children"),
                  ("NIH adults", "NIH adults"))],
  [1.4, 1.7, 1.7, 1.7], "PSPNet plausibility by diagnosis at all sites (Wilson 95% CIs; AUC from five-fold logistic "
  "regression on the per-image outputs). These are plausibility checks, not accuracy.",
  note="* Includes acquisition differences between Kermany classes.")

H(2, "5.3 Plausibility at other sites and ages")
P(f"At VinDr-PCXR, pedlung passed C1-C4 more often than the PSPNet in infants under one year "
  f"({pc(apr('VinDr <1', 'ours')[0])}% vs {pc(apr('VinDr <1', 'psp')[0])}%) and was more stable under gamma changes "
  f"({pc(apr('VinDr <1', 'ours', 'C6')[0])}% vs {pc(apr('VinDr <1', 'psp', 'C6')[0])}%); the two converged by age "
  f"three (Table {_tab[0] + 1}). In NIH children aged 0-5 both models struggled ({pc(apr('NIH 0-5', 'ours')[0])}% vs "
  f"{pc(apr('NIH 0-5', 'psp')[0])}%); many of these films appear to be whole-body infant radiographs (to be confirmed "
  f"by visual review). Under gamma changes pedlung was stable on {pc(apr('NIH 0-5', 'ours', 'C6')[0])}% of these films "
  f"and the PSPNet on {pc(apr('NIH 0-5', 'psp', 'C6')[0])}%. pedlung was trained only on children aged about one to "
  f"five, yet passed on {pc(apr('NIH adult', 'ours')[0])}% of adult NIH films.")
AGEG = ["Kermany test", "VinDr <1", "VinDr 1-2", "VinDr 3-5", "VinDr 6+", "NIH 0-5", "NIH 6-11", "NIH 12-17", "NIH adult"]
T(["Group", "Films", "C1-C4, pedlung", "C1-C4, PSPNet", "C5 shift, pedlung / PSPNet", "C6 gamma, pedlung / PSPNet"],
  [(k.replace("NIH adult", "NIH adults"), f"{AP[k]['n']:,}", pc(apr(k, 'ours')[0]), pc(apr(k, 'psp')[0]),
    f"{pc(apr(k, 'ours', 'C5')[0])} / {pc(apr(k, 'psp', 'C5')[0])}",
    f"{pc(apr(k, 'ours', 'C6')[0])} / {pc(apr(k, 'psp', 'C6')[0])}") for k in AGEG],
  [1.2, 0.7, 0.95, 0.95, 1.35, 1.35], "Plausibility by site and age (% of films passing; C5 and C6 on up to 1,000 "
  "films per group). All checks with CIs: Table S2.")

H(2, "5.4 Better masks do not change the downstream classifier")
P(f"Classifiers trained on pedlung crops performed the same as those trained on PSPNet crops (Table {_tab[0] + 1}). On the "
  f"VinDr-PCXR test the four primary differences were {', '.join(f'{100 * d[0]:+.1f}' for d in lo_v)} AUC points, "
  f"every 95% CI including zero, and none of the other {len(lo_all) - 4} comparisons (Kermany, validation sets, NIH) "
  f"showed a clear difference. Both crop types scored below the full image on VinDr-PCXR (pedlung crop "
  f"{100 * min(lo_full):+.1f} to {100 * max(lo_full):+.1f} points). The share of Grad-CAM attention inside the lungs "
  "did not change consistently.")
P(f"A likely reason is visible before any classifier is trained. Logistic regression on crop-box geometry alone "
  f"predicted pneumonia with AUC {pc(geo('pspnet', 'kermany')[0])} using PSPNet boxes and "
  f"{pc(geo('pedlung', 'kermany')[0])} using pedlung boxes on Kermany, and {pc(geo('pspnet', 'vindr')[0])} vs "
  f"{pc(geo('pedlung', 'vindr')[0])} on VinDr-PCXR. Lung area alone was less informative with pedlung on Kermany "
  f"({pc(area('pedlung', 'kermany')[0])} vs {pc(area('pspnet', 'kermany')[0])}) but not on VinDr-PCXR "
  f"({pc(area('pedlung', 'vindr')[0])} vs {pc(area('pspnet', 'vindr')[0])}). The box reflects body habitus, "
  "positioning and inspiration, which differ between sick and well children; a more accurate mask does not change "
  "that.")
rows7 = []
for e in STU:
    for a in ARM:
        k = f"{a}/{e}/vindr"
        rows7.append((STU[e], ARM[a], cip(LO["auc"][f"{a}/full/{e}/vindr"]), cip(LO["auc"][f"{a}/psp/{e}/vindr"]),
                      cip(LO["auc"][f"{a}/ours/{e}/vindr"]), dp(LO["ours_minus_psp"][k]["diff"]),
                      f"{pc(gc[f'{a}/{e}']['lung_share'][0], 0)}"))
T(["Student", "Arm", "Full image", "PSPNet crop", "pedlung crop", "pedlung minus PSPNet", "Grad-CAM in lungs (%)"],
  rows7, [0.95, 0.65, 1.0, 1.0, 1.0, 1.15, 0.7],
  "Pneumonia-vs-normal AUC (%) on the VinDr-PCXR test set by crop source (3-seed ensembles; differences in points "
  f"with 95% paired-bootstrap CIs; Grad-CAM share for pedlung crops, uniform = {pc(gc['plain/resnet18-img224']['uniform'], 0)}%).")
T(["Site", "Box geometry, PSPNet", "Box geometry, pedlung", "Lung area, PSPNet", "Lung area, pedlung"],
  [(lab, cip(geo("pspnet", s)), cip(geo("pedlung", s)), cip(area("pspnet", s)), cip(area("pedlung", s)))
   for lab, s in (("Kermany", "kermany"), ("VinDr-PCXR", "vindr"))],
  [1.1, 1.35, 1.35, 1.3, 1.3], "How well the crop alone predicts pneumonia (test AUC %, logistic regression, no image "
  "content).")

H(2, "5.5 Quality control and cost")
P(f"The consistency score had a median of {PR['consistency_median']:.3f} (5th percentile {PR['consistency_p5']:.3f}). "
  f"It correlated with true Dice (Spearman {PR['spearman_consistency_dice']:.2f}) and identified the "
  f"{round(PR['dice_lt_0.9_share'] * n_te)} test films with Dice < 0.9 with AUC "
  f"{PR['auc_inconsistency_for_dice_lt_0.9']:.2f}. Every test film passed C1-C4, so the pass/fail flag was not "
  "tested in-domain. The released package, run from raw image files on a CPU, reproduced the research results "
  f"(median per-image |ΔDice| {PR['median_abs_diff']:.4f}; 95th percentile {PR['p95_abs_diff']:.4f}). It has "
  f"{CO['params'] / 1e6:.1f} million parameters ({CO['weights_bytes'] / 1e6:.0f} MB) and took "
  f"{CO['cpu_20thr_predict_noqc_s']:.2f} s per image on a 20-thread CPU without the QC score and "
  f"{CO['cpu_20thr_predict_qc_s']:.2f} s with it ({CO['cpu_1thr_predict_noqc_s']:.2f} s and "
  f"{CO['cpu_1thr_predict_qc_s']:.2f} s on one thread; measured while the machine was busy).")

# ============================================================================================= 4 discussion
H(1, "6. Discussion")
H(2, "6.1 Principal findings")
P("Adult-trained lung segmenters do not fail at random on pediatric films. They fail on pneumonia films, and in the "
  "lung zones where pediatric pneumonia and the retrocardiac lung are. Any pipeline that masks or crops pediatric "
  "films with such a segmenter gives its classifier a route to the label that has nothing to do with lung findings: "
  "the errors do not cancel out, they point toward the diagnosis.")
P(f"A pediatric model shrinks the error but does not remove it. Training on 4,176 human-outlined pediatric films "
  f"removed the large failures and flattened the zone map, but the ranking AUC stayed near {AUC[OURS]:.2f}. Two "
  "explanations remain: consolidated lung has genuinely blurred borders, which any reader or model will draw "
  "differently; or the V7 annotators drew pneumonia films differently and pedlung learned that. Only independent "
  "readers can separate them; our outlining tool and an 88-film sample are prepared for that step.")
P("The crop box leaks regardless of the segmenter. This is the result most relevant to practitioners. A better "
  "segmenter cleaned the mask but not the box, and the downstream classifier did not change. Masking and cropping "
  "are therefore not a sufficient guard against shortcut learning in pediatric pneumonia. Any study that uses masks "
  "or crops can report a cheap control: fit a simple model on mask or box geometry alone and report how well it "
  "predicts the label. A value well above 0.5 means the preprocessing itself carries diagnostic information.")
P(f"Definitions matter. Whether the heart shadow counts as lung changed Dice by "
  f"{g0('PSPNet lungs', 'all') - g0('PSPNet lungs+heart', 'all'):.2f}-"
  f"{g0('HybridGNet lungs+heart', 'all') - g0('HybridGNet lungs', 'all'):.2f} for the same model, as large as many "
  "reported differences between methods. Pediatric segmentation studies should state their lung-field definition and, "
  "where possible, report results under both conventions [12].")
H(2, "6.2 Limitations")
B(["**One source of outlines.** All outlined films come from one hospital and a narrow age range (about one to five "
   "years), and V7 is the only reference; pedlung was trained on its convention. Independent outlines, including "
   "infants, are the most important missing piece.",
   "**No outlines at external sites.** Results at VinDr-PCXR and NIH are plausibility, not accuracy.",
   "**Incomplete descriptors.** Kermany provides no age, sex, view or device per film, so the outlined cohort cannot "
   "be described or stratified by them; VinDr-PCXR provides no patient identifier, so films per patient are unknown.",
   "**Baselines as released.** They were run without pediatric fine-tuning: fair to their intended use, not their "
   "best possible performance. A model trained on COVID-QU-Ex masks [22] or on JSRT, Montgomery and Shenzhen masks "
   "would add a second independent convention.",
   "**Reused test sets.** The test sets were used in earlier analyses within the same project. Each analysis's rules "
   "were fixed before it ran, but the sets are not untouched.",
   "**One downstream recipe.** Only cropping was tested; masking, or masks as an attention prior, may behave "
   "differently.",
   "**Cost under load.** CPU times were measured while other work ran and will be re-measured."])

H(1, "7. Conclusions")
P("Lung segmentation is not a neutral preprocessing step for pediatric pneumonia models. Adult segmenters miss "
  "consolidated lung, mostly behind the heart. A pediatric segmenter reduces this error, but the crop box still "
  "carries the diagnosis. We provide a pediatric segmenter with a quality-control score and an offline outlining "
  "tool, and recommend that masking studies report how well mask or box geometry alone predicts the label.")

H(1, "Declarations")
P("**Data availability.** Kermany films [1] and V7 outlines [13] are public under CC BY 4.0. NIH ChestX-ray14 [15] is "
  "public. VinDr-PCXR [14] is available on PhysioNet under its Restricted Health Data License 1.5.0; only aggregate "
  "results are reported, with counts below five suppressed. VinDr-CXR was not used. The split file list is part of "
  "the release package; no images are redistributed.")
P("**Code and model availability.** Code (MIT licence), weights (CC BY 4.0), the split list, the evaluation script and "
  "the outlining tool: [URL after the authors' publishing decision].")
P("**Ethics.** Secondary analysis of public and credentialed de-identified datasets under their licences and data-use "
  "agreements; no new data were collected. [Authors to confirm whether an exemption statement is needed.]")
P("**Use of AI tools.** Analysis code and an initial draft were prepared with an AI coding assistant (Claude, "
  "Anthropic) under the authors' direction; all numbers are generated by the listed scripts.")
P("**Author contributions, funding, competing interests.** [To be completed by the authors.]")

H(1, "References")
P("References marked † were checked only at abstract level during drafting; verify details before submission.",
  size=9)
REFS = [
    "Kermany DS, Goldbaum M, Cai W, et al. Identifying medical diagnoses and treatable diseases by image-based deep "
    "learning. Cell. 2018;172(5):1122-1131.e9.",
    "Zech JR, Badgeley MA, Liu M, et al. Variable generalization performance of a deep learning model to detect "
    "pneumonia in chest radiographs: a cross-sectional study. PLoS Med. 2018;15(11):e1002683.",
    "DeGrave AJ, Janizek JD, Lee SI. AI for radiographic COVID-19 detection selects shortcuts over signal. Nat Mach "
    "Intell. 2021;3:610-619.",
    "† Teixeira LO, et al. Impact of lung segmentation on the diagnosis and explanation of "
    "COVID-19 in chest X-ray images. Sensors. 2021;21(21):7116.",
    "† Bassi PRAS, Attux R. COVID-19 detection using chest X-rays: is lung segmentation important for "
    "generalization? Res Biomed Eng. 2022. arXiv:2104.06176.",
    "† Miao et al. arXiv:2512.23089; 2025 [title to be added].",
    "† Candemir S, et al. Lung boundary detection in pediatric chest x-rays. Proc "
    "SPIE Medical Imaging 2015.",
    "Rajaraman S, Yang F, Zamzmi G, Xue Z, Antani S. Generalizability of deep adult lung segmentation models to the "
    "pediatric population. arXiv:2211.02475; 2022 (rev. 2023).",
    "Laborie, Lee, Antram, Küfner Lein, Shelmerdine. Performance of adult-trained AI models in paediatric "
    "imaging: a scoping review. Eur Radiol. 2026;36(7):5916-5939. doi:10.1007/s00330-026-12354-5.",
    "† Del Tejo Catalá O, et al. Bias analysis on public X-ray image datasets of "
    "pneumonia and COVID-19 patients. IEEE Access. 2021;9:42370-42383.",
    "Min et al. Bioengineering. 2026;13(11):1260. doi:10.3390/bioengineering13111260 [title to be added].",
    "† Bombiński et al. arXiv:2402.11510; 2024 [title to be added].",
    "V7 Labs. COVID-19 X-ray dataset with lung annotations. GitHub (v7labs/covid-19-xray-dataset); 2020. CC BY 4.0.",
    "Pham HH, et al. PediCXR: an open, large-scale chest radiograph dataset for interpretation of common "
    "thoracic diseases in children (VinDr-PCXR). Sci Data. 2023 [volume and page to be verified].",
    "Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. ChestX-ray8: hospital-scale chest X-ray database and "
    "benchmarks. CVPR 2017:2097-2106.",
    "Ronneberger O, Fischer P, Brox T. U-Net: convolutional networks for biomedical image segmentation. MICCAI "
    "2015:234-241.",
    "He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. CVPR 2016:770-778.",
    "Cohen JP, Viviano JD, Bertin P, et al. TorchXRayVision: a library of chest X-ray datasets and models. Proc Mach "
    "Learn Res. 2022;172:231-249 (MIDL 2022).",
    "Gaggion N, Mansilla L, Mosquera C, Milone DH, Ferrante E. Improving anatomical plausibility in medical image "
    "segmentation via hybrid graph neural networks: applications to chest x-ray analysis. arXiv:2203.10977; 2022.",
    "Gaggion N, Mosquera C, Mansilla L, et al. CheXmask: a large-scale dataset of anatomical segmentation masks for "
    "multi-center chest x-ray images. Sci Data. 2024;11:511.",
    "Ma J, He Y, Li F, Han L, You C, Wang B. Segment anything in medical images. Nat Commun. 2024;15:654.",
    "Tahir AM, Chowdhury MEH, Khandakar A, et al. COVID-19 infection localization and severity grading from chest "
    "X-ray images. Comput Biol Med. 2021;139:105002.",
]
for i, r in enumerate(REFS, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.3)
    p.paragraph_format.space_after = Pt(2)
    runs(p, f"[{i}] {r}", 9.5)

# ============================================================================================= supplement
H(1, "Supplementary material")
H(2, "S1. All twelve zones")
T(["Zone (patient side)", "pedlung", "PSPNet, lungs", "PSPNet, lungs + heart"],
  [(z.replace("_", " "), d3(zone("pedlung", z)["diff"]), d3(zone("psp", z)["diff"]), d3(zone("psph", z)["diff"]))
   for z in ZONES],
  [1.6, 1.6, 1.6, 1.6], "Zone recall, pneumonia minus normal (Kermany test, bootstrap 95% CIs).", size=8,
  label="Table S1")
H(2, "S2. Every plausibility check by group")
rowsS2 = []
for k in AGEG:
    for who, lab in (("ours", "pedlung"), ("psp", "PSPNet")):
        rowsS2.append((k.replace("NIH adult", "NIH adults") if who == "ours" else "", lab,
                       *[pc(AP[k][f"{who}_C{c}"][0]) for c in (1, 2, 3, 4, 5, 6)]))
T(["Group", "Model", "C1", "C2", "C3", "C4", "C5", "C6"], rowsS2, [1.2, 0.8, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7],
  "Pass rates (%) for each check: C1 both lungs present; C2 lungs in one piece; C3 correct sides; C4 area 10-55%; "
  "C5 stable under shift; C6 stable under gamma.", size=7.5, label="Table S2")
H(2, "S3. Release package")
P("`pedlung` Python package (load, predict, quality control, lung and chest boxes), command-line tool, weights with "
  "SHA-256 checksum, model card, MIT and CC BY 4.0 licences, the offline outliner and its protocol, and "
  "`eval/evaluate_v7.py`, which reproduces Table 2 from the public Kermany and V7 data. Smoke tests pass. The package "
  "contains no VinDr-PCXR or NIH images or per-image values.")
H(2, "S4. Outlining protocol")
P("The protocol for the outlining tool (chest box required; lungs, heart, mediastinum and rib points optional, each "
  "with a confidence label) is `release/pedlung-v0.1/OUTLINING_PROTOCOL.md`.")
H(2, "S5. Reproducibility and pre-specification")
B(["Segmenter: `python scripts/cxr_lungseg.py` (`runs/lungseg/`; decision D-121).",
   "Baselines: HybridGNet and MedSAM on the Kermany test (`runs/baselines/kermany_test.json`; D-123).",
   "Zone error map: `python scripts/seg_error_map.py` (`reports/seg_error_map_20261226-135818.md`; D-124).",
   f"Downstream crops: `python scripts/cxr3_lungcrop_ours.py seg|leak|train|gradcam|report` "
   f"(`{LO_PATH.relative_to(ROOT).as_posix()}`; D-124).",
   "Package parity and cost: `python scripts/pedlung_release_check.py split|parity|cost` (`runs/pedlung_release/`).",
   f"PSPNet audit: `python scripts/cxr_seg_audit.py` (`{SA_PATH.relative_to(ROOT).as_posix()}`; D-113).",
   f"Descriptive statistics (Sections 2-3): `python scripts/seg_descriptive_stats.py` "
   f"(`{DS_PATH.relative_to(ROOT).as_posix()}`; D-135).",
   "This document: `python scripts/build_pedlung_paper_docx.py` (D-125, D-127, D-135). Text source: "
   "`reports/pedlung_paper_draft_20261226.md`.",
   "Rules for each analysis were written in the script's docstring before the run; decisions D-121 to D-127 in the "
   "project decision log."])

doc.save(OUT)
print(OUT)

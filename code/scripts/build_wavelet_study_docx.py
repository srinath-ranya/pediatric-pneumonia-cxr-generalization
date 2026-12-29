"""Build the consolidated Word report for steps 1-3 (reports/wavelet_study_20261124.docx).

    python scripts/build_wavelet_study_docx.py

Every number is taken from committed analysis files (CV reports, metric CSVs, cost CSVs) or computed from run folders by
the helper scripts; figures come from scripts/wavelet_study_figures.py. Refuses to overwrite an existing report.
"""

from __future__ import annotations

import glob
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401  (kept for easy landscape changes)
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import os
OUT = Path(os.environ.get("WAVESTUDY_OUT", "reports/wavelet_study_20261124.docx"))
FIG = Path("reports/figures")
INK, ACCENT, MUTED = RGBColor(0x1F, 0x1F, 0x1E), RGBColor(0x1C, 0x5C, 0xAB), RGBColor(0x6B, 0x6A, 0x64)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Inches(1))
sec.top_margin = sec.bottom_margin = Inches(0.9)

st = doc.styles
st["Normal"].font.name = "Calibri"
st["Normal"].font.size = Pt(11)
st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.1
for name, size in (("Title", 24), ("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
    s = st[name]
    s.font.name = "Calibri"
    s.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    s.font.size = Pt(size)
    s.font.bold = True
    s.font.color.rgb = INK if name != "Heading 1" else ACCENT
    s.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
    s.paragraph_format.space_after = Pt(4)
    s.paragraph_format.keep_with_next = True
    rpr = s.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts"); rpr.append(fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), "Calibri")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fonts.get(qn(a)) is not None:
            del fonts.attrib[qn(a)]

_fig = [0]
_tab = [0]


def _script(p, text, size=None, italic=False, bold=False, font=None):
    """Plain text with _{sub} and ^{sup} groups."""
    for tok in re.split(r"(_\{[^}]*\}|\^\{[^}]*\})", text):
        if not tok:
            continue
        if tok[:2] in ("_{", "^{"):
            r = p.add_run(tok[2:-1])
            r.font.subscript = tok[0] == "_"
            r.font.superscript = tok[0] == "^"
        else:
            r = p.add_run(tok)
        r.italic = italic or None
        r.bold = bold or None
        if size:
            r.font.size = Pt(size)
        if font:
            r.font.name = font


def runs(p, text, size=None, bold=False):
    """Add text with **bold**, *italic*, `code`, ~~struck~~ (superseded text), _{sub} and ^{sup} markup."""
    for tok in re.split(r"(~~[^~]+~~|\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not tok:
            continue
        if tok.startswith("~~"):
            n0 = len(p.runs)
            runs(p, tok[2:-2], size, bold)
            for r in p.runs[n0:]:
                r.font.strike = True
        elif tok.startswith("**"):
            _script(p, tok[2:-2], size, bold=True)
        elif tok.startswith("`"):
            r = p.add_run(tok[1:-1]); r.font.name = "Consolas"; r.font.size = Pt((size or 11) - 1.5)
        elif tok.startswith("*") and len(tok) > 2:
            _script(p, tok[1:-1], size, italic=True, bold=bold)
        else:
            _script(p, tok, size, bold=bold)
    return p


def H(level, text):
    doc.add_heading(text, level)


def P(text, after=6):
    p = runs(doc.add_paragraph(), text)
    p.paragraph_format.space_after = Pt(after)
    return p


def B(items, style="List Bullet"):
    for t in items:
        p = runs(doc.add_paragraph(style=style), t)
        p.paragraph_format.space_after = Pt(2)


def N(items):
    for i, t in enumerate(items, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(2)
        runs(p, f"{i}.\u2002" + t)


def EQ(text, label=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _script(p, text, 11.5, font="Cambria Math")
    if label:
        r2 = p.add_run(f"     ({label})"); r2.font.size = Pt(10)
    p.paragraph_format.space_after = Pt(6)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)


def T(header, rows, widths, caption, size=8.5, bold_rows=()):
    _tab[0] += 1
    cp = doc.add_paragraph()
    r = cp.add_run(f"Table {_tab[0]}. "); r.bold = True; r.font.size = Pt(9.5)
    r = cp.add_run(caption); r.font.size = Pt(9.5)
    cp.paragraph_format.keep_with_next = True
    cp.paragraph_format.space_after = Pt(3)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        runs(c.paragraphs[0], h, size, bold=True)
        shade(c, "DCE8F7")
    for j, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            runs(cells[i].paragraphs[0], str(v), size, bold=j in bold_rows)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "57"); e.set(qn("w:type"), "dxa"); mar.append(e)
    t._tbl.tblPr.append(mar)
    assert sum(widths) <= 6.55, (caption[:40], sum(widths))
    for i, w in enumerate(widths):
        t.columns[i].width = Inches(w)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
    # repeat header row
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def F(path, caption, width=6.4):
    _fig[0] += 1
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp = doc.add_paragraph()
    r = cp.add_run(f"Figure {_fig[0]}. "); r.bold = True; r.font.size = Pt(9.5)
    r = cp.add_run(caption); r.font.size = Pt(9.5)
    cp.paragraph_format.space_after = Pt(8)


# ----------------------------------------------------------------------------------------------- data from files
cost = pd.concat([pd.read_csv("reports/model_cost_20261124-165639.csv"), pd.read_csv("reports/model_cost_20261124-003120.csv")])
cost = cost.drop_duplicates("model", keep="first").set_index("model")
s2 = pd.read_csv("reports/cv_full_20261124-015521_metrics.csv")
sD = pd.read_csv(sorted(glob.glob("reports/wavelet_stageD_*_metrics.csv"))[-1])
imb_files = sorted(glob.glob("reports/class_imbalance_*.csv"))
imb = pd.read_csv(imb_files[-1]) if imb_files else None


def agg(df, model, recipe=None, epochs=None):
    s = df[df.model == model]
    if recipe is not None:
        s = s[s.recipe == recipe]
    if epochs is not None:
        s = s[s.epochs == epochs]
    m = s.mean(numeric_only=True)
    m["acc_sd"] = s.acc.std()
    m["n"] = len(s)
    return m


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


# ----------------------------------------------------------------------------------------------- title + summary
doc.add_heading("WaveScreen: lung cancer CT classification with wavelet-input networks", 0)
P("Consolidated results of steps 1 to 3 (data audit, LCRP reproduction and baselines, wavelet-input models). "
  "24 November 2026. Branch `wavelet-model-tests`. Research only; not for clinical use.", after=10)

H(1, "Summary")
P("**Question.** Can a model that receives a wavelet transform of the CT slice match the accuracy of the LCRP paper's "
  "networks and of standard ImageNet models while using at least ten times less compute? (project goal, D-001)")
P("**Short answer.** In cross-validation it appeared to; on new scans it does not. Small CNNs on lossless wavelet inputs "
  "match ResNet-50 in cross-validation at 85x less compute, but cross-validation turned out to reward recognising "
  "slices of scans already seen. On the untouched test split, whose cancer images come from different scans, they "
  "reach 78-84% against 96.6% for ResNet-50 and 87.3% for MobileNetV3-Small. On independent data (IQ-OTH/NCCD) no "
  "model trained on this Kaggle dataset separates normal from cancer.")
B([
    "**Data.** The Kaggle Chest CT-Scan set (1,000 slices, 4 classes) contains exact copies, leaked normal test images, "
    "a label conflict and an acquisition shortcut for the normal class. After cleaning, 841 images remain (train+valid "
    "573, test 268). Model selection used grouped 5-fold cross-validation (CV) on the 573 images, 3 seeds; the test "
    "split was used once, at the end (section 8).",
    "**Paper models.** The LCRP paper reports 97-98.5% accuracy. Under CV with the paper's recipe its AlexNet reaches "
    "71.0%, ResNet-50 81.9% and VGG16 76.3%. With the best recipe, ResNet-50 reaches 82.8 ± 0.6% in CV and 96.6% "
    "(95% CI 92.5-98.7) on the test split; MobileNetV3-Small 81.3% and 87.3% at 0.059 GMACs.",
    "**Wavelet models in CV.** About 100 configurations were screened. The best are small CNNs trained from scratch on a "
    "lossless wavelet packet (GHM multiwavelet or sym4, 16 bands at 56 x 56): 85.0% CV accuracy, macro AUC "
    "0.962-0.963, at 0.048-0.049 GMACs and 4.8-5.0 ms per image on a laptop CPU (ResNet-50: 4.11 GMACs, 63.5 ms). "
    "Against the same network fed a plain resized image, the wavelet input wins on every seed in CV (+3.2 to +8.2 "
    "points); a resize discards 15/16 or 63/64 of the image's dimensions, a wavelet packet none.",
    "**On the test split the comparison with ResNet-50 reverses.** Wavelet finalists: 77.6-84.3%, 12.3-19.0 points "
    "below ResNet-50 (paired group-bootstrap CIs exclude 0) and 3.0-9.7 below MobileNetV3-Small (significant only for "
    "the cheapest). Cause, measured: in CV, 88% of held-out cancer images have a same-class training image correlating "
    "at r >= 0.7 (median 0.755); on the test split 5% do (median 0.597). The CV folds leak neighbouring slices of the "
    "same scan, which small scratch CNNs exploit more than ImageNet-pretrained networks (D-030). On the test split the "
    "wavelet inputs are also not shown to beat a plain resize (differences −1.5 to +3.7 points, all CIs include 0), "
    "though single wavelet models vary less between seeds.",
    "**External data (IQ-OTH/NCCD).** Every model is at or near chance for normal vs malignant (slice AUC 0.43-0.72, "
    "case AUC 0.50-0.79) and calls most malignant slices normal: on Kaggle, 'normal' was learned as the image source, "
    "not as anatomy. ~~Lung-PET-CT-Dx (cancer subtypes on new scanners) is being downloaded; its evaluation protocol is "
    "fixed.~~ Update 2026-11-25: on Lung-PET-CT-Dx (314 patients, new scanners) every model is near chance for the "
    "cancer subtype (lung-window slice macro AUC 0.53-0.62) and 44-91% of cancer slices are called normal; no wavelet "
    "model beats ResNet-50 or its resize control (section 9.2).",
    "**Class imbalance (3.7 : 1).** Post-hoc logit adjustment, the provably correct correction for balanced error, adds "
    "1.1-1.5 points of balanced accuracy in CV; on the test split, whose normal share (2.6%) is far below training "
    "(10%), it lowers accuracy. Class-weighted training is in section 7.",
    "**Benchmark (MNIST, CIFAR-10; section 13).** On clean labels, lossless wavelets add no accuracy (one level ties "
    "pixels on MNIST; −0.7 to −2.1 points on CIFAR-10) but beat a resize of the same size (up to +10 points on "
    "CIFAR-10) at a quarter of the CNN's compute. Scattering helps only linear models and the smallest training set. "
    "The noise robustness of wavelet CNNs on MNIST does not carry over to CIFAR-10.",
    "**Conclusion.** The compute target (ResNet-50 accuracy at >= 10x less compute) is not met on new scans by any model "
    "tested; MobileNetV3-Small comes closest (87.3% at 70x less). The wavelet advantage over resizing seen in CV is not "
    "confirmed on new scans, and wavelet inputs do not give small scratch CNNs the cross-scan generalisation of "
    "pretrained features. The dataset itself (few scans per class, no patient IDs, a source-confounded normal class) "
    "limits what any model trained on it can show.",
])

# ----------------------------------------------------------------------------------------------- 1 dataset
H(1, "1. Dataset")
P("The Kaggle Chest CT-Scan dataset, which the LCRP paper (Tawfeek et al., Neural Computing and Applications, 2025) "
  "uses, has 1,000 axial CT slices as PNG/JPEG files in four classes, shipped as train / valid / test folders "
  "(613 / 72 / 315). It has no patient identifiers, no DICOM metadata and no information on slice selection or "
  "windowing.")
T(["Class", "Train", "Valid", "Test", "Total"],
  [["Adenocarcinoma", 195, 23, 120, 338], ["Large-cell carcinoma", 115, 21, 51, 187], ["Normal", 148, 13, 54, 215],
   ["Squamous-cell carcinoma", 155, 15, 90, 260], ["All", 613, 72, 315, 1000]],
  [2.2, 0.9, 0.9, 0.9, 0.9], "Files in the shipped dataset.", bold_rows=(4,))

# ----------------------------------------------------------------------------------------------- 2 cleaning
H(1, "2. Audit and cleaning")
H(2, "2.1 What the audit found")
P("Every file was hashed (MD5) for exact copies, and every pair was compared on a 64 x 64 grayscale thumbnail by "
  "Pearson correlation; pairs with r >= 0.92 were joined with exact copies by union-find into groups that stand in "
  "for patients (D-003). Findings (`reports/kaggle_audit.md`):")
B([
    "153 extra exact copies in 59 sets; 1,000 files form 735 groups.",
    "The normal class has 215 files but only 36 distinct groups; 47 of the 54 normal test images (all of the leaked "
    "test images) have a copy or near-copy in train/valid. Cancer classes leak only between train and valid (4 groups).",
    "One MD5 set carries two labels (`l4.png` large-cell and `sq2.png` squamous-cell).",
    "Acquisition shortcut: normal images have a median size of 600 x 479 pixels and 185 KB, many RGB; cancer images "
    "are about 410 x 280, 88 KB, almost all RGBA. A model can separate normal from cancer without looking at anatomy.",
])
H(2, "2.2 Cleaning rule and why it was chosen")
P("The evaluation set is Kaggle's own split with leakage removed (`datasets/Kaggle-orig-clean/`, D-014):")
N(["drop the label-conflict pair;",
   "give each audit group to the earliest split it appears in (train, then valid, then test) and drop its files "
   "from later splits;",
   "keep one file per MD5 within a split."])
T(["Class", "Train", "Valid", "Test", "Total"],
  [["Adenocarcinoma", 194, 20, 120, 334], ["Large-cell carcinoma", 114, 21, 51, 186], ["Normal", 55, 3, 7, 65],
   ["Squamous-cell carcinoma", 152, 14, 90, 256], ["All", 515, 58, 268, 841]],
  [2.2, 0.9, 0.9, 0.9, 0.9], "Cleaned dataset used for every audited result (159 files removed: 96 same-split "
  "copies, 61 files whose group is already in train, 2 label conflict). No group crosses splits.", bold_rows=(4,))
P("**Why Kaggle's split and not a new grouped split.** Groups at r >= 0.92 capture copies but not neighbouring "
  "slices of the same scan, which correlate less. A re-split that keeps only r >= 0.92 groups together therefore "
  "puts neighbouring slices of one scan on both sides: 77% of its cancer test images had a training image with "
  "r >= 0.80, against 0.8% in Kaggle's own split, whose cancer test images come from different scans. Lowering the "
  "threshold does not fix this: images with different labels, hence from different patients, already correlate up "
  "to r = 0.89, so any threshold low enough to join same-scan neighbours also joins different patients. Kaggle's split is the only partition available that "
  "separates scans for the cancer classes; the cleaning rule removes the normal-class leakage it has.")
P("**What remains.** The normal class still comes from a different source. Normal-vs-cancer performance (normal-class "
  "AUC 0.97-0.99 for every model) is therefore not evidence of clinical skill, and every result is also reported on "
  "the three cancer classes (D-005). The test split has only 7 normal images, so normal-class metrics come from CV "
  "only (D-017).")

# ----------------------------------------------------------------------------------------------- 3 protocol
H(1, "3. Evaluation protocol")
H(2, "3.1 Grouped 5-fold cross-validation")
P("The validation split has 58 images (3 normal), too few to compare models. All selection and all headline numbers "
  "therefore use 5-fold CV on the 573 train+valid images (D-015). Folds keep together every chain of same-class "
  "images correlating at r >= 0.80 (single linkage within each class) and are stratified by class (11-14 normal "
  "images per fold). This makes the held-out fold approximately independent of the training folds, which an "
  "image-level split would violate for neighbouring slices.")
P("Each configuration is scored on the held-out folds **at the final epoch**, with no epoch selection: choosing the "
  "best epoch on the same fold that reports it biases the estimate upwards. Each configuration is run with 3 seeds "
  "(0, 100, 200; the folds are fixed, the seed changes initialisation, augmentation and batch order), so a reported "
  "accuracy is the mean over seeds of the 5-fold mean, ± the SD over seeds.")
H(2, "3.2 Metrics (D-018)")
B([
    "Accuracy, macro F1, cancer-only accuracy; balanced accuracy (mean per-class recall).",
    "One-vs-rest AUC per class and macro-averaged, with a 95% bootstrap CI (2,000 resamples of the pooled "
    "out-of-fold images per seed, bounds averaged over seeds); sensitivity, specificity, and sensitivity at 90% "
    "specificity.",
    "Calibration: log loss, Brier score, expected calibration error with 10 equal-width bins, "
    "ECE = ∑_{b} (n_{b} / n) |acc_{b} − conf_{b}|, where bin b holds n_{b} of the n predictions.",
    "Compute: multiply-accumulates (MACs) per 224 x 224 image (fvcore for networks; analytic count for wavelet filter "
    "banks), parameters, median CPU latency at batch size 1 (laptop CPU, PyTorch default threads; all models in "
    "Table 9 measured in one session).",
])
H(2, "3.3 Convergence rule (D-023)")
P("A configuration is trained long enough when the least-squares slope of the mean held-out accuracy over the last 10 "
  "epochs is at most +0.2 points per epoch (otherwise at least 2 more points are likely available). Every reported "
  "configuration passes this check; where it failed, training was lengthened and the longer run is the one reported.")

# ----------------------------------------------------------------------------------------------- 4 paper models
H(1, "4. The LCRP paper's models")
P("The paper evaluates an AlexNet (its Fig. 4, 58.3 M parameters, trained from scratch) and ImageNet-pretrained "
  "ResNet-50 and VGG16. They were rebuilt in PyTorch with the paper's stated settings: 3 x 3 mean filter, resize "
  "256, random crop 224 (227 for AlexNet) and horizontal flip, \"dual optimisers\" read as Adam (lr 1e-4) for the "
  "first half of training then SGD (lr 1e-3, momentum 0.9), batch 32 (recipe D-013).")
rows = []
for mdl, lab, paper, orig, clean in (("alexnet", "AlexNet (scratch)", "98.50", "48.9", "63.4"),
                                     ("resnet50", "ResNet-50 (ImageNet)", "98.15", "92.4", "91.8"),
                                     ("vgg16", "VGG16 (ImageNet)", "97.0", "94.9", "90.7")):
    ep = 100 if mdl == "alexnet" else 30
    a = agg(s2, mdl, "D-013", ep); b = agg(s2, mdl, "s6", ep)
    rows.append([lab, paper, orig, clean, f"{pct(a.acc)} ± {pct(a.acc_sd)}", f"{a.macro_auc:.3f}",
                 f"{pct(b.acc)} ± {pct(b.acc_sd)}", f"{b.macro_auc:.3f}", f"{cost.loc[mdl, 'GMACs']:.2f}"])
T(["Model", "Paper acc.", "Shipped split, test (leaky)", "Cleaned split, test (1 seed)", "CV acc., paper recipe",
   "CV AUC", "CV acc., best recipe (s6)", "CV AUC", "GMACs"], rows,
  [1.25, 0.6, 0.75, 0.75, 0.85, 0.5, 0.85, 0.5, 0.45],
  "LCRP reproduction. CV = grouped 5-fold, 3 seeds; AlexNet at 100 epochs (not converged at 30).")
P("**Interpretation.** No model approaches the paper's numbers under any leakage-free evaluation. On the shipped "
  "split the normal class is near-perfect because of the leaked copies; removing them leaves the cancer-class "
  "accuracy of ResNet-50 and VGG16 unchanged (same 261 cancer test images), so the leakage inflated only the normal "
  "class. AlexNet's 58 M parameters trained from scratch on about 500 images overfit (98-100% training accuracy, "
  "71% held-out). The single-split test numbers are about 10 points above CV because they rest on one partition of "
  "268 correlated slices; CV averages 15 partitions of 573 images and is the estimate used for every decision "
  "(D-017).")

# ----------------------------------------------------------------------------------------------- 5 HPO
H(1, "5. Hyperparameter optimisation of the paper models and standard baselines")
H(2, "5.1 ResNet-50 search")
T(["Setting (ResNet-50, 30 epochs, seed 0)", "CV acc.", "Macro AUC (95% CI)"],
  [["Paper recipe D-013 (Adam 1e-4 then SGD 1e-3, constant)", "80.9 ± 2.8", "0.958 (0.947-0.968)"],
   ["+ cosine decay", "79.9 ± 3.4", "0.955 (0.944-0.965)"],
   ["+ cosine + weight decay 5e-4", "79.3 ± 4.9", "0.951 (0.939-0.962)"],
   ["+ cosine + weight decay + class weights", "80.1 ± 2.9", "0.959 (0.948-0.969)"],
   ["+ cosine + weight decay + label smoothing 0.1", "82.9 ± 4.2", "0.957 (0.946-0.968)"],
   ["SGD only, lr 0.01, cosine, weight decay", "82.6 ± 2.4", "0.956 (0.943-0.968)"],
   ["s6: Adam only, lr 1e-4, cosine, weight decay 5e-4", "82.1 ± 4.9", "0.962 (0.951-0.972)"]],
  [3.6, 1.0, 1.6], "First stage of the ResNet-50 search (± = SD over folds). All AUC intervals overlap.")
P("With three seeds the best setting (label smoothing) was +0.8 points above the paper recipe (82.7 ± 0.8 vs "
  "81.9 ± 1.1), inside the seed-to-seed spread, with no AUC gain; SGD at lr 0.01 failed to train on one fold. "
  "Conclusion: ResNet-50's limit on these data is generalisation to unseen scans, not optimisation.")
H(2, "5.2 Shared recipe and training length")
P("Two recipes were then run on all eleven models, 3 seeds each: the paper's D-013 and s6 (Adam 1e-4 throughout, "
  "cosine decay, weight decay 5e-4). Paired by seed and fold, s6 was better for 8 of 11 models (ViT-Tiny +8.9 points: "
  "D-013's constant-rate SGD phase made it collapse in 6 of 15 fold-runs, s6 in none; EfficientNet-B0 +2.8 on every "
  "seed) and clearly worse for none that had converged. s6 therefore became the shared recipe for every model except "
  "the faithful reproduction (D-022). The convergence rule flagged MobileNetV3-L/S and SqueezeNet as still rising at "
  "30 epochs (+0.6-0.7 points per epoch); at 100 epochs they gained 10.6-17.1 points and plateaued (D-023).")
rows = []
for mdl, lab, r, e in (("resnet50", "ResNet-50", "s6", 30), ("mobilenet_v3_small", "MobileNetV3-Small", "s6", 100),
                       ("deit_small", "DeiT-Small", "D-013", 30), ("vit_tiny", "ViT-Tiny", "s6", 30),
                       ("resnet18", "ResNet-18", "s6", 30), ("efficientnet_b0", "EfficientNet-B0", "s6", 30),
                       ("mobilenet_v3_large", "MobileNetV3-Large", "s6", 100), ("densenet121", "DenseNet-121", "s6", 30),
                       ("vgg16", "VGG16", "s6", 30), ("squeezenet1_1", "SqueezeNet 1.1", "s6", 100),
                       ("alexnet", "AlexNet (scratch)", "s6", 100)):
    a = agg(s2, mdl, r, e)
    rows.append([lab, f"{r}, {e} ep", f"{cost.loc[mdl, 'GMACs']:.3g}", f"{cost.loc[mdl, 'params_M']:.1f}",
                 f"{pct(a.acc)} ± {pct(a.acc_sd)}", pct(a.macro_f1), f"{a.macro_auc:.3f}", pct(a.macro_sens),
                 pct(a.sens_large_cell), f"{a.ece:.3f}"])
T(["Model (ImageNet-pretrained)", "Recipe", "GMACs", "Params (M)", "CV acc.", "Macro F1", "Macro AUC", "Bal. acc.",
   "Large-cell recall", "ECE"], rows, [1.35, 0.75, 0.5, 0.55, 0.75, 0.5, 0.55, 0.5, 0.6, 0.45],
  "Step 2 reference models, best configuration per model (3 seeds).")
P("The seven best models (79.6-82.8%, AUC 0.940-0.958) cannot be separated statistically on 573 images. "
  "MobileNetV3-Small sits 1.5 points below ResNet-50 at 70x less compute; it, not ResNet-50, is the bar a "
  "compute-efficient wavelet model has to clear. Every fine-tuned model reaches 99-100% training accuracy and its "
  "held-out loss rises after an early minimum, so probabilities are over-confident (ECE about 0.10); AUC and "
  "calibration are therefore reported next to accuracy.")

# ----------------------------------------------------------------------------------------------- 6 wavelets
H(1, "6. Wavelet-input models")
H(2, "6.1 Design: a fixed transform inside the model")
P("Every wavelet model is `wav:<front-end>:<backbone>`: a fixed, non-trainable transform of the grayscale "
  "slice, a per-band standardisation (batch normalisation without affine parameters), then a trainable backbone "
  "(D-024). Because the transform runs inside the model on the same 224 x 224 input as every step-2 model, the data, "
  "augmentation, folds, metrics and cost accounting are identical, and the transform's cost is counted. PCA, used by "
  "Abdullah & Hashem (2026) after their GHM transform, was excluded by the brief.")
H(3, "Scalar discrete wavelet transform")
P("For a length-N signal and a wavelet with low-pass filter h and high-pass filter g (length L), one periodised level "
  "is a matrix M = [H; G], where H and G are N/2 x N circulant matrices that filter and keep every second sample. "
  "In two dimensions a level is")
EQ("Y = M X M^{T},   Y = [ LL  LH ;  HL  HH ],   each band (N/2) × (N/2)", "1")
P("For orthogonal wavelets (Haar, Daubechies dbN, Symlets symN, Coiflets coifN) MMᵀ = I, so ‖Y‖_F = ‖X‖_F (Parseval) "
  "and X = Mᵀ Y M: nothing is lost. Repeating the split on the LL band only gives the Mallat decomposition; "
  "splitting every band again gives the wavelet packet. A J-level packet of an N x N image has 4^J bands of "
  "(N/2^J) x (N/2^J), i.e. exactly N² coefficients, and is invertible:")
EQ("224^{2} = 16 · 56^{2} = 64 · 28^{2} = 50,176 coefficients", "2")
P("The implementation builds M column by column from PyWavelets (`dwt` of unit vectors, periodisation), matches "
  "PyWavelets to 1e-7 and preserves energy to 1.000000 for every orthogonal family (self-test, "
  "`reports/wavelet_selftest_20261124b.md`). bior2.2 is invertible but not orthogonal (energy ratio 1.10).")
H(3, "The LL band of Haar is a downsampled image")
P("Haar's low-pass filter is h = (1, 1)/√2. Applying it separably J times and keeping every 2^{J}-th sample gives")
EQ("LL_{J}[i, j] = 2^{−J} ∑_{(u,v) ∈ B(i,j)} X[u, v] = 2^{J} · mean_{B(i,j)} X", "3")
P("where B(i, j) is the 2^{J} × 2^{J} pixel block at position (i, j), so an LL-only input is average pooling (verified numerically to 2e-6 for J = 1, 2, 3). Other LL bands are "
  "smoother low-pass versions of the same thing. This is why a downsampling control is required: a claim that an "
  "LL band helps is a claim about a resize.")
H(3, "Why a lossless packet can beat a resize")
P("A resize from 224 x 224 to 56 x 56 is a linear map R of rank at most 56² = 3,136; its null space has dimension at "
  "least 47,040, and any image component in it is invisible to every later layer. A packet W (eq. 2) is invertible "
  "with W⁻¹ = Wᵀ. For any function f of the resized image there is a function of the packet with the same output, "
  "g(z) = f(R Wᵀ z), because R x = R Wᵀ (W x); the converse does not hold. A network on the packet can therefore "
  "represent everything a network on the resize can (up to the receptive field needed to implement the local linear "
  "map R Wᵀ in its first layers), plus the detail the resize removes. Whether a small network trained on 573 images "
  "uses that detail is an empirical question, answered in section 6.6.")
H(3, "GHM multiwavelet")
P("A multiwavelet has a vector of scaling functions Φ = (φ_{1}, φ_{2}) with a matrix two-scale relation "
  "Φ(t) = ∑_{k} H_{k} Φ(2t − k), H_{k} ∈ ℝ^{2×2}. The Geronimo-Hardin-Massopust (GHM) system has four 2 x 2 taps, is "
  "orthogonal, its scaling functions are symmetric with short support ([0, 1] and [0, 2]) and it has approximation "
  "order 2. No scalar wavelet can combine these: the only real, compactly supported, orthogonal and symmetric scalar "
  "wavelet is Haar (Daubechies, 1992), which has approximation order 1. Symmetry gives linear phase, so edges are not "
  "displaced between bands, and short support limits periodic wrap-around on small images. The implementation pairs "
  "consecutive samples into 2-vectors (critically sampled), so one level maps N samples to four N/4 sub-signals "
  "(L1, L2, H1, H2) and a 2-D level gives 16 bands of 56 x 56 (`ghm_full`). Two levels in packet form (`ghm2_full`) "
  "give 64 bands of 28 x 28. Both matrices are orthogonal to 2e-16 and reconstruct the image to 3e-7; the two-level "
  "low path equals a direct recursion on the level-1 low block (6.8e-7).")
H(3, "Other front-ends tested")
B(["DTCWT (dual-tree complex wavelet, near_sym_b / qshift_b, two levels): lowpass + magnitudes of 12 oriented "
   "sub-bands, 13 x 56 x 56; nearly shift-invariant but not invertible (phase discarded).",
   "Resize controls `resize-56` and `resize-28`: antialiased bilinear downsampling of the same grayscale slice, "
   "1 channel, fed to the same backbone."])
H(3, "Cost")
P("The front-end is counted as a filter bank: a scalar level on an n x n array costs 2 n² L MACs for the packet "
  "(both directions, every band), the Mallat path ∑_{l} 2 (N/2^{l−1})^{2} L; one GHM level costs 16 N^{2}. A "
  "convolution layer costs H · W · C_{in} · C_{out} · k^{2}. At 224 x 224 the GHM front-end costs 0.80 MMACs (one level; 1.7% of GHM-56 + CNN-S's "
  "48 MMACs) or 1.61 MMACs (two levels; 9% of GHM2-28 + CNN-S's 18 MMACs); the front-end is cheap, and the saving comes from the backbone running on 56 x 56 or 28 x 28 grids instead of 224 x 224.")

H(2, "6.2 Backbones")
T(["Name", "Description", "Parameters", "Initialisation"],
  [["CNN", "4 stages of two 3x3 conv-BN-ReLU layers, widths 32/64/128/256, max-pooling between stages, global "
           "average pooling, dropout 0.2, linear", "1.2 M", "scratch"],
   ["CNN-S", "same with widths 16/32/64/128", "0.3 M", "scratch"],
   ["Logistic regression / MLP", "flattened coefficients -> linear (or 512 hidden units)", "0.01-13 M", "scratch"],
   ["MobileNetV3-Small", "first conv replaced by a stride-1 conv over the bands", "1.5 M", "ImageNet"],
   ["ViT-Tiny", "patch embedding resampled to 4 x 4 or 8 x 8 patches over the bands", "5.4-6.1 M", "ImageNet"],
   ["ResNet-18 (entry at layer 2)", "stem and layer 1 replaced by a 3x3 conv-BN adapter to 64 channels (the "
                                    "wavelet does the stem's downsampling)", "11 M", "ImageNet"]],
  [1.4, 3.3, 0.8, 0.9], "Backbones combined with the wavelet front-ends.", size=8.5)

H(2, "6.3 Search design and selection rules")
P("The search was staged so that each stage answers one question with everything else fixed, and the rules were "
  "written down before the runs (`docs/wavelet_plan.md`):")
N(["**Stage 0, recipe pilot:** learning rate per backbone type.",
   "**Stage A, front-end screen:** 23 front-ends on one backbone (CNN), seed 0; top three plus the control "
   "confirmed with 3 seeds.",
   "**Stage B, architecture screen:** kept front-ends and controls at 56 x 56 and 28 x 28 x all backbones, seed 0.",
   "**Stage C, hyperparameter search:** one change at a time on the best accuracy-per-compute configurations, seed 0. "
   "A change is adopted only if it gains >= 2 accuracy points without lowering AUC.",
   "**Stage D, finalists:** 3 seeds, paired with the resize control on the same backbone, full metrics and CPU "
   "latency."])
P("**Why a 2-point threshold.** In stage A the SD over seeds of a configuration's CV accuracy was 0.4-1.4 points, so "
  "the difference between two single-seed runs has an SD of about √2 × 1.4 ≈ 2 points. A smaller single-seed "
  "difference is within noise. Selections made on the same folds that report them are optimistically biased; the "
  "number of configurations tried (about 100) is stated so that this can be judged, and the untouched test split is "
  "the unbiased check.")

H(2, "6.4 Stage 0 and stage A: which transform")
P("Stage 0 (Haar packet, seed 0) fixed the recipe: Adam with cosine decay and weight decay 5e-4; lr 1e-3 for "
  "backbones trained from scratch (the CNN reached 74.9% at 30 epochs and 82.7% at 100, so 100 epochs), lr 3e-4 for "
  "pretrained CNNs, 1e-4 for ViT.")
F(FIG / "wavelet_study_20261124_stageA.png",
  "Stage A, seed 0: six scalar wavelets in three representations, the GHM multiwavelet and DTCWT, all on the same "
  "1.2 M-parameter CNN at 56 x 56. Dashed line: the resize control.")
T(["Front-end (CNN, 56 x 56)", "CV acc. (3 seeds)", "Macro AUC", "Log loss", "ECE",
   "Paired diff. vs control (15 fold-runs)", "Per-seed diff."],
  [["GHM, all 16 bands", "84.2 ± 1.4", "0.961", "0.523", "0.071", "+1.5 (SD 7.0), 9/15 wins", "+4.1 / −0.5 / +1.0"],
   ["sym4 packet, 16 bands", "83.8 ± 0.7", "0.957", "0.539", "0.072", "+1.2 (SD 7.0), 7/15", "+1.6 / −0.4 / +2.3"],
   ["Haar LL + level-2 details", "83.0 ± 0.4", "0.957", "0.559", "0.084", "+0.4 (SD 3.8), 8/15", "+1.6 / −0.7 / +0.2"],
   ["resize-56 control", "82.7 ± 1.1", "0.963", "0.556", "0.088", "", ""]],
  [1.6, 0.85, 0.6, 0.55, 0.45, 1.45, 1.0], "Stage A confirmation with 3 seeds.")
P("**Findings.** (i) With the 1.2 M CNN at 56 x 56, no wavelet beats the resize control reliably (+0.4 to +1.5 "
  "points, each with one losing seed). (ii) Detail bands do not help scalar wavelets: averaged over the six families, "
  "LL only, LL + details and the full packet give 81.7 / 81.5 / 81.8% and AUC falls from 0.960 to 0.949 as bands are "
  "added. (iii) Short filters do best (Haar, sym4, db2); the longest scalar filter (db4, 8 taps) and DTCWT "
  "magnitudes are worst (79.3%); the GHM multiwavelet is best in every representation. Because a large CNN on a "
  "56 x 56 resize already matches ResNet-50, the place where a lossless transform should matter is a smaller network "
  "or a coarser grid, where a resize loses more than the network can compensate for. Stage B therefore kept GHM and "
  "sym4 packets plus the control, and added 28 x 28 inputs (D-025).")

H(2, "6.5 Stage B and C: which architecture and recipe")
T(["Backbone", "GHM 56 (16 bands)", "sym4 56 (16)", "resize-56", "GHM2 28 (64)", "sym4 28 (64)", "resize-28"],
  [["Logistic regression", "44.2", "45.1", "44.7", "", "", ""],
   ["MLP", "55.9", "52.8", "61.3", "", "", ""],
   ["CNN-S (0.3 M, scratch)", "**84.1**", "**84.7**", "79.0", "82.0", "76.0", "79.7"],
   ["CNN (1.2 M, scratch)", "84.2*", "83.8*", "82.7*", "**84.7**", "78.8", "81.2"],
   ["MobileNetV3-Small (ImageNet)", "81.0", "78.4", "76.5", "74.5", "48.1", "71.8"],
   ["ViT-Tiny, patch 8 / 4 (ImageNet)", "82.8", "77.3", "79.5", "79.1", "69.6", "79.1"],
   ["ResNet-18 from layer 2 (ImageNet)", "81.4", "83.1", "76.6", "81.8", "68.1", "82.2"]],
  [1.9, 0.85, 0.75, 0.7, 0.8, 0.75, 0.7],
  "Stage B, CV accuracy (%), seed 0 (* = 3-seed mean from stage A). GMACs: CNN-S 0.04-0.05 at 56 x 56 and "
  "0.01-0.02 at 28 x 28; CNN 0.16-0.18 / 0.04-0.05; MobileNetV3-S 0.005-0.024; ViT 0.27-0.28; ResNet-18 0.34-1.27.")
P("**Findings.** Fully connected models fail on every input (44-61%): without the translation equivariance and "
  "locality of convolution, 573 images are far too few to learn from 3,136-50,176 inputs. Pretrained backbones never "
  "beat the scratch CNNs and cost the same or more: their first layer must be replaced or resampled for 16-64 wavelet "
  "channels, which removes much of what ImageNet pretraining provides. With the lighter backbones the lossless inputs "
  "beat the control by 2-6 points at 56 x 56. At 28 x 28 only GHM keeps its advantage; the sym4 level-3 packet is "
  "worse than resizing on every backbone even though it is lossless. Both are invertible 64-band representations of "
  "the same image, so the difference is not information but how it is arranged: an 8-tap filter iterated three times "
  "on a 28 x 28 grid has a large periodic wrap-around and a frequency-scrambled packet ordering, while GHM's 4-tap "
  "symmetric filters stay local. Small scratch CNNs therefore define the accuracy-per-compute front (D-026).")
P("Stage C changed one setting at a time on the four front-runners (20 runs). The stage-0 recipe was not improved: "
  "lr 3e-4 cost 1.4-5.5 points everywhere, lr 3e-3 never helped, weight decay 5e-3 ranged −3.7 to +0.6, label "
  "smoothing 0.1 halved ECE (0.098 -> 0.058 for GHM2 + CNN-S) but cost up to 2.7 points. The single adopted change "
  "was 200 epochs for sym4 + CNN-S, the one configuration the convergence rule had flagged as still rising at 100 "
  "epochs (86.7% and AUC 0.970 vs 84.7% and 0.959; it plateaus at 200) (D-027).")

H(2, "6.6 Stage D: final results")
fin = [("wav:ghm-ghm_full:cnns", 100, "GHM-56 + CNN-S"), ("wav:sym4-p2:cnns", 200, "sym4-56 + CNN-S, 200 ep"),
       ("wav:ghm-ghm2_full:cnn", 100, "GHM2-28 + CNN"), ("wav:ghm-ghm_full:cnn", 100, "GHM-56 + CNN"),
       ("wav:sym4-p2:cnns", 100, "sym4-56 + CNN-S, 100 ep"), ("wav:ghm-ghm2_full:cnns", 100, "GHM2-28 + CNN-S"),
       ("wav:resize-56:cnn", 100, "control: resize-56 + CNN"), ("wav:resize-28:cnn", 100, "control: resize-28 + CNN"),
       ("wav:resize-56:cnns", 100, "control: resize-56 + CNN-S"), ("wav:resize-28:cnns", 100, "control: resize-28 + CNN-S")]
rows = []
for m, e, lab in fin:
    a = agg(sD, m, "adam-lr0.001-cosine-wd0.0005", e)
    assert a.n == 3, (m, e, a.n)
    c = cost.loc[m]
    rows.append([lab, f"{c.GMACs:.3f}", f"{c.params_M:.2f}", f"{c.cpu_ms_median:.1f}", f"{pct(a.acc)} ± {pct(a.acc_sd)}",
                 pct(a.macro_f1), pct(a.cancer_acc), f"{a.macro_auc:.3f} ({a.macro_auc_lo:.3f}-{a.macro_auc_hi:.3f})",
                 pct(a.macro_sens), pct(a.macro_s90), pct(a.sens_large_cell), f"{a.ece:.3f}"])
for mdl, lab, r, e in (("resnet50", "ref: ResNet-50 (s6)", "s6", 30), ("mobilenet_v3_small", "ref: MobileNetV3-S (s6)", "s6", 100)):
    a = agg(s2, mdl, r, e); c = cost.loc[mdl]
    rows.append([lab, f"{c.GMACs:.3f}", f"{c.params_M:.2f}", f"{c.cpu_ms_median:.1f}", f"{pct(a.acc)} ± {pct(a.acc_sd)}",
                 pct(a.macro_f1), pct(a.cancer_acc), f"{a.macro_auc:.3f} ({a.macro_auc_lo:.3f}-{a.macro_auc_hi:.3f})",
                 pct(a.macro_sens), pct(a.macro_s90), pct(a.sens_large_cell), f"{a.ece:.3f}"])
T(["Model", "GMACs", "Params M", "CPU ms", "CV acc.", "F1", "Cancer acc.", "Macro AUC (95% CI)", "Bal. acc.",
   "Sens. @90% spec.", "Large-cell recall", "ECE"], rows,
  [1.25, 0.42, 0.42, 0.38, 0.62, 0.4, 0.45, 0.85, 0.4, 0.45, 0.45, 0.41],
  "Stage D: finalists, resize controls and the two step-2 references, 3 seeds each, same folds. CPU latency measured "
  "in one session (batch 1).", size=7, bold_rows=(0, 1))
F(FIG / "wavelet_study_20261124_pareto.png",
  "Accuracy vs compute for every step-2 model (best configuration) and the step-3 finalists and controls. "
  "Cross-validation estimates; section 8 gives the held-out test split, where the ranking differs.")
F(FIG / "wavelet_study_20261124_paired.png",
  "Wavelet input vs resize control on the same backbone and recipe; bars are 3-seed means, dots single seeds, "
  "labels the mean difference.")
T(["Comparison (same seeds and folds)", "Mean diff. (points)", "Fold SD", "Per-seed diff.", "Fold wins",
   "Paired t p", "Wilcoxon p"],
  [["GHM2-28 + CNN-S vs resize-28 + CNN-S", "+3.2", "4.0", "+2.3 / +5.1 / +2.0", "11/15", "0.009", "0.016"],
   ["GHM2-28 + CNN vs resize-28 + CNN", "+3.5", "4.8", "+3.6 / +4.3 / +2.5", "12/15", "0.015", "0.022"],
   ["GHM-56 + CNN-S vs resize-56 + CNN-S", "+8.2", "12.0", "+5.1 / +13.6 / +5.8", "10/15", "0.019", "0.009"],
   ["sym4-56 + CNN-S (200 ep) vs resize-56 + CNN-S", "+8.2", "10.1", "+7.7 / +13.0 / +3.8", "12/15", "0.007", "0.004"],
   ["GHM-56 + CNN vs resize-56 + CNN", "+1.5", "7.0", "+4.1 / −0.5 / +1.0", "9/15", "0.42", "0.61"],
   ["GHM-56 + CNN-S vs ResNet-50", "+2.2", "6.1", "+2.0 / +2.8 / +1.9", "8/15", "0.18", "0.38"],
   ["sym4-56 + CNN-S (200 ep) vs ResNet-50", "+2.2", "6.0", "+4.6 / +2.2 / −0.1", "9/15", "0.17", "0.28"],
   ["GHM2-28 + CNN vs ResNet-50", "+1.4", "6.9", "+2.7 / +0.5 / +1.1", "9/15", "0.44", "0.41"],
   ["GHM-56 + CNN-S vs MobileNetV3-S", "+3.7", "4.8", "+3.3 / +4.7 / +3.0", "12/15", "0.010", "0.011"],
   ["sym4-56 + CNN-S (200 ep) vs MobileNetV3-S", "+3.7", "4.5", "+5.9 / +4.1 / +1.0", "11/15", "0.007", "0.010"],
   ["GHM2-28 + CNN vs MobileNetV3-S", "+2.8", "5.1", "+3.9 / +2.3 / +2.3", "11/15", "0.049", "0.065"],
   ["GHM2-28 + CNN-S vs MobileNetV3-S", "−0.3", "3.6", "+1.2 / +1.7 / −3.8", "5/15", "0.76", "0.72"]],
  [2.45, 0.6, 0.45, 1.15, 0.5, 0.5, 0.55], "Paired comparisons of CV accuracy.", size=8)
P("**How to read the tests.** The 15 fold-runs share the same 5 folds across the 3 seeds, so they are not fully "
  "independent and the p-values are approximate (somewhat optimistic). The per-seed column is the conservative view: "
  "every finalist beats its resize control on all three seeds, and the two best beat MobileNetV3-Small on all three.")
F(FIG / "wavelet_study_20261124_curves.png",
  "Learning curves of GHM-56 + CNN-S. Training accuracy reaches 99.5%; held-out loss reaches its minimum at "
  "epoch 73 (0.369) and rises by 0.088 by epoch 100, the smallest rise of all finalists; held-out accuracy plateaus "
  "(final-10-epoch slope +0.12 points per epoch).", width=6.4)
H(3, "Conclusions from cross-validation")
P("These conclusions rest on the CV folds, which section 8.2 shows to leak neighbouring slices of the same scan. They "
  "hold as statements about CV; the comparison with ResNet-50 does not survive the test split (section 8).")
N([
    "**In CV the compute target is met:** GHM-56 + CNN-S and sym4-56 + CNN-S (200 epochs) reach 85.0% and macro AUC "
    "0.962-0.963 at 0.048-0.049 GMACs, level with ResNet-50 (+2.2 points, not significant) and above MobileNetV3-Small "
    "(+3.7, p ≈ 0.01).",
    "**The wavelet beats resizing for the same scratch network** on every seed (+3.2 to +8.2 points), most where the "
    "network is smallest relative to what the resize discards, as the rank argument of section 6.1 predicts; the "
    "1.2 M CNN at 56 x 56 can compensate (+1.5, not significant). On the test split this advantage is not "
    "confirmed (section 8.1).",
    "**Which wavelet:** the GHM multiwavelet is the most robust family (best in stage A, the only one that survives "
    "28 x 28, most stable finalist: seed SD 0.9, ECE 0.053). Short, symmetric filters matter; LL bands alone and "
    "DTCWT magnitudes do not help.",
    "**Per class:** large-cell recall 82-90% for the GHM finalists vs 70-74% for the pretrained references in CV; on "
    "the test split all models recognise large-cell well (86-100%) and the wavelet models lose on adenocarcinoma and "
    "squamous-cell scans (section 8).",
])


# ----------------------------------------------------------------------------------------------- 7 imbalance
H(1, "7. Class imbalance")
P("Train+valid has 214 adenocarcinoma, 135 large-cell, 58 normal and 166 squamous-cell images (prior "
  "π = 0.373 / 0.236 / 0.101 / 0.290; largest-to-smallest ratio 3.7). Measures already in place: class-stratified "
  "folds, class-balanced metrics (macro F1, balanced accuracy, per-class AUC and recall), and the ResNet-50 search, "
  "where inverse-frequency class weights gave no reliable gain (Table 4). Two corrections were tested on the "
  "finalists.")
H(2, "7.1 Theory: what the correction should be")
P("Plain accuracy weights each class by its frequency; balanced error weights each class equally:")
EQ("BER(f) = (1/K) ∑_{y} P( f(x) ≠ y | y )", "4")
P("Writing P(f(x) = y | y) = ∫ 1[f(x) = y] p(x | y) dx and p(x | y) = p(y | x) p(x) / π_{y} gives")
EQ("1 − BER(f) = (1/K) ∫ p(x) ∑_{y} 1[f(x) = y] · p(y | x) / π_{y} dx", "5")
P("which is maximised pointwise by f^{*}(x) = argmax_{y} p(y | x) / π_{y}. The balanced-error-optimal classifier "
  "is therefore the ordinary one with its log-probabilities shifted by −log π_{y} (logit adjustment; Menon et al., "
  "2021). Class-weighted cross-entropy with weights w_{y} ∝ 1/π_{y} has population minimiser q(y | x) ∝ w_{y} p(y | x), whose "
  "argmax is the same rule. Both methods target the same decision rule; post-hoc adjustment needs no retraining, and "
  "with τ = 1 fixed in advance it adds no tuned parameter and no selection bias.")
H(2, "7.2 Results")
if imb is not None:
    la = imb[imb.analysis == "logit_adjustment"]
    rows = []
    for mdl in la.model.unique():
        a, b = la[(la.model == mdl) & (la.tau == 0)].iloc[0], la[(la.model == mdl) & (la.tau == 1)].iloc[0]
        rows.append([mdl.split(" (")[0], f"{a.acc:.1f} -> {b.acc:.1f}", f"{a.bal_acc:.1f} -> {b.bal_acc:.1f}",
                     f"{a.macro_f1:.1f} -> {b.macro_f1:.1f}", f"{a.recall_large_cell:.1f} -> {b.recall_large_cell:.1f}",
                     f"{a.recall_normal:.1f} -> {b.recall_normal:.1f}"])
    T(["Model", "Accuracy", "Balanced acc.", "Macro F1", "Large-cell recall", "Normal recall"], rows,
      [1.75, 0.95, 0.95, 0.95, 0.95, 0.95],
      "Post-hoc logit adjustment, τ = 0 -> τ = 1 (pooled out-of-fold predictions, mean over 3 seeds).")
    cw = imb[imb.analysis == "class_weights"]
    if len(cw):
        rows = [[r.model.split(" (")[0], int(r.seeds), f"{r.acc_unweighted:.1f} -> {r.acc_weighted:.1f}",
                 f"{r.bal_unweighted:.1f} -> {r.bal_weighted:.1f}", f"{r.f1_unweighted:.1f} -> {r.f1_weighted:.1f}",
                 f"{r.diff_mean:+.1f} (SD {r.diff_sd:.1f}), {int(r.wins)}/{int(r.n)}", f"{r.wilcoxon_p:.3f}"]
                for r in cw.itertuples()]
        T(["Model", "Seeds", "CV acc.", "Balanced acc.", "Macro F1", "Paired fold diff., wins", "Wilcoxon p"], rows,
          [1.5, 0.45, 0.85, 0.85, 0.85, 1.4, 0.6],
          "Class-weighted training (inverse frequency) vs the same configuration unweighted, paired by seed and fold.")
    P("**Findings.** Logit adjustment raises balanced accuracy of every wavelet finalist in CV (+1.1 to +1.5 points) "
      "and normal-class recall (+4.0 to +4.6 points) without lowering accuracy; it does nothing for the pretrained "
      "references. Class-weighted training does not help: accuracy falls by 1.0-2.2 points, balanced accuracy moves "
      "by −2.2 to +1.1, and no change is significant (Wilcoxon p >= 0.05). Both target the same decision rule "
      "(section 7.1); the weighted loss reaches it less well, because up-weighting 46 normal training images per fold "
      "by 2.5x makes the gradient noisier and encourages memorising them. Neither is adopted as the default: the "
      "imbalance costs little here, since the smallest class is the easiest, and section 8 shows that the adjustment is "
      "harmful when the deployment prior differs from the training prior (2.6% normal on the test split). Logit "
      "adjustment remains the correction of choice when the deployment prevalence is known, with π replaced by it.")

# ----------------------------------------------------------------------------------------------- 8 test split
import json as _json
TE = {t: _json.load(open(f"reports/test_eval_20261124/{t}.json", encoding="utf-8"))["levels"] for t in
      ("ghm56_cnns", "sym4_56_cnns_e200", "ghm2_28_cnn", "ghm2_28_cnns", "resnet50_s6", "mnv3s_s6_e100")}
TV = {t: _json.load(open(f"reports/test_eval_20261124/{t}_vs_mnv3s.json", encoding="utf-8"))["levels"] for t in
      ("ghm56_cnns", "sym4_56_cnns_e200", "ghm2_28_cnn", "ghm2_28_cnns")}
LAB = {"ghm56_cnns": ("GHM-56 + CNN-S", "wav:ghm-ghm_full:cnns", 100), "sym4_56_cnns_e200": ("sym4-56 + CNN-S, 200 ep", "wav:sym4-p2:cnns", 200),
       "ghm2_28_cnn": ("GHM2-28 + CNN", "wav:ghm-ghm2_full:cnn", 100), "ghm2_28_cnns": ("GHM2-28 + CNN-S", "wav:ghm-ghm2_full:cnns", 100),
       "resnet50_s6": ("ResNet-50 (s6)", "resnet50", 30), "mnv3s_s6_e100": ("MobileNetV3-S (s6)", "mobilenet_v3_small", 100)}
H(1, "8. Evaluation on the held-out test split")
P("Following D-028 and the protocol fixed beforehand (`docs/external_eval_protocol.md`), each finalist and reference "
  "was retrained on all 573 train+valid images with its CV-fixed recipe and epoch budget (seeds 0, 100, 200; "
  "`lcrp.final`), and the mean of the three seeds' probabilities was scored on the 268 test images (finalists and references in one evaluation, D-028; resize controls in a second, D-031). Confidence "
  "intervals bootstrap the test images' 75 pseudo-patients (same-class chains at r >= 0.80), not single slices.")
rows = []
for t, (lab, m, e) in LAB.items():
    r = TE[t]["slice_tau0"]; pt, ci, sm, sd = r["point"], r["ci"], r["seed_mean"], r["seed_sd"]
    cv = (agg(sD, m, "adam-lr0.001-cosine-wd0.0005", e) if m.startswith("wav") else
          agg(s2, m, "s6", e)).acc
    vr = (f"{100 * r['compare']['diff']['all4.accuracy']:+.1f} ({100 * r['compare']['ci']['all4.accuracy'][0]:+.1f} to "
          f"{100 * r['compare']['ci']['all4.accuracy'][1]:+.1f})") if "compare" in r else ""
    vm = ""
    if t in TV:
        c = TV[t]["slice_tau0"]["compare"]
        vm = f"{100 * c['diff']['all4.accuracy']:+.1f} ({100 * c['ci']['all4.accuracy'][0]:+.1f} to {100 * c['ci']['all4.accuracy'][1]:+.1f})"
    rows.append([lab, pct(cv), f"{pct(pt['all4.accuracy'])} ({pct(ci['all4.accuracy'][0])}-{pct(ci['all4.accuracy'][1])})",
                 f"{pct(sm['all4.accuracy'])} ± {pct(sd['all4.accuracy'])}", pct(pt["cancer3.accuracy"]),
                 pct(pt["cancer3.balanced_accuracy"]), f"{pt['all4.macro_auc']:.3f}", pct(pt["cancer3.sens_large_cell"]),
                 f"{pt['all4.ece']:.3f}", vr, vm])
T(["Model", "CV acc.", "Test acc., ensemble (95% CI)", "Test acc., single seeds", "Cancer acc.", "Cancer bal. acc.",
   "Macro AUC", "Large-cell sens.", "ECE", "vs ResNet-50 (95% CI)", "vs MobileNetV3-S (95% CI)"], rows,
  [1.05, 0.4, 0.8, 0.6, 0.45, 0.5, 0.45, 0.5, 0.4, 0.7, 0.65],
  "Test split (268 images, 75 pseudo-patients). Differences are paired: this model minus the reference, accuracy in "
  "points.", size=7)
P("**Findings.** ResNet-50 is the best model on new scans by a wide margin (96.6%, cancer-only 96.9%); every wavelet "
  "model is 12-19 points below it with CIs that exclude zero. Against MobileNetV3-Small the three best wavelet "
  "models are 3-5 points lower with CIs that include zero (not resolvable on 75 pseudo-patients), and the cheapest "
  "(GHM2-28 + CNN-S) is 9.7 points lower. The wavelet models' errors are concentrated in a few scans: 18 of the 44 "
  "errors of GHM-56 + CNN-S come from one squamous-cell pseudo-patient that ResNet-50 classifies correctly; squamous "
  "cell has only 11 pseudo-patients in the test split. Logit adjustment (τ = 1) lowers the wavelet models' test "
  "accuracy by 4.1-7.8 points, because the test split has 2.6% normal images against 10% in training; the "
  "pretrained models are essentially unaffected (0 and −0.4 points).")
H(2, "8.1 Wavelet input vs resize on new scans (D-031)")
P("The resize controls were retrained as frozen models with their wavelet partners' recipes and scored on the same "
  "test images (a second, owner-approved use of the test split). Paired differences, wavelet minus resize, same "
  "backbone; 95% CIs from the pseudo-patient bootstrap:")
PAIRS = [("ghm56_cnns", "resize56_cnns", "GHM-56 vs resize-56 (CNN-S)"),
         ("sym4_56_cnns_e200", "resize56_cnns", "sym4-56, 200 ep vs resize-56 (CNN-S)"),
         ("ghm2_28_cnn", "resize28_cnn", "GHM2-28 vs resize-28 (CNN)"),
         ("ghm2_28_cnns", "resize28_cnns", "GHM2-28 vs resize-28 (CNN-S)")]
rows = []
for w, c, lab in PAIRS:
    cmpd = _json.load(open(f"reports/test_eval_20261124/{w}_vs_{c}.json", encoding="utf-8"))["levels"]["slice_tau0"]["compare"]
    cw_ = TE[w]["slice_tau0"]
    cc_ = _json.load(open(f"reports/test_eval_20261124/{c}.json", encoding="utf-8"))["levels"]["slice_tau0"]
    d, ci = cmpd["diff"], cmpd["ci"]
    f = lambda k, sc=100, fmt="+.1f": f"{sc * d[k]:{fmt}} ({sc * ci[k][0]:{fmt}} to {sc * ci[k][1]:{fmt}})"
    rows.append([lab, f"{pct(cw_['point']['all4.accuracy'])} / {pct(cc_['point']['all4.accuracy'])}",
                 f"{pct(cw_['seed_mean']['all4.accuracy'])} ± {pct(cw_['seed_sd']['all4.accuracy'])} / "
                 f"{pct(cc_['seed_mean']['all4.accuracy'])} ± {pct(cc_['seed_sd']['all4.accuracy'])}",
                 f("all4.accuracy"), f("cancer3.accuracy"), f("all4.macro_auc", 1, "+.3f")])
T(["Pair", "Test acc., wavelet / resize", "Single seeds, wavelet / resize", "Accuracy diff. (95% CI)",
   "Cancer-only acc. diff.", "Macro AUC diff."], rows, [1.55, 0.85, 1.15, 1.05, 1.0, 0.9],
  "Wavelet vs resize control on the test split (ensembles of 3 seeds).", size=7.5)
P("**Findings.** On new scans the wavelet inputs are not shown to beat a plain resize: every confidence interval "
  "includes zero, the accuracy differences range from −1.5 to +3.7 points, and the cancer-only differences lean "
  "slightly towards the resize (−1.1 to −3.4). The CV advantage of +3.2 to +8.2 points (section 6.6) was therefore "
  "at least largely an effect of the leaking folds, or is too small to detect with 75 pseudo-patients. One "
  "exploratory observation is consistent across all four pairs: single wavelet models vary less between seeds "
  "(SD 2.6-5.7 points) than single resize models (5.6-11.2), so the lossless input may make training more stable "
  "even where it does not raise the ensemble's accuracy.")
H(2, "8.2 Why cross-validation and the test split disagree")
P("For every cancer image the most similar same-class image on the training side was found (Pearson correlation of "
  "64 x 64 grayscale thumbnails):")
T(["Held-out images", "Median nearest-neighbour r", "10th-90th percentile", "Share with r >= 0.7", "Share with r >= 0.6"],
  [["CV: held-out fold vs the other four folds", "0.755", "0.692-0.790", "88%", "98%"],
   ["Test split vs all of train+valid", "0.597", "0.506-0.689", "5%", "49%"]],
  [2.2, 1.2, 1.1, 1.0, 1.0], "Similarity of held-out cancer images to their nearest training image.")
P("The CV folds keep together only chains of images correlating at r >= 0.80 (D-015). Slices of one scan that "
  "correlate at 0.70-0.80 still fall on both sides of a fold, so CV largely measures how well a model recognises "
  "further slices of scans it has seen. Kaggle's own test split is partitioned by scan, so it measures generalisation "
  "to new scans. A small network trained from scratch on 458 images can fit scan-specific appearance and is rewarded "
  "for it in CV; features pretrained on ImageNet are less tied to particular scans and transfer. This explains why the "
  "scratch models lose 0.7-3.4 points from CV to test while the pretrained models gain (ResNet-50 +13.8, "
  "MobileNetV3-Small +6.0). The size of the pretrained models' gain is not fully explained by this; training on 25% "
  "more images (573 vs 458) and the test split's small number of scans (75 pseudo-patients, CI width about 6 points) "
  "contribute. The conclusion is recorded in D-030: generalisation claims between model families rest on the test "
  "split and external data, not on these CV folds.")

# ----------------------------------------------------------------------------------------------- 9 external
IQ = {t: _json.load(open(f"reports/iqoth_eval_20261124/{t}.json", encoding="utf-8"))["levels"] for t in LAB}
H(1, "9. External validation")
H(2, "9.1 IQ-OTH/NCCD (normal vs malignant)")
P("IQ-OTH/NCCD (Mendeley Data v4, CC BY 4.0) holds 1,097 CT slices from 110 cases scanned on a Siemens SOMATOM in "
  "Iraq, labelled normal, benign or malignant (no histological subtype). The audit (`reports/iqoth_audit.md`) found "
  "43 exact copies (dropped), no case IDs (cases were recovered as slice-order segments: 20 / 50 / 37 for 15 / 40 / 55 "
  "stated cases, so case-level numbers are approximate), and one patient that appears under both benign and normal. "
  "Under the fixed protocol: malignant = positive, normal = negative, benign reported separately; score "
  "s = 1 − p(normal); a slice is called cancer if the 4-class argmax is not normal.")
rows = []
for t, (lab, _, _) in LAB.items():
    a1, a2 = IQ[t]["slice_tau0"], IQ[t]["patient_tau0"]
    k = "normal_vs_cancer."
    f = lambda r, m: f"{r['point'][k + m]:.3f} ({r['ci'][k + m][0]:.3f}-{r['ci'][k + m][1]:.3f})"
    rows.append([lab, f(a1, "auc"), f(a2, "auc"), pct(a1["point"][k + "sensitivity"]), pct(a1["point"][k + "specificity"]),
                 pct(a1["point"][k + "balanced_accuracy"]), pct(a1["point"].get(k + "report_called_cancer", float("nan")))])
T(["Model", "Slice AUC (95% CI)", "Case AUC (95% CI)", "Sensitivity", "Specificity", "Balanced acc.",
   "Benign called cancer"], rows, [1.4, 1.1, 1.1, 0.7, 0.7, 0.7, 0.75],
  "IQ-OTH/NCCD, 1,054 unique slices (547 malignant, 405 normal, 102 benign), 102 case segments; 3-seed ensembles, "
  "argmax rule.", size=8)
P("**Findings.** No model separates normal from malignant: slice AUCs are 0.43-0.58 for five of six models (case level "
  "0.50-0.67) and 0.72 (slice) / 0.79 (case) for MobileNetV3-Small, and 65-95% of malignant slices are called normal. On the Kaggle data "
  "the normal class comes from a different source (larger, RGB/JPEG images; section 2.1), and every model learned that "
  "source rather than normal anatomy; IQ-OTH/NCCD's uniform 512 x 512 lung-window JPEGs resemble that source, so they "
  "are called normal. A contributing factor is that IQ-OTH/NCCD labels are per case, so some malignant-case slices "
  "show no tumour, which caps slice-level sensitivity; the case-level results are also weak, so this does not explain "
  "the failure. The Kaggle normal-class AUC of 0.97-0.99 is therefore not evidence of an ability to recognise normal "
  "lungs.")
H(2, "9.2 Lung-PET-CT-Dx (cancer subtypes on new scanners)")
P("Lung-PET-CT-Dx (TCIA, CC BY 4.0; 355 patients, 1,295 series, 127.2 GB) is being downloaded with its tumour "
  "bounding-box annotations and clinical data to `<data>/Lung-PET-CT-Dx` (D-029). The protocol is "
  "fixed: annotated axial CT slices, lung window (W 1500, L −600 HU) with a mediastinal-window sensitivity analysis, "
  "adenocarcinoma / large-cell / squamous-cell subjects mapped to the three cancer classes (small-cell excluded), "
  "cancer-only metrics with probabilities renormalised over the cancer classes, patient-level results and a patient "
  "bootstrap. ~~Results will be added to this report when the evaluation has run.~~")
P("**Update 2026-11-25: results.** The conversion (`scripts/convert_lung_pet_ct_dx.py`, `reports/lpcd_conversion.md`) "
  "kept 27,327 annotated axial CT slices (512 x 512) of 314 patients: adenocarcinoma 248 patients / 19,910 slices, "
  "large-cell 5 / 201, squamous-cell 61 / 7,216. Excluded: 3,116 small-cell slices, 1,097 annotations with no matching "
  "CT slice (PET), 21 whose object name disagrees with the patient's class, one unreadable annotation file. Large-cell "
  "has only 5 patients and is listed but not interpreted. All nine frozen models (the four wavelet finalists, the two "
  "references and the three resize controls) were scored as 3-seed ensembles under the fixed protocol "
  "(`scripts/run_lpcd_eval.sh`, `reports/lpcd_eval_20261124/`).")
LPCD = "reports/lpcd_eval_20261124/"
LPFIX = {"lung_resize56_cnns", "mediastinal_resize56_cnns", "mediastinal_sym4_56_cnns_e200"}
LAB2 = dict(LAB, resize56_cnns=("Resize-56 + CNN-S", None, 100), resize28_cnn=("Resize-28 + CNN", None, 100),
            resize28_cnns=("Resize-28 + CNN-S", None, 100))


def _lp(win, t):
    n = f"{win}_{t}"
    p = ("reports/lpcd_eval_20261125_zerofix/" if n in LPFIX else LPCD) + n + ".json"
    return _json.load(open(p, encoding="utf-8"))["levels"]


for win, wl in (("lung", "lung window (W 1500, L −600), primary"), ("mediastinal", "mediastinal window (W 350, L 40), sensitivity")):
    rows = []
    for t, (lab, _, _) in LAB2.items():
        L = _lp(win, t)
        s, pa = L["slice_tau0"], L["patient_tau0"]
        k = "cancer3."
        f = lambda r, m: f"{r['point'][k + m]:.3f} ({r['ci'][k + m][0]:.3f}-{r['ci'][k + m][1]:.3f})"
        rows.append([lab, f(s, "macro_auc"), f(pa, "macro_auc"), pct(s["point"][k + "balanced_accuracy"]),
                     f"{s['point'][k + 'auc_adenocarcinoma']:.3f}",
                     f"{s['point'][k + 'auc_squamous_cell']:.3f}", pct(s["point"][k + "called_normal"])])
    T(["Model", "Slice macro AUC (95% CI)", "Patient macro AUC (95% CI)", "Balanced acc.", "AUC adeno", "AUC squamous",
       "Cancer slices called normal"], rows, [1.45, 1.15, 1.15, 0.65, 0.6, 0.65, 0.8],
      f"Lung-PET-CT-Dx, {wl}: 27,327 slices, 314 patients; three cancer classes, argmax rule; CIs bootstrap patients.",
      size=8)
rows = []
for t in ("ghm56_cnns", "sym4_56_cnns_e200", "ghm2_28_cnn", "ghm2_28_cnns"):
    for ref in ("resnet50_s6", {"ghm56_cnns": "resize56_cnns", "sym4_56_cnns_e200": "resize56_cnns",
                                "ghm2_28_cnn": "resize28_cnn", "ghm2_28_cnns": "resize28_cnns"}[t]):
        c = _json.load(open(f"{LPCD}lung_{t}_vs_{ref}.json", encoding="utf-8"))["levels"]["slice_tau0"]["compare"]
        g = lambda m: f"{c['diff']['cancer3.' + m]:+.3f} ({c['ci']['cancer3.' + m][0]:+.3f} to {c['ci']['cancer3.' + m][1]:+.3f})"
        rows.append([LAB2[t][0], LAB2[ref][0], g("macro_auc"), g("balanced_accuracy")])
T(["Wavelet model", "Compared with", "Δ slice macro AUC (95% CI)", "Δ balanced accuracy (95% CI)"], rows,
  [1.6, 1.4, 1.75, 1.75], "Paired differences on Lung-PET-CT-Dx (lung window), wavelet minus comparator, patient bootstrap.",
  size=8)
P("**Findings.** (1) No model transfers. Slice macro AUCs in the lung window are 0.53-0.62 (patient level 0.52-0.59), "
  "barely above chance, and squamous cell is almost never predicted (sensitivity 0-11%). On Kaggle's test split the "
  "same models reach 77.6-97.6% accuracy; the cancer-subtype skill learned on Kaggle does not carry over to these "
  "scanners, consistent with the trust audit's finding that the Kaggle classes are a few tens of scans each "
  "(`reports/kaggle_trust_audit_20261124-220551.md`). (2) 44-91% of the cancer slices are called normal, the "
  "IQ-OTH/NCCD failure again: 'normal' was learned as an image source. (3) Wavelets give no advantage here: against "
  "ResNet-50 every wavelet model is lower in macro AUC (−0.03 to −0.08; significant only for GHM-56 + CNN-S), and "
  "against the resize control of the same size no wavelet model is better (−0.065 to +0.009; GHM-56 significantly "
  "lower, −0.044). (4) In the mediastinal window every model is at chance (0.36-0.56), as expected since all were "
  "trained on lung-window images. ResNet-50 is the least poor model (0.611 lung window) but is itself near chance.")
P("**Correction made during this evaluation.** For three model-window pairs a handful of slices (2-25 of 27,327 per "
  "seed) had all three cancer probabilities rounded to 0 in the prediction files, so renormalising over the cancer "
  "classes gave 0/0 and the macro AUC came out undefined. `lcrp/evaluate.py` now gives such rows the uniform 1/3 "
  "(the limit of the renormalised distribution); the three affected reports were re-run into "
  "`reports/lpcd_eval_20261125_zerofix/` (originals kept). The earlier test-split and IQ-OTH/NCCD reports have no "
  "such rows and are unchanged; the paired comparisons use ensembles without such rows (D-035).")


# ----------------------------------------------------------------------------------------------- 8 decisions
H(1, "10. Why each decision was made")
T(["Decision", "Evidence and argument"],
  [["Kaggle's split with leakage removed, not a re-split (D-014)",
    "Only partition that separates scans for cancer classes (0.8% vs 77% of cancer test images with a training "
    "neighbour at r >= 0.80); removes all 47 leaked normal test images."],
   ["Grouped 5-fold CV as the headline (D-015, D-017)",
    "58 validation images cannot rank models; grouping by r >= 0.80 chains keeps neighbouring slices on one side; "
    "final-epoch scoring avoids selection bias; test split kept for one unbiased check."],
   ["3 seeds before ranking (D-018)", "Seed SD 0.4-2.4 points; single-seed rankings changed in stages A and D."],
   ["s6 recipe for all non-reproduction models (D-022)", "Never clearly worse on a converged model; removed ViT "
    "collapses (6/15 fold-runs) and gave +2.8 to +8.9 points on several models."],
   ["Training length by convergence slope (D-023)", "30 epochs under-trained the mobile models by 10.6-17.1 points; "
    "the same rule picked 200 epochs for sym4 + CNN-S."],
   ["Wavelet inside the model, resize control (D-024)", "Identical data path and counted cost; eq. (3) shows an LL "
    "band is a resize, so only a resize control isolates the wavelet's effect."],
   ["Keep GHM and sym4 packets, add 28 x 28 (D-025)", "Best families in stage A; rank argument predicts the "
    "lossless advantage grows as the grid shrinks."],
   ["Small scratch CNNs as finalists (D-026)", "Front of accuracy vs GMACs in stage B; fully connected models fail; "
    "pretrained backbones lose their pretrained input layer and cost more."],
   ["Baseline recipe kept, 200 epochs for sym4 only (D-027)", "19/20 single changes within noise or worse; the "
    "exception met the pre-set >= 2-point rule and was flagged unconverged beforehand."],
   ["Logit adjustment with τ = 1 for imbalance", "Bayes-optimal for balanced error (eq. 5); no retraining, no tuned "
    "parameter. Reported as secondary: it is only right when the deployment prior matches training."],
   ["Frozen models, one test evaluation, protocol fixed in advance (D-028)", "The test split is the only unbiased "
    "in-distribution check left after about 130 configurations were selected on CV; group bootstrap respects slice "
    "correlation."],
   ["External data on D:, IQ-OTH/NCCD audited first (D-029)", "Public CC BY 4.0 data; audit found copies, missing case "
    "IDs and a patient under two labels, handled by rules written before scoring."],
   ["CV folds leak; generalisation judged on the test split (D-030)", "Nearest-neighbour r 0.755 (CV) vs 0.597 "
    "(test) for held-out cancer images; the CV ranking reversed on the test split."],
   ["Resize controls scored on the test split (D-031)", "The only check on new scans of the CV wavelet-vs-resize gain; "
    "models and comparisons were fixed beforehand, so no selection is added."],
   ["Trust audit of the Kaggle data (D-032)", "Scan clustering found tens of scans per class, not 1-3; metadata alone "
    "does not separate the cancer classes, but the normal class is a different source."],
   ["0/0 guard in the cancer renormalisation (D-035)", "A few slices called normal with certainty made three "
    "Lung-PET-CT-Dx macro AUCs undefined; uniform 1/3 is the limit; affected reports re-run, originals kept."],
   ["MNIST / CIFAR-10 benchmark (D-033)", "Clean labels and 10,000 test images, where the Kaggle confounds do not apply; "
    "the datasets on which scattering networks were first benchmarked."],
   ["Controlled noise test (D-034)", "The MNIST noise result was confounded by learning rate and standardisation; "
    "retraining every front-end at both rates isolated the front-end as the cause on MNIST."],
   ["Noise robustness not claimed as general (D-036)", "On CIFAR-10, at equal learning rates, wavelet CNNs are only "
    "slightly more robust than pixels and less robust than resize controls."]],
  [2.2, 4.3], "Decisions and their justification (numbers refer to entries in decisions.md).", size=8.5)

# ----------------------------------------------------------------------------------------------- limits
H(1, "11. Limitations")
B([
    "Single source, 573 training images, no patient IDs: CV estimates have SDs of 0.6-2.4 points over seeds and "
    "3-12 points over folds; differences under about 2 points are not resolvable.",
    "The CV folds leak same-scan slices (section 8.2), so every CV number overstates generalisation to new scans, "
    "more for models trained from scratch. About 130 configurations were also selected on these folds.",
    "The test split has 268 images but only 75 pseudo-patients (11 for squamous cell); CIs are 6-16 points wide.",
    "IQ-OTH/NCCD has per-case labels and no case IDs; case-level results use recovered slice-order segments.",
    "The Kaggle data may contain very few patients per cancer class: every training and validation folder name carries "
    "a single tumour location and TNM stage (adenocarcinoma: left lower lobe, T2 N0 M0, stage Ib; large-cell: left "
    "hilum, T2 N2 M0, IIIa; squamous-cell: left hilum, T1 N2 M0, IIIa), and the test split's 268 images form only 75 "
    "pseudo-patients. If each training class is one or a few patients, a classifier can learn patient identity "
    "rather than histology; this has not yet been tested.",
    "The normal class comes from a different source than the cancer classes; normal-vs-cancer performance is not "
    "evidence of clinical skill.",
    "All models over-fit the training folds (99-100% training accuracy); probabilities are over-confident (ECE "
    "0.05-0.14). Label smoothing halves ECE at some cost in accuracy, if calibrated probabilities are needed.",
    "CPU latency is for one laptop at batch size 1 and depends on load and thread count; MACs are the "
    "machine-independent measure.",
])

# ----------------------------------------------------------------------------------------------- 10 external
H(1, "12. Next steps")
N([
    "~~**Lung-PET-CT-Dx:** convert the annotated CT slices (lung and mediastinal windows), score under the fixed "
    "protocol, add to section 9.2.~~ Done 2026-11-25 (section 9.2). Since Lung-PET-CT-Dx has patient IDs and "
    "histology for 314 patients, it is a candidate training set in its own right (patient-grouped CV), which removes "
    "the Kaggle source confound; not started.",
    "**Training data and CV:** the dataset's weaknesses (section 11) cap what can be learned from it; the next step is "
    "to establish how many independent scans it contains and to rebuild the folds by scan (or to train on a dataset "
    "with patient IDs such as Lung-PET-CT-Dx).",
    "**Stricter CV:** rebuild the folds so that no held-out cancer image has a same-class training neighbour above "
    "r ≈ 0.65 (checked with the nearest-neighbour statistic of section 8.2), then re-rank the families.",
    "**Combine the two strengths:** the test split favours ImageNet-pretrained features; the wavelet front-end helps "
    "small networks. A pretrained small backbone that accepts the lossless packet without discarding its pretrained "
    "first layers (for example, the packet folded back into a full-resolution image for the stem, or a learned 1 x 1 "
    "projection to 3 channels) is the natural next experiment.",
    "**Normal class:** no conclusion about normal-vs-cancer screening can be drawn from these data; a dataset with "
    "normal and cancer scans from the same source is required.",
])


# ----------------------------------------------------------------------------------------------- 13 benchmark
H(1, "13. Benchmark: wavelet inputs on MNIST and CIFAR-10 (D-033, D-034, D-036)")
P("The Kaggle data cannot show whether the wavelet front-ends help in general, because its labels are confounded "
  "(sections 8-9). The same front-ends were therefore tested on two standard benchmarks with clean labels and 10,000 "
  "test images: MNIST (handwritten digits, zero-padded to 32 x 32) and CIFAR-10 (natural colour images, 32 x 32), with "
  "the wavelet applied per channel. Backbones: linear, MLP, a small CNN and a CIFAR ResNet-18, all trained from "
  "scratch; controls: raw pixels and a resize to the same grid as the wavelet bands. Added: the wavelet scattering "
  "transform (kymatio, J = 2, L = 8), the transform of the classical scattering networks. Protocol fixed in advance "
  "(`docs/benchmark_plan.md`): learning rate chosen on a 5,000-image validation split, the test set scored once per "
  "final model, 3 seeds, ensemble accuracy with bootstrap CIs, paired bootstrap and McNemar tests, MACs and CPU "
  "latency (batch 1, one thread, median of 200), a low-data experiment and test-time Gaussian noise.")
BM = {ds: _json.load(open(f, encoding="utf-8")) for ds, f in
      (("mnist", "reports/benchmark_mnist_20261125-144839.json"), ("cifar10", "reports/benchmark_cifar10_20261125-144937.json"))}
NAMES = {"pix": "Pixels 32x32", "resize16": "Resize 16x16", "resize8": "Resize 8x8", "haar-p1": "Haar, 1 level",
         "sym4-p1": "sym4, 1 level", "haar-p2": "Haar, 2 levels", "sym4-p2": "sym4, 2 levels", "ghm": "GHM, 1 level",
         "ghm2": "GHM, 2 levels", "scat": "Scattering"}
for bb, bbname in (("cnn", "small CNN"), ("resnet18", "ResNet-18")):
    rows = []
    for fe, nm in NAMES.items():
        k = f"{fe}:{bb}"
        if k not in BM["cifar10"]["E1"]:
            continue
        m, c = BM["mnist"]["E1"][k], BM["cifar10"]["E1"][k]
        rows.append([nm, f"{100*m['ens']:.2f}", f"{100*c['ens']:.2f} ({100*c['ens_ci'][0]:.1f}-{100*c['ens_ci'][1]:.1f})",
                     f"{c['MACs']/1e6:.0f}", f"{c['cpu_ms']:.1f}"])
    T(["Front-end", "MNIST acc. %", "CIFAR-10 acc. % (95% CI)", "CIFAR MMACs", "CIFAR CPU ms"], rows,
      [1.5, 1.1, 1.9, 1.0, 1.0], f"Full training set, {bbname}: 3-seed ensemble test accuracy, compute and CPU latency."
      + (" ResNet-18 has no resize controls." if bb == "resnet18" else ""), bold_rows=(0,))
P("**Findings.** (1) Lossless wavelets add no accuracy. On MNIST one level ties pixels with the CNN and ResNet-18; on "
  "CIFAR-10 it costs 1.8-2.1 points with the CNN and 0.7-1.0 with ResNet-18 (all CIs exclude 0), at a quarter of the "
  "CNN's MACs (40 M vs 153 M; CPU 1.8 vs 5.1 ms) and three quarters of ResNet-18's (424 M vs 557 M; 13.3 vs 16.9 ms). "
  "Two levels and GHM cost 0.25-0.35 points on MNIST and 3.8-7.3 on CIFAR-10. (2) Wavelets are a much better way to "
  "shrink the input than resizing: against the size-matched resize, the CIFAR-10 CNN gains 2.8-3.2 points at 16 x 16 "
  "and 8.8-10.0 at 8 x 8 (MNIST: +0.6 at 8 x 8). This is the same direction as the Kaggle CV result and is now "
  "shown on clean labels. (3) Scattering adds information only a weak classifier can use: linear model 99.3% vs "
  "92.5% (MNIST) and 69.4% vs 39.1% (CIFAR-10, equal to LeNet-5); with CNNs it ties (MNIST) or loses 5 points "
  "(CIFAR-10), and its FFT front-end makes it the slowest model on CPU (19-35 ms). (4) With little data (1% and 10% "
  "of the training set) lossless wavelets are 6-13 points below pixels on both datasets; only scattering helps, and "
  "only at the smallest size (CIFAR-10, 500 images: +1.4 points).")
NZ = {}
for r in _json.load(open("reports/benchmark_noise_20261125-072853.json", encoding="utf-8")):
    if r["lr"] == 0.1:
        NZ[r["fe"]] = r
rows = []
for fe, nm in NAMES.items():
    c = BM["cifar10"]["E1"][f"{fe}:cnn"]
    m = NZ.get(fe)
    rows.append([nm, f"{100*m['eval_acc'][0]:.1f}" if m else "", f"{100*m['noise_0.1_acc'][0]:.1f}" if m else "",
                 f"{100*c['seed_mean']:.1f}", f"{100*c['noise']['0.1']:.1f}"])
T(["Front-end (small CNN)", "MNIST clean", "MNIST noise SD 0.1", "CIFAR-10 clean", "CIFAR-10 noise SD 0.1"], rows,
  [1.6, 1.1, 1.3, 1.1, 1.4], "Test-time Gaussian noise, mean over 3 seeds, learning rate 0.1 for every front-end "
  "(MNIST: controlled test D-034; CIFAR-10: E3, where every CNN was selected at 0.1). Same noise draws for every model.",
  bold_rows=(0,))
P("**Noise.** On MNIST, pixel-input CNNs collapse under test-time noise while wavelet-input CNNs keep 97-99% at SD "
  "0.1; the controlled test (D-034) showed this follows the front-end, not the learning rate or the standardisation "
  "layer. On CIFAR-10 it does not carry over: every CNN and ResNet-18 loses most of its accuracy, wavelets keep only "
  "somewhat more than pixels (29-52% vs 23% for the CNN), and the low-pass resize controls are the most robust "
  "(62-67%). With linear and MLP backbones, wavelet and scattering inputs are far more fragile than pixels. A possible "
  "mechanism, not tested: an orthogonal transform spreads noise evenly over the sub-bands and the input "
  "standardisation then amplifies it in the detail bands, whose clean variance is small. Wavelet inputs therefore do "
  "not give general noise robustness (D-036).")
T(["Reference point", "Method", "MNIST %", "CIFAR-10 %"],
  [["When the dataset appeared", "LeNet-5 (1998); Krizhevsky (2009) DBN", "99.05", "65"],
   ["Soon after (CIFAR-10)", "Krizhevsky (2010) conv. DBN, 1.6 M extra unlabelled images", "", "78.90"],
   ["Wavelet milestone", "Scattering + SVM (Bruna & Mallat 2013); scattering + ResNet (Oyallon et al. 2017)",
    "99.57", "93.1"],
   ["Best today", "Capsule ensemble (Byerly et al. 2021); ViT-H/14 with JFT-300M pretraining (2020)", "99.87",
    "about 99.5"],
   ["This benchmark, best ensemble", "Pixels + CNN / ResNet-18 (MNIST tie); pixels + ResNet-18 (CIFAR-10)",
    f"{100*BM['mnist']['E1']['pix:cnn']['ens']:.2f}", f"{100*BM['cifar10']['E1']['pix:resnet18']['ens']:.2f}"],
   ["This benchmark, best wavelet", "sym4 1 level + CNN (MNIST); Haar 1 level + ResNet-18 (CIFAR-10)",
    f"{100*BM['mnist']['E1']['sym4-p1:cnn']['ens']:.2f}", f"{100*BM['cifar10']['E1']['haar-p1:resnet18']['ens']:.2f}"]],
  [1.6, 3.1, 0.9, 0.9], "Against historical and current best results. Literature values have their own training "
  "conditions (augmentation, ensembles, extra data) and are context, not paired comparisons. The 78.90% figure was "
  "checked against Table 2 of Krizhevsky (2010).", bold_rows=(0,))
P("**What the benchmark means for WaveScreen.** On clean data the wavelet front-end is a nearly free way to shrink "
  "the input that beats resizing at the same size, and with a strong backbone one level costs under 1 point on "
  "natural images while cutting compute by a quarter. It does not add accuracy, does not help with little data and "
  "does not reliably add noise robustness. This agrees with the Kaggle CV result (wavelet beats resize) and gives no "
  "reason to expect wavelet inputs to fix the cross-scan generalisation failure of sections 8-9. Reports: "
  "`reports/benchmark_mnist_20261125-024745.md` (with interpretation), `..._144839.md` (latency), "
  "`reports/benchmark_cifar10_20261125-144937.md`, `reports/benchmark_noise_20261125-072853.md`.")

# ----------------------------------------------------------------------------------------------- refs + files
H(1, "References")
B([
    "Tawfeek et al. (2025). LCRP lung cancer CT classifier. Neural Computing and Applications.",
    "Abdullah & Hashem (2026). GHM multiwavelet features with CNNs, PCA and LightGBM for lung CT classification "
    "(project literature review, entry 18).",
    "Geronimo, J. S., Hardin, D. P., Massopust, P. R. (1994). Fractal functions and wavelet expansions based on "
    "several scaling functions. Journal of Approximation Theory 78.",
    "Daubechies, I. (1992). Ten Lectures on Wavelets. SIAM.",
    "Mallat, S. (1989). A theory for multiresolution signal decomposition: the wavelet representation. IEEE TPAMI 11.",
    "Kingsbury, N. (2001). Complex wavelets for shift invariant analysis and filtering of signals. Applied and "
    "Computational Harmonic Analysis 10.",
    "Menon, A. K., et al. (2021). Long-tail learning via logit adjustment. ICLR.",
    "Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML.",
    "He, K., et al. (2016). Deep residual learning for image recognition. CVPR. Howard, A., et al. (2019). Searching "
    "for MobileNetV3. ICCV. Dosovitskiy, A., et al. (2021). An image is worth 16x16 words. ICLR.",
], style="List Bullet")
H(1, "Appendix: where everything is")
B([
    "Data audit and cleaning: `reports/kaggle_audit.md`, `reports/kaggle_original_clean.md`; split "
    "`splits/kaggle_original_split_clean.csv`; folds `splits/kaggle_orig_clean_cv5.csv`.",
    "Step 2: `reports/cv_step2_final_20261124.md`, full analysis `reports/cv_full_20261124-015521.md`, ResNet-50 search "
    "`reports/cv_resnet50_search_20261123.md`.",
    "Step 3: `docs/wavelet_plan.md`; stage reports `reports/wavelet_stage0_20261124.md`, "
    "`reports/wavelet_stageA_20261124.md`, `reports/wavelet_stageB_20261124.md`, `reports/wavelet_stageC_20261124.md`; "
    "stage D analysis `reports/wavelet_stageD_20261124-165659.md`; costs `reports/model_cost_20261124-165639.md`; "
    "self-test `reports/wavelet_selftest_20261124b.md`; class imbalance `reports/class_imbalance_*.md`.",
    "Code: `wavescreen/` (front-ends, backbones, cost, self-test), `lcrp/` (training, CV, reporting, measurement), "
    "`scripts/wavelet_study_figures.py`, `scripts/class_imbalance_analysis.py`, this document's builder "
    "`scripts/build_wavelet_study_docx.py`.",
    "Decisions ~~D-001 to D-027~~ ~~D-001 to D-035~~ D-001 to D-036 with their reasons: `decisions.md`. Lung-PET-CT-Dx: conversion "
    "`reports/lpcd_conversion.md`, results `reports/lpcd_eval_20261124/` and `reports/lpcd_eval_20261125_zerofix/`. Benchmark: `docs/benchmark_plan.md`, code `bench/`, "
    "reports `reports/benchmark_*_20261125-*.md`.",
])

if OUT.exists():
    raise SystemExit(f"{OUT} exists; not overwriting")
doc.save(OUT)
print("wrote", OUT, "tables", _tab[0], "figures", _fig[0])

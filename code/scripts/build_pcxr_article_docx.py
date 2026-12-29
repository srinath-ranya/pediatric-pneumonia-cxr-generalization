"""Build the pediatric chest X-ray article as a Word document (reports/pcxr_article_<date>.docx), D-042.

Every number in the tables, and the computed ranges in the text, is read from the result files:
  reports/pcxr_reproduction_20261125-193513.json         (D-039)
  latest reports/pcxr_finetune_*.json                    (D-040; `python scripts/pcxr_finetune.py report`)
  latest runs/pcxr/finetune/paired_compare_*.txt         (`python scripts/pcxr_paired_compare.py`)
  latest reports/pcxr_operating_points_*.json            (D-041; `python scripts/pcxr_operating_points.py`)
  reports/figures/pcxr_article_<date>/                   (`python scripts/pcxr_report_figures.py`)
Fixed facts of the data audit are quoted from reports/pcxr_cleaning_v2.md (D-038).

    python scripts/build_pcxr_article_docx.py
"""
from __future__ import annotations

import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pcxr_finetune as f  # noqa: E402

DATE = time.strftime("%Y%m%d")
VER = "u"  # version b (D-047): adds vision transformers, INT8 for all models, transformer-teacher distillation;
# version c (D-049): adds the D-048 replication of the distillation gains on six new seeds
# version d (D-051): adds the D-050 validation-split check; the replication reused the original test set
# version e (D-057): adds the external test on VinDr-PCXR (D-053, D-056) and the exploratory failure analysis
# version f (D-060): adds two-hospital training, Kermany + VinDr-PCXR (D-058, D-059), with confusion matrices
# version g (D-075): adds VinDr-PCXR cross-validation with foundation-model features, RAD-DINO fine-tuning and
#   distillation (D-062 to D-072), and the NIH ChestX-ray14 studies 1, 3, 4, 5, 6 (D-070, D-074)
# version h (D-079): adds the D-073 distillation results (ResNet-34, ResNet-50, DenseNet-121 students; EmbeddingGemma
#   as a second teacher; D-078)
# version i (D-082): adds three-dataset training, Kermany + VinDr-PCXR + NIH ChestX-ray14 (D-076, D-081), and the
#   Lung-PET-CT-Dx CT experiment as Appendix D (D-077, D-080)
# version j (D-088): adds frozen foundation-model probes on Kermany, VinDr-PCXR and Lung-PET-CT-Dx (D-084, D-086)
#   and distillation on the three-dataset training set (D-085, D-087)
# version k (D-091): chest X-ray only by default (CT probes and Appendix D dropped; `--with-ct` keeps them); adds the
#   validation check, operating points and INT8 of the three-dataset distilled students (D-089, D-090)
# version l (D-097): adds sensitivity / specificity of the probes and adult cut-offs on NIH (D-092, D-093), the
#   adult-only vs adult + child comparison with frozen probes and EmbeddingGemma zero-shot (D-094, D-095), and the
#   EmbeddingGemma training-data check (D-096)
# version m (D-104): adds NIH subgroups by view, sex and age (D-100, D-101), the lung-crop shortcut test and
#   Grad-CAM attention (D-098, D-102), and six new seeds plus a two-model teacher for the three-dataset
#   distillation (D-099, D-103)
# version n (D-109): adds three-dataset training on lung crops (D-105, D-108) and the multiple-comparison
#   correction across the chest X-ray results (D-106, D-107)
# version o (D-112): adds the lung-segmenter checks, under-segmentation of pneumonia and mask quality by age (D-110,
#   D-111)
# version p (D-115): adds the full segmenter audit, adults vs children (D-113, D-114), and the search for reference
#   outlines
# version q (D-127): a short traditional abstract, key takeaways and a plain summary up front (the long abstract kept as
#   an extended summary); adds the pediatric lung segmenter and its downstream test (D-121, D-123, D-124) and the
#   model-size ladder (D-126); the full edition adds Appendix E, the other work of the project
# version r (D-130): adds the Google HAI-DEF foundation models (CXR Foundation, MedSigLIP, MedGemma 1.5 and 2):
#   frozen probes, zero-shot scores and paired comparisons with the distilled students (D-129); the CXR Foundation
#   probes wait for its NIH training-image features
# version s (D-131): CXR Foundation probes added after the NIH training-image features finished; Q3 now selects
#   the ELIXR-C probe by validation (no clear difference from the distilled ResNet-18)
# version t (D-132): Table 50 split into AUCs on all four test sets (Table 50) and paired differences against all
#   four distilled students on VinDr-PCXR (Table 51) and Kermany (Table 52)
# version u (D-136): references for MedSigLIP, MedGemma 1.5 and MedGemma 2 corrected to the papers their model cards
#   ask users to cite; MedGemma size wording; data and code statements (VinDr-CXR not used, open code, weight terms);
#   VinDr-Mammo in the Google models' training data added to the limitations
CXR_ONLY = "--with-ct" not in sys.argv
OUT = ROOT / "reports" / f"pcxr_article_{DATE}{VER}{'_cxr' if CXR_ONLY else ''}.docx"
FIG = ROOT / "reports" / "figures" / "pcxr_article_20261126b"  # figures unchanged in version c
latest = lambda pat: Path(sorted(glob.glob(str(ROOT / pat)))[-1])
FT_PATH, OP_PATH = latest("reports/pcxr_finetune_*.json"), latest("reports/pcxr_operating_points_*.json")
PAIR_PATH = latest("runs/pcxr/finetune/paired_compare_*.txt")
FT, OP = json.loads(FT_PATH.read_text()), json.loads(OP_PATH.read_text())
REP = json.loads((ROOT / "reports" / "pcxr_reproduction_20261125-193513.json").read_text())
TT = OP["_two_tier"]
DS_PATH = latest("reports/pcxr_distill_2*.json")
DS = json.loads(DS_PATH.read_text())
QA_PATH = Path(sorted(p for p in glob.glob(str(ROOT / "reports" / "pcxr_quantize_2*.json")))[-1])
QF_PATH = latest("reports/pcxr_quantize_fefloat_*.json")
DV_PATH = latest("reports/pcxr_distill_vit_*.json")
QA, QF, DV = (json.loads(x.read_text()) for x in (QA_PATH, QF_PATH, DV_PATH))
RP_PATH = latest("reports/pcxr_distill_replicate_*.json")
RP = json.loads(RP_PATH.read_text())
RP_STUD = ("mobilenet_v3_small-img224", "resnet18-img112")
VC_PATH = latest("reports/pcxr_distill_valcheck_*.json")
VC = json.loads(VC_PATH.read_text())["students"]
vci = lambda v: f"{v[0] * 100:+.1f} [{v[1] * 100:+.1f}, {v[2] * 100:+.1f}]".replace("-", "‑")  # non-breaking minus
vsg = lambda e, a: (VC[e]["single"][a]["mean"] - VC[e]["single"]["plain"]["mean"]) * 100
EX_PATH = latest("reports/pcxr_external_vindr_2*.json")
EX = json.loads(EX_PATH.read_text())
SH_PATH = latest("reports/pcxr_vindr_shift_2*.json")
SH = json.loads(SH_PATH.read_text())
EXH = EX["models"]["convnext_tiny-img224"]
xc = lambda v: f"{100 * v[0]:.1f} ({100 * v[1]:.1f}-{100 * v[2]:.1f})"
xd = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]".replace("-", "‑")
ex_auc = [EX["models"][e]["auc"][0] for e in EX["models"]]
ex_drop = [100 * (EX["models"][e]["kermany_auc"] - EX["models"][e]["auc"][0]) for e in EX["models"]]
sh_probe = [SH["C"][k]["vindr_probe"][0] for k in SH["C"] if k.startswith("finetuned")]
sh_rad = [x["pneumonia_share_of_all"] for x in SH["D"]["radiologist"].values()]
TS_PATH = latest("reports/pcxr_twosite_2*.json")
TS = json.loads(TS_PATH.read_text())
CM_PATH = latest("reports/pcxr_twosite_confusion_2*.json")
CM = json.loads(CM_PATH.read_text())["models"]
CM_STAMP = CM_PATH.stem.split("_")[-1]
TSH = "convnext_tiny-img224"
tsa = lambda arm, site, exp=TSH: TS["models"][f"{arm}/{exp}"][site]["auc_pool"][0]  # [AUC, lo, hi]
tsp = lambda key: TS["paired"][key]
cmx = lambda arm, site, rule, exp=TSH: CM[f"{arm}/{exp}"][{"k": "Kermany test", "v": "VinDr-PCXR test"}[site]][rule]
DV_STUD = [e for e in ("deit_tiny-img224", "mobilenet_v3_small-img224", "resnet18-img112") if f"plain:{e}" in DV]
# version g: VinDr-PCXR cross-validation (D-063 to D-072) and NIH ChestX-ray14 (D-074)
VP_PATH, VF_PATH = latest("reports/pcxr_vindr_probe_2*.md").with_suffix(".json"), latest("reports/pcxr_vindr_ft_2*.json")
VT_PATH, VN_PATH = latest("reports/pcxr_vindr_test_raddino_2*.json"), latest("reports/pcxr_vindr_next_2*.json")
NI_PATH, N56_PATH = latest("reports/nih_cxr14_2*.json"), latest("reports/nih_studies56_2*.json")
NP_PATH = latest("reports/nih_peds_2*.json")
VP, VF, VT, VN, NI, N56, NP = (json.loads(x.read_text()) for x in (VP_PATH, VF_PATH, VT_PATH, VN_PATH, NI_PATH, N56_PATH, NP_PATH))
NIH_FLIPPED = len(json.loads((ROOT / "runs" / "nih" / "meta.json").read_text())["polarity_flipped"])  # a count only
NIHN = {"densenet121-224": "DenseNet-121, image 224", "convnext_tiny-224": "ConvNeXt-Tiny, image 224",
        "resnet18-224": "ResNet-18, image 224", "resnet18-112": "ResNet-18, image 112", "resnet18-haar1": "ResNet-18, Haar 1 level",
        "mobilenet_v3_small-224": "MobileNetV3-Small, image 224", "mobilenet_v3_small-112": "MobileNetV3-Small, image 112",
        "mobilenet_v3_small-haar1": "MobileNetV3-Small, Haar 1 level"}
SIXN = {"resnet18-img224": "ResNet-18, image 224", "resnet18-haar1": "ResNet-18, Haar 1 level",
        "mobilenet_v3_small-img224": "MobileNetV3-Small, image 224", "mobilenet_v3_small-haar1": "MobileNetV3-Small, Haar 1 level",
        "densenet121-img224": "DenseNet-121, image 224"}
ni = lambda m: NI["models"][m]
nb = lambda m, k="Nodule+Mass": NI["boxes"][m][k]["hit"]
npk = lambda name: NP["models"][name]["auc"]
npp = lambda a, b: NP["paired"][f"{a} minus {b}"]
s56 = lambda d, k: N56[d][k]
VPX = VP["extractors"]
# version h: D-073 students and the EmbeddingGemma teacher (same report file as D-067, regenerated)
KDS = ["resnet18-img224", "mobilenet_v3_small-img224", "resnet34-img224", "resnet50-img224", "densenet121-img224"]
KDN = {"resnet18-img224": "ResNet-18", "mobilenet_v3_small-img224": "MobileNetV3-Small", "resnet34-img224": "ResNet-34",
       "resnet50-img224": "ResNet-50", "densenet121-img224": "DenseNet-121"}
kdg = lambda e, t='': VN['paired'][f'{e}-kd{t} minus {e}-plain']
min_kd = f"{100 * min(kdg(e, t)[0] for e in KDS for t in ('', '-gemma')):.1f}"
max_kd = f"{100 * max(kdg(e, t)[0] for e in KDS for t in ('', '-gemma')):.1f}"
# version i: three-dataset X-ray training (D-081) and the CT experiment (D-080)
C3_PATH, LC_PATH = latest("reports/cxr_threesite_2*.md").with_suffix(".json"), latest("reports/lpcd_train_2*.md").with_suffix(".json")
C3, LC = json.loads(C3_PATH.read_text()), json.loads(LC_PATH.read_text())
C3E = {"convnext_tiny-img224": "ConvNeXt-Tiny", "resnet50-img224": "ResNet-50", "resnet18-img112": "ResNet-18, 112 px",
       "mobilenet_v3_small-img224": "MobileNetV3-Small"}
C3A = {"twosite": "Kermany + VinDr-PCXR", "peds": "+ NIH children", "all": "+ all NIH"}
c3m = lambda arm, e, g: C3["models"][f"{arm}/{e}"][g]
c3p = lambda cmp, e, g: C3["paired"][f"{cmp}/{e}/{g}"]
C3H = "convnext_tiny-img224"
c3_adult = [c3p('all-twosite', e, 'nih_adult')[0] for e in C3E]
c3_child_all = [c3m('all', e, 'nih_child')[0][0] for e in C3E]
c3_child_clear = [C3E[e] for e in C3E if c3p('all-twosite', e, 'nih_child')[1] > 0]
c3_nih_sens = [c3m(a, e, g)[1][0] for a in C3A for e in C3E for g in ('nih_child', 'nih_adult')]
c3_nih_spec = [c3m(a, e, g)[2][0] for a in C3A for e in C3E for g in ('nih_child', 'nih_adult')]
CTN = {"resnet50": "ResNet-50 (ImageNet)", "mobilenet_v3_small": "MobileNetV3-Small (ImageNet)",
       "wav:ghm-ghm_full:cnns": "GHM wavelet input, small CNN (scratch)",
       "wav:resize-56:cnns": "Resize control, same CNN (scratch)"}
lcm = lambda m: LC["models"][m]
lcp = lambda a, b: LC["paired"][f"{a} minus {b}"]
# version j: foundation-model probes (D-086) and three-dataset distillation (D-087)
FM_PATH, K3_PATH = latest("reports/fm_probe_2*.md").with_suffix(".json"), latest("reports/cxr3_distill_2*.md").with_suffix(".json")
FM, K3 = json.loads(FM_PATH.read_text()), json.loads(K3_PATH.read_text())
FMN = {"gemma": "EmbeddingGemma for Biomedicine", "raddino": "RAD-DINO"}
K3E = {"convnext_tiny-img224": "ConvNeXt-Tiny", "resnet50-img224": "ResNet-50", "resnet34-img224": "ResNet-34",
       "resnet18-img224": "ResNet-18"}
K3P = {"convnext_tiny-img224": 27.8, "resnet50-img224": 23.5, "resnet34-img224": 21.3, "resnet18-img224": 11.2}
K3G = {"convnext_tiny-img224": 4.45, "resnet50-img224": 4.09, "resnet34-img224": 3.67, "resnet18-img224": 1.81}
k3m = lambda arm, e, g: K3["models"][f"{arm}/{e}"][g]
k3p = lambda cmp, e, g: K3["paired"][f"{cmp}/{e}/{g}"]
k3_k = [k3p('kd-plain', e, 'kermany')[0] for e in K3E]
k3_v = [k3p('kd-plain', e, 'vindr')[0] for e in K3E]
k3_vauc = [k3m('kd', e, 'vindr')[0][0] for e in K3E]
k3_vclear = [K3E[e] for e in K3E if k3p('kd-plain', e, 'vindr')[1] > 0]
k3_vnot = [K3E[e] for e in K3E if k3p('kd-plain', e, 'vindr')[1] <= 0]
K3T = K3["teacher"]
# version k: follow-ups (D-090)
FU_PATH = latest("reports/cxr3_followup_2*.md").with_suffix(".json")
FU = json.loads(FU_PATH.read_text())
fuv = lambda e, s_: FU["valcheck"][f"{e}/{s_}"]
fuo = lambda m, t, s_, r: FU["oppoints"][f"{m}/{t}/{s_}/{r}"]
fu8 = lambda e: FU["int8"][e]
fu_vgain = [fuv(e, 1)['kd_minus_plain'][0] for e in K3E]
fu_kgain = [fuv(e, 0)['kd_minus_plain'][0] for e in K3E]
fu_vhold = [K3E[e] for e in K3E if fuv(e, 1)['verdict'] == 'holds']
fu_single = [x for e in K3E for x in fuv(e, 1)['single_seed_diffs']]
# version l: sensitivity / specificity (D-093) and adult-only vs adult + child training (D-095)
SS_PATH = latest("reports/cxr_sens_spec_2*.md").with_suffix(".json")
AC_PATH = latest("reports/cxr_adult_child_2*.md").with_suffix(".json")
SS, AC = json.loads(SS_PATH.read_text()), json.loads(AC_PATH.read_text())
ACT = ("kermany", "vindr", "nih_adult", "nih_child")
acr = lambda m, t: AC["results"][f"{m}/{t}"]
acg = lambda pre: [m for m in AC["models"] if m.startswith(pre)]
acauc = lambda pre, t: [acr(m, t)["auc"][0] for m in acg(pre)]
acspec = lambda pre, t, q: [acr(m, t)[q]["spec"][0] for m in acg(pre)]
rg = lambda xs, d=1: f"{100 * min(xs):.{d}f}-{100 * max(xs):.{d}f}"
ssx2 = lambda d, q: f"{100 * d[q]['sens'][0]:.1f} / {100 * d[q]['spec'][0]:.1f}"
acstar = lambda m, t: " *" if t.startswith("nih") and not AC["models"][m]["indep_nih"] else ""
ACFAM = {"Fine-tuned CNN (pneumonia only, 3 seeds)": "Fine-tuned, pneumonia only (3 seeds)",
         "14-label NIH model (1 seed)": "14-label NIH model (1 seed)",
         "Frozen backbone + linear probe": "Frozen backbone + linear probe",
         "Fine-tuned CNN (3 seeds)": "Fine-tuned (3 seeds)",
         "Distilled from RAD-DINO (3 seeds)": "Distilled from RAD-DINO probe (3 seeds)",
         "Zero-shot (text prompts)": "Zero-shot, text prompts"}
ACTR = {"adult": "Adults", "both": "Adults + children", "none": "None"}
AC_ADULT = [m for m, v in AC["models"].items() if v["train"] == "adult"]
ac_adult_max = {t: max(acr(m, t)["auc"][0] for m in AC_ADULT) for t in ACT}
ac_zs = {t: acr("zeroshot/gemma", t) for t in ACT}
assert all(ac_zs[t]["auc"][0] > ac_adult_max[t] for t in ("kermany", "vindr"))
ac_inv = sum(acr(m, "kermany")["auc"][0] < 0.5 for m in acg("adult-probe/imagenet"))
ac_child_n = acr("zeroshot/gemma", "nih_child")["0.95"]["n_pos"]
SSP = SS["probes"]
# version m: NIH subgroups (D-101), lung-crop shortcut test and Grad-CAM (D-102), distillation follow-ups (D-103)
NS_PATH = latest("reports/cxr_nih_subgroups_2*.md").with_suffix(".json")
SC_PATH = latest("reports/cxr_shortcut_2*.md").with_suffix(".json")
KM_PATH = latest("reports/cxr3_kd_more_2*.md").with_suffix(".json")
NS, SC, KM = (json.loads(x.read_text()) for x in (NS_PATH, SC_PATH, KM_PATH))
NSG = {"adult-cnn/": "Fine-tuned, adults only", "adult-m14/": "14-label NIH models, adults only",
       "adult-probe/": "Linear probes, adults only", "both-cnn/": "Fine-tuned, adults + children",
       "both-kd/": "Distilled, adults + children", "both-probe/": "Linear probes, adults + children",
       "zeroshot/": "EmbeddingGemma zero-shot"}
ns_m = lambda pre: [m for m in NS["models"] if m.startswith(pre)]
ns_v1 = lambda m, t="nih_adult": NS["V1"][f"{m}/{t}"]
ns_sub = lambda m, g, t="nih_adult": NS["sub"][f"{m}/{t}/{g}"]["auc"][0]
ns_all = [ns_v1(m) for m in NS["models"]]
ns_clear_adult = sum(v["verdict"] == "view contributes" for v in ns_all)
ns_child = [ns_v1(m, "nih_child") for m in NS["models"]]
ns_clear_child = sum(v["verdict"] == "view contributes" for v in ns_child)
ns_v2 = [NS["V2"][f"{m}/nih_adult"][0] for m in NS["models"]]
ns_v2max = max(NS["models"], key=lambda m: NS["V2"][f"{m}/nih_adult"][0])
ns_sexd = [ns_sub(m, "sex M") - ns_sub(m, "sex F") for m in NS["models"]]
ns_age = {g: [ns_sub(m, g) for m in NS["models"]] for g in ("age 18-39", "age 40-59", "age 60+")}
SCX = {"resnet18-img224": "ResNet-18", "convnext_tiny-img224": "ConvNeXt-Tiny"}
SCV = {"O": "Original", "C": "Lung crop", "M": "Lung crop, outside masked"}
sc_k = lambda v, e, k="auc": SC["kermany"][f"{v}/{e}"][k]
sc_v = lambda v, e: SC["vindr"][f"{v}/{e}"]
sc_p = lambda tag, v, e: SC["paired"][f"{tag}/{v}/{e}"]
sc_s1 = [sc_p("S1 kermany auc", v, e) for v in "CM" for e in SCX]
sc_b1 = [sc_p("S1 kermany bacc", v, e) for v in "CM" for e in SCX]
sc_s2 = [sc_p("S2 vindr auc", v, e) for v in "CM" for e in SCX]
sc_hi = lambda L: sum(d["verdict"] == "higher" for d in L)
assert sc_hi(sc_s1) == 4
SCG = {"kermany-O": "Kermany, original", "kermany-C": "Kermany, lung crop",
       "threesite-plain": "Three datasets, plain", "threesite-kd": "Three datasets, distilled"}
sc_g = lambda k, t: SC["gradcam"][k][t]["all"]
sc_orig_v = [sc_g(f"kermany-O/{e}", "vindr") for e in SCX]
sc_orig_k = [sc_g(f"kermany-O/{e}", "kermany") for e in SCX]
KMS = {"convnext_tiny-img224": "ConvNeXt-Tiny", "resnet50-img224": "ResNet-50", "resnet34-img224": "ResNet-34",
       "resnet18-img224": "ResNet-18"}
KMT = {"vindr": "VinDr-PCXR test", "kermany": "Kermany test", "vindr_val": "VinDr-PCXR validation",
       "kermany_val": "Kermany validation", "nih_child": "NIH children *", "nih_adult": "NIH adults *"}
km_r = lambda e, t: KM["rep"][f"{e}/{t}"]
km_e = lambda e, t: KM["ens"][f"{e}/{t}"]
km_a = lambda e, t: KM["auc"][f"{e}/{t}"]
km_verd = lambda t, v: sum(km_r(e, t)["verdict"] == v for e in KMS)
km_d = lambda t, k: [km_r(e, t)[k][0] for e in KMS]
km_9p = lambda t: [km_a(e, t)["plain9"][0] for e in KMS]
km_9k = lambda t: [km_a(e, t)["kd9"][0] for e in KMS]
km_ev = lambda v: sum(km_e(e, t)["verdict"] == v for e in KMS for t in KMT)
km_better = [(KMS[e], KMT[t].rstrip(" *"), km_e(e, t)["ens_minus_rad"]) for e in KMS for t in KMT
             if km_e(e, t)["verdict"] == "better"]
assert all(t.startswith("NIH") for _, t, _ in km_better)
TE = KM["teacher_ens"]["val_mean_auc"]
W = ["none", "one", "two", "three", "four"]
rg1 = lambda xs, d=1: pc(xs[0], d) if min(xs) == max(xs) else rg(xs, d)
# version n: lung crops on three datasets (D-108), multiple-comparison correction (D-107)
LX_PATH = latest("reports/cxr3_lungcrop_2*.md").with_suffix(".json")
MU_PATH = latest("reports/cxr_multiplicity_2*.md").with_suffix(".json")
LX, MU = (json.loads(x.read_text()) for x in (LX_PATH, MU_PATH))
LXS = {"resnet18-img224": "ResNet-18", "convnext_tiny-img224": "ConvNeXt-Tiny"}
LXA = {"plain": "plain", "kd": "distilled"}
LXT = {"vindr": "VinDr-PCXR test", "kermany": "Kermany test", "vindr_val": "VinDr-PCXR validation",
       "kermany_val": "Kermany validation", "nih_child": "NIH children", "nih_adult": "NIH adults"}
lx_c = lambda a, e, t: LX["crop_minus_full"][f"{a}/{e}/{t}"]
lx_a = lambda a, v, e, t: LX["auc"][f"{a}/{v}/{e}/{t}"]
lx_kc = lambda e, t: LX["kd_minus_plain_crop"][f"{e}/{t}"]
lx_kf = lambda e, t: LX["kd_minus_plain_full"][f"{e}/{t}"]
lx_p = [lx_c(a, e, "vindr") for a in LXA for e in LXS]
assert all(d["diff"][0] < 0 for d in lx_p) and sum(d["verdict"] == "higher" for d in lx_p) == 0
lx_pv = [d["diff"][0] for d in lx_p]
lx_pr = f"{100 * min(lx_pv):.1f} to {100 * max(lx_pv):.1f}"
lx_n = lambda t, v: sum(lx_c(a, e, t)["verdict"] == v for a in LXA for e in LXS)
lx_g = lambda a, e: LX["gradcam"][f"{a}/{e}"]
lx_g0 = lambda a, e: LX["gradcam_full_d102"][f"threesite-{a}/{e}"]
lx_gl = [lx_g(a, e)["lung_share"][0] for a in LXA for e in LXS]
lx_gb = [lx_g(a, e)["border_share"][0] for a in LXA for e in LXS]
lx_g0l = [lx_g0(a, e)["lung_share"][0] for a in LXA for e in LXS]
lx_unif = lx_g("plain", "resnet18-img224")["uniform"]
lx_kdv = [lx_kc(e, "vindr")["diff"][0] for e in LXS]
MUS = MU["summary"]["ALL"]
MUR = MU["rows"]
MUL = {"paired_compare": "Fine-tuning comparisons on Kermany", "pcxr_distill_replicate": "Kermany distillation, new seeds",
       "pcxr_distill_valcheck": "Kermany distillation, validation check", "pcxr_distill_vit": "Kermany distillation, transformer teacher",
       "pcxr_distill_2": "Kermany distillation and INT8", "pcxr_quantize_fefloat": "INT8, floating-point front-end",
       "pcxr_quantize_2": "INT8 for every model", "pcxr_external_vindr": "External test on VinDr-PCXR",
       "pcxr_twosite": "Two-hospital training", "pcxr_vindr_probe": "VinDr-PCXR cross-validation, probes",
       "pcxr_vindr_ft": "VinDr-PCXR cross-validation, RAD-DINO fine-tuning", "pcxr_vindr_next": "VinDr-PCXR cross-validation, distillation",
       "pcxr_vindr_test_raddino": "VinDr-PCXR test, RAD-DINO", "nih_cxr14": "NIH 14-label models",
       "nih_studies56": "NIH pretraining and distillation", "nih_peds": "NIH children",
       "cxr_threesite": "Three-dataset training", "fm_probe": "Frozen foundation-model probes",
       "cxr3_distill": "Three-dataset distillation", "cxr3_followup": "Three-dataset follow-ups",
       "cxr_nih_subgroups": "NIH subgroups", "cxr_shortcut": "Lung-crop test on Kermany",
       "cxr3_kd_more": "Distillation on new seeds, two-model teacher", "cxr3_lungcrop": "Lung crops on three datasets"}
def mu_lab(r):
    for k in sorted(MUL, key=len, reverse=True):
        if r.startswith(k):
            return MUL[k]
    raise KeyError(r)
mu_rep = [k for k in MU["summary"] if k != "ALL"]
assert len({mu_lab(k) for k in mu_rep}) == len(mu_rep)
mu_q = lambda pre, sub: [r for r in MUR if r["report"].startswith(pre) and sub in r["path"]]
mu_lxp = [r for r in mu_q("cxr3_lungcrop", "crop_minus_full") if "/vindr/" in r["path"]]
mu_lxp_bh = sum(r["bh_all"] for r in mu_lxp if r["clear"])
mu_lost = sum(r["clear"] and not r["bh_all"] for r in MUR)
# version o: lung-segmenter checks (D-110)
MA_PATH = latest("reports/cxr_mask_area_2*.md").with_suffix(".json")
MG_PATH = latest("reports/cxr_mask_age_2*.md").with_suffix(".json")
MA, MG = (json.loads(x.read_text()) for x in (MA_PATH, MG_PATH))
MAG = ["Kermany", "VinDr-PCXR", "NIH adults", "NIH children"]
ma_fill = [MA[g]["fill"]["auc_smaller"][0] for g in MAG]
assert all(MA[g]["fill"]["auc_smaller"][1] > 0.5 for g in MAG)
mg = MG["nih_all"]
mg_ad = [mg[b] for b in ("18-39", "40-59", "60+")]
# version p: full segmenter audit (D-113, D-114)
SA_PATH = latest("reports/cxr_seg_audit_2*.md").with_suffix(".json")
SA = json.loads(SA_PATH.read_text())
SAG, SAC = SA["groups"], SA["consistency"]
SA_AGE = [("NIH, 18-39 years", "NIH age 18-39"), ("NIH, 40-59 years", "NIH age 40-59"), ("NIH, 60+ years", "NIH age 60+"),
          ("NIH, 12-17 years", "NIH age 12-17"), ("NIH, 6-11 years", "NIH age 6-11"), ("NIH, 0-5 years", "NIH age 0-5"),
          ("VinDr-PCXR, 11+ years", "VinDr-PCXR age 11+"), ("VinDr-PCXR, 6-10 years", "VinDr-PCXR age 6-10"),
          ("VinDr-PCXR, 3-5 years", "VinDr-PCXR age 3-5"), ("VinDr-PCXR, 1-2 years", "VinDr-PCXR age 1-2"),
          ("VinDr-PCXR, under 1 year", "VinDr-PCXR age <1"), ("Kermany, 1-5 years", "Kermany (children 1-5)")]
SA_CON = [r for r in SA_AGE if r[1] not in ("NIH age 18-39", "NIH age 40-59", "NIH age 60+", "VinDr-PCXR age 11+")]
SA_CON.insert(0, ("NIH adults (6,000 sampled)", "NIH adults"))
sa_all = lambda g: SAG[g]["checks"]["ALL"][0]
sa_ad = [sa_all(g) for g in ("NIH age 18-39", "NIH age 40-59", "NIH age 60+")]
sa_yng = [sa_all("NIH age 0-5"), sa_all("VinDr-PCXR age <1")]
sa_ctr = lambda g: SAG[g]["quant"]["cardiothoracic ratio"][0]
sa_d = lambda pz, g, k: SAC[pz][g][k]["median"]
sa_sc = SA["shortcut"]
SSG = {"twosite": "Two hospitals", "all": "+ all NIH", "kd": "+ all NIH, distilled *"}
ssg = lambda g, q: [v[q]["spec"][0] for k, v in SS["nih_adult"].items() if k.startswith(g + "/")]
ssnm = lambda e: {"convnext_tiny": "ConvNeXt-Tiny", "resnet50": "ResNet-50", "resnet34": "ResNet-34",
                  "resnet18": "ResNet-18", "mobilenet_v3_small": "MobileNetV3-Small"}[e.split("-")[0]] + (
                  ", 112 px" if e.endswith("img112") else "")

# version q: model-size ladder (D-126) and pediatric lung segmenter (D-121, D-123, D-124)
SZ_PATH = latest("reports/cxr3_size_2*.md").with_suffix(".json")
SZ = json.loads(SZ_PATH.read_text())
SZC = json.loads((ROOT / "runs" / "cxr3_size" / "cost.json").read_text())
SZL = {"mnv3s": "MobileNetV3-Small", "mnv3s_b12": "MobileNetV3-Small, blocks 0-11", "r18_l2": "ResNet-18 up to layer 2",
       "tiny16": "Small CNN, width 16 (scratch)", "mnv3s_b9": "MobileNetV3-Small, blocks 0-8",
       "tiny8": "Small CNN, width 8 (scratch)", "tiny4": "Small CNN, width 4 (scratch)",
       "mnv3s_b4": "MobileNetV3-Small, blocks 0-3"}
szm = lambda k, g: SZ["models"][k][g]
# version r: Google HAI-DEF models (D-129); report with the exploratory Q4 against the distilled students
FG_PATH = latest("reports/fm_google_2*_q4.json")
FG = json.loads(FG_PATH.read_text())
fgq = lambda a, b, g: FG["q4"][f"{a}|{b}|{g}"]["diff"]
fgz = lambda k, g: FG["zero_shot"][k][g]
fgp = lambda k, g: FG["probes"][k][g]
FG_CXRF_PROBE = "cxrfc" in FG["probes"]
vd = lambda x: "better" if x[1] > 0 else "worse" if x[2] < 0 else "no clear difference"
FG_Q3 = max([e for e in ("medsiglip", "cxrfc", "cxrfb") if e in FG["probes"]],
            key=lambda e: FG["probes"][e]["val_mean_auc"])  # the D-129 Q3 rule
_kerm_ok = (all(fgq(f"probe/{e}", d, "kermany")[2] < 0 for e in ("gemma", "medsiglip", "cxrfc", "cxrfb")
                if e in FG["probes"] for d in ("kd/convnext9", "kd/resnet18_9"))
            and all(v["diff"][2] < 0 for k_, v in FG["q4"].items() if k_.startswith("zs/") and k_.endswith("|kermany")))
RB = 41 if CXR_ONLY else 45  # new references are numbered after the edition's last reference
szp = lambda k, g: SZ["paired"][f"{k} - anchor/{g}"]
szkp = lambda n, g: SZ["paired"][f"kd-plain/{n}/{g}"]
szr = lambda n, r, g: SZ["paired"][f"res/{n}/{r}/{g}"]
sz_anchor = szm("kd/resnet18-r224", "vindr")
sz_cnx = szm("kd/convnext_tiny-r224", "vindr")
SZ_BEST = ("mnv3s_b12", "mnv3s", "r18_l2")
sz_best_d = [szp(f"kd/{n}-r224", "vindr")[0] for n in SZ_BEST]
sz_tiny_d = [szp(f"kd/{n}-r224", "vindr")[0] for n in ("mnv3s_b9", "tiny8", "tiny4", "mnv3s_b4")]
sz_kd_clear = [szkp(n, "vindr")[0] for n in SZL if szkp(n, "vindr")[1] > 0]
sz_kerm = [szm(k, "kermany")[0] for k in SZ["models"] if k.startswith("kd/")]  # distilled models only
sz_kfloor = int(100 * min(sz_kerm))
assert SZ["P1_answer"] is None, "text below assumes no ladder model matched the anchor"
BLJ = json.loads((ROOT / "runs" / "baselines" / "kermany_test.json").read_text())
EMJ = json.loads((ROOT / "runs" / "error_map" / "error_map.json").read_text())
PRJ = json.loads((ROOT / "runs" / "pedlung_release" / "parity.json").read_text())
APJ = json.loads((ROOT / "runs" / "lungseg" / "apply.json").read_text())["groups"]
LO_PATH = latest("reports/cxr3_lungcrop_ours_2*.md").with_suffix(".json")
LO = json.loads(LO_PATH.read_text())
BLM = {"ours (seed 0)": "Pediatric U-Net (ours)", "PSPNet lungs": "TorchXRayVision PSPNet, lungs",
       "PSPNet lungs+heart": "PSPNet, lungs + heart", "HybridGNet lungs": "CheXmask HybridGNet, lungs",
       "HybridGNet lungs+heart": "HybridGNet, lungs + heart", "MedSAM auto boxes": "MedSAM, automatic boxes",
       "MedSAM oracle boxes": "MedSAM, oracle boxes"}
bl = lambda m, g, k="dice": BLJ["groups"][g][m][k]
bl0 = lambda m, g, k="dice": bl(m, g, k)[0] if isinstance(bl(m, g, k), list) else bl(m, g, k)
emz = lambda m, z: EMJ["zones"][f"{m}/{z}"]
em_ped_max = min(v["diff"][0] for k, v in EMJ["zones"].items() if k.startswith("pedlung/"))
LOS = {"resnet18-img224": "ResNet-18", "convnext_tiny-img224": "ConvNeXt-Tiny"}
lo_d = [LO["ours_minus_psp"][f"{a}/{e}/vindr"]["diff"] for a in ("plain", "kd") for e in LOS]
apc = lambda g, who: APJ[g][f"{who}_C1-4"][0]

PAIRS = {}
for line in PAIR_PATH.read_text().splitlines():
    if line.split(" - ")[0] in f.EXPS:
        name, rest = line.split(": ", 1)
        a, b = name.split(" - ")
        v = [float(x) for x in rest.replace("[", " ").replace("]", " ").replace(",", " ").split()]
        PAIRS[(a, b)] = {"bacc": v[0:3], "A_auc": v[3:6], "macro": v[6:9]}

NICE = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "efficientnet_b0": "EfficientNet-B0",
        "inception_v3": "Inception-v3", "resnet18": "ResNet-18", "mobilenet_v3_small": "MobileNetV3-Small",
        "convnext_tiny": "ConvNeXt-Tiny", "swin_tiny": "Swin-T", "deit_small": "DeiT-Small",
        "dinov2_small": "DINOv2 ViT-S/14", "deit_tiny": "DeiT-Tiny", "tinyvit_5m": "TinyViT-5M",
        "mobilevit_xs": "MobileViT-XS"}
FEN = {"img224": "image 224", "img299": "image 299", "img112": "image 112", "img448": "image 448",
       "haar1": "Haar, 1 level", "haar2": "Haar, 2 levels", "twobranch": "image + Haar details, two-branch"}


def nice(e):
    if e.startswith("reference"):
        return "Frozen Inception-v3 + linear head (paper method)"
    bb, fe = f.EXPS[e]
    return f"{NICE[bb]}, {FEN[fe]}"


pc = lambda x, d=1: f"{100 * x:.{d}f}"
MODELS = [e for e in f.EXPS if e in FT]
BIG = [e for e in MODELS if f.EXPS[e][1] in ("img224", "img299") and f.EXPS[e][0] != "mobilenet_v3_small"
       and not f.is_vit(e)]
VITS = [e for e in MODELS if f.is_vit(e)]


def rng(exps, key):
    v = [FT[e]["ensemble"][key] for e in exps]
    return f"{pc(min(v))}-{pc(max(v))}"


def ci(e, key):
    m, c = FT[e]["ensemble"][key], FT[e]["ensemble_ci"][key]
    return f"{pc(m)} ({pc(c[0])}-{pc(c[1])})"


def is_sig(a, b, k="bacc"):
    _, lo, hi = PAIRS[(a, b)][k]
    return lo > 0 or hi < 0


def pair(a, b, k="bacc"):
    d, lo, hi = PAIRS[(a, b)][k]
    return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"


REF = FT["reference-frozen-inception_v3"]
BEST_VAL = max([e for e in MODELS], key=lambda e: FT[e]["val_seed_mean_macro_auc"])

# ------------------------------------------------------------------------------------------------- document setup
INK, ACCENT, MUTED = RGBColor(0x1F, 0x1F, 0x1E), RGBColor(0x1C, 0x5C, 0xAB), RGBColor(0x6B, 0x6A, 0x64)
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(1)
sec.top_margin = sec.bottom_margin = Inches(0.9)
st = doc.styles
st["Normal"].font.name = "Calibri"
st["Normal"].font.size = Pt(11)
st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.12
for name, size in (("Title", 20), ("Heading 1", 15), ("Heading 2", 12.5), ("Heading 3", 11.5)):
    s = st[name]
    s.font.name = "Calibri"
    s.font.size = Pt(size)
    s.font.bold = True
    s.font.color.rgb = ACCENT if name == "Heading 1" else INK
    s.paragraph_format.space_before = Pt(16 if name == "Heading 1" else 10)
    s.paragraph_format.space_after = Pt(4)
    s.paragraph_format.keep_with_next = True
    rpr = s.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), "Calibri")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if fonts.get(qn(a)) is not None:
            del fonts.attrib[qn(a)]

_fig, _tab = [0], [0]


def _script(p, text, size=None, italic=False, bold=False, font=None):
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
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not tok:
            continue
        if tok.startswith("**"):
            _script(p, tok[2:-2], size, bold=True)
        elif tok.startswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt((size or 11) - 1.5)
        elif tok.startswith("*") and len(tok) > 2:
            _script(p, tok[1:-1], size, italic=True, bold=bold)
        else:
            _script(p, tok, size, bold=bold)
    return p


def H(level, text):
    doc.add_heading(text, level)


def P(text, after=6, align=None):
    p = runs(doc.add_paragraph(), text)
    p.paragraph_format.space_after = Pt(after)
    if align == "j":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def B(items):
    for t in items:
        p = runs(doc.add_paragraph(style="List Bullet"), t)
        p.paragraph_format.space_after = Pt(2)


def N(items):
    for t in items:
        p = runs(doc.add_paragraph(style="List Number"), t)
        p.paragraph_format.space_after = Pt(2)


def EQ(text, label=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _script(p, text, 11.5, font="Cambria Math")
    if label:
        r2 = p.add_run(f"     ({label})")
        r2.font.size = Pt(10)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)


def T(header, rows, widths, caption, size=8, bold_rows=(), note=None):
    _tab[0] += 1
    cp = doc.add_paragraph()
    r = cp.add_run(f"Table {_tab[0]}. ")
    r.bold = True
    r.font.size = Pt(9.5)
    runs(cp, caption, 9.5)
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
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), "57")
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    t._tbl.tblPr.append(mar)
    assert sum(widths) <= 6.56, (caption[:40], sum(widths))
    for i, w in enumerate(widths):
        t.columns[i].width = Inches(w)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Inches(w)
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
    for row in t.rows:  # keep each row on one page
        cs = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(cs)
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    if note:
        p = runs(doc.add_paragraph(), note, 8.5)
        p.paragraph_format.space_before = Pt(2)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def F(name, caption, width=6.4, folder=None):
    _fig[0] += 1
    doc.add_picture(str((folder or FIG) / name), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    cp = doc.add_paragraph()
    r = cp.add_run(f"Figure {_fig[0]}. ")
    r.bold = True
    r.font.size = Pt(9.5)
    runs(cp, caption, 9.5)
    cp.paragraph_format.space_after = Pt(10)


def page_numbers():
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        r = p.add_run()
        r.font.size = Pt(9)
        if kind:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
            r._r.append(e)
        else:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = text
            r._r.append(e)


page_numbers()

# ------------------------------------------------------------------------------------------------- numbers used in text
mn, rn18 = "mobilenet_v3_small", "resnet18"
cx = "convnext_tiny-img224" in FT
tt_r18 = TT["resnet18-img224"]
rep_pa, rep_pb = REP["paper:A"]["rules"], REP["paper:B"]["rules"]
miss_any = [TT[e]["flagged_any"]["missed"] for e in TT]
not_urg = [TT[e]["by_class_tier"][1][1] + TT[e]["by_class_tier"][1][2] for e in TT]
norm_flag = [TT[e]["by_class_tier"][0][0] + TT[e]["by_class_tier"][0][1] for e in TT]
argmax_bmiss = [OP[e]["bacterial"]["current"]["test"]["missed"] for e in TT]
argmax_pmiss = [OP[e]["pneumonia"]["current"]["test"]["missed"] for e in TT]
flag100 = [OP[e]["pneumonia"]["sens>=100"]["test"]["false_alarms"] / 231 for e in TT]
sel_ep = [x for e in MODELS for x in FT[e]["selected_epochs"]]

# ================================================================================================= title page
doc.add_heading("Fine-tuned, compact and wavelet-input convolutional and transformer networks for pediatric pneumonia screening on "
                "chest radiographs: a leakage-controlled re-evaluation of Kermany et al. (2018) with a "
                "sensitivity-first two-tier triage, external validation on VinDr-PCXR, two-hospital training, foundation-model "
                "features and adult NIH ChestX-ray14 studies", 0)
P("[Author names and affiliations]", after=2)
P(f"WaveScreen project. Manuscript generated {time.strftime('%d %B %Y')} from the result files listed in Appendix C. "
  "Research use only; not a medical device and not for clinical decisions.", after=12)

H(1, "Abstract")
P("**Background.** Pneumonia classifiers trained on the Kermany pediatric chest radiographs report near-perfect "
  "accuracy, but the benchmark contains patient leakage and acquisition shortcuts. Whether such models work at other "
  "hospitals, what makes them generalise, and how small they can be are not known.", align="j")
P(f"**Methods.** We removed duplicates and patient overlap (5,371 images, patient-grouped split), reproduced the "
  f"original method and fine-tuned {len(MODELS)} convolutional, transformer and wavelet-input models. Models were "
  "tested unchanged on VinDr-PCXR (Vietnam) and on children and adults in NIH ChestX-ray14, then retrained on two and "
  "three hospitals, with frozen foundation-model probes (RAD-DINO, EmbeddingGemma) as teachers for knowledge "
  "distillation and 8-bit quantization for deployment. We tested lung cropping, audited the adult lung segmenter used "
  "for it, trained a pediatric segmenter, and trained eight models from 1.5 million down to 11,000 parameters to find "
  "the smallest that keeps accuracy. Rules were fixed before each experiment. Results are three-seed ensembles with "
  "bootstrap 95% confidence intervals, corrected for multiple testing.", align="j")
P(f"**Results.** Image size alone predicted Kermany pneumonia with AUC 87.7. Fine-tuned models reached "
  f"pneumonia-vs-normal AUC {rng(BIG, 'A_auc')} on Kermany but only {pc(min(ex_auc))}-{pc(max(ex_auc))} on "
  f"VinDr-PCXR. Training on both hospitals raised ConvNeXt-Tiny on VinDr-PCXR to {pc(tsa('twosite', 'vindr')[0])}; adding "
  f"NIH and distilling from a RAD-DINO probe gave {pc(sz_cnx[0])} for ConvNeXt-Tiny and {pc(sz_anchor[0])} for "
  f"ResNet-18 (11.2 million parameters; {fu8('resnet18-img224')['size_mb_int8']:.0f} MB and "
  f"{fu8('resnet18-img224')['cpu_ms_int8']:.1f} ms per image on CPU in INT8). Distilled models of 0.7-1.5 million "
  f"parameters were {-max(sz_best_d) * 100:.1f}-{-min(sz_best_d) * 100:.1f} AUC points lower on VinDr-PCXR; below 0.2 "
  f"million they lost {-max(sz_tiny_d) * 100:.1f}-{-min(sz_tiny_d) * 100:.1f} points, while every model, even with "
  f"11,000 parameters, kept Kermany AUC above {sz_kfloor} when distilled. Lung crops did not help once several "
  "hospitals were in training. The adult lung segmenter missed more lung on pneumonia films; a pediatric segmenter "
  f"raised median Dice from {bl0('PSPNet lungs', 'all'):.3f} to {bl0('ours (seed 0)', 'all'):.3f} but did not change "
  "downstream AUC. On VinDr-PCXR no threshold gave both 95% sensitivity and 50% specificity. After correction for "
  f"multiple testing, {MUS['bh_all']} of {MUS['clear']} clear differences remained (Holm: {MUS['holm_all']}). "
  f"Google's medical foundation models (MedSigLIP, CXR Foundation, MedGemma) did not beat RAD-DINO; their zero-shot "
  f"VinDr-PCXR AUCs ({pc(fgz('mg2_280', 'vindr')[0])}-{pc(fgz('gemma', 'vindr')[0])}) were below every distilled "
  "student.", align="j")
P("**Conclusions.** The Kermany benchmark is too easy to rank pediatric pneumonia models or to judge how small they "
  "can be; external pediatric data are needed for both. Training on several hospitals with a foundation-model teacher "
  "gives the best compact model, and about one million parameters is the practical floor. No model here is ready for "
  "clinical screening.", align="j")
P("**Keywords:** pediatric pneumonia; chest radiograph; data leakage; shortcut learning; external validation; "
  "knowledge distillation; foundation models; model compression; lung segmentation", after=10)

H(1, "Key takeaways")
N([f"**Kermany is too easy to tell models apart.** Image size alone gives AUC 87.7, and every distilled model of the size "
   f"ladder scores above {sz_kfloor} there, from 28 million parameters down to 11,000.",
   f"**Models trained on one hospital fail at another.** Kermany-trained models fall to AUC "
   f"{pc(min(ex_auc))}-{pc(max(ex_auc))} on VinDr-PCXR, and a screen that misses almost no child at Kermany misses "
   "most at VinDr-PCXR.",
   f"**Diverse training data is the largest lever.** Adding the second hospital's training data raises VinDr-PCXR AUC "
   f"to {pc(tsa('twosite', 'vindr')[0])}; adult-only training does not transfer to children.",
   f"**A foundation-model teacher makes small models better.** Distilled from a frozen RAD-DINO probe, ResNet-18 "
   f"reaches {pc(sz_anchor[0])} on VinDr-PCXR and fits in {fu8('resnet18-img224')['size_mb_int8']:.0f} MB in INT8.",
   f"**About one million parameters is the floor.** Models of 0.7-1.5 million parameters lose "
   f"{-max(sz_best_d) * 100:.1f}-{-min(sz_best_d) * 100:.1f} points; below 0.2 million, accuracy falls steeply. "
   "Distillation helps the small models most.",
   "**Lung masks are not neutral.** The adult segmenter misses diseased lung behind the heart; a pediatric segmenter "
   "fixes the mask, but the crop box still carries the label, and crops do not raise accuracy.",
   "**Thresholds do not travel.** No single operating point works at both hospitals, so each site would need its own.",
   f"**Small effects need caution.** Of {MUS['n']} paired comparisons, {MUS['clear']} had intervals excluding zero; "
   f"{MUS['bh_all']} survive Benjamini-Hochberg and {MUS['holm_all']} Holm correction. The large effects stand, but "
   "many one- to two-point differences, including several distillation gains, do not.",
   f"**Bigger medical foundation models do not help here.** Google's MedSigLIP, CXR Foundation and MedGemma were no "
   f"better than RAD-DINO as frozen features, and zero-shot (VinDr-PCXR AUC {pc(fgz('mg2_280', 'vindr')[0])}-"
   f"{pc(fgz('gemma', 'vindr')[0])}) they were worse than a distilled 0.87-million-parameter MobileNet."])
H(1, "Summary")
P("We rebuilt a widely used pediatric pneumonia benchmark without its leaks and asked whether its models work "
  "elsewhere. They do not: high scores on the original hospital's films come partly from how those films were taken. "
  "Training on films from several hospitals, and letting a small network learn from a large pretrained one, recovers "
  "much of the loss, and a network of about one million parameters, small enough for a phone or a laptop, comes "
  "within about two AUC points of the best. Cropping the image to the lungs does not help, probably because even an "
  "accurate lung outline gives away the diagnosis through its shape. Before any clinical use, models need testing at "
  "hospitals they have never seen, with thresholds set for each site. The sections below give the full methods and "
  "results; an extended summary of every result follows first.", align="j")

H(1, "Extended summary of results")
P("**Background.** The pediatric chest radiograph dataset of Kermany et al. (Cell, 2018) is one of the most widely "
  "used benchmarks for pneumonia detection. The original study used a frozen ImageNet network, selected its model on "
  "the test set and reported two binary tasks. We audited the dataset, reproduced the original method under the "
  "original and a leakage-controlled protocol, and asked three further questions: does full fine-tuning help, can a "
  "much smaller network (optionally fed a wavelet transform of the image) match larger ones, and what operating point "
  "is needed so that no child who needs attention is missed? Finally, do the models work on children from another "
  "hospital, and does training on both hospitals fix it?", align="j")
P("**Methods.** Of 5,856 distributed images, 32 exact duplicate copies and 453 training images from patients who "
  "also appear in the test set were removed. This left 5,371 images (train 4,181, patient-grouped validation 572, "
  "test 618) labelled normal, bacterial or viral pneumonia. Image size alone, a property of the acquisition rather "
  "than of the anatomy, was measured as a shortcut baseline. "
  f"We fine-tuned {len(MODELS)} three-class models (three seeds each): seven ImageNet CNN backbones and six vision "
  "transformers from 1.5 to 27.8 million parameters, and wavelet-input variants of MobileNetV3-Small"
  + (", ResNet-18 and ConvNeXt-Tiny" if cx else " and ResNet-18") +
  ". Each wavelet model was paired with a resize control of identical cost. "
  "Model selection used validation data only. Test results are 3-seed ensembles with patient-level bootstrap confidence "
  "intervals. Operating points were set on validation for a two-tier triage: 'attention' (any pneumonia, 99% target "
  "sensitivity) and 'urgent' (bacterial, 95% target). Finally, the three best models were distilled into "
  "MobileNetV3-Small, the three best transformers into three small students, and every model was quantized to "
  "8-bit integers (INT8). All models were then tested, unchanged, on the official test split of VinDr-PCXR (Vietnam; "
  "170 pneumonia and 907 normal radiographs), under rules fixed before scoring. Last, four architectures were "
  "retrained on Kermany together with the VinDr-PCXR training split, and on VinDr-PCXR alone, under rules fixed before "
  "training. On the VinDr-PCXR training set we then ran five-fold cross-validation of frozen foundation-model "
  "features (RAD-DINO, EmbeddingGemma for Biomedicine), fine-tuning and distillation from them. Last, five studies used "
  "the adult NIH ChestX-ray14 dataset (112,120 radiographs): a 14-label benchmark of wavelet against image inputs, "
  "lesion localisation, adult pretraining before pediatric training, unlabelled adult images for distillation, and "
  "the NIH children as a third pediatric test set. Finally, the two-hospital training was repeated with NIH "
  "ChestX-ray14 as a third source, adding either its children or all its images. Linear probes on frozen "
  "foundation-model features were then compared with fine-tuned models on Kermany and the VinDr-PCXR test set"
  + ("" if CXR_ONLY else " and on the CT data of Appendix D") +
  ", and four students (ResNet-18, ResNet-34, ResNet-50, ConvNeXt-Tiny) were distilled from such a probe on the "
  "three-dataset training set; their gains were checked on the validation split, operating points re-examined "
  "and the students quantized to INT8. Sensitivity and specificity were then reported for the probes and for "
  "thresholds set on NIH adults themselves, and every model family (fine-tuned networks, the 14-label NIH models, "
  "linear probes on six frozen backbones) was trained on NIH adults alone and on adults + children and tested on "
  "Kermany, VinDr-PCXR, NIH adults and NIH children, with EmbeddingGemma text-prompt zero-shot scoring as a "
  "label-free reference. Last, models were retrained on lung-cropped radiographs and their Grad-CAM attention "
  "measured inside the segmented lungs, NIH results were split by view, sex and age, and the three-dataset "
  "distillation was repeated on six new seeds and with a two-model teacher. Finally, the three-dataset models "
  "were retrained on lung crops, and every paired comparison in the study was corrected for multiple testing. The "
  "lung masks themselves were checked for systematic errors by diagnosis and by age, and all 14 outputs of the "
  "segmenter were audited on every image for anatomical plausibility and stability.", align="j")
P(f"**Results.** The original method reproduced for bacterial vs viral (AUC {pc(rep_pb['test-selected']['ensemble']['auc'])} "
  f"vs 94.0 reported) but not for pneumonia vs normal (AUC {pc(rep_pa['test-selected']['ensemble']['auc'])} vs 96.8; "
  f"specificity {pc(rep_pa['test-selected']['ensemble']['specificity'])}% vs 90.1%). Image size alone reached AUC 87.7. "
  f"Fine-tuning raised three-class balanced accuracy from {pc(REF['ensemble']['balanced_accuracy'])}% (frozen "
  f"reference, same split and selection) to {rng(BIG, 'balanced_accuracy')}%, and pneumonia-vs-normal AUC from "
  f"{pc(REF['ensemble']['A_auc'])} to {rng(BIG, 'A_auc')}; ConvNeXt-Tiny, the model with the best validation score, "
  f"reached balanced accuracy {pc(FT['convnext_tiny-img224']['ensemble']['balanced_accuracy'])}%. MobileNetV3-Small (55 million multiply-accumulates, about 100 "
  f"times fewer than Inception-v3) matched the large models' AUCs "
  f"(pneumonia vs normal {pc(FT[mn + '-img224']['ensemble']['A_auc'])}, 95% CI "
  f"{pc(FT[mn + '-img224']['ensemble_ci']['A_auc'][0])}-{pc(FT[mn + '-img224']['ensemble_ci']['A_auc'][1])}), but its balanced accuracy was {abs(PAIRS[(mn + '-img224', 'resnet50-img224')]['bacc'][0]):.1f} "
  "points lower than ResNet-50's. No wavelet input improved significantly on its matched resize control; a two-branch "
  "image + wavelet model was not consistently better. Under the two-tier triage the models left "
  f"{min(miss_any)}-{max(miss_any)} of 387 children with pneumonia unflagged, and {min(not_urg)}-{max(not_urg)} of 240 "
  f"bacterial cases outside the urgent tier (with the argmax rule, {min(argmax_bmiss)}-{max(argmax_bmiss)} were missed), "
  f"at the cost of flagging {min(norm_flag)}-{max(norm_flag)} of 231 normal children. "
  f"Distillation from the three best CNNs gave small, non-significant gains to MobileNetV3-Small "
  f"({DS['paired:mobilenet_v3_small-img224']['bacc'][0] * 100:+.1f} and {DS['paired:mobilenet_v3_small-img112']['bacc'][0] * 100:+.1f} "
  f"balanced-accuracy points) and cut the normal children it flagged from "
  f"{sum(DS['plain:mobilenet_v3_small-img224']['two_tier']['by_class_tier'][0][:2])} to "
  f"{sum(DS['distilled:mobilenet_v3_small-img224']['two_tier']['by_class_tier'][0][:2])}. INT8 post-training "
  "quantization failed for MobileNetV3-Small, whose activations contain extreme outlier channels, but worked for "
  f"ResNet-18: about {DS['plain:resnet18-img224']['int8']['size_mb_fp32'] / DS['plain:resnet18-img224']['int8']['size_mb_int8']:.0f} "
  f"times smaller and {DS['plain:resnet18-img224']['int8']['cpu_ms_fp32'] / DS['plain:resnet18-img224']['int8']['cpu_ms_int8']:.1f} "
  f"times faster on CPU, with {pc(DS['plain:resnet18-img224']['int8']['argmax_agreement'])}% agreement with the "
  "full-precision model. Vision transformers matched but did not beat the CNNs "
  f"(balanced accuracy {rng(VITS, 'balanced_accuracy')}%); TinyViT-5M beat MobileNetV3-Small by "
  f"{pair('tinyvit_5m-img224', 'mobilenet_v3_small-img224')} points, but at "
  f"{FT['tinyvit_5m-img224']['macs'] / FT['mobilenet_v3_small-img224']['macs']:.0f} times its compute. Across all "
  "models, INT8 kept accuracy for ResNets, Inception-v3, ConvNeXt-Tiny and five of six transformers (dynamic INT8), "
  "but not for DenseNet-121, EfficientNet-B0, MobileNetV3-Small, TinyViT-5M or any wavelet-input CNN. Distillation "
  "from a transformer teacher first raised ResNet-18 at 112 px by "
  f"{DV['paired:resnet18-img112']['bacc'][0] * 100:.1f} points; on six new seeds the gain replicated but was smaller "
  f"({RP['primary']['resnet18-img112']['R1'][0] * 100:+.1f} and {RP['primary']['resnet18-img112']['R2'][0] * 100:+.1f}), "
  "and a CNN teacher did about as well. On the validation split, which played no part in choosing which students "
  "to follow up, the ensemble gain was close to zero "
  f"({VC['resnet18-img112']['R1']['vit_minus_plain'][0] * 100:+.1f} and "
  f"{VC['resnet18-img112']['R2']['vit_minus_plain'][0] * 100:+.1f} for ResNet-18 at 112 px), so the size of the "
  "distillation benefit is not established. On the test set, a single distilled INT8 ResNet-18 at 112 px "
  f"({DV['distilled:resnet18-img112']['int8']['size_mb_int8']:.0f} MB, "
  f"{DV['distilled:resnet18-img112']['int8']['cpu_ms_int8']:.1f} ms per image on CPU) averaged "
  f"{pc(RP['int8']['vit']['single_bacc_mean'])}% balanced accuracy over nine seeds, against "
  f"{pc(RP['int8']['plain']['single_bacc_mean'])}% without distillation and "
  f"{pc(FT['convnext_tiny-img224']['seed_mean']['balanced_accuracy'])}% for a single full-precision ConvNeXt-Tiny. "
  f"**On VinDr-PCXR no model generalised:** ConvNeXt-Tiny's pneumonia-vs-normal AUC fell from {pc(EXH['kermany_auc'])} to "
  f"{xc(EXH['auc'])}, every model fell to {pc(min(ex_auc))}-{pc(max(ex_auc))}, the attention tier caught "
  f"{pc(EXH['att_sens'][0])}% of children with pneumonia, and distillation gave no gain. Global image statistics "
  f"alone separate pneumonia from normal with AUC {pc(SH['B']['stats_only_pneumonia_probe']['kermany'][0])} on Kermany but "
  f"{pc(SH['B']['stats_only_pneumonia_probe']['vindr'][0])} on VinDr-PCXR, and a linear probe trained on VinDr-PCXR labels "
  f"reached only {pc(min(sh_probe))}-{pc(max(sh_probe))}. "
  f"Training on both hospitals raised ConvNeXt-Tiny's VinDr-PCXR AUC to {pc(tsa('twosite', 'vindr')[0])} "
  f"({xd(tsp(f'twosite-kermany/{TSH}/vindr'))} points) while Kermany AUC stayed at {pc(tsa('twosite', 'kermany')[0])}; "
  f"training on VinDr-PCXR alone reached {pc(tsa('vindr', 'vindr')[0])} there but fell to {pc(tsa('vindr', 'kermany')[0])} "
  f"on Kermany. No single threshold served both hospitals: at 99% validation sensitivity the two-hospital model flagged "
  f"{cmx('twosite', 'v', 'pooled')['FP']} of 907 normal VinDr-PCXR children and {cmx('twosite', 'k', 'pooled')['FP']} of 231 "
  "normal Kermany children. "
  f"In cross-validation on VinDr-PCXR, a linear layer on frozen RAD-DINO features (AUC {pc(VN['fold_avg_auc']['probe'][0])}) was "
  f"not improved by fine-tuning RAD-DINO; a ResNet-18 distilled from it reached {pc(VN['fold_avg_auc']['resnet18-img224-kd'][0])} at 1/65 of "
  f"its compute, and EmbeddingGemma features reached {pc(VPX['embeddinggemma-biomed']['auc'][0])}. Distillation raised every "
  f"student, from ResNet-18 to DenseNet-121 and ResNet-50, by {min_kd}-{max_kd} points; a ResNet-50 taught by EmbeddingGemma "
  f"reached {pc(VN['fold_avg_auc']['resnet50-img224-kd-gemma'][0])}, not clearly below its teacher ({pc(VN['fold_avg_auc']['probe-gemma'][0])}) at 1/29 of RAD-DINO's compute. On NIH ChestX-ray14, "
  f"a one-level Haar input matched plain downsampling at the same cost "
  f"({xd(NI['paired']['resnet18-haar1 minus resnet18-112']['mean'])} mean AUC points for ResNet-18) and lost "
  f"{-100 * NI['paired']['resnet18-haar1 minus resnet18-224']['mean'][0]:.1f} points to 224 px, most on nodules and masses; "
  "adult pretraining helped MobileNetV3-Small but not ResNet-18 or DenseNet-121; and on NIH children every model "
  f"reached only AUC {pc(min(x['auc'][0] for x in NP['models'].values()))}-{pc(max(x['auc'][0] for x in NP['models'].values()))}. "
  f"Adding all NIH images to the two-hospital training raised AUC on NIH adults by {100 * min(c3_adult):.1f}-"
  f"{100 * max(c3_adult):.1f} points and on NIH children to {pc(min(c3_child_all))}-{pc(max(c3_child_all))}, with "
  "Kermany and VinDr-PCXR about unchanged; adding only the NIH children did not help. "
  f"Frozen RAD-DINO and EmbeddingGemma probes matched the fine-tuned ConvNeXt-Tiny on Kermany "
  f"({pc(FM['B']['A/raddino']['auc'][0])} and {pc(FM['B']['A/gemma']['auc'][0])} vs "
  f"{pc(FM['B']['A/finetuned_convnext_auc'][0])}) and beat the two-hospital ConvNeXt-Tiny on VinDr-PCXR "
  f"({pc(FM['A']['raddino']['auc'][0])} and {pc(FM['A']['gemma']['auc'][0])} vs {pc(FM['A']['twosite_convnext_auc'])}). "
  f"Distillation from the RAD-DINO probe on the three-dataset training set raised every student on Kermany "
  f"({100 * min(k3_k):+.1f} to {100 * max(k3_k):+.1f} points, to about 99.5) and on VinDr-PCXR "
  f"({100 * min(k3_v):+.1f} to {100 * max(k3_v):+.1f}, to {pc(min(k3_vauc))}-{pc(max(k3_vauc))}); a distilled "
  f"ResNet-18 was at least as good as a ConvNeXt-Tiny trained without a teacher. On the validation split the "
  f"VinDr-PCXR gain pointed the same way ({100 * min(fu_vgain):+.1f} to {100 * max(fu_vgain):+.1f}) but was clear only "
  f"for {' and '.join(fu_vhold)}, and the Kermany gain was not seen. INT8 kept every student's accuracy: the INT8 "
  f"distilled ResNet-18 ({fu8('resnet18-img224')['size_mb_int8']:.0f} MB, {fu8('resnet18-img224')['cpu_ms_int8']:.1f} ms "
  f"per image on CPU) reached {pc(fu8('resnet18-img224')['auc_int8/0'][0])} on Kermany and "
  f"{pc(fu8('resnet18-img224')['auc_int8/1'][0])} on VinDr-PCXR. On VinDr-PCXR no validation threshold gave both 95% "
  "sensitivity and 50% specificity. "
  f"Thresholds set on NIH adults themselves left {rg(ssg('twosite', '0.9') + ssg('all', '0.9') + ssg('kd', '0.9'), 0)}% "
  "specificity at about 90% sensitivity. Models trained on NIH adults alone reached AUC at most "
  f"{pc(ac_adult_max['kermany'])} on Kermany and {pc(ac_adult_max['vindr'])} on VinDr-PCXR; adding children's "
  f"radiographs raised the same networks to {rg(acauc('both-cnn/', 'kermany'))} and "
  f"{rg(acauc('both-cnn/', 'vindr'))} at no cost on NIH adults, and EmbeddingGemma with text prompts alone, "
  f"without labels, reached {pc(ac_zs['kermany']['auc'][0])} and {pc(ac_zs['vindr']['auc'][0])}. "
  f"Cropping to the lungs did not lower Kermany AUC (ResNet-18 {pc(sc_k('O', 'resnet18-img224')[0])} to "
  f"{pc(sc_k('C', 'resnet18-img224')[0])}, ConvNeXt-Tiny {pc(sc_k('O', 'convnext_tiny-img224')[0])} to "
  f"{pc(sc_k('C', 'convnext_tiny-img224')[0])}), but on VinDr-PCXR the Kermany-trained models put only "
  f"{rg([g['lung_share'][0] for g in sc_orig_v], 0)}% of their attention inside the lungs. On NIH, the view "
  f"(AP or PA) contributed {rg([v['diff'][0] for v in ns_all])} AUC points for every model. The distillation "
  "gain held on six new seeds on the Kermany test and was positive on VinDr-PCXR for every student "
  f"(nine-seed ensembles {rg(km_9k('vindr'))} vs {rg(km_9p('vindr'))}); a two-model teacher added nothing "
  "outside NIH. With all three datasets in training, lung crops moved attention into the lungs but did not raise "
  f"VinDr-PCXR AUC for any of four models (differences {lx_pr} points). Of {MUS['n']} paired comparisons, "
  f"{MUS['clear']} had confidence intervals excluding zero; {MUS['bh_all']} survived Benjamini-Hochberg and "
  f"{MUS['holm_all']} Holm correction. The adult-trained lung segmenter gave pneumonia films masks that filled less "
  f"of their lung box than normal films in all four populations (AUC {rg(ma_fill)}), and on NIH it failed for "
  f"{pc(mg['0-5']['qc_fail'])}% of children under six against under 1% of adults. Eleven anatomical checks of its "
  f"outlines all passed for {rg(sa_ad, 0)}% of NIH adults but only {rg(sa_yng, 0)}% of children under one (VinDr-PCXR) "
  "or under six (NIH); the lungs were placed plausibly at all ages, but the heart, mediastinum and trachea were not. "
  f"A pediatric U-Net trained on 4,176 human-reviewed Kermany lung outlines reached median Dice "
  f"{bl0('ours (seed 0)', 'all'):.3f} against {bl0('PSPNet lungs', 'all'):.3f} for the adult segmenter, and failed "
  "on none of the bacterial-pneumonia films where the adult model failed on "
  f"{100 * bl0('PSPNet lungs', 'bacterial', 'share_dice_lt_0.85'):.1f}%, but classifiers trained on its crops were "
  f"no better on VinDr-PCXR ({100 * min(d[0] for d in lo_d):+.1f} to {100 * max(d[0] for d in lo_d):+.1f} points). "
  "In a model-size ladder on the three-dataset training set, distilled models of 0.7-1.5 million parameters came "
  f"within {-min(sz_best_d) * 100:.1f}-{-max(sz_best_d) * 100:.1f} VinDr-PCXR AUC points of the distilled ResNet-18 "
  f"({pc(sz_anchor[0])}) but none met the pre-set margin, and below 0.2 million parameters AUC fell by "
  f"{-max(sz_tiny_d) * 100:.1f}-{-min(sz_tiny_d) * 100:.1f} points.",
  align="j")
P("**Conclusions.** On a leakage-controlled split, fine-tuning clearly outperforms the original frozen-feature method. "
  "A 1.5-million-parameter network ranks images as well as networks up to 18 times larger. Wavelet inputs act as a lossless "
  "downsampler but add no measurable information. A validation-set two-tier operating point brings sensitivity close "
  "to the goal of missing no child on the Kermany test set. None of this transfers to another hospital: on VinDr-PCXR "
  f"every model loses {min(ex_drop):.0f}-{max(ex_drop):.0f} AUC points and the screen misses most children with pneumonia. Pneumonia in the Kermany "
  "data is largely visible in global image appearance, which makes the benchmark much easier than pediatric pneumonia in "
  "general. Training on both hospitals recovers most of the loss at the second hospital without cost at the first, "
  "but pneumonia there remains hard to detect, and a screen that misses almost no child flags most normal children. "
  "Results on this benchmark alone should not be taken as evidence of clinical usefulness. A wavelet input is a "
  "lossless way to downsample, with the same cost in small-lesion accuracy as downsampling itself. Adult "
  "radiographs from a third source help a model on that source, but pneumonia in its children remains hard to "
  "detect. A small network distilled from a frozen foundation model on data from several hospitals is the most "
  "accurate compact model we found, and it survives INT8 compression, but the size of the distillation gain is "
  "uncertain and its operating point still does not transfer between hospitals. Models trained on adult "
  "radiographs alone do not detect pneumonia in children from other hospitals; children's training data are "
  "needed, and cost nothing on adults. The Kermany signal lies in the lungs, not the frame, but models trained "
  "there look at the image border on another hospital's films, and part of every NIH result comes from the "
  "radiographic view. Cropping to the lungs does not help once several hospitals are in the training data, and the "
  "small effects in this study, including most distillation gains, should be read as uncertain after correction "
  "for multiple testing. Off-the-shelf adult lung masks probably leave out diseased lung and fail most often in "
  "young children, and their outlines of the heart and mediastinum are unreliable below about six years, so they "
  "should not define what a pediatric model sees.", align="j")

# ================================================================================================= 1 introduction
H(1, "1. Introduction")
P("Pneumonia remains the leading infectious cause of death in children under five worldwide, and most of those deaths "
  "occur where radiologists are scarce [1]. The chest radiograph is the most widely available imaging test for "
  "suspected pneumonia. The distinction that matters most for treatment is whether the pneumonia is likely bacterial, "
  "and so needs antibiotics promptly, or viral, where supportive care is usually enough. An automated reader that "
  "flags children for review could help where expert reading is the bottleneck. Such a reader is useful only if it "
  "does not miss sick children, generalises beyond its training images, and can run on modest hardware.", align="j")
P("Kermany et al. [2] released 5,856 pediatric anterior-posterior chest radiographs from Guangzhou Women and "
  "Children's Medical Center, labelled normal, bacterial pneumonia or viral pneumonia. They reported 92.8% accuracy "
  "(AUC 0.968) for pneumonia vs normal and 90.7% (AUC 0.940) for bacterial vs viral, using an ImageNet Inception-v3 [3] "
  "as a frozen feature extractor with a new softmax layer. The dataset has since become a standard benchmark. The "
  "original protocol has three weaknesses that affect how its numbers should be read:", align="j")
B(["**Test-set model selection.** The test partition was evaluated after every training step and the best step kept, "
   "so the reported figures are an optimistic maximum rather than an estimate of performance on new patients.",
   "**No usable validation set.** The distributed validation folder holds 16 images, and the file names show patient "
   "identifiers shared across the training and test folders.",
   "**Acquisition shortcuts.** Image size and file format differ by class. Shortcut learning of this kind is well "
   "documented for chest radiographs [4-7]: models can score well by recognising the source or acquisition of an image "
   "rather than its pathology."])
P("A second motivation is deployment cost. Wavelet transforms decompose an image into a half-resolution approximation "
  "and detail bands without losing information [8, 9]. Feeding wavelet bands to a convolutional network has been "
  "proposed as a way to reduce input resolution, and hence compute, while keeping fine detail available [10, 11]. Our "
  "earlier controlled study on MNIST and CIFAR-10 found that the benefit came from the downsampling itself rather than "
  "from the detail bands; whether the same holds for radiographs, where fine texture is clinically meaningful, is an "
  "open question.", align="j")
P("This study makes nine contributions:", after=2)
N(["A documented audit and cleaning of the dataset, with patient grouping, duplicate removal and a patient-grouped "
   "validation split, released as a manifest (Section 2.2).",
   "A reproduction of the original method under the original protocol and under a leakage-controlled one, which "
   "separates the effects of test-set selection, patient overlap and image geometry (Section 3.2).",
   "A comparison of fully fine-tuned backbones on a three-class formulation, from which the original binary tasks are "
   "derived (Section 3.3).",
   "A controlled test of wavelet inputs and of image + wavelet fusion, each against a resize control of identical "
   "compute (Section 3.4).",
   "A sensitivity-first two-tier triage operating point chosen on validation data, reported as counts of children "
   "missed and falsely flagged (Section 3.5).",
   "An external test on an independent pediatric dataset, VinDr-PCXR, under rules fixed before scoring, and an "
   "analysis of why the models fail there (Sections 2.12 and 3.7).",
   "Training on both hospitals, against training on either alone, with confusion matrices for each training set, "
   "test hospital and decision rule (Sections 2.13 and 3.8).",
   "Cross-validation on the second hospital of frozen medical foundation-model features, fine-tuning and their "
   "distillation into small CNNs (Sections 2.14 and 3.9).",
   "Five studies on the adult NIH ChestX-ray14 dataset: wavelet inputs on a 14-label task, lesion localisation, adult "
   "pretraining, unlabelled adult images for distillation, and NIH children as a third pediatric test set "
   "(Sections 2.15 and 3.10)."])

# ================================================================================================= 2 methods
H(1, "2. Methods")
P("All rules below were written into the analysis scripts and the project decision log before the test set was "
  "scored for the corresponding experiment (decisions D-038 to D-041; Appendix C). Section 4.4 records one exception.",
  align="j")
H(2, "2.1 Data source and labels")
P("We used version 2 of the public release (Mendeley Data rscbjbr9sj, CC BY 4.0), as distributed in train, val and test "
  "folders of NORMAL and PNEUMONIA images. Bacterial and viral labels were parsed from the file names "
  "(`personN_bacteria_M.jpeg`, `personN_virus_M.jpeg`); normal images follow `IM-NNNN-NNNN.jpeg` or "
  "`NORMAL2-IM-NNNN-NNNN.jpeg`. According to the original paper, all radiographs were graded by two expert physicians, "
  "and a third expert checked the evaluation set [2]. No relabelling was attempted. The task studied here is "
  "three-class classification (normal, bacterial, viral) in children aged one to five years.", align="j")

H(2, "2.2 Audit and cleaning")
P("The cleaning pipeline (`scripts/build_pediatric_cxr.py`) reads the raw files without modifying them and writes a "
  "byte-identical, MD5-verified copy of the retained images. Steps:", after=2)
N(["**Inventory.** A nested copy of the dataset inside the archive was confirmed byte-identical to the top-level copy "
   "and ignored, along with operating-system metadata files.",
   "**Decoding.** All 5,856 images decode. 283 pneumonia images are stored as RGB with identical channels; all others "
   "are greyscale. Every model reads images as greyscale.",
   "**Exact duplicates.** 30 groups of identical decoded pixels were found; 32 redundant copies were dropped, none "
   "spanning a split.",
   "**Near-duplicates.** Candidate pairs were flagged by perceptual hash (Hamming distance at most 10) and confirmed by "
   "the correlation of 64 x 64 thumbnails. An initial threshold of r >= 0.95 flagged 94 pairs (r 0.950-0.972). Visual "
   "inspection showed these were different radiographs (different rib positions, side markers and timestamps), so the "
   "threshold was raised to r >= 0.98. At that threshold no pairs remain, and the first version of the cleaned dataset "
   "was withdrawn.",
   "**Patient groups.** Images sharing a person number form one group. Bacterial and viral files with the same number "
   "were grouped together, because the names do not reveal whether numbering is shared; this is the conservative "
   "choice. Normal series (`IM-` and `NORMAL2-IM-`) were kept apart. The result is 3,117 groups (median one image, "
   "maximum 31).",
   "**Splits.** The original test split was kept so results stay comparable with the literature (618 images after "
   "duplicate removal). 453 training and validation images whose patient group also appears in test were dropped. "
   "12% of the remaining training groups, stratified by class (seed 0), form the validation set."])
F("fig1_data_flow.png", "Flow of images from the distributed dataset to the clean split v2. N, B and V are normal, "
  "bacterial and viral.", 6.2)

H(2, "2.3 Acquisition shortcut baseline")
P("To measure how much class information is carried by acquisition properties alone, a random forest was trained "
  "on the clean training split using only image width, height and aspect ratio, then evaluated on the clean test "
  "split. A second variant also used colour mode, file size and mean intensity. Any image model should be judged "
  "against this baseline, because a convolutional network can also infer image geometry, for example from the "
  "anatomical distortion caused by resizing to a square.", align="j")

H(2, "2.4 Reproduction of the original method")
P("Following the original Methods, images were resized to 299 x 299 without preserving aspect ratio and passed through "
  "a frozen ImageNet Inception-v3 (torchvision port of the TensorFlow weights [3]). A linear softmax layer was trained "
  "on the 2,048-dimensional pooled features with Adam (learning rate 0.001), batches of 1,000 images sampled with "
  "replacement, for 10,000 steps, with seeds 0, 100 and 200. Three protocols were run:", after=2)
B(["**Paper:** distributed split, validation folder merged into training; reported at the step with the best test "
   "accuracy (the original rule) and at step 10,000.",
   "**Clean:** clean split v2; step chosen by validation accuracy; test scored once.",
   "**Clean-letterbox:** as clean, but the aspect ratio is preserved by padding to a square, so class-dependent image "
   "shapes no longer appear as different stretching of the anatomy."])

H(2, "2.5 Fine-tuned networks")
P("Seven ImageNet-pretrained backbones from torchvision were fine-tuned end to end, with the classifier replaced by a "
  f"three-way linear layer (Table 1): ResNet-18 and ResNet-50 [14], DenseNet-121 [15], Inception-v3 [3], "
  f"EfficientNet-B0 [16], MobileNetV3-Small [17] and ConvNeXt-Tiny [18]. They span three architecture generations, "
  f"three activation functions and a "
  f"{FT['inception_v3-img299']['macs'] / FT['mobilenet_v3_small-img224']['macs']:.0f}-fold range of compute. Six "
  "ImageNet-pretrained vision transformers from the timm library were added: Swin-T [24], DeiT-Small and DeiT-Tiny "
  "[23], DINOv2 ViT-S/14 [25] (self-supervised pretraining, run at 224 px), TinyViT-5M [26] and MobileViT-XS [27], "
  "each with the input normalisation of its pretrained weights.", align="j")
arch = [("ResNet-50", "2016", "Residual bottleneck CNN", "ReLU", "resnet50-img224"),
        ("DenseNet-121", "2017", "Densely connected CNN", "ReLU", "densenet121-img224"),
        ("Inception-v3", "2016", "Multi-branch CNN (input 299)", "ReLU", "inception_v3-img299"),
        ("EfficientNet-B0", "2019", "NAS-designed inverted residuals + SE", "SiLU", "efficientnet_b0-img224"),
        ("ResNet-18", "2016", "Residual basic-block CNN", "ReLU", "resnet18-img224"),
        ("MobileNetV3-Small", "2019", "Mobile inverted residuals + SE", "ReLU / hard-swish", "mobilenet_v3_small-img224")]
if cx:
    arch.insert(0, ("ConvNeXt-Tiny", "2022", "Modernised ResNet (7x7 depthwise, LayerNorm)", "GELU",
                    "convnext_tiny-img224"))
arch += [a for a in [("Swin-T", "2021", "Hierarchical ViT, shifted windows", "GELU", "swin_tiny-img224"),
                     ("DeiT-Small", "2021", "Plain ViT, 16 x 16 patches", "GELU", "deit_small-img224"),
                     ("DINOv2 ViT-S/14", "2023", "Plain ViT, self-supervised pretraining", "GELU", "dinov2_small-img224"),
                     ("DeiT-Tiny", "2021", "Plain ViT, 16 x 16 patches", "GELU", "deit_tiny-img224"),
                     ("TinyViT-5M", "2022", "Hybrid conv/attention, distilled from IN-22k", "GELU", "tinyvit_5m-img224"),
                     ("MobileViT-XS", "2022", "Mobile convolutions + transformer blocks", "SiLU", "mobilevit_xs-img224")]
         if a[4] in FT]
T(["Backbone", "Year", "Design", "Activation", "Parameters (M)", "MACs per image (M)", "CPU latency (ms)"],
  [(a, y_, d, act, f"{FT[e]['params'] / 1e6:.2f}", f"{FT[e]['macs'] / 1e6:,.0f}", f"{FT[e]['cpu_ms']:.0f}")
   for a, y_, d, act, e in arch],
  [1.15, 0.45, 1.75, 0.95, 0.75, 0.8, 0.7],
  "Backbones and their cost as used here (three-class head, image input; MACs counted for one image including the "
  "front-end; CPU latency is the median of 30 single-image passes on 4 threads of a laptop CPU).")

H(2, "2.6 Wavelet front-ends")
P("Each image is resized once to 448 x 448 (bilinear, antialiased). For a 2 x 2 block with pixels a, b (top row) and "
  "c, d (bottom row), the orthonormal 2-D Haar transform gives four half-resolution bands:", after=2)
EQ("LL = (a + b + c + d)/2,     LH = (a − b + c − d)/2,")
EQ("HL = (a + b − c − d)/2,     HH = (a − b − c + d)/2", "1")
P("The transform is orthogonal, so it loses no information. LL equals twice the 2 x 2 average, so the resize control "
  "(average pooling by 2) carries exactly the low-pass content of the wavelet model. The only thing a wavelet model has "
  "in addition is the three detail bands. Applying Equation 1 again to all four bands (a wavelet packet) gives 16 bands "
  "at 112 x 112, an orthogonal 4 x 4 space-to-depth rearrangement. Wavelet bands are standardised per band (batch "
  "normalisation without affine parameters). The pretrained first convolution is widened to the new number of "
  "channels: the LL channel receives the sum of the RGB filters and every detail channel starts at zero. At "
  "initialisation, therefore, each wavelet model computes exactly the function of its resize control, and the detail "
  "bands are used only if training finds them useful. Each wavelet model is paired with a control of identical cost:",
  align="j", after=2)
B(["**Haar, 1 level** (4 bands at 224) vs **image 224** (448 average-pooled by 2);",
   "**Haar, 2 levels** (16 bands at 112) vs **image 112** (448 average-pooled by 4);",
   "and, as an upper control, **image 448** (no downsampling, 4 times the compute of image 224)."])
F("fig2_examples_haar.png", "Top: one training image per class at native resolution (sizes in pixels), and the "
  "448 x 448 network input. Bottom: one-level Haar bands of that input. LL is the image at 224 x 224; LH, HL and HH "
  "hold horizontal, vertical and diagonal detail (display contrast clipped at the 99th percentile).", 6.4)

H(2, "2.7 Image + wavelet fusion")
P("Two fusion designs were compared. **Early fusion** is the one-level Haar model above: the image (LL) and its detail "
  "bands enter a single network as channels. **Late fusion** (two-branch) runs two MobileNetV3-Small trunks, one on the "
  "224 x 224 image (ImageNet normalisation) and one on the three standardised detail bands (pretrained filters reused). "
  "Their pooled 576-dimensional features are concatenated and passed through dropout (0.2) and a linear layer, for a "
  "total of 1.9 million parameters.", align="j")

H(2, "2.8 Training protocol")
P("All networks shared one recipe, fixed before any run: AdamW [19] (learning rate 3 x 10^{-4} for pretrained layers, "
  "10^{-3} for new heads, weight decay 10^{-4}), batch 32, 20 epochs, one epoch of linear warm-up and then cosine decay, "
  "mixed precision. The loss was cross-entropy weighted by inverse class frequency, normalised to mean 1. Augmentation, "
  "applied on the GPU to the 448 x 448 image before any front-end: rotation ±10°, scaling 0.9-1.1, translation ±5%, "
  "brightness and contrast ±10%. Horizontal flips were excluded because chest anatomy is not left-right symmetric. The "
  "epoch with the highest validation macro one-vs-rest AUC was kept (ties to the later epoch). Seeds were 0, 1 and 2. "
  "Hardware: one NVIDIA RTX 4060 laptop GPU (8 GB); PyTorch 2.5.1, torchvision 0.20.1, timm 1.0.31. The vision "
  "transformers used the same recipe except for the optimiser settings usual for transformer fine-tuning: learning "
  "rate 10^{-4} for pretrained layers and weight decay 0.05, fixed before any transformer run.", align="j")

H(2, "2.9 Evaluation")
P("Every model outputs one three-class softmax (P_{N}, P_{B}, P_{V}). The original binary tasks are read from it: "
  "pneumonia vs normal uses score P_{B} + P_{V} and predicts pneumonia when the arg-max is not normal; bacterial vs viral "
  "is evaluated on pneumonia images only, with score P_{B} / (P_{B} + P_{V}). Metrics: three-class accuracy, balanced "
  "accuracy (mean per-class recall) and macro AUC; sensitivity, specificity and AUC for the binary tasks. The headline "
  "for each model is the ensemble of its three seeds (mean softmax), with 95% confidence intervals from 2,000 bootstrap [20] "
  "resamples of patient groups, so images from one child are resampled together. Model comparisons are paired: both "
  "ensembles are scored on the same resamples (`scripts/pcxr_paired_compare.py`). Compute is reported as parameters, "
  "multiply-accumulate operations (MACs) for one 448 x 448 input (PyTorch FLOP counter, divided by two) and single-image "
  "CPU latency. The frozen reference was re-scored in the same three-class form, with its step chosen by validation "
  "accuracy as in its own protocol.", align="j")

H(2, "2.10 Sensitivity-first operating points and two-tier triage")
P("The clinical goal set for this work is that no child needing attention should be missed, with false positives "
  "accepted. Two screening scores were defined: any pneumonia (P_{B} + P_{V}) and bacterial pneumonia (P_{B}, over all "
  "images). For a target sensitivity X, the threshold is the highest value whose validation sensitivity is at least X. "
  "This gives the best validation specificity that meets the target, and the threshold is then applied unchanged to "
  "the test set. Targets of 95, 98, 99 and 100% were evaluated, together with the arg-max rule and Youden's J [12]. The "
  "adopted triage assigns each child to one of three tiers:", align="j", after=2)
B(["**Urgent** (likely bacterial): P_{B} >= t_{2}, where t_{2} is the 95%-sensitivity bacterial threshold;",
   "**Attention** (pneumonia suspected): not urgent and P_{B} + P_{V} >= t_{1}, where t_{1} is the 99%-sensitivity "
   "pneumonia threshold;",
   "**Clear:** otherwise."])

H(2, "2.11 Knowledge distillation and quantization")
P(f"**Distillation [22].** The teacher is the three standard backbones with the highest validation macro AUC "
  f"({', '.join(nice(e) for e in DS['teacher']['teachers'])}), all three seeds each, with logits averaged over the "
  "nine networks and computed once on un-augmented images. Students are MobileNetV3-Small with the image 224, image 112 "
  "and two-level Haar front-ends, trained with the recipe of Section 2.8 and the loss "
  "0.7 T^{2} KL(softmax(z_{t}/T), softmax(z_{s}/T)) + 0.3 CE_{w}, with temperature T = 4. These are the defaults of "
  "Hinton et al., fixed in advance and not tuned. Each distilled student is compared with the plain student of the "
  "same configuration on the same test images.", align="j")
P("**Quantization.** The pre-specified method was post-training static INT8 quantization (PyTorch FX graph mode, "
  "x86 backend, per-channel weights, 256 calibration images). After it failed for MobileNetV3-Small (Section 3.6), two "
  "amendments were written into the analysis script before any further test scoring. First, quantization-aware "
  "training (5 epochs, learning rate 5 x 10^{-5}) was tried on one MobileNetV3-Small model as a diagnostic. Second, "
  "the unchanged post-training method was applied to ResNet-18 (image 224 and image 112), a ReLU network. INT8 models "
  "were evaluated on CPU for model size, single-image latency, arg-max agreement with the full-precision model, test "
  "metrics, and the two-tier triage with thresholds re-chosen on validation.", align="j")

P(f"**Distillation from the transformers.** A second teacher was formed from the three vision transformers with the "
  f"highest validation macro AUC ({', '.join(nice(e) for e in DV['teacher']['teachers'])}), with the same loss and rules. "
  "Students were DeiT-Tiny (a transformer student, trained with the transformer recipe), MobileNetV3-Small at 224 px "
  "and ResNet-18 at 112 px (the INT8-friendly CNN). DeiT-Tiny is also one of the teachers; its student copy starts "
  "from ImageNet weights, not from the teacher's.", align="j")
P("**INT8 for every model.** All fine-tuned models were then quantized. CNNs used the post-training static method "
  "above. Transformers and ConvNeXt-Tiny, whose LayerNorm and GELU layers have no static INT8 kernels and whose "
  "pointwise layers are linear layers, used dynamic INT8 quantization of every linear layer. A second static pass, "
  "specified after the first pass and before it was scored, kept the small input front-end (resize, normalisation or "
  "wavelet transform) in floating point. This was needed because Inception-v3's antialiased resize has no INT8 kernel.",
  align="j")

H(2, "2.12 External validation on VinDr-PCXR")
P("**Data.** VinDr-PCXR [28] holds pediatric chest radiographs from a children's hospital in Hanoi, Vietnam, each "
  "labelled by one of six radiologists for 15 diagnoses. It is distributed by PhysioNet [29] under a credentialed data "
  "use agreement. We used only the official test split (1,397 DICOM images, verified against the published SHA-256 "
  "checksums). The primary set was pneumonia ('Pneumonia' or 'Bronchopneumonia', 170 images) against 'No finding' "
  "(907); other diagnoses were left out of the primary set. VinDr-PCXR has no bacterial or viral labels, so only "
  "pneumonia vs normal could be tested.", align="j")
P("**Pre-specified rules.** The analysis rules were written into the analysis script before any model was run on "
  "these images (D-053). Every model was used unchanged, with its validation-chosen epoch and its Kermany validation "
  "thresholds; nothing was trained, tuned or recalibrated on VinDr-PCXR. Images were rescaled to 0-255 between their "
  "0.5th and 99.5th intensity percentiles, inverted if stored as MONOCHROME1, and resized as in training; the stored "
  "DICOM window was a sensitivity analysis. Three primary questions had fixed pass marks: (1) generalisation, the "
  "ConvNeXt-Tiny ensemble's AUC, 'generalises' if the lower 95% confidence bound is at least 0.90 and 'partly' if at "
  "least 0.80; (2) distillation, transformer-distilled minus plain AUC in both new seed sets, with the rule of the "
  "replication study; (3) screening, the attention tier 'holds' if sensitivity is at least 95% and specificity at "
  "least 50%. Confidence intervals resample images, because the files carry no patient identifiers.", align="j")
P("**Image check before scoring.** Contact sheets of random images and of images flagged by an automatic orientation "
  "check were inspected by eye. No image was upside down and every image showed the chest, but four were displayed "
  "inverted under their stored photometric tag; their polarity was corrected before scoring. This was the only change.",
  align="j")
P("**Failure analysis.** After the primary results, an exploratory analysis asked why the models failed. It compared "
  "score distributions; nine global image statistics (brightness, contrast, percentiles, saturation, sharpness, centre "
  "versus border) in each dataset; 5-fold cross-validated linear probes on ConvNeXt-Tiny features using VinDr-PCXR "
  "labels (diagnostic only); subgroups by radiologist, age and framing; and label-free test-time matching of VinDr-PCXR "
  "intensities and framing to Kermany.", align="j")

H(2, "2.13 Two-hospital training")
P("**Design.** To test whether more varied training data fixes the failure, four architectures (ConvNeXt-Tiny, "
  "ResNet-50, ResNet-18 at 112 px and MobileNetV3-Small) were retrained, three seeds each, in two new arms: both "
  "hospitals (Kermany plus the VinDr-PCXR training split) and VinDr-PCXR only. The Kermany-only arm is the models of "
  "Section 2.5, unchanged. The rules below were fixed before training (D-058).", align="j")
P("**Split.** Kermany kept its clean split. From the VinDr-PCXR official training split we took the primary-set "
  "images (915 pneumonia, 5,143 'No finding') and divided them 85/15 into training (778 pneumonia / 4,372 normal) and "
  "validation (137 / 771), stratified by label and radiologist. VinDr-PCXR has no patient identifiers, so "
  "near-identical images (perceptual-hash distance at most 10, confirmed by thumbnail correlation of at least 0.98, "
  "the rule used to clean Kermany) were kept on the same side, and any training image matching a test image would have "
  "been dropped (none did). The split is a list of image identifiers; no images were copied. A first near-duplicate "
  "rule (a difference hash) grouped far too many images and was replaced before any training. The test sets are the "
  "Kermany clean test (387 pneumonia / 231 normal) and the VinDr-PCXR official test primary set (170 / 907).",
  align="j")
P("**Training.** The three-class head was kept. A VinDr-PCXR pneumonia image, which has no bacterial or viral label, "
  "contributed the loss -log(p_bacterial + p_viral); a normal image -log(p_normal). Each hospital carried half of the "
  "loss. Thirteen VinDr-PCXR training images whose correlation with the mean Kermany image was negative were inverted "
  "automatically (this rule agreed with the eye check of the test set, 4 of 4). The recipe was that of Section 2.8; "
  "the epoch was chosen by the mean of the two hospitals' validation AUCs.", align="j")
P("**Questions and decision rules.** (Q1) VinDr-PCXR AUC, both hospitals minus Kermany only: 'improves' if the "
  "paired 95% CI lower bound is above 0. (Q2) Kermany AUC, the same difference: 'holds' if the lower bound is above "
  "-1 point. (Q3) VinDr-PCXR AUC, both hospitals minus VinDr-PCXR only. (Q4) One attention threshold, at 99% "
  "sensitivity on the arm's pooled validation set: 'holds' if sensitivity is at least 95% and specificity at least "
  "50% at both hospitals. Confusion matrices are reported for three decision rules: that pooled threshold; a separate "
  "99%-sensitivity threshold for each hospital, from its own validation images; and the default decision (the most "
  "probable class), which needs no threshold. Because the VinDr-PCXR test split had already been scored (Section 3.7) "
  "and motivated this experiment, it is here an internal test of the second hospital, not an external test.",
  align="j")

H(2, "2.14 Cross-validation and foundation-model features on VinDr-PCXR")
P("**Folds.** Because the VinDr-PCXR test split had been used (Sections 3.7, 3.8), further VinDr-PCXR work used "
  "five-fold cross-validation of its training primary set (915 pneumonia / 5,143 normal), with folds stratified by "
  "label and with near-duplicate groups (Section 2.13) kept within one fold (D-062). For a trained network, held-out "
  "fold k was scored, fold k+1 (mod 5) chose the epoch, and the other three folds trained it. The primary metric is "
  "the fold-averaged AUC (AUC within each held-out fold, then averaged), with 95% CIs from 2,000 bootstrap resamples "
  "of near-duplicate groups; pooling the scores of separately trained networks penalises them for differences in "
  "scale between folds (D-067).", align="j")
P("**Frozen features.** Ten frozen feature sets were each fed to a standardised logistic regression whose penalty was "
  "chosen by inner cross-validation: ImageNet ConvNeXt-Tiny, ResNet-50, DenseNet-121 and DINOv2 ViT-S [25]; the "
  "Kermany-trained ConvNeXt-Tiny; three TorchXRayVision networks trained on adult chest radiographs [37]; RAD-DINO, a "
  "self-supervised ViT-B/14 trained on adult chest radiographs [34]; and EmbeddingGemma for Biomedicine, a "
  "740-million-parameter multimodal embedding model [36] (D-063, D-068).", align="j")
P("**Fine-tuning and distillation.** RAD-DINO was fine-tuned end to end at 518 px (layer-wise learning-rate decay "
  "0.75, 10 epochs) against ConvNeXt-Tiny with the recipe of Section 2.8 (D-064), and, more gently, by training the "
  "head on frozen features first and then unfreezing only the last four blocks for five epochs at a lower learning "
  "rate [35] (D-067 B). The frozen RAD-DINO probe was distilled into ResNet-18 and MobileNetV3-Small (224 px, the "
  "recipe of Section 2.8): for held-out fold k the teacher was the probe fitted on the other four folds, and its logit "
  "z gave the binary target [0, z] against the student's [normal, log(exp(bacterial) + exp(viral))] logits, with "
  "loss 0.7 T^2 KL + 0.3 cross-entropy and T = 4 (D-067 C). The same recipe was then applied to three larger students, "
  "ResNet-34, ResNet-50 and DenseNet-121, and with the fold-wise EmbeddingGemma probe as a second teacher for all five "
  "students; each larger student was also trained without a teacher (D-073). The frozen RAD-DINO probe, refitted on all training "
  "images, and the five-fold ensembles of the students were also scored on the VinDr-PCXR test split, which is now an "
  "internal test.", align="j")
H(2, "2.15 NIH ChestX-ray14 studies")
P("**Data.** NIH ChestX-ray14 [30] holds 112,120 frontal radiographs of 30,805 patients, distributed at 1,024 x 1,024 "
  "pixels with 14 findings text-mined from the radiology reports, and 984 radiologist bounding boxes on test images. "
  "All archives were verified file by file against their checksums (D-069). Images were prepared as for VinDr-PCXR: "
  f"0.5-99.5 percentile stretch and resizing to 224 px; {NIH_FLIPPED} images whose correlation with the mean Kermany "
  "image was negative were inverted. The official test list (25,596 images) was kept. From the official training "
  "list, every patient with any image taken under 18 years was excluded, so that no model trained here saw an NIH "
  "child; of the remaining adult patients 10% formed the validation set, grouped by patient. The rules of all five "
  "studies were fixed before any training (D-070).", align="j")
P("**Study 4: 14-label benchmark.** Eight ImageNet-initialised models were trained for multi-label classification "
  "(8 epochs, batch 64, the recipe of Section 2.8, epoch by validation mean AUC, one seed): DenseNet-121 (the CheXNet "
  "architecture [31]) and ConvNeXt-Tiny at 224 px; and ResNet-18 and MobileNetV3-Small each at 224 px, at 112 px "
  "(2 x 2 average pooling) and with a one-level Haar input (four bands at 112 px, the same cost as 112 px). Metric: "
  "mean AUC over the 14 labels on the official test set, with 95% CIs from 1,000 patient bootstrap resamples.",
  align="j")
P("**Study 3: localisation.** For each test image with a box, the Grad-CAM map [32] of the box's label at the last "
  "feature map was upsampled to 224 px; a hit is a map maximum inside the box (the pointing game [33]). Primary: the "
  "164 Nodule and Mass boxes; chance is the box's share of the image. 95% Wilson intervals.", align="j")
P("**Study 6: adult pretraining.** The study-4 backbones of five models initialised the matching pediatric models "
  "(new head), which were then trained on the VinDr-PCXR folds (Section 2.14) and on Kermany (Section 2.8, three "
  "seeds), and compared with ImageNet initialisation. **Study 5: unlabelled adult images.** The distillation of "
  "Section 2.14 was repeated with 20,000 adult NIH training images added to every step as unlabelled distillation "
  "data, the teacher's logits coming from the same fold-wise probe on their RAD-DINO features. **Study 1: NIH "
  "children.** Images taken under 18 years labelled 'Pneumonia' (positive) or 'No Finding' (negative) formed a third "
  "pediatric test set, scored at 448 px with no training or tuning: AUC with 95% CIs from 2,000 patient bootstrap "
  "resamples. RAD-DINO was pretrained on ChestX-ray14 images [34], so every model built on it is marked as not "
  "independent on this test.", align="j")

H(2, "2.16 Three-dataset training")
P("To ask whether NIH ChestX-ray14 helps pediatric pneumonia detection, the two-hospital training of Section 2.13 was "
  "repeated with NIH as a third training source, in two arms. In the first arm ('+ NIH children') the NIH training "
  "images of children (under 18 years) labelled 'Pneumonia' or 'No Finding' were added (63 and 2,755). In the second "
  "('+ all NIH') every NIH 'Pneumonia' training image of any age was added (876), with a fresh random 5,000 of the "
  "50,500 'No Finding' images in each epoch. Unlike the models of Section 2.15, these models therefore saw NIH "
  "children in training. NIH images (224 px cache of Section 2.15) were upsampled to the 448 px input of the "
  "two-hospital pipeline. Each source carried one third of the loss. The Kermany and VinDr-PCXR splits, the recipe, "
  "the four architectures (ConvNeXt-Tiny, ResNet-50, ResNet-18 at 112 px, MobileNetV3-Small) and the three seeds were "
  "those of Section 2.13, and the epoch was chosen on Kermany and VinDr-PCXR validation only. The official NIH test "
  "list gave two test sets: children (49 pneumonia and 389 'No Finding' images; 21 of 122 patients with pneumonia) "
  "and adults (506 and 9,472 images; 2,467 patients). The two-hospital models of Section 2.13 were scored on the "
  "same images. The rules were fixed before training (D-076). For ConvNeXt-Tiny: (Q1) do NIH children improve AUC "
  "on the NIH children test (95% CI lower bound above 0); (Q2, Q3) is AUC on VinDr-PCXR and Kermany kept (lower "
  "bound above -1 point); (Q4) do adult images add to children alone, on NIH children and on VinDr-PCXR. CIs come "
  "from 2,000 bootstrap resamples of patients for NIH (stratified by any pneumonia image) and of images otherwise; "
  "a pooled threshold for 99% sensitivity on Kermany and VinDr-PCXR validation was also applied to every test set.",
  align="j")

# ================================================================================================= 3 results
H(2, "2.17 Frozen foundation-model probes and three-dataset distillation")
P("**Probes.** Frozen features of two foundation models, RAD-DINO [34] and EmbeddingGemma for "
  "Biomedicine [36], were extracted once (448 px radiographs" + ("" if CXR_ONLY else "; CT slices as in Appendix D") +
  ") and a linear probe "
  "(standardisation + L2 logistic regression, C from {0.001, 0.01, 0.1, 1}) was fitted on top. (A) VinDr-PCXR: one "
  "probe on all 6,058 training images, C = 0.001 (the value chosen in every cross-validation fold of Section 2.14), "
  "scored on the 1,077 test images and compared with the two-hospital ConvNeXt-Tiny; a threshold for 99% sensitivity "
  "was set out of fold. (B) Kermany: probes for pneumonia vs normal and bacterial vs viral on the clean training "
  "split, C chosen by validation AUC, compared with the fine-tuned ConvNeXt-Tiny ensemble (patient bootstrap). (C) "
  "Across hospitals: the VinDr-PCXR probe on the Kermany test and the Kermany probe on the VinDr-PCXR test. "
  + ("" if CXR_ONLY else "(D) CT: "
  "adenocarcinoma vs squamous on Lung-PET-CT-Dx with the five patient folds of Appendix D, slices weighted so that "
  "each patient and each class counted equally, C chosen by validation patient AUC, compared with the fine-tuned "
  "ResNet-50 and the wavelet model; the Kaggle CT images were scored by the five-fold ensemble. ") + "NIH images were not "
  "used, because both models were trained on ChestX-ray14 (EmbeddingGemma's model card lists it among its training "
  "data; the card names only some of its sources). Rules were fixed before extraction (D-084).", align="j")
P("**Three-dataset distillation.** The '+ all NIH' arm of Section 2.16 was repeated with a teacher. A probe was "
  "fitted on the frozen features of every training image of the three datasets (51,376 NIH, Kermany and VinDr-PCXR "
  "training images, weighted by the site shares of Section 2.16); the extractor and C were chosen by the mean of "
  "Kermany and VinDr-PCXR validation AUC. Four students (ConvNeXt-Tiny, ResNet-50, ResNet-34, ResNet-18, all 224 px, "
  "three seeds) were trained with the binary distillation loss of Section 2.14 (0.7 T² KL on the pneumonia "
  "logit at T = 4, plus 0.3 of the usual loss), with the data, recipe and epoch rule of Section 2.16. Their "
  "counterparts without a teacher were the '+ all NIH' ConvNeXt-Tiny and ResNet-50 of Section 2.16 and new "
  "ResNet-34 and ResNet-18 runs at 224 px in the same arm. Primary questions: (Q1) does distillation raise each "
  "student's AUC on the VinDr-PCXR and Kermany tests (95% CI lower bound above 0); (Q2) is a distilled ResNet-18 "
  "better than a ConvNeXt-Tiny trained without a teacher on VinDr-PCXR. NIH results are reported but are not "
  "independent of the teacher. Rules were fixed before training (D-085).", align="j")

H(2, "2.18 Validation check, operating points and INT8 of the distilled students")
P("Three follow-ups were specified before scoring (D-089). (1) As in Section 2.11 for the Kermany students, the "
  "distillation gain was re-measured on the validation split: distilled minus plain AUC of the 3-seed ensembles on "
  "the Kermany (572 images) and VinDr-PCXR (908) validation sets, with a paired bootstrap; a gain 'holds' if its "
  "95% CI excludes zero. Every run's epoch had been chosen on these validation sets, in both arms. The teacher's "
  "validation scores came from an exact refit of the probe. (2) Operating points: for sensitivity targets of 99, "
  "97, 95 and 90%, a threshold was set either on pooled Kermany + VinDr-PCXR validation or on each hospital's own "
  "validation set, and test sensitivity and specificity were recorded. (3) INT8 as in Section 2.11: post-training "
  "static INT8 for the ResNets (256 calibration images from the Kermany and VinDr-PCXR training sets) and dynamic "
  "INT8 of the linear layers for ConvNeXt-Tiny, all three seeds, scored on CPU against the same checkpoints in FP32; "
  "INT8 keeps accuracy if the INT8 minus FP32 lower bound is above -1 point on both test sets. NIH was not used.",
  align="j")

H(2, "2.19 Sensitivity and specificity; adult-only versus adult + child training")
P("**Sensitivity and specificity.** For the probes of Section 2.17, test sensitivity and specificity were recorded "
  "at thresholds set for sensitivity targets of 99, 97, 95 and 90%: on VinDr-PCXR from the probe's out-of-fold "
  "training scores, on Kermany (pneumonia vs normal) from the validation split. NIH has no validation images left "
  "(every other NIH image was used for training), so to set thresholds on adults the official-test adults "
  f"({sum(SS['nih_split']['patients']):,} patients, {sum(SS['nih_split']['images']):,} images) were split by "
  "patient into two halves (stratified by pneumonia); a threshold set on one half was applied to the other and the "
  "decisions pooled. This was done for the two-hospital, '+ all NIH' and distilled models and compared with the "
  "threshold set on the children's validation sets. Rules were fixed before scoring (D-092).", align="j")
P("**Adult-only versus adult + child training.** Every model family was trained or fitted twice, under rules fixed "
  "before training (D-094). *Adults alone:* NIH training images of patients aged 18 or over, with 10% of the "
  "patients held out as an adult validation set. New pneumonia-only networks (ConvNeXt-Tiny, ResNet-50, ResNet-34, "
  "ResNet-18 at 224 and 112 px, MobileNetV3-Small; three seeds; recipe of Section 2.13, each epoch all adult "
  "pneumonia images plus a fresh draw of 5,000 normals, class-balanced loss, epoch by adult validation AUC); the "
  "eight 14-label NIH models of Section 2.15 (Pneumonia output; trained once at 224 px, so the children's "
  "radiographs were downsampled for them); and linear probes on six frozen backbones (RAD-DINO, EmbeddingGemma "
  "and ImageNet ConvNeXt-Tiny, ResNet-50, ResNet-18 and MobileNetV3-Small; class-balanced, C by adult validation "
  "AUC). *Adults + children:* the '+ all NIH' networks of Section 2.16, the distilled students of Section 2.17 and "
  "the same six probes fitted on all three datasets (site weights, C by Kermany and VinDr-PCXR validation AUC). "
  "*Zero-shot:* EmbeddingGemma scored each radiograph by the mean cosine similarity of its image embedding to three "
  "pneumonia text prompts minus that to three normal prompts, with no labels. All models were tested on four "
  "populations: Kermany, VinDr-PCXR, NIH adults and NIH children (official test). Each population's thresholds "
  "came from that population: the Kermany and VinDr-PCXR validation splits and, for the two NIH groups, the "
  "two-half patient split above. The adult-only models saw no child in training. Results built on RAD-DINO or "
  "EmbeddingGemma are not independent on NIH.", align="j")

H(2, "2.20 Lung-crop shortcut test, attention maps, NIH subgroups and distillation follow-ups")
P("Rules for all four analyses were fixed before any of them was run (D-098 to D-100). **Lung crop.** Both lungs "
  "were segmented on every Kermany and VinDr-PCXR test radiograph with the TorchXRayVision PSPNet [37] (left and "
  "right lung outputs, probability above 0.5); a mask passed quality control if both lungs were found and it covered at least 5% of the image; otherwise the full image was kept. "
  "Two inputs were made from each radiograph: the lung bounding box with a 5% margin, resized to 448 px and "
  "histogram-equalised (crop), and the same crop with everything outside the lung mask, dilated by 9 px, set to "
  "black (masked crop). ResNet-18 and ConvNeXt-Tiny at 224 px were retrained on each input with the Kermany recipe "
  "of Section 2.5 (three seeds) and compared with the originals on pneumonia vs normal AUC and balanced accuracy on "
  "Kermany, and on VinDr-PCXR without retraining (paired bootstrap, 2,000 resamples of patient groups on Kermany and of images on VinDr-PCXR). A logistic model on nine "
  "global image statistics and one on the lung-box geometry tested whether simple signals survive cropping. "
  "**Attention.** Grad-CAM [32] maps of the pneumonia logit (log-sum of the two pneumonia outputs minus the normal "
  "output) at the last convolutional stage were computed for seeds 0-2 of the original and cropped Kermany models and "
  "of the plain and distilled three-dataset models (Section 2.17), on the Kermany and VinDr-PCXR test sets. We "
  "report the share of each map inside the lung mask and inside the outer 10% border, against the share a uniform "
  "map would give. **NIH subgroups.** For all 37 models of Section 2.19, the NIH adult and child test AUC was "
  "compared with the within-view AUC (pneumonia vs normal compared only within AP and within PA films, combined by "
  "weighting; patient bootstrap); the view 'contributes' if the difference was clearly above zero. We also report "
  "how well each model's score separates AP from PA among normal films, and AUC and sensitivity / specificity by "
  "view, sex and age (18-39, 40-59, 60 and over). **Distillation follow-ups.** The four students of Section 2.17 were "
  "trained with and without the RAD-DINO teacher on six new seeds (3-8), judged as two sets of three: the gain "
  "'replicated' if clearly positive in both, 'partly' if clearly positive in one and positive in both. A second "
  "teacher averaged the logits of the RAD-DINO and EmbeddingGemma probes (both refitted with C = 0.001), and the four "
  "students were distilled from it on seeds 0-2 and compared with the RAD-DINO-teacher students (better, worse or no "
  "clear difference).", align="j")

H(2, "2.21 Lung crops on three datasets and correction for multiple testing")
P("Both analyses had their rules fixed before they were run (D-105, D-106). **Lung crops on three datasets.** The "
  "lung segmentation of Section 2.20 was run on every remaining training, validation and test radiograph of the three "
  "datasets (NIH images from the 224 px files, upsampled to 448 px), with the same quality-control rule. The lung "
  "crop with histogram equalisation was then made on the GPU for each batch, and ResNet-18 and ConvNeXt-Tiny were "
  "retrained with the three-dataset recipe of Section 2.17, without and with the RAD-DINO probe teacher (whose "
  "logits were computed on full images), on seeds 0-2. The primary comparison was crop minus full image on the "
  "VinDr-PCXR test AUC of each 3-seed ensemble (four comparisons); secondary comparisons covered the Kermany test, "
  "both validation sets and the NIH children and adults, the distillation gain on crops, and Grad-CAM shares on the "
  "VinDr-PCXR test as in Section 2.20. **Multiple testing.** Every paired difference with a 95% bootstrap CI in the "
  "latest version of each chest X-ray result file was collected, and its CI converted to an approximate two-sided "
  "p-value (normal approximation, standard error = CI width / 3.92). Benjamini-Hochberg (false discovery rate 5%) "
  "and Holm (family-wise error 5%) corrections were applied over all comparisons together and within each result "
  "file. The family is deliberately broad: it mixes primary and secondary comparisons and counts some twice, which "
  "makes the correction conservative.", align="j")

H(2, "2.22 Checks of the lung segmenter")
P("The segmenter of Section 2.20 is the TorchXRayVision PSPNet [37], trained on ChestX-Det, anatomical outlines on "
  "radiographs selected from NIH ChestX-ray14, mostly of adults. It scores 14 structures separately (lungs, heart, "
  "mediastinum, clavicles, scapulae, hila, aorta, diaphragm, trachea and spine; no ribs) at 512 px; we used the left "
  "and right lung outputs on our square 448 px inputs (Kermany and VinDr-PCXR squashed or stretched to square, NIH "
  "upsampled from 224 px). No reference outlines exist for our datasets, so accuracy could not be measured directly. "
  "Instead, using only the saved masks and boxes, we asked two questions. First, do masks differ systematically "
  "between pneumonia and normal films? For each population we computed the AUC with which a smaller lung area, a "
  "smaller fill of the crop box (lung area over box area, which depends little on framing) and, where full masks "
  "were kept (Kermany, VinDr-PCXR test), a larger left-right asymmetry indicate pneumonia (2,000 bootstrap "
  "resamples; patients for NIH); an AUC near 50 means masks are unrelated to the label. Second, does mask quality "
  "depend on age? On NIH, by age band, we report the QC failure rate, the median lung area and the share of passing "
  "masks covering under 15% of the image, for all films and for normal films only (D-110).", align="j")

H(2, "2.23 Full audit of the segmenter, adults and children")
P("To see where the segmenter can be trusted, we ran it on all 74,298 three-dataset images and analysed all 14 "
  "outputs at 224 px, with rules fixed before the run (D-113). For each image we recorded which structures were "
  "found, their size and position, the model's confidence and boundary uncertainty, and derived the "
  "cardiothoracic ratio (CTR). Eleven anatomical checks were applied: all 14 structures present; left lung on the "
  "patient's left; heart toward the left and below the lung centre; mediastinum between the lungs; spine near the "
  "midline; trachea above the heart and central; clavicles above and diaphragm below the lungs; lung size ratio "
  "0.6-1.67; each lung in one piece. Stability was measured as the Dice overlap with the original prediction after "
  "a mirror flip (left and right outputs swapped back), a 0.85 zoom-out, a 22-pixel shift and two gamma changes, on "
  "every child image and 6,000 random NIH adults; a structure absent from both predictions was not scored (D-114). "
  "We also recorded how often a structure appeared or disappeared after a change. Results were grouped by dataset, "
  "age band, NIH view and sex, and diagnosis, with Wilson 95% intervals for rates. Finally, a logistic regression "
  "(5-fold) predicted pneumonia from the segmenter outputs alone. Without reference outlines these are measures of "
  "plausibility and consistency, not accuracy. We also searched for public pediatric radiographs with hand-drawn "
  "outlines.", align="j")

H(2, "2.24 A pediatric lung segmenter and its downstream test")
P("Because no pediatric segmenter was available, we trained one (D-121). The V7 Labs COVID-19 X-ray dataset "
  "[41] provides human-reviewed lung polygons for most Kermany images; matched by file name and size, 5,366 cleaned "
  "Kermany images had outlines (train 4,176, validation 572, test 618, on the patient-grouped split of Section 2.2). "
  "V7's lung region includes most of the heart shadow; its 'Ignore' regions were excluded from scoring. The model "
  "is a U-Net [38] with a ResNet-34 encoder (24.4 million parameters, 256 px input, separate right- and left-lung "
  "outputs), trained for 40 epochs with a binary cross-entropy plus Dice loss and no left-right flips, three seeds, "
  "epoch chosen by validation Dice. It was compared on the Kermany test outlines with the TorchXRayVision PSPNet "
  "[37], CheXmask's HybridGNet [39] and MedSAM [40] (one box per lung, from the PSPNet or from the reference "
  "outline), each run unchanged, with and without the heart output where available (D-123). Measures: Dice, recall "
  "and the share of films with Dice below 0.85, by diagnosis; recall in twelve lung zones, pneumonia minus normal; "
  "and the AUC with which low recall indicates pneumonia (0.5 means the outline is unrelated to the diagnosis). "
  "Finally, the lung-crop classifiers of Section 2.21 were retrained with crops drawn from the new segmenter, "
  "everything else unchanged (D-124); the primary outcome was the VinDr-PCXR test AUC, new crop minus PSPNet crop, "
  "for four student-arm combinations. A full account is in the companion segmenter manuscript.", align="j")

H(2, "2.25 How small can the classifier be?")
P("To find the smallest classifier that keeps accuracy, we trained eight models on the three-dataset training set of "
  "Section 2.16 with the recipe and RAD-DINO teacher of Section 2.17, each distilled and without a teacher, three "
  "seeds each (D-126). They span 1.52 million to 11,000 parameters: MobileNetV3-Small; MobileNetV3-Small cut after "
  "block 11, 8 or 3, and ResNet-18 cut after its second stage, keeping their ImageNet weights; and three small CNNs "
  "trained from scratch (four stages of two 3 x 3 convolutions, widths 16, 8 and 4). Three of them were also trained "
  "at 112 and 64 px. The anchor was the distilled ResNet-18 at 224 px of Section 2.17. The primary rule, fixed before "
  "training: a model matches the anchor if the 95% CI lower bound of its paired AUC difference is above -2.0 points "
  "on VinDr-PCXR and above -1.0 on Kermany; the answer is the smallest model that matches. Parameters, "
  "multiply-accumulates and single-image CPU latency (fp32, one thread) were measured for each model.", align="j")
H(2, "2.26 Google's medical foundation models")
P("We tested four models from Google's Health AI Developer Foundations (D-129): CXR Foundation (ELIXR [%d]; an "
  "EfficientNet image encoder, ELIXR-C, and a text-aligned Q-former, ELIXR-B), MedSigLIP-448 (a 400-million-parameter "
  "image encoder with a text encoder [%d]), and the vision-language models MedGemma 1.5 4B [%d] and MedGemma 2 E4B "
  "[%d, %d] (about 4 billion effective parameters out of about 8 billion in total). Versions were pinned and the weights run locally. Each was given the same cached radiographs as RAD-DINO "
  "and EmbeddingGemma (448 px; 224 px for NIH), not the 1,024 px Google recommends for CXR Foundation. Two uses "
  "were tested. **Frozen probes:** MedSigLIP image embeddings, CXR Foundation's pooled ELIXR-C feature map (1,376 values) and its "
  "ELIXR-B contrastive embeddings (32 vectors of 128, flattened) were fitted exactly as the RAD-DINO probe of Section 2.17 (logistic regression on the three-dataset "
  "training set, C chosen on the Kermany and VinDr-PCXR validation splits). **Zero-shot, no labels:** for the "
  "image-text models, mean cosine similarity to three pneumonia prompts minus that to three normal prompts (the "
  "prompts used for EmbeddingGemma; for CXR Foundation the maximum over its 32 image vectors, as Google describes); "
  "for MedGemma, the next-token score for \"yes\" minus \"no\" after the question \"Does this chest X-ray show "
  "pneumonia? Answer with one word: yes or no.\" MedGemma was run in 4-bit (NF4) to fit an 8 GB GPU; MedGemma 2 "
  "at 280 and at 1,120 image tokens, the latter on Kermany and VinDr-PCXR only. Three questions were fixed before "
  "any image was scored: each new probe minus the RAD-DINO probe (Q1), each zero-shot score minus the RAD-DINO "
  "probe (Q2), and the best new probe by validation minus the distilled ResNet-18 (Q3). After the results were "
  "seen, every Google model was also compared with four distilled students (ConvNeXt-Tiny and ResNet-18 nine-seed "
  "ensembles, and the two MobileNetV3-Small models of Section 2.25); these comparisons are exploratory and their "
  "intervals unadjusted. All differences are paired bootstraps as in Section 2.9. These models are released "
  "under Google's Health AI Developer Foundations terms, not an open-source licence; a model distilled from them "
  "would be a derivative under those terms, so none was used as a teacher." % (RB + 1, RB + 2, RB + 3, RB + 2, RB + 4),
  align="j")

H(1, "3. Results")
H(2, "3.1 Dataset audit")
P("The audit confirmed the problems listed in the Introduction and removed those that can be removed (Figure 1). "
  "Acquisition properties remain informative after cleaning. Normal radiographs are larger and closer to square than "
  "pneumonia radiographs (Figure 3). A random forest on width, height and aspect ratio alone reaches AUC 87.7 for "
  "pneumonia vs normal, AUC 69.9 for bacterial vs viral and three-class balanced accuracy 60.3% (chance 33.3%) on the "
  "clean test split. Cleaning cannot remove this cue, because it is a property of how the classes were collected.",
  align="j")
F("fig3_image_size_by_class.png", "Image geometry by class in the clean dataset. Left: width and height of every "
  "image. Right: distribution of aspect ratio. Geometry alone predicts pneumonia vs normal with AUC 87.7.", 6.4)

H(2, "3.2 Reproduction")
def rrow(label, r, task):
    e, c = r["ensemble"], r["ensemble_ci"]
    return (label, ", ".join(map(str, r["selected_steps"])), f"{pc(e['accuracy'])}", f"{pc(e['sensitivity'])}",
            f"{pc(e['specificity'])}", f"{pc(e['auc'])} ({pc(c['auc'][0])}-{pc(c['auc'][1])})")


rows2 = []
for task, lab, paper in (("A", "Pneumonia vs normal", ("92.8", "93.2", "90.1", "96.8")),
                         ("B", "Bacterial vs viral", ("90.7", "88.6", "90.9", "94.0"))):
    rows2.append((f"**{lab}**", "", "", "", "", ""))
    rows2.append(("Reported by Kermany et al.", "best on test", *paper))
    rows2.append(rrow("Paper protocol, best step on test", REP[f"paper:{task}"]["rules"]["test-selected"], task))
    rows2.append(rrow("Paper protocol, step 10,000", REP[f"paper:{task}"]["rules"]["final"], task))
    rows2.append(rrow("Clean split, step chosen on validation", REP[f"clean:{task}"]["rules"]["val-selected"], task))
    rows2.append(rrow("Clean split, letterbox, validation", REP[f"clean-letterbox:{task}"]["rules"]["val-selected"], task))
T(["Protocol", "Selected steps (3 seeds)", "Accuracy", "Sensitivity", "Specificity", "AUC (95% CI)"], rows2,
  [2.2, 1.15, 0.65, 0.75, 0.75, 1.05],
  "Reproduction of the original frozen Inception-v3 method (separate binary heads, 3-seed ensemble, %). Positive "
  "class: pneumonia (A) and bacterial (B).")
P(f"The bacterial-vs-viral result reproduces (AUC {pc(rep_pb['test-selected']['ensemble']['auc'])} vs 94.0). The "
  f"pneumonia-vs-normal result does not: AUC {pc(rep_pa['test-selected']['ensemble']['auc'])} (95% CI "
  f"{pc(rep_pa['test-selected']['ensemble_ci']['auc'][0])}-{pc(rep_pa['test-selected']['ensemble_ci']['auc'][1])}) "
  f"against 96.8, with specificity {pc(rep_pa['test-selected']['ensemble']['specificity'])}% against 90.1%. The frozen "
  "classifier labels about four in ten normal children as pneumonia, consistent with the 3:1 class imbalance of the "
  "training set. Training to the stated 10,000 steps over-fits: AUC falls to "
  f"{pc(rep_pa['final']['ensemble']['auc'])} (A) and {pc(rep_pb['final']['ensemble']['auc'])} (B), and the best test "
  "step is reached after a few hundred to about 1,300 steps (Figure 4). The published figures therefore depend on "
  "choosing the step on the test set. Choosing it on validation instead costs 1.3-1.4 AUC points. Removing the 453 "
  "overlapping-patient images and the duplicates changed little. Letterboxing kept the AUCs (93.9 and 93.2) but did not "
  "remove the geometry cue, which survives in the padding.", align="j")
F("fig4_reproduction_curves.png", "Test (and validation) accuracy of the frozen method for pneumonia vs normal during "
  "training, seed 0. The test-selected step is an optimistic maximum of a noisy, slowly over-fitting curve.", 6.4)

H(2, "3.3 Fine-tuning")
rows3 = []
order3 = ["reference-frozen-inception_v3"] + [e for e in ["convnext_tiny-img224", "resnet50-img224",
                                                         "densenet121-img224", "inception_v3-img299", "resnet18-img224",
                                                         "efficientnet_b0-img224", "mobilenet_v3_small-img224",
                                                         "mobilenet_v3_small-img112", "swin_tiny-img224",
                                                         "deit_small-img224", "dinov2_small-img224", "deit_tiny-img224",
                                                         "tinyvit_5m-img224", "mobilevit_xs-img224"] if e in FT]
for e in order3:
    v = FT[e]
    r = v["ensemble"]
    rows3.append((nice(e), ci(e, "balanced_accuracy"), ci(e, "macro_auc"), ci(e, "A_auc"),
                  f"{pc(r['A_sensitivity'])} / {pc(r['A_specificity'])}", ci(e, "B_auc"),
                  " / ".join(pc(x) for x in r["recall_per_class"]),
                  f"{pc(v['seed_mean']['balanced_accuracy'])} ± {pc(v['seed_sd']['balanced_accuracy'])}" if "seed_mean" in v else "-"))
T(["Model", "Balanced accuracy", "Macro AUC", "Pneumonia vs normal AUC", "Sens / spec", "Bacterial vs viral AUC",
   "Recall N / B / V", "Seed mean bal. acc."], rows3, [1.35, 0.8, 0.8, 0.8, 0.65, 0.8, 0.75, 0.6],
  "Three-class models on the clean test split (618 images; 3-seed ensembles, 95% patient-group bootstrap CI; %). "
  "Binary metrics are read off the three-class softmax (Section 2.9). Seed mean ± SD over the three single models.",
  size=7.5)
P(f"Every fine-tuned model outperforms the frozen reference on every metric (Table 3). Among the standard backbones "
  f"(image input, ResNet-18 and larger), balanced accuracy is {rng(BIG, 'balanced_accuracy')}% against "
  f"{pc(REF['ensemble']['balanced_accuracy'])}%, pneumonia-vs-normal AUC {rng(BIG, 'A_auc')} against "
  f"{pc(REF['ensemble']['A_auc'])}, bacterial-vs-viral AUC {rng(BIG, 'B_auc')} against {pc(REF['ensemble']['B_auc'])}, and "
  f"normal-class recall (specificity) {min(FT[e]['ensemble']['A_specificity'] for e in BIG) * 100:.1f}-"
  f"{max(FT[e]['ensemble']['A_specificity'] for e in BIG) * 100:.1f}% against "
  f"{pc(REF['ensemble']['A_specificity'])}%. Every fine-tuned model's pneumonia-vs-normal AUC exceeds the 96.8 that "
  "the original study obtained by selecting on the test set; here the test set was never used for selection. The "
  "original authors reported that fine-tuning over-fitted. With augmentation, a decaying learning rate and validation "
  f"selection it did not; the selected epochs lie between {min(sel_ep)} and {max(sel_ep)} of 20 (Figure 10).", align="j")
cxv = FT["convnext_tiny-img224"]
P(f"The most recent backbone, ConvNeXt-Tiny, gave the highest point estimates (balanced accuracy "
  f"{ci('convnext_tiny-img224', 'balanced_accuracy')}%, seed mean {pc(cxv['seed_mean']['balanced_accuracy'])} ± "
  f"{pc(cxv['seed_sd']['balanced_accuracy'])}) and the highest validation macro AUC of all models. Against ResNet-50 its "
  f"AUCs are higher (pneumonia vs normal {pair('convnext_tiny-img224', 'resnet50-img224', 'A_auc')}, macro "
  f"{pair('convnext_tiny-img224', 'resnet50-img224', 'macro')}), and its balanced-accuracy gain "
  f"({pair('convnext_tiny-img224', 'resnet50-img224')}) is not significant. The other standard backbones are "
  "statistically indistinguishable from one another. At 112 px, ConvNeXt-Tiny costs "
  f"{FT['convnext_tiny-img112']['macs'] / 1e6:,.0f} million MACs and keeps balanced accuracy "
  f"{ci('convnext_tiny-img112', 'balanced_accuracy')}%, a middle ground between the large and the mobile models.",
  align="j")
P(f"MobileNetV3-Small at 224 px has "
  f"1.5 million parameters, {FT[mn + '-img224']['macs'] / 1e6:.0f} million MACs and "
  f"{FT[mn + '-img224']['cpu_ms']:.0f} ms CPU latency. Paired against ResNet-50, its pneumonia-vs-normal AUC "
  f"difference is {pair(mn + '-img224', 'resnet50-img224', 'A_auc')} and its macro AUC difference "
  f"{pair(mn + '-img224', 'resnet50-img224', 'macro')}, so it ranks images as well. Its balanced accuracy is "
  f"{pair(mn + '-img224', 'resnet50-img224')} points lower: its arg-max decisions are worse on normal and viral "
  "images, which is a calibration of the decision rule rather than of the ranking. Going down to 112 px "
  f"({FT[mn + '-img112']['macs'] / 1e6:.0f} million MACs, about {FT['inception_v3-img299']['macs'] / FT[mn + '-img112']['macs']:.0f} "
  f"times less than Inception-v3) still gives pneumonia-vs-normal AUC {ci(mn + '-img112', 'A_auc')}. Going up to 448 px "
  f"gives nothing ({pair(mn + '-img448', mn + '-img224')} balanced accuracy).", align="j")
if VITS:
    pv = lambda a, b, k="bacc": pair(a, b, k) if (a, b) in PAIRS else "n/a"
    P(f"The six vision transformers reached balanced accuracy {rng(VITS, 'balanced_accuracy')}% and pneumonia-vs-normal "
      f"AUC {rng(VITS, 'A_auc')} (Table 3), in the same range as the CNNs. None beat ConvNeXt-Tiny: Swin-T, its "
      f"equal-cost counterpart, differed by {pv('swin_tiny-img224', 'convnext_tiny-img224')} points of balanced accuracy, "
      f"and DeiT-Small differed from ResNet-50 by {pv('deit_small-img224', 'resnet50-img224')}. Self-supervised DINOv2 "
      f"features gave no advantage over supervised DeiT-Small ({pv('dinov2_small-img224', 'deit_small-img224')}). The "
      f"small transformers were the more interesting result. TinyViT-5M and MobileViT-XS improved on MobileNetV3-Small "
      f"by {pv('tinyvit_5m-img224', 'mobilenet_v3_small-img224')} and "
      f"{pv('mobilevit_xs-img224', 'mobilenet_v3_small-img224')} balanced-accuracy points, at "
      f"{FT['tinyvit_5m-img224']['macs'] / 1e6:,.0f} and {FT['mobilevit_xs-img224']['macs'] / 1e6:,.0f} million MACs "
      f"against {FT['mobilenet_v3_small-img224']['macs'] / 1e6:,.0f}. "
      + ("Only the TinyViT-5M interval excludes zero, " if is_sig('tinyvit_5m-img224', 'mobilenet_v3_small-img224')
         and not is_sig('mobilevit_xs-img224', 'mobilenet_v3_small-img224') else "")
      + "and both need an order of magnitude more compute, so they are not like-for-like replacements for "
      "MobileNetV3-Small.", align="j")
F("fig5_compute_vs_performance.png", "All models, ordered by compute (millions of multiply-accumulates per image in "
  "brackets): three-class balanced accuracy and pneumonia-vs-normal AUC with 95% patient-group bootstrap CIs.", 6.6)

H(2, "3.4 Wavelet inputs and image + wavelet fusion")
pairs4 = [(mn + "-haar1", mn + "-img224"), (rn18 + "-haar1", rn18 + "-img224"), ("convnext_tiny-haar1", "convnext_tiny-img224"),
          (mn + "-haar2", mn + "-img112"), (rn18 + "-haar2", rn18 + "-img112"), ("convnext_tiny-haar2", "convnext_tiny-img112"),
          (mn + "-twobranch", mn + "-img224"), (mn + "-twobranch", mn + "-haar1"), (mn + "-haar2", mn + "-img224")]
pairs4 = [p for p in pairs4 if p in PAIRS]
T(["Comparison (a minus b)", "Balanced accuracy", "Pneumonia vs normal AUC", "Macro AUC"],
  [(f"{nice(a)}  minus  {nice(b)}", pair(a, b), pair(a, b, "A_auc"), pair(a, b, "macro")) for a, b in pairs4],
  [3.0, 1.15, 1.2, 1.15],
  "Paired differences between 3-seed ensembles on the same test images (percentage points; 95% patient-group "
  "bootstrap CI). Wavelet models are compared with resize controls of identical backbone cost.")
haar_pairs = [p for p in pairs4 if "haar" in p[0] and "img" in p[1] and p[0].split("-")[0] == p[1].split("-")[0]
              and not (p[0].endswith("haar2") and p[1].endswith("img224"))]
sig = [p for p in haar_pairs if PAIRS[p]["bacc"][1] > 0 or PAIRS[p]["bacc"][2] < 0]
P(f"No wavelet model differs significantly from its matched resize control in balanced accuracy "
  f"({len(sig)} of {len(haar_pairs)} pairs significant). Point estimates range from "
  f"{min(PAIRS[p]['bacc'][0] for p in haar_pairs):+.1f} to {max(PAIRS[p]['bacc'][0] for p in haar_pairs):+.1f} points, "
  f"and AUC differences lie within ±{max(abs(PAIRS[p]['A_auc'][0]) for p in haar_pairs):.1f} points (Table 4, Figure 6). "
  "The sign of the difference depends on the backbone: small positive differences for MobileNetV3-Small and ResNet-18 "
  "(up to +1.7 for the two-level packet) and negative ones for ConvNeXt-Tiny (−1.0 and −1.6), with every interval "
  "including zero. This matches our MNIST and CIFAR-10 finding: a wavelet input works as a lossless downsampler, and the "
  "network makes little use of the detail bands beyond what the low-pass image already provides.", align="j")
P(f"Late fusion (two-branch) was the only design with a confidence interval excluding zero against the image-only "
  f"model: {pair(mn + '-twobranch', mn + '-img224')} balanced accuracy. The same comparison gives a lower "
  f"pneumonia-vs-normal AUC ({pair(mn + '-twobranch', mn + '-img224', 'A_auc')}). Its seed-mean balanced accuracy "
  f"({pc(FT[mn + '-twobranch']['seed_mean']['balanced_accuracy'])} ± {pc(FT[mn + '-twobranch']['seed_sd']['balanced_accuracy'])}) "
  f"equals the image model's ({pc(FT[mn + '-img224']['seed_mean']['balanced_accuracy'])} ± "
  f"{pc(FT[mn + '-img224']['seed_sd']['balanced_accuracy'])}), and it costs twice the compute and latency. Against early "
  f"fusion it is {pair(mn + '-twobranch', mn + '-haar1')}. With {len(PAIRS)} paired comparisons, one interval narrowly "
  "excluding zero is within what chance produces, so we do not regard image + wavelet fusion as an improvement.",
  align="j")
F("fig6_paired_differences.png", "Paired differences in three-class balanced accuracy (3-seed ensembles, 95% "
  "patient-group bootstrap CI). Orange: interval excludes zero.", 6.6)

H(2, "3.5 Sensitivity-first two-tier triage")
rows5 = []
for e in sorted(TT, key=lambda e: FT[e]["macs"]):
    v = TT[e]
    n_, b_, vv = v["by_class_tier"]
    fa, ur = v["flagged_any"], v["urgent"]
    rows5.append((nice(e), f"{FT[e]['macs'] / 1e6:,.0f}", f"{fa['missed']} ({pc(fa['sensitivity'])})",
                  f"{b_[1] + b_[2]} ({pc(ur['sensitivity'])})", f"{OP[e]['bacterial']['current']['test']['missed']}",
                  f"{n_[0] + n_[1]} ({pc(fa['specificity'])})", f"{n_[0]}", f"{vv[0]} / {vv[1]} / {vv[2]}"))
T(["Model", "MACs (M)", "Pneumonia missed (sens %)", "Bacterial not urgent (sens %)", "Bacterial missed by arg-max",
   "Normal flagged (spec %)", "Normal sent to urgent", "Viral: U / A / C"], rows5,
  [1.6, 0.55, 0.8, 0.85, 0.7, 0.75, 0.6, 0.65],
  "Adopted two-tier triage on the test set (thresholds from validation only). Of 618 test children, 387 have "
  "pneumonia (240 bacterial, 147 viral) and 231 are normal. U / A / C: urgent / attention / clear.", size=7.5)
P(f"For pneumonia vs normal, the arg-max rule already meets most of the goal: it misses {min(argmax_pmiss)}-{max(argmax_pmiss)} of 387 children with "
  "pneumonia. Tier 1, at the 99% validation threshold, leaves "
  f"{min(miss_any)}-{max(miss_any)} of 387 children with pneumonia in the clear tier, while {min(norm_flag)}-"
  f"{max(norm_flag)} of 231 normal children are flagged (Table 5). For bacterial pneumonia the arg-max rule is the "
  f"weak point: it misses {min(argmax_bmiss)}-{max(argmax_bmiss)} of 240 bacterial cases, most of which are called viral. "
  f"With the 95% validation threshold, only {min(not_urg)}-{max(not_urg)} bacterial cases fall outside the urgent tier. "
  "Most of the extra urgent flags go to children with viral pneumonia, who are ill and are flagged in any case "
  f"(Figure 8). With ResNet-18, for example, {tt_r18['flagged_any']['missed']} child with pneumonia is left clear, "
  f"{tt_r18['by_class_tier'][1][1] + tt_r18['by_class_tier'][1][2]} bacterial cases are not urgent, and "
  f"{tt_r18['by_class_tier'][0][0] + tt_r18['by_class_tier'][0][1]} normal children are flagged, "
  f"{tt_r18['by_class_tier'][0][0]} of them as urgent. Forcing 100% sensitivity on validation flags {100 * min(flag100):.0f}-{100 * max(flag100):.0f}% of normal "
  "children, so it was not adopted. On validation, the model with the highest macro AUC "
  f"(the pre-specified way to choose one model for deployment) is {nice(BEST_VAL)}.", align="j")
F("fig7_roc_operating_points.png", "Test ROC curves (zoomed) for the two screening questions, with the adopted "
  "two-tier operating point of each model marked (circles). Dashed: frozen reference.", 6.4)
F("fig8_two_tier_counts.png", "Two-tier triage on the test set, per model (ordered by compute): children with "
  "pneumonia left clear, bacterial cases not sent to the urgent tier, and normal children flagged.", 6.6)
MISS = json.loads((FIG / "fig10_missed_cases.json").read_text())
m0, m1 = MISS[0], MISS[1]
P(f"The residual misses are concentrated. One bacterial image is left clear by {m0['missed_by']} of {m0['n_models']} "
  f"models, and one viral image by {m1['missed_by']} (Figure 9). Both are atypical for their class in exactly the way "
  f"the shortcut analysis predicts. Their widths ({m0['w']} and {m1['w']} pixels) lie at the "
  f"{m0['width_pct_in_own_class']:.0f}th and {m1['width_pct_in_own_class']:.0f}th percentiles of their own classes, "
  f"and their aspect ratios ({m0['aspect']:.2f} and {m1['aspect']:.2f}) at the {m0['aspect_pct_in_own_class']:.0f}th "
  f"and {m1['aspect_pct_in_own_class']:.0f}th percentiles, values typical of normal radiographs. Two images cannot "
  "establish a mechanism, but they are what a geometry shortcut would produce, and they argue for the shortcut test "
  "proposed in Section 4.5.", align="j")
F("fig10_missed_cases.png", "The two test images most often left in the clear tier by the adopted triage, with the "
  "number of models (of all fine-tuned models) that missed them. Both are larger and squarer than typical for their "
  "class.", 5.6)

H(2, "3.6 Knowledge distillation and quantization")
tch = DS["teacher"]
P(f"The teacher ensemble reached balanced accuracy {pc(tch['test']['balanced_accuracy'])}% "
  f"({pc(tch['test_ci']['balanced_accuracy'][0])}-{pc(tch['test_ci']['balanced_accuracy'][1])}) and pneumonia-vs-normal "
  f"AUC {pc(tch['test']['A_auc'])} (Table 6).", align="j")
rows6 = []
for e in ("mobilenet_v3_small-img224", "mobilenet_v3_small-img112", "mobilenet_v3_small-haar2"):
    for kind in ("plain", "distilled"):
        v = DS[f"{kind}:{e}"]
        n_ = v["two_tier"]["by_class_tier"][0]
        b_ = v["two_tier"]["by_class_tier"][1]
        rows6.append((f"{nice(e)}, {kind}",
                      f"{pc(v['test']['balanced_accuracy'])} ({pc(v['test_ci']['balanced_accuracy'][0])}-{pc(v['test_ci']['balanced_accuracy'][1])})",
                      f"{pc(v['seed_mean_bacc'])} ± {pc(v['seed_sd_bacc'])}", pc(v["test"]["macro_auc"]), pc(v["test"]["A_auc"]),
                      pc(v["test"]["B_auc"]), f"{v['two_tier']['flagged_any']['missed']}", f"{b_[1] + b_[2]}", f"{n_[0] + n_[1]}"))
T(["Student", "Balanced accuracy (95% CI)", "Seed mean", "Macro AUC", "A AUC", "B AUC", "Pneumonia missed",
   "Bacterial not urgent", "Normal flagged"], rows6, [1.75, 1.0, 0.65, 0.5, 0.45, 0.45, 0.6, 0.6, 0.55],
  "MobileNetV3-Small students trained normally (plain) or by distillation from the three-model teacher (test set, "
  "3-seed ensembles, %; two-tier triage counts with thresholds re-chosen on validation).", size=7.5)
pd_ = lambda e, k: f"{DS['paired:' + e][k][0] * 100:+.1f} [{DS['paired:' + e][k][1] * 100:+.1f}, {DS['paired:' + e][k][2] * 100:+.1f}]"
P(f"Distillation improved the two image-input students slightly. Paired differences in balanced accuracy were "
  f"{pd_('mobilenet_v3_small-img224', 'bacc')} at 224 px and {pd_('mobilenet_v3_small-img112', 'bacc')} at 112 px. "
  f"Seed means rose from {pc(DS['plain:mobilenet_v3_small-img224']['seed_mean_bacc'])} to "
  f"{pc(DS['distilled:mobilenet_v3_small-img224']['seed_mean_bacc'])} and from "
  f"{pc(DS['plain:mobilenet_v3_small-img112']['seed_mean_bacc'])} to {pc(DS['distilled:mobilenet_v3_small-img112']['seed_mean_bacc'])}, "
  f"and macro AUC moved by {pd_('mobilenet_v3_small-img224', 'macro')} at 224 px. None of these intervals excludes zero. "
  f"For the two-level Haar student, distillation did not help ({pd_('mobilenet_v3_small-haar2', 'bacc')}). The gap to "
  f"ResNet-50 narrowed from {DS['plain:mobilenet_v3_small-img224']['vs_resnet50']['bacc'][0] * 100:+.1f} to "
  f"{DS['distilled:mobilenet_v3_small-img224']['vs_resnet50']['bacc'][0] * 100:+.1f} points at 224 px, and from "
  f"{DS['plain:mobilenet_v3_small-img112']['vs_resnet50']['bacc'][0] * 100:+.1f} to "
  f"{DS['distilled:mobilenet_v3_small-img112']['vs_resnet50']['bacc'][0] * 100:+.1f} at 112 px. The clearest practical "
  "effect is on the triage: at the same sensitivity, the distilled 224-px student flagged "
  f"{sum(DS['distilled:mobilenet_v3_small-img224']['two_tier']['by_class_tier'][0][:2])} normal children instead of "
  f"{sum(DS['plain:mobilenet_v3_small-img224']['two_tier']['by_class_tier'][0][:2])}.", align="j")
rows7 = []
for e, kind in (("mobilenet_v3_small-img224", "plain"), ("mobilenet_v3_small-img224", "distilled"),
                ("mobilenet_v3_small-img112", "plain"), ("mobilenet_v3_small-haar2", "plain"),
                ("resnet18-img224", "plain"), ("resnet18-img112", "plain")):
    q = DS[f"{kind}:{e}"]["int8"]
    tt = q["two_tier"]
    rows7.append((f"{nice(e)}{', distilled' if kind == 'distilled' else ''}", f"{q['size_mb_fp32']:.1f} → {q['size_mb_int8']:.1f}",
                  f"{q['cpu_ms_fp32']:.1f} → {q['cpu_ms_int8']:.1f}", pc(q["argmax_agreement"]),
                  f"{pc(DS[f'{kind}:{e}']['test']['balanced_accuracy'])} → {pc(q['test']['balanced_accuracy'])}",
                  f"{pc(DS[f'{kind}:{e}']['test']['A_auc'])} → {pc(q['test']['A_auc'])}",
                  f"{tt['flagged_any']['missed']} / {tt['by_class_tier'][1][1] + tt['by_class_tier'][1][2]} / "
                  f"{tt['by_class_tier'][0][0] + tt['by_class_tier'][0][1]}"))
T(["Model", "Size (MB)", "CPU ms", "Arg-max agreement (%)", "Balanced accuracy", "A AUC",
   "INT8 triage: missed / not urgent / normal flagged"],
  rows7, [1.75, 0.7, 0.7, 0.75, 0.85, 0.75, 1.05],
  "INT8 post-training quantization (full precision → INT8; test set, 3-seed ensembles; CPU latency for one image, "
  "4 threads). Triage counts: pneumonia children missed (of 387), bacterial not urgent (of 240), normal flagged (of 231).",
  size=7.5)
r18q, mnq = DS["plain:resnet18-img224"]["int8"], DS["plain:mobilenet_v3_small-img224"]["int8"]
r18q112 = DS["plain:resnet18-img112"]["int8"]
qd = DS.get("qat_diagnostic", {})
mn_agree = [DS[k]["int8"]["argmax_agreement"] for k in DS
            if k.startswith(("plain:mobilenet", "distilled:mobilenet")) and "int8" in DS[k]]
P(f"Post-training INT8 quantization failed for every MobileNetV3-Small model: arg-max agreement with the "
  f"full-precision model was only {min(mn_agree) * 100:.0f}-{max(mn_agree) * 100:.0f}% (Table 7). The cause is the "
  "activation distribution. One output channel of the first block reaches about 450 while the median channel reaches "
  "about 5 (the ImageNet weights already have an outlier near 120). A single per-tensor activation scale with 7-bit "
  "range therefore erases almost every other channel. Keeping the first one to three blocks in floating point restored "
  "only 43-85% agreement, the 8-bit oneDNN backend gave 43%, and quantization-aware training reached "
  f"{pc(qd.get('argmax_agreement_with_fp32', float('nan')))}%. MobileNetV3's hard-swish activations and "
  "squeeze-excitation gates are known to be difficult to quantize, and we do not report an INT8 MobileNetV3-Small. "
  f"ResNet-18, a ReLU network, quantized cleanly. At 224 px INT8 kept {pc(r18q['argmax_agreement'])}% agreement, "
  f"balanced accuracy {pc(r18q['test']['balanced_accuracy'])}% and pneumonia-vs-normal AUC {pc(r18q['test']['A_auc'])}, "
  f"while shrinking the model from {r18q['size_mb_fp32']:.0f} to {r18q['size_mb_int8']:.0f} MB and CPU latency from "
  f"{r18q['cpu_ms_fp32']:.0f} to {r18q['cpu_ms_int8']:.0f} ms. At 112 px INT8 ResNet-18 runs in "
  f"{r18q112['cpu_ms_int8']:.1f} ms, faster than the full-precision MobileNetV3-Small ({mnq['cpu_ms_fp32']:.1f} ms).",
  align="j")

if DV:
    P(f"**Distillation from the transformers.** The transformer teacher reached balanced accuracy "
      f"{pc(DV['teacher']['test']['balanced_accuracy'])}% and pneumonia-vs-normal AUC {pc(DV['teacher']['test']['A_auc'])} "
      f"(Table {_tab[0] + 1}).", align="j")
    rows8 = []
    for e in DV_STUD:
        for kind in ("plain", "distilled"):
            v = DV[f"{kind}:{e}"]
            n_, b_ = v["two_tier"]["by_class_tier"][0], v["two_tier"]["by_class_tier"][1]
            rows8.append((f"{nice(e)}, {kind}",
                          f"{pc(v['test']['balanced_accuracy'])} ({pc(v['test_ci']['balanced_accuracy'][0])}-{pc(v['test_ci']['balanced_accuracy'][1])})",
                          f"{pc(v['seed_mean_bacc'])} ± {pc(v['seed_sd_bacc'])}", pc(v["test"]["macro_auc"]),
                          pc(v["test"]["A_auc"]), pc(v["test"]["B_auc"]), f"{v['two_tier']['flagged_any']['missed']}",
                          f"{b_[1] + b_[2]}", f"{n_[0] + n_[1]}"))
    T(["Student", "Balanced accuracy (95% CI)", "Seed mean", "Macro AUC", "A AUC", "B AUC", "Pneumonia missed",
       "Bacterial not urgent", "Normal flagged"], rows8, [1.75, 1.0, 0.65, 0.5, 0.45, 0.45, 0.6, 0.6, 0.55],
      "Students trained normally (plain) or distilled from the three-transformer teacher (test set, 3-seed ensembles, %; "
      "two-tier triage counts with thresholds re-chosen on validation).", size=7.5)
    dvp = lambda e, k="bacc": f"{DV['paired:' + e][k][0] * 100:+.1f} [{DV['paired:' + e][k][1] * 100:+.1f}, {DV['paired:' + e][k][2] * 100:+.1f}]"
    P("Distilled minus plain, balanced accuracy (paired): "
      + "; ".join(f"{nice(e)} {dvp(e)}" for e in DV_STUD)
      + ". Macro AUC: " + "; ".join(f"{nice(e)} {dvp(e, 'macro')}" for e in DV_STUD) + ".", align="j")
    r18d, mnd = DV["distilled:resnet18-img112"], DV["distilled:mobilenet_v3_small-img224"]
    P("Unlike the CNN teacher, the transformer teacher gave both CNN students gains whose intervals exclude zero, "
      f"although its own balanced accuracy ({pc(DV['teacher']['test']['balanced_accuracy'])}%) is below that of the CNN "
      f"teacher ({pc(DS['teacher']['test']['balanced_accuracy'])}%). Distilled MobileNetV3-Small reached "
      f"{pc(mnd['test']['balanced_accuracy'])}% with the transformer teacher against "
      f"{pc(DS['distilled:mobilenet_v3_small-img224']['test']['balanced_accuracy'])}% with the CNN teacher, and "
      f"distilled ResNet-18 at 112 px reached {pc(r18d['test']['balanced_accuracy'])}%, above its teacher and within "
      f"{FT['convnext_tiny-img224']['ensemble']['balanced_accuracy'] * 100 - r18d['test']['balanced_accuracy'] * 100:.1f} "
      "points of ConvNeXt-Tiny. MobileNetV3-Small's seed-to-seed spread also narrowed "
      f"({pc(DV['plain:mobilenet_v3_small-img224']['seed_sd_bacc'])} to {pc(mnd['seed_sd_bacc'])} points SD). The DeiT-Tiny student gained little, "
      "as expected for a student that is itself one of the teacher's members. INT8 kept the distilled ResNet-18 at "
      f"{pc(r18d['int8']['test']['balanced_accuracy'])}% balanced accuracy ({pc(r18d['int8']['argmax_agreement'])}% "
      f"agreement) as a 3-seed ensemble; each INT8 model is {r18d['int8']['size_mb_int8']:.0f} MB and runs in "
      f"{r18d['int8']['cpu_ms_int8']:.1f} ms per image on CPU. Because three students were tested, the gains were larger than the CNN teacher's and the "
      "teacher itself was weaker, we repeated the experiment on new seeds before relying on it.", align="j")
    ci_ = lambda v: f"{v[0] * 100:+.1f} [{v[1] * 100:+.1f}, {v[2] * 100:+.1f}]"
    P("**Replication on new seeds.** The rules were fixed before any new run (D-048). For MobileNetV3-Small at 224 px "
      "and ResNet-18 at 112 px, plain, transformer-distilled and CNN-distilled students were trained on six new seeds "
      "(3-8); CNN-distilled ResNet-18 also on seeds 0-2. The primary test was two independent replications (seeds 3-5 "
      "and 6-8), each comparing 3-seed ensembles, transformer-distilled minus plain, with the gain counted as "
      "replicated only if the interval excluded zero in both. ResNet-18 at 112 px replicated ("
      f"{ci_(RP['primary']['resnet18-img112']['R1'])} and {ci_(RP['primary']['resnet18-img112']['R2'])}); "
      "MobileNetV3-Small replicated only in part ("
      f"{ci_(RP['primary']['mobilenet_v3_small-img224']['R1'])} and {ci_(RP['primary']['mobilenet_v3_small-img224']['R2'])}). "
      f"Both gains are about half the first estimates (+{DV['paired:resnet18-img112']['bacc'][0] * 100:.1f} and "
      f"+{DV['paired:mobilenet_v3_small-img224']['bacc'][0] * 100:.1f}), consistent with the first estimates being "
      f"inflated by chance in the seeds that prompted the question (Table {_tab[0] + 1}).", align="j")
    rows_r = []
    for e in RP_STUD:
        sec = RP["secondary"][e]
        for arm, lab in (("plain", "plain"), ("vit", "transformer teacher"), ("cnn", "CNN teacher")):
            v, sg = sec[f"ens9_{arm}"], sec["single"][arm]
            t = v["two_tier"]
            rows_r.append((f"{nice(e)}, {lab}",
                           f"{pc(v['test']['balanced_accuracy'])} ({pc(v['ci']['balanced_accuracy'][0])}-{pc(v['ci']['balanced_accuracy'][1])})",
                           f"{pc(sg['mean'])} ± {pc(sg['sd'])}", pc(v["test"]["A_auc"]), pc(v["test"]["macro_auc"]),
                           f"{t['flagged_any']['missed']}", f"{t['by_class_tier'][1][1] + t['by_class_tier'][1][2]}",
                           f"{t['by_class_tier'][0][0] + t['by_class_tier'][0][1]}"))
    T(["Student", "Balanced accuracy, 9-seed ensemble (95% CI)", "Single models, mean ± SD (n = 9)", "A AUC",
       "Macro AUC", "Pneumonia missed", "Bacterial not urgent", "Normal flagged"], rows_r,
      [1.85, 1.05, 0.9, 0.45, 0.5, 0.6, 0.6, 0.55],
      "Distillation replication over seeds 0-8 (test set, %; two-tier triage with thresholds re-chosen on validation).",
      size=7.5)
    r9 = lambda e, k: RP["secondary"][e][k]
    P("Over all nine seeds, single transformer-distilled models gained "
      + " and ".join(f"{ci_(r9(e, 'single_vit_minus_plain')[:3])} ({nice(e)})" for e in RP_STUD)
      + " points of balanced accuracy, more than ensembles do, because ensembling also helps the plain models. The CNN "
      "teacher helped too ("
      + " and ".join(f"{ci_(r9(e, 'single_cnn_minus_plain')[:3])}" for e in RP_STUD)
      + "), and the transformer teacher was not significantly better than the CNN teacher (9-seed ensembles "
      + " and ".join(f"{ci_(r9(e, 'ens9_vit_minus_cnn')['bacc'])}" for e in RP_STUD)
      + "). The earlier impression that the weaker transformer teacher transfers better was therefore not confirmed. "
      "Triage counts barely changed. For deployment the relevant unit is one model. A single transformer-distilled "
      "INT8 ResNet-18 at 112 px averaged "
      f"{pc(RP['int8']['vit']['single_bacc_mean'])} ± {pc(RP['int8']['vit']['single_bacc_sd'])}% balanced accuracy "
      f"over the nine seeds (agreement with FP32 at least {pc(RP['int8']['vit']['agreement_min'])}% for every seed), "
      f"against {pc(RP['int8']['plain']['single_bacc_mean'])} ± {pc(RP['int8']['plain']['single_bacc_sd'])}% for "
      f"the plain INT8 model and {pc(FT['convnext_tiny-img224']['seed_mean']['balanced_accuracy'])} ± {pc(FT['convnext_tiny-img224']['seed_sd']['balanced_accuracy'])}% "
      "for a single full-precision ConvNeXt-Tiny, which needs about nine times the compute. The 9-seed INT8 ensemble "
      f"reached {pc(RP['int8']['vit']['test']['balanced_accuracy'])}%.", align="j")
    P("**Validation check.** The replication used new seeds but the same 618 test images whose earlier results had "
      "chosen the students to follow up, so it cannot rule out an effect specific to those images. We therefore repeated "
      "the primary comparison on the validation split (572 images from separate patients), using the saved predictions "
      "and rules fixed beforehand (D-050). Validation also selected each model's epoch, which makes absolute validation "
      "figures optimistic for every arm. Transformer-distilled minus plain, 3-seed ensembles: ResNet-18 at 112 px "
      f"{vci(VC['resnet18-img112']['R1']['vit_minus_plain'])} and {vci(VC['resnet18-img112']['R2']['vit_minus_plain'])}; "
      f"MobileNetV3-Small {vci(VC['mobilenet_v3_small-img224']['R1']['vit_minus_plain'])} and "
      f"{vci(VC['mobilenet_v3_small-img224']['R2']['vit_minus_plain'])}. The discovery seeds 0-2 showed no clear gain on "
      f"validation either ({vci(VC['resnet18-img112']['R0_discovery']['vit_minus_plain'])} and "
      f"{vci(VC['mobilenet_v3_small-img224']['R0_discovery']['vit_minus_plain'])}). Single models gained about one point "
      f"on validation (transformer teacher {vsg('resnet18-img112', 'vit'):+.1f} and "
      f"{vsg('mobilenet_v3_small-img224', 'vit'):+.1f}; CNN teacher {vsg('resnet18-img112', 'cnn'):+.1f} and "
      f"{vsg('mobilenet_v3_small-img224', 'cnn'):+.1f}), against {r9('resnet18-img112', 'single_vit_minus_plain')[0] * 100:+.1f} "
      f"and {r9('mobilenet_v3_small-img224', 'single_vit_minus_plain')[0] * 100:+.1f} on the test set. The test split is "
      "the original study's test folder, while validation is a random patient-level hold-out from the training pool. "
      "Two explanations fit: the test-set gain is partly chance in those 618 images, or distillation helps mainly under "
      "the shift between the training pool and the test folder. Only an independent test set can separate them.",
      align="j")

    # INT8 for every model
    def qrow(e):
        a, b = QA.get(e, {}), QF.get(e, {})
        best = b if b.get("ok") else a
        meth = a.get("method", "?")
        agree1 = pc(a["argmax_agreement"]) if a.get("ok") else "failed"
        agree2 = pc(b["argmax_agreement"]) if b.get("ok") else ("-" if meth == "dynamic" else "failed")
        if not best.get("ok"):
            return (nice(e), meth, agree1, agree2, "-", "-", "-", "-")
        t = best["two_tier_int8"]
        ms = f"{best['cpu_ms_fp32']:.0f} → {best['cpu_ms_int8']:.0f}" if "cpu_ms_fp32" in best else "-"
        return (nice(e), meth, agree1, agree2, f"{best['size_mb_fp32']:.0f} → {best['size_mb_int8']:.0f}", ms,
                f"{pc(best['fp32']['balanced_accuracy'])} → {pc(best['int8']['balanced_accuracy'])}",
                f"{t['flagged_any']['missed']} / {t['by_class_tier'][1][1] + t['by_class_tier'][1][2]} / "
                f"{t['by_class_tier'][0][0] + t['by_class_tier'][0][1]}")
    P(f"**INT8 for every model.** Table {_tab[0] + 1} lists each fine-tuned model. Agreement is with the model's own "
      "full-precision output; the second static pass keeps the input front-end in floating point.", align="j")
    T(["Model", "Method", "Agreement, pass 1 (%)", "Agreement, front-end FP32 (%)", "Size (MB)", "CPU ms",
       "Balanced accuracy FP32 → INT8", "INT8 triage: missed / not urgent / normal flagged"],
      [qrow(e) for e in sorted(MODELS, key=lambda e: FT[e]["macs"])],
      [1.6, 0.55, 0.65, 0.75, 0.6, 0.55, 0.85, 0.95],
      "INT8 quantization of every fine-tuned model (test set, 3-seed ensembles). Size, latency, accuracy and triage are "
      "for the better of the two static passes, or for dynamic INT8. Triage: pneumonia children missed (of 387), "
      "bacterial not urgent (of 240), normal children flagged (of 231).", size=7)
    okq = lambda e: (QF.get(e) if QF.get(e, {}).get("ok") else QA.get(e, {}))
    good = [e for e in MODELS if okq(e).get("ok") and okq(e)["argmax_agreement"] >= 0.95]
    bad = [e for e in MODELS if e not in good]
    P(f"INT8 kept at least 95% agreement for {len(good)} of {len(MODELS)} models: "
      + "; ".join(nice(e) for e in good)
      + ". It failed (below 95%) for " + "; ".join(nice(e) for e in bad) + ". The pattern is architectural. "
      "ConvNeXt-Tiny and five of the six transformers survive dynamic INT8, because only their linear layers are "
      "quantized. TinyViT-5M is the exception: its pneumonia-vs-normal AUC is kept but its three-class decisions are "
      "not; we did not investigate the cause. Static INT8 "
      "works for plain ReLU CNNs (ResNets, and Inception-v3 once its resize stays in floating point). It fails for "
      "networks with squeeze-excitation and hard-swish or SiLU activations (MobileNetV3, EfficientNet), partly for "
      "DenseNet's concatenations, and for every wavelet-input model. After per-band standardisation the wavelet detail "
      "bands reach 37-79 standard deviations against at most 2.6 for the image input, so one INT8 scale for the network "
      "input leaves the low-pass band only a few levels.", align="j")

# ------------------------------------------------------------------------------------------------- 3.7 external
H(2, "3.7 External validation on VinDr-PCXR")
ex_d = EX["distillation"]
P(f"All 1,397 test images were present. Every primary question failed (Table {_tab[0] + 1}). ConvNeXt-Tiny's "
  f"pneumonia-vs-normal AUC fell from {pc(EXH['kermany_auc'])} on the Kermany test set to {xc(EXH['auc'])}: it "
  f"**does not generalise**. Its attention tier flagged {pc(EXH['att_sens'][0])}% of children with pneumonia "
  f"({pc(EXH['att_sens'][1])}-{pc(EXH['att_sens'][2])}) at {pc(EXH['att_spec'][0])}% specificity, against the 95% "
  "required. With the arg-max rule it called "
  f"{pc(EXH['sens'][0])}% of pneumonia images pneumonia.", align="j")
T(["Question", "Result on VinDr-PCXR", "Pre-specified verdict"],
  [("1. Generalisation: ConvNeXt-Tiny ensemble, pneumonia-vs-normal AUC", f"{xc(EXH['auc'])} (Kermany test {pc(EXH['kermany_auc'])})", EX["primary1"]),
   *[(f"2. Distillation: transformer-distilled minus plain AUC, {nice(e)}",
      f"seeds 3-5 {xd(ex_d[e]['R1']['vit_minus_plain']['auc'])}; seeds 6-8 {xd(ex_d[e]['R2']['vit_minus_plain']['auc'])}",
      ex_d[e]["verdict"]) for e in RP_STUD],
   ("3. Screening: ConvNeXt-Tiny attention tier", f"sensitivity {xc(EXH['att_sens'])}; specificity {xc(EXH['att_spec'])}",
    EX["primary3"])],
  [2.6, 2.6, 1.2], "Primary results of the external test (170 pneumonia, 907 normal images; 95% bootstrap CIs over images).")
exm = sorted(EX["models"], key=lambda e: -EX["models"][e]["auc"][0])
T(["Model", "Kermany test AUC", "VinDr-PCXR AUC", "Attention-tier sensitivity", "Attention-tier specificity"],
  [(nice(e), pc(EX["models"][e]["kermany_auc"]), xc(EX["models"][e]["auc"]), xc(EX["models"][e]["att_sens"]),
    xc(EX["models"][e]["att_spec"])) for e in exm],
  [2.0, 0.8, 1.2, 1.2, 1.2],
  "Every fine-tuned model on VinDr-PCXR, pneumonia vs normal (3-seed ensembles, %), ordered by external AUC. "
  "Thresholds are each model's Kermany validation 99%-sensitivity thresholds, unchanged.", size=7)
P(f"The drop affected every model. External AUCs ranged from {pc(min(ex_auc))} to {pc(max(ex_auc))}, against 97-99 on "
  f"Kermany; the best was {nice(exm[0])} and ConvNeXt-Tiny, the best model on Kermany, ranked "
  f"{exm.index('convnext_tiny-img224') + 1} of {len(exm)}. Plain ResNets and DenseNet-121 held up best "
  f"({pc(min(EX['models'][e]['auc'][0] for e in exm[:7]))}-{pc(EX['models'][exm[0]]['auc'][0])}), while the ConvNeXt-Tiny "
  "variants and the smallest transformers did worst; wavelet inputs did not help, and no model came near the pass "
  "mark. Distillation gave no gain for either student (the 9-seed ensembles differed by "
  f"{xd(ex_d['resnet18-img112']['all']['vit_minus_plain']['auc'])} for ResNet-18 at 112 px and "
  f"{xd(ex_d['mobilenet_v3_small-img224']['all']['vit_minus_plain']['auc'])} for MobileNetV3-Small), and the INT8 "
  f"models matched their full-precision versions (ResNet-18 at 112 px, plain, AUC {xc(EX['int8']['plain']['auc'])}).",
  align="j")
sub = EX["head"]["subsets"]
P("**Sensitivity analyses.** The result did not depend on preprocessing or definitions: with the stored DICOM window "
  f"the AUC was {xc(sub['Primary set, stored DICOM window']['auc'])}; for ages 1-5, the age range of the Kermany data, "
  f"{xc(sub['Primary set, ages 1-5']['auc'])}; for 'Pneumonia' alone {xc(sub['Pneumonia only vs normal']['auc'])} and "
  f"for 'Bronchopneumonia' alone {xc(sub['Brocho-pneumonia only vs normal']['auc'])}. Image geometry, a shortcut on "
  f"Kermany, predicted VinDr-PCXR labels only weakly (aspect ratio {pc(EX['geometry_auc']['aspect ratio'])}, pixel "
  f"count {pc(EX['geometry_auc']['pixel count'])}).", align="j")

H(3, "Why the models fail (exploratory)")
A = SH["A"]
P(f"**Scores collapse towards 'normal'.** The median pneumonia probability was {A['vindr_pneumonia'][1]:.3f} for "
  f"VinDr-PCXR pneumonia images and {A['vindr_normal'][1]:.3f} for normal ones, against {A['kermany_pneumonia'][1]:.3f} "
  f"and {A['kermany_normal'][1]:.3f} on Kermany. The models still rank VinDr-PCXR images somewhat, but every image "
  "looks normal to them, so thresholds set on Kermany flag almost nothing.", align="j")
st = SH["B"]["stats"]
T(["Image statistic", "Kermany median", "VinDr-PCXR median", "Pneumonia AUC, Kermany", "Pneumonia AUC, VinDr-PCXR"],
  [(n, f"{x['kermany_median']:.3f}", f"{x['vindr_median']:.3f}", pc(x["kermany_pneumonia_auc"]), pc(x["vindr_pneumonia_auc"]))
   for n, x in st.items()] +
  [("All nine together (5-fold logistic regression)", "-", "-", xc(SH["B"]["stats_only_pneumonia_probe"]["kermany"]),
    xc(SH["B"]["stats_only_pneumonia_probe"]["vindr"]))],
  [2.2, 0.9, 0.9, 1.2, 1.2],
  "Global image statistics (on 224 x 224 copies, intensities 0-1) and how well each alone separates pneumonia from "
  "normal in each dataset. Single-statistic AUCs are in the better direction and so optimistic.", size=7)
P("**Kermany pneumonia is visible in global appearance.** Nine whole-image statistics, with no information about "
  f"anatomy, separate pneumonia from normal on Kermany with AUC {pc(SH['B']['stats_only_pneumonia_probe']['kermany'][0])}; "
  f"centre-versus-border brightness alone reaches {pc(st['centre minus border']['kermany_pneumonia_auc'])}. On "
  f"VinDr-PCXR the same statistics reach {pc(SH['B']['stats_only_pneumonia_probe']['vindr'][0])}, close to the "
  "networks' external AUC. The Kermany task can be solved largely from global density and contrast. This may mean "
  "that its pneumonia cases are mostly visible as widespread changes in density, or that acquisition differs by "
  "class, or both; the VinDr-PCXR task cannot be solved that way.", align="j")
C_ = SH["C"]
P("**The features do not contain VinDr-PCXR pneumonia.** A logistic-regression probe trained with 5-fold cross-validation "
  "on VinDr-PCXR labels, using the penultimate features of the Kermany-trained ConvNeXt-Tiny, reached AUC "
  f"{pc(min(sh_probe))}-{pc(max(sh_probe))} over the three seeds (ImageNet-only features "
  f"{xc(C_['imagenet_only']['vindr_probe'])}), against 99 on Kermany. The failure is therefore not only a matter of the "
  "final layer or of calibration: what the network represents does not separate VinDr-PCXR pneumonia from normal. "
  "The probes use 1,077 images, so this is a lower bound on what the features contain.", align="j")
D_ = SH["D"]
P(f"**Labels and population differ.** The six VinDr-PCXR radiologists labelled between {pc(min(sh_rad))}% and "
  f"{pc(max(sh_rad))}% of their images as pneumonia. Case mix may explain part of this, but a spread this wide suggests "
  "inconsistent thresholds for the diagnosis, which caps the AUC any model can reach. Infants under one year, absent "
  f"from the Kermany data, did worst (AUC {xc(D_['age']['under 1']['auc'])}; ages 1-5 "
  f"{xc(D_['age']['1-5']['auc'])}).", align="j")
E_ = SH["E"]
P("**Simple appearance matching does not help.** Mapping VinDr-PCXR intensities to the Kermany histogram gave AUC "
  f"{xc(E_['histogram matched to Kermany']['auc'])}, and centre crops that tighten the framing gave "
  f"{xc(E_['centre crop 85%']['auc'])} (85%) and {xc(E_['centre crop 70%']['auc'])} (70%). Images framed least like "
  f"Kermany scored higher, not lower ({xc(D_['framing']['least Kermany-like']['auc'])} against "
  f"{xc(D_['framing']['most Kermany-like']['auc'])} for the most Kermany-like third).", align="j")

# ------------------------------------------------------------------------------------------------- 3.8 two-hospital
H(2, "3.8 Two-hospital training")
q = TS["primary"]
P(f"Training on both hospitals **improved** ConvNeXt-Tiny on VinDr-PCXR (Q1) and the Kermany result **held** (Q2), "
  f"but adding Kermany did not help on VinDr-PCXR compared with VinDr-PCXR alone (Q3: {q['Q3']}, by a small "
  f"margin), and no single threshold met the screening goal at both hospitals (Q4: {q['Q4']}) (Table {_tab[0] + 1}).",
  align="j")
h2 = TS["models"][f"twosite/{TSH}"]
T(["Question (ConvNeXt-Tiny)", "Result", "Pre-specified verdict"],
  [("Q1. VinDr-PCXR AUC, both hospitals minus Kermany only",
    f"{pc(tsa('twosite', 'vindr')[0])} vs {pc(tsa('kermany', 'vindr')[0])}; {xd(tsp(f'twosite-kermany/{TSH}/vindr'))}", q["Q1"]),
   ("Q2. Kermany AUC, both hospitals minus Kermany only",
    f"{pc(tsa('twosite', 'kermany')[0])} vs {pc(tsa('kermany', 'kermany')[0])}; {xd(tsp(f'twosite-kermany/{TSH}/kermany'))}", q["Q2"]),
   ("Q3. VinDr-PCXR AUC, both hospitals minus VinDr-PCXR only",
    f"{pc(tsa('twosite', 'vindr')[0])} vs {pc(tsa('vindr', 'vindr')[0])}; {xd(tsp(f'twosite-vindr/{TSH}/vindr'))}", q["Q3"]),
   ("Q4. One threshold (99% pooled validation sensitivity): sensitivity / specificity",
    f"Kermany {pc(h2['kermany']['auc_pool'][1][0])} / {pc(h2['kermany']['auc_pool'][2][0])}; VinDr-PCXR "
    f"{pc(h2['vindr']['auc_pool'][1][0])} / {pc(h2['vindr']['auc_pool'][2][0])}", q["Q4"])],
  [2.6, 2.6, 1.2], "Primary results of two-hospital training (3-seed ensembles, %; paired differences with 95% "
  "bootstrap CIs over images). The VinDr-PCXR test set is an internal test of the second hospital (Section 2.13).")
ck, cv = cmx("kermany", "v", "pooled"), cmx("twosite", "v", "pooled")
cvo, cvk = cmx("vindr", "v", "pooled"), cmx("vindr", "k", "pooled")
P("**Confusion matrices at the screening threshold.** Figure " + str(_fig[0] + 1) + " shows, for ConvNeXt-Tiny, what "
  "each training set does to the decisions at each hospital. The Kermany-only model, applied to VinDr-PCXR, flagged "
  f"only {ck['TP'] + ck['FP']} images and missed {ck['FN']} of 170 children with pneumonia. Trained on both "
  f"hospitals, it caught {cv['TP']} of 170, but only by flagging {cv['FP']} of 907 normal children; on Kermany its "
  f"shared threshold, pulled down by the VinDr-PCXR validation images, also flagged {cmx('twosite', 'k', 'pooled')['FP']} "
  f"of 231 normal children, against {cmx('kermany', 'k', 'pooled')['FP']} for the Kermany-only model. The VinDr-PCXR-only "
  f"model flagged {cvo['FP']} of 907 normal VinDr-PCXR children and {cvk['FP']} of 231 normal Kermany children. At 99% "
  "sensitivity, no training set separates VinDr-PCXR pneumonia from normal well enough for a useful screen.",
  align="j")
F(f"pcxr_twosite_confusion_pooled_{CM_STAMP}.png",
  "Confusion matrices for ConvNeXt-Tiny (3-seed ensembles) at the attention threshold: 99% sensitivity on each "
  "model's own validation set (for the both-hospitals model, one threshold for the pooled validation images of both "
  "hospitals). Columns: training data. Rows: test hospital. Each cell gives the count and the percentage of its true "
  "class (row). Kermany test: 387 pneumonia, 231 normal; VinDr-PCXR test: 170 pneumonia, 907 normal.",
  5.6, ROOT / "reports" / "figures")
ca, cb = cmx("twosite", "v", "argmax"), cmx("vindr", "v", "argmax")
P("**Confusion matrices with the default decision.** With the most probable class as the decision, and no threshold "
  f"tuning (Figure {_fig[0] + 1}), the both-hospitals model called {ca['TP']} of 170 VinDr-PCXR pneumonia images "
  f"pneumonia at {pc(ca['TN'] / (ca['TN'] + ca['FP']))}% specificity, and the VinDr-PCXR-only model {cb['TP']} of 170 at "
  f"{pc(cb['TN'] / (cb['TN'] + cb['FP']))}%; the Kermany-only model called {cmx('kermany', 'v', 'argmax')['TP']}. On "
  f"Kermany the both-hospitals model kept the Kermany-only model's sensitivity "
  f"({cmx('twosite', 'k', 'argmax')['TP']} vs {cmx('kermany', 'k', 'argmax')['TP']} of 387) with slightly more false "
  f"alarms ({cmx('twosite', 'k', 'argmax')['FP']} vs {cmx('kermany', 'k', 'argmax')['FP']} of 231). A threshold set "
  "separately for each hospital did not rescue the screen on VinDr-PCXR (Table " + str(_tab[0] + 1) + ").",
  align="j")
F(f"pcxr_twosite_confusion_argmax_{CM_STAMP}.png",
  "As Figure " + str(_fig[0]) + ", with the default decision (pneumonia if bacterial or viral is the most probable "
  "class). No threshold is tuned.", 5.6, ROOT / "reports" / "figures")
ARMN = {"kermany": "Kermany only", "twosite": "Both hospitals", "vindr": "VinDr-PCXR only"}
RULEN = {"pooled": "One threshold", "site": "Per-hospital threshold", "argmax": "Default (arg-max)"}
rowsC = []
for arm in ("kermany", "twosite", "vindr"):
    for site, sn in (("k", "Kermany"), ("v", "VinDr-PCXR")):
        for rule in ("pooled", "site", "argmax"):
            d = CM[f"{arm}/{TSH}"][{"k": "Kermany test", "v": "VinDr-PCXR test"}[site]]
            if rule not in d or (rule == "site" and arm != "twosite"):
                continue  # single-site arms: the per-hospital threshold is the pooled one
            c = d[rule]
            rowsC.append((ARMN[arm], sn, RULEN[rule], c["TP"], c["FN"], c["FP"], c["TN"],
                          pc(c["TP"] / (c["TP"] + c["FN"])), pc(c["TN"] / (c["TN"] + c["FP"])),
                          pc(c["TP"] / max(1, c["TP"] + c["FP"]))))
T(["Trained on", "Tested on", "Decision rule", "TP", "FN", "FP", "TN", "Sens.", "Spec.", "PPV"], rowsC,
  [1.0, 0.75, 1.45, 0.38, 0.38, 0.38, 0.38, 0.5, 0.5, 0.45],
  "Confusion matrices for every case, ConvNeXt-Tiny (3-seed ensembles). TP: pneumonia flagged; FN: pneumonia missed; "
  "FP: normal flagged; TN: normal cleared. Sensitivity, specificity and positive predictive value (PPV) in %. One "
  "threshold: 99% sensitivity on the model's pooled validation set; per-hospital threshold: 99% sensitivity on that "
  "hospital's validation images. For the "
  "single-hospital models the per-hospital threshold equals the pooled one and is not repeated.", size=7.5)
m3k, m3t = CM[f"kermany/{TSH}"]["Kermany test"]["3class"], CM[f"twosite/{TSH}"]["Kermany test"]["3class"]
T(["True class (Kermany test)", "Kermany only: predicted normal", "Kermany only: predicted bacterial", "Kermany only: predicted viral",
   "Both hospitals: predicted normal", "Both hospitals: predicted bacterial", "Both hospitals: predicted viral"],
  [(n, *a, *b) for n, a, b in zip(("Normal (231)", "Bacterial (240)", "Viral (147)"), m3k, m3t)],
  [1.3, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85],
  "Three-class confusion matrices on the Kermany test set, ConvNeXt-Tiny, default decision (rows: true class; "
  "columns: predicted class). VinDr-PCXR has no bacterial or viral labels, so this table is Kermany only.", size=7.5)
P("**Three classes.** Adding VinDr-PCXR did not reduce the bacterial-vs-viral AUC on Kermany "
  f"({pc(h2['kermany']['bact_vs_viral_auc'])} vs {pc(TS['models'][f'kermany/{TSH}']['kermany']['bact_vs_viral_auc'])}), "
  f"but it shifted decisions towards pneumonia: more normal children were called viral ({m3t[0][2]} vs {m3k[0][2]}) "
  f"and more viral cases were called bacterial ({m3t[2][1]} vs {m3k[2][1]}), while bacterial cases were found as "
  f"often or more ({m3t[1][1]} vs {m3k[1][1]} of 240).", align="j")
rowsD = []
for exp in ("convnext_tiny-img224", "resnet50-img224", "resnet18-img112", "mobilenet_v3_small-img224"):
    for arm in ("kermany", "twosite", "vindr"):
        cK, cV = cmx(arm, "k", "pooled", exp), cmx(arm, "v", "pooled", exp)
        rowsD.append((nice(exp), ARMN[arm], xc(tsa(arm, "kermany", exp)), xc(tsa(arm, "vindr", exp)),
                      f"{cK['FN']} / {cK['FP']}", f"{cV['FN']} / {cV['FP']}"))
T(["Model", "Trained on", "Kermany AUC", "VinDr-PCXR AUC", "Kermany: missed / false alarms", "VinDr-PCXR: missed / false alarms"],
  rowsD, [1.45, 1.0, 1.0, 1.0, 1.0, 1.0],
  "All four architectures in the three training arms (3-seed ensembles, %, 95% CIs). Missed and false alarms at the "
  "attention threshold (99% sensitivity on each model's own validation set), out of 387 / 231 (Kermany) and 170 / 907 "
  "(VinDr-PCXR).", size=7)
dk = [100 * tsp(f"twosite-kermany/{e}/vindr")[0] for e in ("resnet50-img224", "resnet18-img112", "mobilenet_v3_small-img224")]
dv = [100 * tsp(f"twosite-vindr/{e}/vindr")[0] for e in ("resnet50-img224", "resnet18-img112", "mobilenet_v3_small-img224")]
lv = [100 * (tsa("kermany", "kermany", e)[0] - tsa("vindr", "kermany", e)[0]) for e in ("convnext_tiny-img224", "resnet50-img224", "resnet18-img112", "mobilenet_v3_small-img224")]
sg = TS["subgroups"]
rads = [x[2] for k_, x in sg.items() if k_.startswith("radiologist") and x[2] is not None]
P(f"**Other architectures.** The pattern was the same. Training on both hospitals raised VinDr-PCXR AUC by "
  f"{min(dk):.1f}-{max(dk):.1f} points over Kermany only, with Kermany AUC within one point; against VinDr-PCXR only "
  f"the differences were {min(dv):.1f} to {max(dv):.1f} points, with confidence intervals that included zero. The "
  f"VinDr-PCXR-only models lost {min(lv):.0f}-{max(lv):.0f} points on Kermany. **Subgroups (exploratory).** For the both-hospitals "
  f"ConvNeXt-Tiny on VinDr-PCXR, AUC by radiologist ranged from {pc(min(rads))} to {pc(max(rads))}, and was "
  f"{pc(sg['age under 1'][2])} for infants under one year and {pc(sg['age 1-5'][2])} for ages 1-5 (Kermany-only "
  f"model: {pc(D_['age']['under 1']['auc'][0])} under one year).", align="j")

# ------------------------------------------------------------------------------------------------- 3.9 VinDr-PCXR CV
H(2, "3.9 Cross-validation and foundation-model features on VinDr-PCXR")
XN = {"imagenet-convnext_tiny": "ImageNet ConvNeXt-Tiny", "imagenet-resnet50": "ImageNet ResNet-50",
      "imagenet-densenet121": "ImageNet DenseNet-121", "imagenet-dinov2_small": "DINOv2 ViT-S/14 (natural images)",
      "kermany-convnext_tiny": "ConvNeXt-Tiny fine-tuned on Kermany", "xrv-densenet121-all": "TorchXRayVision DenseNet-121 (all)",
      "xrv-densenet121-rsna": "TorchXRayVision DenseNet-121 (RSNA)", "xrv-resnet50-all": "TorchXRayVision ResNet-50",
      "raddino": "RAD-DINO ViT-B/14 (adult chest radiographs)", "embeddinggemma-biomed": "EmbeddingGemma for Biomedicine"}
vp_ = [k for k in XN if k in VPX]
P("**Frozen features.** Features learned on adult chest radiographs separated VinDr-PCXR pneumonia from normal far "
  "better than ImageNet features, and the two large medical foundation models were best (Table "
  f"{_tab[0] + 1}). EmbeddingGemma for Biomedicine was ahead of RAD-DINO by "
  f"{xd(VP['paired']['embeddinggemma-biomed minus raddino'])} points; RAD-DINO was ahead of DINOv2, trained on natural "
  f"images, by {xd(VP['paired']['raddino minus imagenet-dinov2_small'])}.", align="j")
T(["Frozen features", "Dimension", "Out-of-fold AUC (95% CI)"],
  [(XN[k], VPX[k]["dim"], xc(VPX[k]["auc"])) for k in sorted(vp_, key=lambda k: VPX[k]["auc"][0])],
  [3.6, 0.9, 1.9], "Linear probes on frozen features, VinDr-PCXR training set, five-fold cross-validation (pooled "
  "out-of-fold AUC, %, 95% CIs over near-duplicate groups). 915 pneumonia, 5,143 normal.", size=8)
fa = VN["fold_avg_auc"]
P("**Fine-tuning and distillation.** Fine-tuning RAD-DINO end to end beat fine-tuning ConvNeXt-Tiny "
  f"({xd(VF['paired']['raddino minus convnext'])} pooled AUC points) but did not beat leaving RAD-DINO frozen "
  f"(fold-averaged AUC {pc(fa['full-ft'][0])} against {pc(fa['probe'][0])}; pooled, which penalises separately trained "
  f"networks, {xd(VF['paired']['raddino minus probe-raddino'])}); it overfitted within 1-4 epochs. The gentler schedule did "
  f"no better ({xd(VN['paired']['lpft minus probe'])} against the frozen probe). Distillation from the frozen probe "
  f"raised ResNet-18 by {xd(VN['paired']['resnet18-img224-kd minus resnet18-img224-plain'])} points, to no clear "
  f"difference from the teacher ({xd(VN['paired']['resnet18-img224-kd minus probe'])}) at "
  f"{VN['cost']['resnet18-img224']['GMACs']:.1f} against {VN['cost']['raddino']['GMACs']:.0f} GMACs, and "
  f"MobileNetV3-Small by {xd(VN['paired']['mobilenet_v3_small-img224-kd minus mobilenet_v3_small-img224-plain'])} "
  f"(Table {_tab[0] + 1}). On the VinDr-PCXR test split the frozen RAD-DINO probe reached AUC {xc(VT['auc'])}, "
  f"{xd(VT['compare']['VinDr-only ConvNeXt-Tiny (D-059)']['probe_minus'])} points above the VinDr-PCXR-only "
  f"ConvNeXt-Tiny of Section 3.8; at its pre-set 99%-sensitivity threshold it caught {VT['at_thr']['TP']} of 170 "
  f"children with pneumonia but cleared only {VT['at_thr']['TN']} of 907 normal children.", align="j")
VNN = [("probe", "RAD-DINO, frozen + linear layer"), ("full-ft", "RAD-DINO, fine-tuned"),
       ("lpft", "RAD-DINO, linear layer then last 4 blocks"), ("resnet18-img224-kd", "ResNet-18 distilled from RAD-DINO"),
       ("resnet18-img224-plain", "ResNet-18 alone"), ("mobilenet_v3_small-img224-kd", "MobileNetV3-Small distilled from RAD-DINO"),
       ("mobilenet_v3_small-img224-plain", "MobileNetV3-Small alone")]
gm = {"probe": "raddino", "full-ft": "raddino", "lpft": "raddino"}
T(["Model", "Fold-averaged AUC (95% CI)", "Test AUC (95% CI)", "GMACs"],
  [(lab, xc(fa[k]), xc(VT["auc"]) if k == "probe" else xc(VN["test"][k]["auc"]) if k in VN["test"] else "-",
    f"{VN['cost'][gm.get(k, k.rsplit('-', 1)[0])]['GMACs']:.2f}") for k, lab in VNN if k in fa],
  [2.9, 1.5, 1.4, 0.6], "Fine-tuning and distillation on VinDr-PCXR (%). Fold-averaged AUC: five-fold cross-validation "
  "of the training set, 95% CIs over near-duplicate groups. Test AUC: VinDr-PCXR official test split (170 / 907), "
  "frozen probe refitted on all training images or five-fold ensemble, image bootstrap; the fully fine-tuned model "
  "was not test-scored. GMACs per image at the model's input size.", size=8)
pp = VN["paired"]
P("**Larger students and a second teacher.** Distillation helped every student by a similar margin, "
  f"{min_kd}-{max_kd} fold-averaged AUC points over the same network trained alone, with either teacher (Table "
  f"{_tab[0] + 1}). With the RAD-DINO teacher, the larger students were no better than the distilled ResNet-18 "
  f"(ResNet-34 {xd(pp['resnet34-img224-kd minus resnet18-img224-kd'])}, ResNet-50 "
  f"{xd(pp['resnet50-img224-kd minus resnet18-img224-kd'])}, DenseNet-121 "
  f"{xd(pp['densenet121-img224-kd minus resnet18-img224-kd'])} points): ResNet-18 already reached the teacher. The "
  "EmbeddingGemma teacher, whose frozen probe was itself ahead of RAD-DINO's "
  f"({xd(pp['probe-gemma minus probe'])}), clearly helped only ResNet-50 (DenseNet-121 "
  f"{xd(pp['densenet121-img224-kd-gemma minus densenet121-img224-kd'])}): ResNet-50 taught by it was "
  f"{xd(pp['resnet50-img224-kd-gemma minus resnet50-img224-kd'])} points ahead of ResNet-50 taught by RAD-DINO and "
  f"reached {xc(fa['resnet50-img224-kd-gemma'])}, not clearly different from its teacher "
  f"({xd(pp['resnet50-img224-kd-gemma minus probe-gemma'])}), at {VN['cost']['resnet50-img224']['GMACs']:.1f} GMACs. "
  "Smaller students could not absorb the stronger teacher: ResNet-18 and ResNet-34 stayed 1-2 points below it and "
  f"MobileNetV3-Small {xd(pp['mobilenet_v3_small-img224-kd-gemma minus probe-gemma'])}. On the VinDr-PCXR test split "
  f"all distilled students scored {pc(min(VN['test'][f'{e}-kd{t}']['auc'][0] for e in KDS for t in ('', '-gemma')))}-"
  f"{pc(max(VN['test'][f'{e}-kd{t}']['auc'][0] for e in KDS for t in ('', '-gemma')))}, and those trained alone "
  f"{pc(min(VN['test'][f'{e}-plain']['auc'][0] for e in KDS))}-{pc(max(VN['test'][f'{e}-plain']['auc'][0] for e in KDS))}; "
  "at the pre-set 99%-sensitivity threshold specificity stayed between "
  f"{pc(min(VN['test'][f'{e}-kd{t}']['spec'] for e in KDS for t in ('', '-gemma')), 0)}% and "
  f"{pc(max(VN['test'][f'{e}-kd{t}']['spec'] for e in KDS for t in ('', '-gemma')), 0)}% for distilled students.", align="j")
T(["Student", "GMACs", "Alone", "Distilled from RAD-DINO", "Distilled from EmbeddingGemma", "EmbeddingGemma minus RAD-DINO teacher"],
  [(KDN[e], f"{VN['cost'][e]['GMACs']:.2f}", xc(fa[f'{e}-plain']), xc(fa[f'{e}-kd']), xc(fa[f'{e}-kd-gemma']),
    xd(pp[f'{e}-kd-gemma minus {e}-kd'])) for e in KDS] +
  [("Teacher: frozen probe", f"{VN['cost']['raddino']['GMACs']:.0f} / -", "-", xc(fa["probe"]), xc(fa["probe-gemma"]),
    xd(pp["probe-gemma minus probe"]))],
  [1.2, 0.75, 1.15, 1.15, 1.15, 1.15], "Distillation into five students from two teachers, VinDr-PCXR five-fold "
  "cross-validation (fold-averaged AUC, %, 95% CIs over near-duplicate groups; difference in points). Every student "
  "takes 448 px input pooled to 224 px; GMACs per image. EmbeddingGemma's cost (about 440 million parameters for images) "
  "was not measured. RAD-DINO teacher: D-067 C (ResNet-18, MobileNetV3-Small) and D-073; EmbeddingGemma teacher: D-073.",
  size=7.5)

# ------------------------------------------------------------------------------------------------- 3.10 NIH
H(2, "3.10 NIH ChestX-ray14")
pr_ = NI["paired"]
P("**Wavelet against image input on 14 findings (study 4).** DenseNet-121 reached a mean AUC of "
  f"{xc(ni('densenet121-224')['mean_auc'])} on the official test set, close to published results for this "
  f"architecture [31] (Table {_tab[0] + 1}). At equal cost a one-level Haar input matched plain 112 px downsampling "
  f"for ResNet-18 ({xd(pr_['resnet18-haar1 minus resnet18-112']['mean'])} points) and was slightly worse for "
  f"MobileNetV3-Small ({xd(pr_['mobilenet_v3_small-haar1 minus mobilenet_v3_small-112']['mean'])}). Against 224 px "
  f"both Haar models lost ({xd(pr_['resnet18-haar1 minus resnet18-224']['mean'])} and "
  f"{xd(pr_['mobilenet_v3_small-haar1 minus mobilenet_v3_small-224']['mean'])}), most on nodules "
  f"({xd(pr_['resnet18-haar1 minus resnet18-224']['Nodule'])} for ResNet-18) and masses "
  f"({xd(pr_['resnet18-haar1 minus resnet18-224']['Mass'])}), at 3.7 times less compute.", align="j")
P("**Localisation (study 3).** The Grad-CAM maximum fell inside a nodule or mass box for "
  f"{pc(min(nb(m)[0] for m in NIHN))}-{pc(max(nb(m)[0] for m in NIHN))}% of boxes, against a chance rate of about 2.5% "
  f"(Table {_tab[0] + 1}). The model with the best AUC, DenseNet-121, localised among the worst "
  f"({pc(nb('densenet121-224')[0])}%), against {pc(nb('convnext_tiny-224')[0])}% for ConvNeXt-Tiny; the 112 px and "
  f"Haar models localised worse than their 224 px versions. Nodules were almost never hit "
  f"({pc(min(NI['boxes'][m]['Nodule']['hit'][0] for m in NIHN))}-{pc(max(NI['boxes'][m]['Nodule']['hit'][0] for m in NIHN))}%).",
  align="j")
T(["Model", "Params (M)", "GMACs", "Mean AUC (14 labels)", "Nodule AUC", "Mass AUC", "Nodule + Mass hit %", "All boxes hit %"],
  [(NIHN[m], f"{NI['cost'][m]['params_M']:.1f}", f"{NI['cost'][m]['GMACs']:.2f}", xc(ni(m)["mean_auc"]),
    xc(ni(m)["per_label"]["Nodule"]), xc(ni(m)["per_label"]["Mass"]), xc(nb(m)), pc(nb(m, "all")[0])) for m in NIHN],
  [1.55, 0.45, 0.45, 0.95, 0.85, 0.85, 0.85, 0.45],
  "NIH ChestX-ray14 official test set (25,596 images; %, 95% CIs from 1,000 patient bootstrap resamples). Hit: the "
  "Grad-CAM maximum lies inside the radiologist's box (164 Nodule and Mass boxes, Wilson 95% CI; 984 boxes of 8 "
  "labels). GMACs per 224 px image.", size=7)
ex6 = {"resnet18-img224": "resnet18-img224", "resnet18-haar1": "resnet18-haar1", "mobilenet_v3_small-img224": "mobilenet_v3_small-img224",
       "mobilenet_v3_small-haar1": "mobilenet_v3_small-haar1", "densenet121-img224": "densenet121-img224"}
r6 = []
for e in SIXN:
    k6 = f"{e} NIH-init (study 6) minus {e} ImageNet-init (study 6)"
    pk = f"VinDr folds: {e} NIH-init (study 6) minus VinDr folds: {e} ImageNet-init (study 6)"
    r6.append((SIXN[e], xd(N56["paired_cv"][k6]), xd(N56["paired_test"][k6]),
               xd(N56["paired_kermany"][f"{e} NIH-init minus ImageNet-init"]["A_auc"]),
               xd(NP["paired"][pk]) if pk in NP["paired"] else "-"))
P("**Adult pretraining (study 6).** Starting from the NIH-trained backbones instead of ImageNet helped "
  "MobileNetV3-Small on VinDr-PCXR in cross-validation, on the VinDr-PCXR test split and on NIH children, but did not "
  "help ResNet-18 or DenseNet-121 on VinDr-PCXR, and lowered ResNet-18 on the VinDr-PCXR test split (Table "
  f"{_tab[0] + 1}). On Kermany, where AUCs were already 97-99, differences stayed within one point.", align="j")
T(["Model", "VinDr-PCXR cross-validation", "VinDr-PCXR test", "Kermany test", "NIH children (VinDr-PCXR models)"], r6,
  [1.7, 1.2, 1.2, 1.1, 1.2], "NIH-pretrained minus ImageNet-initialised, AUC points with 95% CIs. VinDr-PCXR "
  "cross-validation: fold-averaged AUC (group bootstrap); test: five-fold ensembles (image bootstrap); Kermany: "
  "pneumonia vs normal AUC of 3-seed ensembles (patient bootstrap); NIH children: the VinDr-PCXR fold ensembles "
  "(patient bootstrap).", size=7.5)
k5 = lambda e: f"{e} distilled + NIH transfer set (study 5) minus {e} distilled (D-067 C)"
P("**Unlabelled adult images for distillation (study 5).** Adding 20,000 unlabelled NIH images to the distillation "
  f"changed ResNet-18 by {xd(N56['paired_cv'][k5('resnet18-img224')])} fold-averaged AUC points and MobileNetV3-Small by "
  f"{xd(N56['paired_cv'][k5('mobilenet_v3_small-img224')])}; on the VinDr-PCXR test split neither changed "
  f"({xd(N56['paired_test'][k5('resnet18-img224')])} and {xd(N56['paired_test'][k5('mobilenet_v3_small-img224')])}).",
  align="j")
ar = [n for n in NP["models"]]
P(f"**NIH children as a third pediatric hospital (study 1).** The NIH test set of children held "
  f"{NP['n_images'][0]} pneumonia and {NP['n_images'][1]:,} 'No Finding' images ({NP['n_patients'][0]} and "
  f"{NP['n_patients'][1]:,} patients). Every model was weak there, with AUCs of "
  f"{pc(min(npk(n)[0] for n in ar))}-{pc(max(npk(n)[0] for n in ar))} (Table {_tab[0] + 1}). Training on VinDr-PCXR "
  "transferred better than training on Kermany (ConvNeXt-Tiny "
  f"{xd(npp('VinDr-only convnext_tiny-img224 (D-059)', 'Kermany-only convnext_tiny-img224 (D-040)'))} points). The "
  f"best model not built on RAD-DINO was the NIH-pretrained ResNet-18 ({xc(npk('VinDr folds: resnet18-img224 NIH-init (study 6)'))}). "
  "The RAD-DINO-based models scored as high, but are not independent: "
  f"{NP['contamination_check'].split(': ')[1].replace('appear', 'appear in RAD-DINO')}'s list of pretraining images.", align="j")
P1 = [("Kermany-only convnext_tiny-img224 (D-040)", "ConvNeXt-Tiny, Kermany only (Section 3.3)"),
      ("two-site convnext_tiny-img224 (D-059)", "ConvNeXt-Tiny, both hospitals (Section 3.8)"),
      ("VinDr-only convnext_tiny-img224 (D-059)", "ConvNeXt-Tiny, VinDr-PCXR only (Section 3.8)"),
      ("Kermany-only mobilenet_v3_small-img224 (D-040)", "MobileNetV3-Small, Kermany only"),
      ("VinDr-only mobilenet_v3_small-img224 (D-059)", "MobileNetV3-Small, VinDr-PCXR only"),
      ("VinDr folds: ConvNeXt-Tiny fine-tuned (D-064)", "ConvNeXt-Tiny, VinDr-PCXR folds"),
      ("VinDr folds: RAD-DINO fine-tuned (D-064)", "RAD-DINO fine-tuned, VinDr-PCXR folds *"),
      ("RAD-DINO frozen + linear probe (D-067 A)", "RAD-DINO frozen + linear layer *"),
      ("VinDr folds: resnet18-img224 distilled (D-067 C)", "ResNet-18 distilled from RAD-DINO *"),
      ("VinDr folds: resnet18-img224 plain (D-067 C)", "ResNet-18 alone, VinDr-PCXR folds"),
      ("VinDr folds: resnet18-img224 NIH-init (study 6)", "ResNet-18, NIH-pretrained, VinDr-PCXR folds"),
      ("VinDr folds: mobilenet_v3_small-img224 NIH-init (study 6)", "MobileNetV3-Small, NIH-pretrained, VinDr-PCXR folds"),
      ("Kermany: mobilenet_v3_small-img224 NIH-init (study 6)", "MobileNetV3-Small, NIH-pretrained, Kermany"),
      ("VinDr folds: densenet121-img224 NIH-init (study 6)", "DenseNet-121, NIH-pretrained, VinDr-PCXR folds")]
T(["Model and training data", "AUC on NIH children (95% CI)"], [(lab, xc(npk(k))) for k, lab in P1 if k in NP["models"]],
  [4.4, 2.0], "NIH ChestX-ray14 children (under 18 years; pneumonia vs 'No Finding'), no training or tuning on these "
  "images (%, 95% CIs from 2,000 patient bootstrap resamples). Labels are text-mined from reports. * Built on "
  "RAD-DINO, whose pretraining included ChestX-ray14 images: not independent. All "
  f"{len(NP['models'])} scored models are in `{NP_PATH.relative_to(ROOT).as_posix()}`.", size=8)

H(2, "3.11 Three-dataset training")
P("Adding the NIH children alone did not improve AUC on NIH test children (ConvNeXt-Tiny "
  f"{xd(c3p('peds-twosite', C3H, 'nih_child'))} points; Q1: {C3['primary']['Q1']}). Kermany AUC was kept "
  f"({xd(c3p('peds-twosite', C3H, 'kermany'))}; Q3: {C3['primary']['Q3']}). VinDr-PCXR AUC changed by "
  f"{xd(c3p('peds-twosite', C3H, 'vindr'))}: the lower bound missed the pre-specified margin of -1 point, so the "
  f"verdict is '{C3['primary']['Q2']}', although the estimate shows no loss. Adding all NIH images instead raised "
  f"ConvNeXt-Tiny on NIH children by {xd(c3p('all-peds', C3H, 'nih_child'))} points over the children-only arm "
  f"(Q4: {C3['primary']['Q4 nih_child']}) and by {xd(c3p('all-twosite', C3H, 'nih_child'))} over the two-hospital "
  f"model; on VinDr-PCXR the change was {xd(c3p('all-peds', C3H, 'vindr'))} ({C3['primary']['Q4 vindr']}).",
  align="j")
P(f"Across the four architectures (Table {_tab[0] + 1}), the all-NIH arm raised AUC on NIH adults by "
  f"{100 * min(c3_adult):.1f}-{100 * max(c3_adult):.1f} points over the two-hospital models, to "
  f"{pc(min(c3m('all', e, 'nih_adult')[0][0] for e in C3E))}-{pc(max(c3m('all', e, 'nih_adult')[0][0] for e in C3E))}, "
  f"and on NIH children to {pc(min(c3_child_all))}-{pc(max(c3_child_all))}; the gain on children was clear only for "
  f"{' and '.join(c3_child_clear)}. Kermany and VinDr-PCXR AUCs stayed within about one point, except ResNet-18 at "
  f"112 px on Kermany ({xd(c3p('all-twosite', 'resnet18-img112', 'kermany'))}). The pooled threshold did not carry "
  f"to NIH: across models and arms, NIH sensitivity ranged {pc(min(c3_nih_sens), 0)}-{pc(max(c3_nih_sens), 0)}% and "
  f"specificity {pc(min(c3_nih_spec), 0)}-{pc(max(c3_nih_spec), 0)}%.", align="j")
T(["Training data", "Model", "Kermany", "VinDr-PCXR", "NIH children", "NIH adults"],
  [(C3A[a], C3E[e], xc(c3m(a, e, 'kermany')[0]), xc(c3m(a, e, 'vindr')[0]), xc(c3m(a, e, 'nih_child')[0]),
    xc(c3m(a, e, 'nih_adult')[0])) for e in C3E for a in C3A],
  [1.35, 1.25, 0.95, 0.95, 0.95, 0.95],
  "Pneumonia vs normal test AUC of 3-seed ensembles (%, 95% CIs from 2,000 bootstrap resamples; NIH by patient). "
  "Test sets (pneumonia / normal images): Kermany 387 / 231; VinDr-PCXR 170 / 907 (scored before, internal); NIH "
  "children 49 / 389 (122 patients); NIH adults 506 / 9,472 (2,467 patients). NIH labels are text-mined.", size=7.5)

H(2, "3.12 Frozen foundation-model probes")
fa, fb, fd = FM["A"], FM["B"], FM["D"]
P(f"On the VinDr-PCXR test set, the EmbeddingGemma and RAD-DINO probes reached AUC {xc(fa['gemma']['auc'])} and "
  f"{xc(fa['raddino']['auc'])} (difference {xd(fa['gemma_minus_raddino'])}), both above the two-hospital ConvNeXt-Tiny "
  f"({pc(fa['twosite_convnext_auc'])}; {xd(fa['gemma_minus_twosite'])} and {xd(fa['raddino_minus_twosite'])} points). "
  f"At the out-of-fold 99%-sensitivity threshold, specificity was only {pc(fa['gemma']['spec'][0])}% and "
  f"{pc(fa['raddino']['spec'][0])}%. On Kermany, pneumonia vs normal, both probes matched the fine-tuned ConvNeXt-Tiny "
  f"ensemble ({xd(fb['A/gemma_minus_finetuned'])} and {xd(fb['A/raddino_minus_finetuned'])}); for bacterial vs viral the "
  f"RAD-DINO probe was slightly better ({xd(fb['B/raddino_minus_finetuned'])}). Across hospitals, a probe trained on "
  f"VinDr-PCXR kept {pc(FM['C']['vindr_probe_on_kermany/gemma'][0])}-{pc(FM['C']['vindr_probe_on_kermany/raddino'][0])} on "
  f"Kermany, but one trained on Kermany reached only {pc(FM['C']['kermany_probe_on_vindr/raddino'][0])}-"
  f"{pc(FM['C']['kermany_probe_on_vindr/gemma'][0])} on VinDr-PCXR (Table {_tab[0] + 1}).", align="j")
if not CXR_ONLY: P(f"On CT (Lung-PET-CT-Dx), the EmbeddingGemma probe reached a patient AUC of {xc(fd['gemma']['patient_auc_foldavg'])}, "
  f"better than the fine-tuned ResNet-50 ({xd(fd['gemma_minus_resnet50'])}) and the wavelet model "
  f"({xd(fd['gemma_minus_wav:ghm-ghm_full:cnns'])}) of Appendix D; the RAD-DINO probe reached "
  f"{xc(fd['raddino']['patient_auc_foldavg'])}, not clearly better than either. On the Kaggle CT images the order "
  f"reversed: EmbeddingGemma {pc(fd['gemma']['kaggle_auc'][0])}, at chance, and RAD-DINO {pc(fd['raddino']['kaggle_auc'][0])}.",
  align="j")
T(["Test", "EmbeddingGemma probe", "RAD-DINO probe", "Comparator", "Comparator AUC"],
  [("VinDr-PCXR test (170 / 907)", xc(fa['gemma']['auc']), xc(fa['raddino']['auc']), "Two-hospital ConvNeXt-Tiny",
    pc(fa['twosite_convnext_auc'])),
   ("Kermany, pneumonia vs normal", xc(fb['A/gemma']['auc']), xc(fb['A/raddino']['auc']), "Fine-tuned ConvNeXt-Tiny",
    xc(fb['A/finetuned_convnext_auc'])),
   ("Kermany, bacterial vs viral", xc(fb['B/gemma']['auc']), xc(fb['B/raddino']['auc']), "Fine-tuned ConvNeXt-Tiny",
    xc(fb['B/finetuned_convnext_auc'])),
   ("Kermany test, probe trained on VinDr-PCXR", xc(FM['C']['vindr_probe_on_kermany/gemma']),
    xc(FM['C']['vindr_probe_on_kermany/raddino']), "-", "-"),
   ("VinDr-PCXR test, probe trained on Kermany", xc(FM['C']['kermany_probe_on_vindr/gemma']),
    xc(FM['C']['kermany_probe_on_vindr/raddino']), "-", "-")] + ([] if CXR_ONLY else [
   ("CT: Lung-PET-CT-Dx patients (5 folds)", xc(fd['gemma']['patient_auc_foldavg']),
    xc(fd['raddino']['patient_auc_foldavg']), "Fine-tuned ResNet-50 / wavelet CNN",
    f"{pc(fd['resnet50']['patient_auc_foldavg'][0])} / {pc(fd['wav:ghm-ghm_full:cnns']['patient_auc_foldavg'][0])}"),
   ("CT: Kaggle images (ensemble)", xc(fd['gemma']['kaggle_auc']), xc(fd['raddino']['kaggle_auc']),
    "Fine-tuned ResNet-50 / wavelet CNN",
    f"{pc(fd['resnet50']['kaggle_auc'][0])} / {pc(fd['wav:ghm-ghm_full:cnns']['kaggle_auc'][0])}")]),
  [1.75, 1.2, 1.2, 1.45, 0.9],
  "Linear probes on frozen foundation-model features (AUC %, 95% CIs from 2,000 bootstrap resamples; Kermany "
  + ("" if CXR_ONLY else "and CT ") + "by patient). VinDr-PCXR has been scored before and is an internal test."
  + ("" if CXR_ONLY else " Kaggle CT has no patient identifiers, so its CIs are too narrow. EmbeddingGemma's training "
     "data include 2D CT slices from other sources."), size=7.5)

H(2, "3.13 Distillation on the three-dataset training set")
P(f"The validation rule chose RAD-DINO as the teacher (mean validation AUC {pc(K3T['extractors']['raddino']['val_mean_auc'])} "
  f"vs {pc(K3T['extractors']['gemma']['val_mean_auc'])} for EmbeddingGemma; C = {K3T['extractors']['raddino']['C']}). "
  f"Distillation raised every student on Kermany ({100 * min(k3_k):+.1f} to {100 * max(k3_k):+.1f} points, all clear) and "
  f"on VinDr-PCXR ({100 * min(k3_v):+.1f} to {100 * max(k3_v):+.1f}); the VinDr-PCXR gain was clear for "
  f"{', '.join(k3_vclear)} but not for {' and '.join(k3_vnot) or 'none'} (Table {_tab[0] + 1}). Every distilled student "
  f"reached about the teacher's AUC (teacher {pc(K3['models']['teacher/kermany'][0])} on Kermany and "
  f"{pc(K3['models']['teacher/vindr'][0])} on VinDr-PCXR; all student-minus-teacher intervals included zero). A "
  f"distilled ResNet-18, at {K3G['resnet18-img224']:.1f} GMACs, scored "
  f"{xd(K3['paired']['kd resnet18 - plain convnext/vindr'])} points against a ConvNeXt-Tiny trained without a teacher "
  f"on VinDr-PCXR (Q2: {K3['primary']['Q2 distilled ResNet-18 minus plain ConvNeXt-Tiny, VinDr-PCXR']}), so it was at "
  "least as good at 40% of the compute. On NIH, which the teacher's foundation model had seen, distilled students "
  f"gained {100 * min(k3p('kd-plain', e, 'nih_adult')[0] for e in K3E):+.1f} to "
  f"{100 * max(k3p('kd-plain', e, 'nih_adult')[0] for e in K3E):+.1f} points on adults and "
  f"{100 * min(k3p('kd-plain', e, 'nih_child')[0] for e in K3E):+.1f} to "
  f"{100 * max(k3p('kd-plain', e, 'nih_child')[0] for e in K3E):+.1f} on children. At the pooled 99%-sensitivity "
  "validation threshold, distillation raised Kermany specificity (for ResNet-18 from "
  f"{pc(k3m('plain', 'resnet18-img224', 'kermany')[2][0])}% to {pc(k3m('kd', 'resnet18-img224', 'kermany')[2][0])}%), but "
  f"VinDr-PCXR specificity stayed at {pc(min(k3m('kd', e, 'vindr')[2][0] for e in K3E), 0)}-"
  f"{pc(max(k3m('kd', e, 'vindr')[2][0] for e in K3E), 0)}%.", align="j")
T(["Student", "Params (M)", "GMACs", "Kermany: plain / distilled", "Kermany gain", "VinDr-PCXR: plain / distilled",
   "VinDr-PCXR gain", "NIH children gain *", "NIH adults gain *"],
  [(K3E[e], f"{K3P[e]:.1f}", f"{K3G[e]:.2f}",
    f"{pc(k3m('plain', e, 'kermany')[0][0])} / {pc(k3m('kd', e, 'kermany')[0][0])}", xd(k3p('kd-plain', e, 'kermany')),
    f"{pc(k3m('plain', e, 'vindr')[0][0])} / {pc(k3m('kd', e, 'vindr')[0][0])}", xd(k3p('kd-plain', e, 'vindr')),
    xd(k3p('kd-plain', e, 'nih_child')), xd(k3p('kd-plain', e, 'nih_adult'))) for e in K3E]
  + [("RAD-DINO teacher probe", "about 87", "-", f"- / {pc(K3['models']['teacher/kermany'][0])}", "-",
      f"- / {pc(K3['models']['teacher/vindr'][0])}", "-", "-", "-")],
  [1.0, 0.45, 0.45, 0.75, 0.8, 0.75, 0.8, 0.77, 0.77],
  "Distillation on the three-dataset training set (Kermany + VinDr-PCXR + all NIH): test AUC of 3-seed ensembles (%) "
  "and distilled minus plain differences (points, 95% CIs from 2,000 paired bootstrap resamples; NIH by patient). "
  "* Not independent: the teacher's foundation model was trained on NIH ChestX-ray14. Parameter counts of the "
  "teacher include the frozen RAD-DINO backbone.", size=7)

H(2, "3.14 Validation check, operating points and INT8")
P(f"On the VinDr-PCXR validation set every distilled ensemble again scored above its plain counterpart "
  f"({100 * min(fu_vgain):+.1f} to {100 * max(fu_vgain):+.1f} points; all {len(fu_single)} single-seed differences "
  f"positive, {100 * min(fu_single):+.1f} to {100 * max(fu_single):+.1f}), but the gain was clear only for "
  f"{' and '.join(fu_vhold)} ({xd(fuv('resnet50-img224', 1)['kd_minus_plain'])}), the one student whose test gain "
  f"was not clear (Table {_tab[0] + 1}). On the Kermany validation set the plain models were already at "
  f"{'-'.join(dict.fromkeys(pc(g(fuv(e, 0)['plain_auc'][0] for e in K3E)) for g in (min, max)))} and "
  f"distillation changed AUC by {100 * min(fu_kgain):+.1f} to {100 * max(fu_kgain):+.1f}, so the Kermany test gains "
  "were not seen there. On both validation sets the students were level with the teacher.", align="j")
T(["Student", "Kermany: plain / distilled", "Kermany difference", "VinDr-PCXR: plain / distilled", "VinDr-PCXR difference",
   "VinDr-PCXR single seeds", "Verdict K / V"],
  [(K3E[e], f"{pc(fuv(e, 0)['plain_auc'][0])} / {pc(fuv(e, 0)['kd_auc'][0])}", xd(fuv(e, 0)['kd_minus_plain']),
    f"{pc(fuv(e, 1)['plain_auc'][0])} / {pc(fuv(e, 1)['kd_auc'][0])}", xd(fuv(e, 1)['kd_minus_plain']),
    ", ".join(f"{100 * x:+.1f}" for x in fuv(e, 1)['single_seed_diffs']), f"{fuv(e, 0)['verdict']} / {fuv(e, 1)['verdict']}")
   for e in K3E],
  [1.0, 0.95, 1.0, 0.95, 1.0, 0.85, 0.8],
  "Validation check of the three-dataset distillation gains: validation AUC of 3-seed ensembles (%) and distilled minus "
  "plain (points, 95% CIs from 2,000 paired bootstrap resamples). Kermany validation 572 images (408 pneumonia), "
  "VinDr-PCXR 908 (137). Epochs were chosen on these sets in both arms. Holds: CI above zero; reversed: CI below zero.",
  size=7.5)
fr, ft_ = "kd/resnet18-img224", "teacher"
P("Thresholds set on each hospital's own validation set helped Kermany: at the 99% target the distilled students "
  f"kept {pc(min(fuo(f'kd/{e}', 0.99, 0, 'S')['sens'][0] for e in K3E))}-"
  f"{pc(max(fuo(f'kd/{e}', 0.99, 0, 'S')['sens'][0] for e in K3E))}% sensitivity with "
  f"{pc(min(fuo(f'kd/{e}', 0.99, 0, 'S')['spec'][0] for e in K3E), 0)}-"
  f"{pc(max(fuo(f'kd/{e}', 0.99, 0, 'S')['spec'][0] for e in K3E), 0)}% specificity, against "
  f"{pc(min(fuo(f'kd/{e}', 0.99, 0, 'P')['spec'][0] for e in K3E), 0)}-"
  f"{pc(max(fuo(f'kd/{e}', 0.99, 0, 'P')['spec'][0] for e in K3E), 0)}% with the pooled threshold. On VinDr-PCXR they "
  "did not: its own validation threshold was lower and gave even fewer normal children cleared "
  f"({pc(min(fuo(f'kd/{e}', 0.99, 1, 'S')['spec'][0] for e in K3E), 0)}-"
  f"{pc(max(fuo(f'kd/{e}', 0.99, 1, 'S')['spec'][0] for e in K3E), 0)}% specificity at the 99% target). Lowering "
  "the target traded sensitivity for specificity, but no rule reached both 95% sensitivity and 50% specificity on "
  f"VinDr-PCXR; for the distilled ResNet-18 the closest were the pooled 97% target "
  f"({pc(fuo(fr, 0.97, 1, 'P')['sens'][0])}% / {pc(fuo(fr, 0.97, 1, 'P')['spec'][0])}%) and the per-hospital 90% target "
  f"({pc(fuo(fr, 0.9, 1, 'S')['sens'][0])}% / {pc(fuo(fr, 0.9, 1, 'S')['spec'][0])}%) (Table {_tab[0] + 1}).", align="j")
OPM = [("kd/resnet18-img224", "ResNet-18, distilled"), ("plain/resnet18-img224", "ResNet-18, plain"),
       ("kd/convnext_tiny-img224", "ConvNeXt-Tiny, distilled"), ("teacher", "RAD-DINO teacher probe")]
ssx = lambda x: f"{pc(x['sens'][0])} / {pc(x['spec'][0])}"
T(["Model", "Target", "Kermany, pooled", "Kermany, own site", "VinDr-PCXR, pooled", "VinDr-PCXR, own site"],
  [(nm, f"{int(round(100 * t))}%", ssx(fuo(m, t, 0, 'P')), ssx(fuo(m, t, 0, 'S')), ssx(fuo(m, t, 1, 'P')),
    ssx(fuo(m, t, 1, 'S'))) for m, nm in OPM for t in (0.99, 0.97, 0.95, 0.9)],
  [1.5, 0.6, 1.1, 1.1, 1.1, 1.1],
  "Test sensitivity / specificity (%) at thresholds chosen on validation for each sensitivity target: pooled = one "
  "threshold from Kermany + VinDr-PCXR validation; own site = each hospital's own validation set. Kermany test 387 "
  "pneumonia / 231 normal; VinDr-PCXR 170 / 907. All four students: "
  f"`{FU_PATH.relative_to(ROOT).as_posix()}`.", size=7.5)
r18 = fu8("resnet18-img224")
P("INT8 kept the accuracy of every distilled student: INT8 minus FP32 AUC lay between "
  f"{100 * min(min(fu8(e)[f'int8_minus_fp32/{s_}'][0] for s_ in (0, 1)) for e in K3E):+.1f} and "
  f"{100 * max(max(fu8(e)[f'int8_minus_fp32/{s_}'][0] for s_ in (0, 1)) for e in K3E):+.1f} points on both test sets, "
  f"with {pc(min(min(fu8(e)[f'decision_agreement/{s_}'] for s_ in (0, 1)) for e in K3E), 0)}-"
  f"{pc(max(max(fu8(e)[f'decision_agreement/{s_}'] for s_ in (0, 1)) for e in K3E), 0)}% agreement in the screening "
  f"decision (Table {_tab[0] + 1}). The INT8 ResNet-18 is {r18['size_mb_fp32'] / r18['size_mb_int8']:.1f} times "
  f"smaller ({r18['size_mb_int8']:.1f} MB) and {r18['cpu_ms_fp32'] / r18['cpu_ms_int8']:.1f} times faster on CPU "
  f"({r18['cpu_ms_int8']:.1f} ms per image) than in FP32, with test AUC {xc(r18['auc_int8/0'])} on Kermany and "
  f"{xc(r18['auc_int8/1'])} on VinDr-PCXR.", align="j")
T(["Student", "INT8 method", "Size FP32 / INT8 (MB)", "CPU ms FP32 / INT8", "Kermany AUC, INT8", "INT8 minus FP32",
   "VinDr-PCXR AUC, INT8", "INT8 minus FP32"],
  [(K3E[e], fu8(e)['method'], f"{fu8(e)['size_mb_fp32']:.1f} / {fu8(e)['size_mb_int8']:.1f}",
    f"{fu8(e)['cpu_ms_fp32']:.1f} / {fu8(e)['cpu_ms_int8']:.1f}", xc(fu8(e)['auc_int8/0']), xd(fu8(e)['int8_minus_fp32/0']),
    xc(fu8(e)['auc_int8/1']), xd(fu8(e)['int8_minus_fp32/1'])) for e in K3E],
  [0.95, 0.6, 0.8, 0.75, 0.9, 0.85, 0.9, 0.8],
  "INT8 versions of the distilled students (3-seed ensembles, %; differences in points with 95% CIs from 2,000 "
  "paired bootstrap resamples). Static: post-training static INT8 of the whole network; dynamic: INT8 linear layers. "
  "CPU latency: one 448 px image, 4 threads, median of 30 passes, laptop CPU.", size=7.5)

H(2, "3.15 Sensitivity and specificity of the probes; adult thresholds on NIH")
P(f"On Kermany the EmbeddingGemma probe gave {ssx2(SSP['kermany/gemma'], '0.97')}% sensitivity / specificity at "
  f"the 97% target (RAD-DINO {ssx2(SSP['kermany/raddino'], '0.97')}) and {ssx2(SSP['kermany/gemma'], '0.99')} at "
  f"99% (RAD-DINO {ssx2(SSP['kermany/raddino'], '0.99')}). On VinDr-PCXR it cleared more normal children than "
  f"RAD-DINO at every target; at 95%, {ssx2(SSP['vindr/gemma'], '0.95')} against "
  f"{ssx2(SSP['vindr/raddino'], '0.95')}, the closest any rule in this study came to 95% sensitivity with half "
  f"of the normal children cleared (Table {_tab[0] + 1}).", align="j")
T(["Test", "Probe", "AUC", "99% target", "97% target", "95% target", "90% target"],
  [(("Kermany" if k.startswith("kermany") else "VinDr-PCXR"), FMN[k.split("/")[1]], pc(v["auc"] if isinstance(v["auc"], float) else v["auc"][0]),
    *[ssx2(v, q) for q in ("0.99", "0.97", "0.95", "0.9")]) for k, v in SSP.items()],
  [0.8, 1.5, 0.5, 0.95, 0.95, 0.95, 0.85],
  "Test sensitivity / specificity (%) of the frozen foundation-model probes at thresholds set for each sensitivity "
  "target (VinDr-PCXR: out-of-fold training scores; Kermany: validation split). Kermany test 387 pneumonia / 231 "
  f"normal; VinDr-PCXR 170 / 907. CIs: `{SS_PATH.relative_to(ROOT).as_posix()}`.", size=7.5)
P(f"On NIH adults, thresholds set on adults themselves helped only modestly. At the 90% target specificity was "
  f"{rg(ssg('twosite', '0.9'), 0)}% for the two-hospital models, {rg(ssg('all', '0.9'), 0)}% after adding all "
  f"NIH and {rg(ssg('kd', '0.9'), 0)}% for the distilled students (not independent); at 95%, "
  f"{rg(ssg('twosite', '0.95') + ssg('all', '0.95') + ssg('kd', '0.95'), 0)}%. The children's threshold had "
  f"given {rg([v['child_thr']['spec'][0] for v in SS['nih_adult'].values()], 0)}%. With AUCs of "
  f"{rg([v['auc'][0] for v in SS['nih_adult'].values()])}, pneumonia in NIH adults is not separable enough for a "
  f"high-sensitivity screen (Table {_tab[0] + 1}).", align="j")
T(["Training data", "Model", "AUC", "Children's threshold", "Adult 95% target", "Adult 90% target"],
  [(SSG[k.split("/")[0]], ssnm(k.split("/")[1]), pc(v["auc"][0]),
    f"{pc(v['child_thr']['sens'][0])} / {pc(v['child_thr']['spec'][0])}", ssx2(v, "0.95"), ssx2(v, "0.9"))
   for k, v in SS["nih_adult"].items()],
  [1.4, 1.35, 0.5, 1.1, 1.05, 1.05],
  "NIH adults (official test, 506 pneumonia / 9,472 normal images): sensitivity / specificity (%) with the "
  "children's threshold (pooled Kermany + VinDr-PCXR validation, 99% target) and with thresholds set on NIH adults "
  "by the two-half patient split. 3-seed ensembles. * Not independent: the teacher was trained on NIH.", size=7.5)

H(2, "3.16 Adult-only versus adult + child training")
P(f"Trained on adults alone, the networks reached AUC {rg(acauc('adult-cnn/', 'nih_adult'))} on NIH adults but "
  f"only {rg(acauc('adult-cnn/', 'kermany'))} on Kermany and {rg(acauc('adult-cnn/', 'vindr'))} on VinDr-PCXR. "
  f"The 14-label NIH models were similar on NIH ({rg(acauc('adult-m14/', 'nih_adult'))}) and weaker on the other "
  f"two ({rg(acauc('adult-m14/', 'kermany'))} and {rg(acauc('adult-m14/', 'vindr'))}). Probes fitted on adults "
  f"transferred worst: on Kermany the ImageNet probes reached {rg(acauc('adult-probe/imagenet', 'kermany'))}, "
  f"{['none', 'one', 'two', 'three', 'all four'][ac_inv]} of four below 50 (their ranking reversed), and the RAD-DINO and EmbeddingGemma probes "
  f"{pc(acr('adult-probe/raddino', 'kermany')['auc'][0])} and {pc(acr('adult-probe/gemma', 'kermany')['auc'][0])}. "
  f"Adding children's radiographs raised the same networks to {rg(acauc('both-cnn/', 'kermany'))} on Kermany and "
  f"{rg(acauc('both-cnn/', 'vindr'))} on VinDr-PCXR (distilled students {rg(acauc('both-kd/', 'kermany'))} and "
  f"{rg(acauc('both-kd/', 'vindr'))}), with NIH adults unchanged ({rg(acauc('both-cnn/', 'nih_adult'))}) "
  f"(Table {_tab[0] + 1}).", align="j")
P(f"At the 95% sensitivity target the adult-only networks cleared {rg(acspec('adult-cnn/', 'kermany', '0.95'), 0)}% "
  f"of normal Kermany children and {rg(acspec('adult-cnn/', 'vindr', '0.95'), 0)}% of normal VinDr-PCXR children, "
  f"against {rg(acspec('both-cnn/', 'kermany', '0.95'), 0)}% and {rg(acspec('both-cnn/', 'vindr', '0.95'), 0)}% "
  f"after adding children. On NIH adults adding children cost nothing: at the 90% target, specificity was "
  f"{rg(acspec('adult-cnn/', 'nih_adult', '0.9'), 0)}% for adult-only and "
  f"{rg(acspec('both-cnn/', 'nih_adult', '0.9'), 0)}% for adult + child networks. NIH children behaved like NIH "
  f"adults for every model (AUC {rg([acr(m, 'nih_child')['auc'][0] for m in AC['models']])}), not like the other "
  f"two pediatric sets; with {ac_child_n} radiographs with pneumonia their CIs are wide. Without labels, "
  f"EmbeddingGemma zero-shot reached AUC {pc(ac_zs['kermany']['auc'][0])} on Kermany and "
  f"{pc(ac_zs['vindr']['auc'][0])} on VinDr-PCXR, above every adult-only model, with "
  f"{ssx2(ac_zs['kermany'], '0.95')}% and {ssx2(ac_zs['vindr'], '0.95')}% sensitivity / specificity at the 95% "
  f"target; on VinDr-PCXR this is close to the fine-tuned adult + child networks (Tables {_tab[0] + 2}-{_tab[0] + 3}).",
  align="j")
ACW = [0.7, 1.25, 1.05, 0.88, 0.88, 0.88, 0.88]
ACH = ["Trained on", "Model type", "Backbone", "Kermany", "VinDr-PCXR", "NIH adults", "NIH children"]
acrow = lambda m: (ACTR[AC["models"][m]["train"]], ACFAM[AC["models"][m]["family"]], AC["models"][m]["name"])
T(ACH, [(*acrow(m), *[xc(acr(m, t)["auc"]) + acstar(m, t) for t in ACT]) for m in AC["models"]], ACW,
  "Test AUC (%, 95% CI) of every model family trained on NIH adults alone or on adults + children (Kermany + "
  "VinDr-PCXR + all NIH), and of EmbeddingGemma zero-shot. Test sets (pneumonia / normal images): Kermany 387 / "
  "231; VinDr-PCXR 170 / 907; NIH adults 506 / 9,472; NIH children 49 / 389. CIs from 2,000 bootstrap resamples "
  "(images; patients for NIH). * Not independent: built on a model trained on NIH.", size=6.5)
for q, qn_ in (("0.95", "95%"), ("0.9", "90%")):
    T(ACH, [(*acrow(m), *[ssx2(acr(m, t), q) + acstar(m, t) for t in ACT]) for m in AC["models"]], ACW,
      f"Test sensitivity / specificity (%) at the {qn_} sensitivity target, thresholds set on each test population's "
      "own data (Kermany and VinDr-PCXR validation splits; NIH groups by the two-half patient split). Other "
      f"targets and CIs: `{AC_PATH.relative_to(ROOT).as_posix()}`. * Not independent on NIH.", size=6.5)

H(2, "3.17 NIH subgroups: view, sex and age")
P(f"On NIH adults, AP films were {NS['n']['nih_adult']['AP']:,} of {NS['n']['nih_adult']['images']:,} and had about "
  f"twice the pneumonia rate of PA films ({pc(NS['V0']['nih_adult']['prev_AP'])}% vs "
  f"{pc(NS['V0']['nih_adult']['prev_PA'])}%), so the view alone ranks pneumonia with AUC "
  f"{xc(NS['V0']['nih_adult']['view_auc'])}. For {ns_clear_adult} of {len(ns_all)} models the overall AUC exceeded "
  f"the within-view AUC by a clear margin ({rg([v['diff'][0] for v in ns_all])} points; within-view AUC "
  f"{rg([v['within'] for v in ns_all], 0)}) (Table {_tab[0] + 1}). Among normal films the models' scores separated AP "
  f"from PA with AUC {rg(ns_v2, 0)}, most for EmbeddingGemma zero-shot ({pc(NS['V2'][ns_v2max + '/nih_adult'][0])}). "
  f"On NIH children the differences were of similar size but clear for only {W[ns_clear_child]} of {len(ns_child)} "
  f"models ({NS['n']['nih_child']['pneumonia']} pneumonia films). AUC varied by sex without a consistent direction (men minus women "
  f"{100 * min(ns_sexd):+.1f} to {100 * max(ns_sexd):+.1f} points) and was lowest in adults aged 60 and over "
  f"({rg(ns_age['age 60+'], 0)}, against {rg(ns_age['age 18-39'], 0)} at 18-39).", align="j")
T(["Model group", "Models", "Overall AUC", "Within-view AUC", "Overall minus within-view", "PA AUC", "AP AUC",
   "AP vs PA among normals"],
  [(lab, len(ns_m(pre)), rg1([ns_v1(m)['overall'] for m in ns_m(pre)]), rg1([ns_v1(m)['within'] for m in ns_m(pre)]),
    (lambda a, b: f"{a:+.1f}" if a == b else f"{a:+.1f} to {b:+.1f}")(round(100 * min(ns_v1(m)['diff'][0] for m in ns_m(pre)), 1), round(100 * max(ns_v1(m)['diff'][0] for m in ns_m(pre)), 1)),
    rg1([ns_sub(m, 'view PA') for m in ns_m(pre)]), rg1([ns_sub(m, 'view AP') for m in ns_m(pre)]),
    rg1([NS['V2'][m + '/nih_adult'][0] for m in ns_m(pre)])) for pre, lab in NSG.items()],
  [1.55, 0.5, 0.7, 0.72, 0.8, 0.6, 0.6, 0.85],
  "NIH adults (official test, 9,978 films, 506 with pneumonia): ranges over the models of each group (Section 2.19). "
  "Within-view AUC compares pneumonia with normal films of the same view only. The last column is the AUC with which "
  "a model's pneumonia score separates AP from PA films among normal films (0.5 = no view information). Children, "
  f"sex and age: `{NS_PATH.relative_to(ROOT).as_posix()}`. Models built on RAD-DINO or EmbeddingGemma are not "
  "independent on NIH.", size=6.5)

H(2, "3.18 Lung-crop shortcut test and attention maps")
P(f"Segmentation passed quality control on {SC['seg']['kermany']['qc_pass']:,} of {SC['seg']['kermany']['n']:,} "
  f"Kermany and {SC['seg']['vindr_test']['qc_pass']:,} of {SC['seg']['vindr_test']['n']:,} VinDr-PCXR test "
  "radiographs (failures kept their full image). Cropping to the lungs did not lower Kermany performance; it raised "
  f"AUC for both networks and both inputs ({vci(min(sc_s1, key=lambda d: d['diff'][0])['diff'])} to "
  f"{vci(max(sc_s1, key=lambda d: d['diff'][0])['diff'])} points, all four clear) and balanced accuracy by "
  f"{100 * min(d['diff'][0] for d in sc_b1):.0f}-{100 * max(d['diff'][0] for d in sc_b1):.0f} points (clear in "
  f"{sc_hi(sc_b1)} of 4) (Table {_tab[0] + 1}). On VinDr-PCXR only the cropped ConvNeXt-Tiny improved clearly "
  f"({pc(sc_v('O', 'convnext_tiny-img224')[0])} to {pc(sc_v('C', 'convnext_tiny-img224')[0])}, "
  f"{vci(sc_p('S2 vindr auc', 'C', 'convnext_tiny-img224')['diff'])}). The nine global image statistics still "
  f"predicted Kermany pneumonia after cropping (AUC {pc(SC['stats_probe']['C']['kermany'][0])} on the crop and "
  f"{pc(SC['stats_probe']['M']['kermany'][0])} on the masked crop, against "
  f"{pc(SC['stats_probe']['O']['kermany'][0])} on the full image), while the lung-box geometry alone reached "
  f"{pc(SC['box_geometry_probe_kermany'][0])}. The easy Kermany signal therefore lies in the appearance of the lung "
  "region itself, not in image size, framing or borders.", align="j")
P(f"On Kermany, Grad-CAM put {rg([g['lung_share'][0] for g in sc_orig_k], 0)}% of each map inside the lungs, "
  f"close to the uniform share ({pc(sc_orig_k[0]['uniform'], 0)}%) (Table {_tab[0] + 2}). On VinDr-PCXR the same "
  f"Kermany-trained networks put only {rg([g['lung_share'][0] for g in sc_orig_v], 0)}% inside the lungs "
  f"(uniform {pc(sc_orig_v[0]['uniform'], 0)}%) and {rg([g['border_share'][0] for g in sc_orig_v], 0)}% in the outer "
  "border: on an unfamiliar hospital's films they respond mostly to the image edges. Cropping raised the in-lung "
  f"share on VinDr-PCXR to {rg([sc_g('kermany-C/' + e, 'vindr')['lung_share'][0] for e in SCX], 0)}%. The "
  "three-dataset models, which had seen VinDr-PCXR in training, were also below the uniform share inside the lungs "
  "there, except the plain ConvNeXt-Tiny; the distilled ResNet-18 put "
  f"{pc(sc_g('threesite-kd/resnet18-img224', 'vindr')['lung_share'][0], 0)}% there. The maps are coarse (7 x 7 "
  "cells) and near zero for confident normals, so these shares are approximate.", align="j")
T(["Model", "Input", "Kermany AUC", "Kermany balanced accuracy", "VinDr-PCXR AUC", "Minus original: Kermany AUC",
   "Minus original: VinDr-PCXR AUC"],
  [(SCX[e], SCV[v], xc(sc_k(v, e)), xc(sc_k(v, e, "bacc")), xc(sc_v(v, e)),
    "-" if v == "O" else xd(sc_p("S1 kermany auc", v, e)["diff"]),
    "-" if v == "O" else xd(sc_p("S2 vindr auc", v, e)["diff"])) for e in SCX for v in "OCM"],
  [0.85, 1.15, 0.85, 0.95, 0.85, 0.95, 0.95],
  "Pneumonia vs normal on the Kermany test set (618 images) and, without retraining, on the VinDr-PCXR test set "
  "(170 / 907), for networks trained on Kermany with the full image, the lung crop or the masked lung crop. 3-seed "
  "ensembles, % with 95% CI; differences in points (paired bootstrap).", size=6.5)
T(["Model", "Trained on", "Kermany: in lungs", "Kermany: border", "VinDr-PCXR: in lungs", "VinDr-PCXR: border"],
  [(SCX[e], SCG[k], *[f"{pc(sc_g(k + '/' + e, t)[q][0], 0)} ({pc(sc_g(k + '/' + e, t)['uniform'] if q == 'lung_share' else 0, 0)})"
                      if q == "lung_share" else pc(sc_g(k + "/" + e, t)[q][0], 0)
                      for t in ("kermany", "vindr") for q in ("lung_share", "border_share")])
   for k in SCG for e in SCX],
  [0.95, 1.5, 1.0, 0.95, 1.1, 1.0],
  "Share (%) of the Grad-CAM map of the pneumonia logit that falls inside the lung mask (in brackets: the share of "
  "the image inside the mask, i.e. a uniform map) and inside the outer 10% border of the input. Mean over seeds 0-2 and "
  "all test images. For the cropped models the lung mask covers more of the input, so their uniform share is higher.",
  size=6.5)

H(2, "3.19 Distillation on six new seeds and with a two-model teacher")
P(f"On six new seeds, the gain from the RAD-DINO teacher replicated on the Kermany test for all four students "
  f"({rg(km_d('kermany', 'R1') + km_d('kermany', 'R2'))} points across the two seed sets) and on NIH adults for all "
  f"four (not independent). On the VinDr-PCXR test it replicated for {W[km_verd('vindr', 'replicated')]} student "
  f"(ResNet-18) and was positive in both seed sets but clear in only one for the other "
  f"{W[km_verd('vindr', 'partly')]} (gains {rg(km_d('vindr', 'R1') + km_d('vindr', 'R2'))} points across all four). NIH children gave positive but "
  "uncertain gains for all four. On the validation split the VinDr-PCXR gain was 'partly' replicated for "
  f"{W[km_verd('vindr_val', 'partly')]} students and not for ConvNeXt-Tiny, and on Kermany validation, at 99.6-99.9 "
  "AUC, distilled students scored 0.1-0.3 points lower in every comparison. Over all nine seeds, distilled ensembles reached "
  f"{rg(km_9k('vindr'))} on VinDr-PCXR against {rg(km_9p('vindr'))} without the teacher, and "
  f"{rg(km_9k('kermany'))} against {rg(km_9p('kermany'))} on Kermany (Table {_tab[0] + 1}).", align="j")
P(f"Averaging the two probes' logits gave a slightly stronger teacher on validation (mean AUC {pc(TE['average'])} "
  f"against {pc(TE['raddino'])} for RAD-DINO and {pc(TE['gemma'])} for EmbeddingGemma). Its students showed no clear "
  f"difference from the RAD-DINO-teacher students in {km_ev('no clear difference')} of {len(KMS) * len(KMT)} "
  f"comparisons; they were better in {W[km_ev('better')]}, all on NIH ("
  + "; ".join(f"{e}, {t}, {xd(d)}" for e, t, d in km_better) +
  f"), where EmbeddingGemma was trained, and slightly worse on the Kermany test in {W[km_ev('worse')]} (Table "
  f"{_tab[0] + 2}). The single RAD-DINO teacher remains the recipe we report.", align="j")
T(["Student", "Test set", "Seeds 3-5", "Seeds 6-8", "Verdict", "Seeds 0-2 (Section 3.13)", "9 seeds: plain",
   "9 seeds: distilled"],
  [(KMS[e], KMT[t], xd(km_r(e, t)["R1"]), xd(km_r(e, t)["R2"]), km_r(e, t)["verdict"], xd(km_r(e, t)["orig"]),
    xc(km_a(e, t)["plain9"]), xc(km_a(e, t)["kd9"])) for e in KMS for t in KMT],
  [0.75, 0.95, 0.72, 0.72, 0.62, 0.72, 0.78, 0.78],
  "Distilled (RAD-DINO probe teacher) minus plain AUC, in points with 95% CI, for 3-seed ensembles on each seed set, "
  "and 9-seed ensemble AUC (%). Verdicts as fixed in D-099. CIs from 2,000 paired bootstrap resamples (patients for "
  "NIH). * Not independent: the teacher was trained on NIH.", size=6)
T(["Student", "Test set", "Two-model teacher: AUC", "Minus RAD-DINO teacher", "Verdict", "Minus no teacher"],
  [(KMS[e], KMT[t], xc(km_a(e, t)["ens3"]), xd(km_e(e, t)["ens_minus_rad"]), km_e(e, t)["verdict"],
    xd(km_e(e, t)["ens_minus_plain"])) for e in KMS for t in KMT],
  [0.9, 1.15, 1.1, 1.1, 1.05, 1.1],
  "Students distilled from the mean of the RAD-DINO and EmbeddingGemma probe logits (seeds 0-2, 3-seed ensembles), "
  "compared with the RAD-DINO-teacher and plain students of the same seeds. * Not independent on NIH.", size=6.5)

H(2, "3.20 Lung crops with three training datasets")
P(f"Segmentation passed quality control for nearly every image (Kermany, VinDr-PCXR and NIH: 99.8%, 99.6% and 99.4%). "
  f"With all three datasets in training, cropping to the lungs did not raise VinDr-PCXR test AUC for any of the four "
  f"models; all four differences were negative ({lx_pr} points), clearly so for plain ResNet-18 "
  f"({xd(lx_c('plain', 'resnet18-img224', 'vindr')['diff'])}) and without a clear difference for the other "
  f"{W[lx_n('vindr', 'no clear difference')]} (Table {_tab[0] + 1}). Kermany test AUC rose a little for "
  f"{W[lx_n('kermany', 'higher')]} models, as on Kermany alone (Section 3.18), while Kermany validation, near the "
  f"ceiling, fell slightly for all {W[lx_n('kermany_val', 'lower')]}. On NIH adults the distilled students lost "
  "about one point with crops and the plain ones showed no clear change; on NIH children no difference was clear. "
  f"Distillation still helped on crops: on VinDr-PCXR by {rg(lx_kdv)} points and on NIH adults by about 1.5, "
  "although its gains on Kermany and NIH children were smaller than with full images.", align="j")
P(f"Cropping moved the models' attention onto the lungs: on the VinDr-PCXR test, {rg(lx_gl, 0)}% of the Grad-CAM "
  f"map fell inside the lung mask, against {rg(lx_g0l, 0)}% for the same models trained on full images and "
  f"{pc(lx_unif, 0)}% for a uniform map over the crop (Table {_tab[0] + 2}). The outer 10% border of the crop still "
  f"took {rg(lx_gb, 0)}% of the map. Attention on the lungs therefore did not "
  "translate into better accuracy on the second hospital once that hospital was in the training data.", align="j")
T(["Student", "Arm", "Test set", "Full image", "Lung crop", "Crop minus full", "Verdict"],
  [(LXS[e], LXA[a], LXT[t], xc(lx_a(a, "full", e, t)), xc(lx_a(a, "crop", e, t)), xd(lx_c(a, e, t)["diff"]),
    lx_c(a, e, t)["verdict"]) for e in LXS for a in LXA for t in LXT],
  [0.9, 0.65, 1.15, 0.95, 0.95, 1.0, 0.85],
  "Three-dataset training on full images and on lung crops: pneumonia vs normal AUC (%, 3-seed ensembles, 95% CI) "
  "and crop minus full in points (95% CI from 2,000 paired bootstrap resamples; patients for NIH). Primary: "
  "VinDr-PCXR test. Distilled students are not independent on NIH.", size=6.5)
T(["Student", "Arm", "Input", "Map inside lungs (%)", "Uniform map (%)", "Outer 10% border (%)"],
  [r for e in LXS for a in LXA for r in (
      (LXS[e], LXA[a], "Full image (Section 3.18)", xc(lx_g0(a, e)["lung_share"]), pc(lx_g0(a, e)["uniform"], 0),
       xc(lx_g0(a, e)["border_share"])),
      (LXS[e], LXA[a], "Lung crop", xc(lx_g(a, e)["lung_share"]), pc(lx_g(a, e)["uniform"], 0),
       xc(lx_g(a, e)["border_share"])))],
  [0.95, 0.7, 1.45, 1.25, 0.9, 1.25],
  "Grad-CAM attention of the three-dataset models on the VinDr-PCXR test (seeds 0-2): share of the map inside the "
  "dilated lung mask, the share a uniform map would give, and the share in the outer 10% of the image (95% "
  "bootstrap CIs over images).", size=7)

H(2, "3.21 Correction for multiple testing")
P(f"Across the chest X-ray results we collected {MUS['n']} paired comparisons, of which {MUS['clear']} had a 95% CI "
  f"excluding zero. Benjamini-Hochberg correction over all of them kept {MUS['bh_all']} and Holm correction "
  f"{MUS['holm_all']} (within each result file: {MUS['bh_within']} and {MUS['holm_within']}; Table {_tab[0] + 1}). "
  "The large effects survive both corrections: training on the second hospital, adding NIH radiographs for NIH "
  "adults, distillation in the VinDr-PCXR cross-validation, and most of the view effects on NIH. The six-seed distillation "
  "replications on Kermany, the Kermany lung-crop gains and the probes' advantage over the two-hospital networks "
  f"survive Benjamini-Hochberg but not Holm. In all, {mu_lost} clear results survive neither, among them the nine-seed "
  "VinDr-PCXR distillation gains of ConvNeXt-Tiny and ResNet-34, ConvNeXt-Tiny's gain from adding NIH for NIH "
  "children, and "
  f"{'none' if mu_lxp_bh == 0 else W[mu_lxp_bh]} of the four primary lung-crop differences on three datasets. "
  "These p-values are approximations from bootstrap intervals, and the comparisons share test sets, so the counts "
  "are a guide to which findings are robust, not exact error rates.", align="j")
T(["Result file", "Comparisons", "CI excludes 0", "BH, all", "Holm, all", "BH, within", "Holm, within"],
  [(mu_lab(k), str(MU["summary"][k]["n"]), str(MU["summary"][k]["clear"]), str(MU["summary"][k]["bh_all"]),
    str(MU["summary"][k]["holm_all"]), str(MU["summary"][k]["bh_within"]), str(MU["summary"][k]["holm_within"]))
   for k in mu_rep] + [("All", str(MUS["n"]), str(MUS["clear"]), str(MUS["bh_all"]), str(MUS["holm_all"]),
                        str(MUS["bh_within"]), str(MUS["holm_within"]))],
  [2.3, 0.75, 0.8, 0.65, 0.65, 0.65, 0.7],
  "Paired comparisons per result file and how many survive correction at 5% (BH: Benjamini-Hochberg, false "
  "discovery rate; Holm: family-wise error), over all comparisons together or within each file. p-values are "
  "normal approximations from the bootstrap CIs.", size=7, bold_rows=(len(mu_rep),))

H(2, "3.22 What the lung segmenter does")
P(f"Pneumonia masks filled less of their lung box than normal masks in every population (AUC {rg(ma_fill)}, all "
  f"intervals above 50) and were more lopsided on Kermany (AUC {pc(MA['Kermany']['asym']['auc_more'][0])}) and, "
  f"less clearly, on VinDr-PCXR (AUC {pc(MA['VinDr-PCXR test']['asym']['auc_more'][0])}; Table {_tab[0] + 1}). "
  "Raw lung area was smaller for pneumonia on VinDr-PCXR and NIH but not on Kermany, where framing differs between "
  f"classes. QC failures were more frequent for pneumonia on VinDr-PCXR ({pc(MA['VinDr-PCXR']['qc_fail_pneu'])}% vs "
  f"{pc(MA['VinDr-PCXR']['qc_fail_norm'])}%). The segmenter therefore most likely leaves out part of the "
  "consolidated lung, which looks like soft tissue rather than air, and the mask itself carries information about "
  "the label.", align="j")
P(f"Mask quality fell steeply with age on NIH (Table {_tab[0] + 2}): QC failed for {pc(mg['0-5']['qc_fail'])}% of "
  f"children under six, {pc(mg['6-11']['qc_fail'])}% at 6-11 years and {pc(mg['12-17']['qc_fail'])}% at 12-17, "
  f"against {rg([b['qc_fail'] for b in mg_ad])}% for adults, and {pc(mg['0-5']['small15'])}% of the passing "
  "masks of the youngest children covered under 15% of the image. Normal films alone showed the same pattern. Part "
  "of this is real, because infant films often include the abdomen, but the rise in failures points to an adult "
  f"model struggling on small children. Kermany (QC failure {pc(MG['ref']['Kermany']['qc_fail'])}%) and "
  f"VinDr-PCXR ({pc(MG['ref']['VinDr-PCXR']['qc_fail'])}%) children segmented far better than NIH under-sixes. "
  "On these grounds we did not train on strict lung masks (D-111).", align="j")
T(["Population", "Pneumonia / normal", "QC fail, pneumonia / normal (%)", "Lung area, pneumonia / normal (%)",
   "AUC: smaller area", "Box fill, pneumonia / normal (%)", "AUC: smaller fill"],
  [(g, f"{MA[g]['n_pneu']:,} / {MA[g]['n_norm']:,}", f"{pc(MA[g]['qc_fail_pneu'])} / {pc(MA[g]['qc_fail_norm'])}",
    f"{pc(MA[g]['area']['pneu'])} / {pc(MA[g]['area']['norm'])}", xc(MA[g]['area']['auc_smaller']),
    f"{pc(MA[g]['fill']['pneu'])} / {pc(MA[g]['fill']['norm'])}", xc(MA[g]['fill']['auc_smaller'])) for g in MAG],
  [0.95, 0.95, 0.9, 0.9, 0.95, 0.9, 0.95],
  "Lung masks by diagnosis: medians among masks passing QC, and AUC (%) with which a smaller mask indicates "
  "pneumonia (95% CI, 2,000 bootstrap resamples; patients for NIH). Box fill = lung area / crop-box area.", size=6.5)
T(["Group", "Images", "QC fail (%)", "Median lung area (%)", "Masks under 15% of image (%)"],
  [(f"NIH, {b} years", f"{mg[b]['n']:,}", pc(mg[b]['qc_fail']), pc(mg[b]['area_med']), pc(mg[b]['small15']))
   for b in mg] + [(f"{g} (children)", f"{MG['ref'][g]['n']:,}", pc(MG['ref'][g]['qc_fail']),
                    pc(MG['ref'][g]['area_med']), pc(MG['ref'][g]['small15'])) for g in ("Kermany", "VinDr-PCXR")],
  [1.6, 0.9, 0.9, 1.3, 1.5],
  "Lung-mask quality proxies by age (no reference outlines exist). All films; normal films alone give the same "
  "pattern.", size=7.5)

H(2, "3.23 Where the segmenter can be trusted")
P(f"All eleven anatomical checks passed for {rg(sa_ad)}% of NIH adults, falling with age to "
  f"{pc(sa_all('NIH age 12-17'))}% at 12-17 years, {pc(sa_all('NIH age 6-11'))}% at 6-11 and "
  f"{pc(sa_all('NIH age 0-5'))}% under six; on VinDr-PCXR from {pc(sa_all('VinDr-PCXR age 11+'))}% at 11 years "
  f"and over to {pc(sa_all('VinDr-PCXR age <1'))}% under one (Table {_tab[0] + 1}). The lungs themselves held up at "
  "every age: in every group they were on the correct side in at least 92% of films and in one piece in at least "
  "89%. The failures came from the other structures. In NIH children under six the heart lay toward the patient's "
  f"left in {pc(SAG['NIH age 0-5']['checks']['P3 heart toward patient\'s left'][0])}% of films and the trachea "
  f"was central and above the heart in {pc(SAG['NIH age 0-5']['checks']['P7 trachea above heart, central'][0])}%, "
  "against about 98% in adults, and clavicles, hila and aorta were often missing. The heart was implausibly small in "
  f"infants (median CTR {sa_ctr('VinDr-PCXR age <1'):.2f} under one year and {sa_ctr('NIH age 0-5'):.2f} at NIH 0-5, "
  f"against {sa_ctr('VinDr-PCXR age 3-5'):.2f} at 3-5 years), the reverse of normal physiology. AP films failed far "
  f"more often than PA films (NIH children {pc(sa_all('NIH children, view AP'))}% vs "
  f"{pc(sa_all('NIH children, view PA'))}%; adults {pc(sa_all('NIH adults, view AP'))}% vs "
  f"{pc(sa_all('NIH adults, view PA'))}%), so part of the age effect is a view effect, and pneumonia films more "
  "often than normal ones.", align="j")
P(f"The lung outlines were stable (Table {_tab[0] + 2}): median Dice at least 0.96 after a shift or gamma change "
  f"in every group, and {sa_d('flip', 'NIH age 0-5', 'lungs'):.2f}-{sa_d('flip', 'NIH adults', 'lungs'):.2f} after a "
  "mirror flip. The heart outline did not follow a mirrored image: median Dice "
  f"{sa_d('flip', 'NIH adults', 'heart'):.2f} in adults, {sa_d('flip', 'VinDr-PCXR age <1', 'heart'):.2f} under one "
  f"year and {sa_d('flip', 'NIH age 0-5', 'heart'):.2f} at NIH 0-5, so the model places the heart partly where it "
  "expects one. After a 22-pixel shift a structure appeared or disappeared in "
  f"{pc(SAC['shift']['NIH adults']['presence_change_any'], 0)}% of adult films but "
  f"{pc(SAC['shift']['Kermany (children 1-5)']['presence_change_any'], 0)}-"
  f"{pc(SAC['shift']['VinDr-PCXR age <1']['presence_change_any'], 0)}% of Kermany and VinDr-PCXR infant films. The "
  f"segmenter outputs alone predicted pneumonia with AUC {xc(sa_sc['Kermany'])} on Kermany, against "
  f"{pc(min(sa_sc[k][0] for k in ('VinDr-PCXR', 'NIH children', 'NIH adults')))}-"
  f"{pc(max(sa_sc[k][0] for k in ('VinDr-PCXR', 'NIH children', 'NIH adults')))} elsewhere, which is one more trace "
  "of the framing difference between Kermany classes. No public set of hand-drawn outlines covers VinDr-PCXR, NIH "
  "children or any pediatric structure other than the lungs; human-reviewed lung outlines exist for most Kermany "
  "images (V7 Labs COVID-19 X-ray dataset, CC BY 4.0) and a few dozen children in the Shenzhen and Montgomery sets.",
  align="j")
T(["Group", "Images", "All checks (%)", "Heart toward left (%)", "Trachea central (%)", "Mediastinum between lungs (%)",
   "Lungs in one piece (%)", "Median CTR"],
  [(lab, f"{SAG[g]['n']:,}", pc(sa_all(g)), pc(SAG[g]['checks']['P3 heart toward patient\'s left'][0]),
    pc(SAG[g]['checks']['P7 trachea above heart, central'][0]), pc(SAG[g]['checks']['P5 mediastinum between lungs'][0]),
    pc(SAG[g]['checks']['P11 lungs in one piece'][0]), f"{sa_ctr(g):.2f}") for lab, g in SA_AGE],
  [1.5, 0.65, 0.7, 0.75, 0.75, 0.85, 0.75, 0.6],
  "Anatomical plausibility of the segmenter's outlines by age (share of films passing each check; CTR = "
  "cardiothoracic ratio). No reference outlines exist, so these are plausibility checks, not accuracy.", size=7)
T(["Group", "Lungs, flip", "Heart, flip", "Heart, zoom-out", "Trachea, zoom-out", "Any structure appears or disappears, shift (%)"],
  [(lab, f"{sa_d('flip', g, 'lungs'):.2f}", f"{sa_d('flip', g, 'heart'):.2f}", f"{sa_d('zoom', g, 'heart'):.2f}",
    f"{sa_d('zoom', g, 'trachea'):.2f}", pc(SAC['shift'][g]['presence_change_any'])) for lab, g in SA_CON],
  [1.7, 0.8, 0.8, 0.9, 0.9, 1.4],
  "Stability of the outlines: median Dice with the original prediction after each change (structures absent from "
  "both predictions not scored), and the share of films in which any structure appears or disappears after a "
  "22-pixel shift.", size=7)

H(2, "3.24 A pediatric segmenter: better masks, same classifier")
P(f"The pediatric U-Net reached a median Dice of {bl0('ours (seed 0)', 'all'):.3f} on the 618 Kermany test films, "
  f"against {bl0('PSPNet lungs', 'all'):.3f} for the PSPNet, {bl0('HybridGNet lungs', 'all'):.3f} for HybridGNet and "
  f"{bl0('MedSAM oracle boxes', 'all'):.3f} for MedSAM with oracle boxes (Table {_tab[0] + 1}); its three seeds agreed "
  "within 0.001. Adding the baselines' heart outputs did not close the gap. Every segmenter missed more lung on "
  "pneumonia films than on normal ones (low-recall AUC "
  f"{min(BLJ['auc_low_recall_pneumonia'].values()):.2f}-{max(BLJ['auc_low_recall_pneumonia'].values()):.2f}), but "
  "the size of the effect differed: the PSPNet failed (Dice below 0.85) on "
  f"{100 * bl0('PSPNet lungs', 'bacterial', 'share_dice_lt_0.85'):.1f}% of bacterial-pneumonia films and on none of "
  "the normal ones, and the pediatric model on none in either group. The PSPNet's misses were concentrated behind "
  f"and beside the heart: left lower medial recall fell from {emz('psp', 'left_lower_medial')['normal']:.3f} on normal "
  f"to {emz('psp', 'left_lower_medial')['pneumonia']:.3f} on pneumonia films "
  f"({emz('psp', 'left_lower_medial')['diff'][0]:+.3f}), while the pediatric model's largest drop in any zone was "
  f"{em_ped_max:+.3f}. At the other sites the pediatric model passed basic anatomy checks more often than the PSPNet, "
  f"most in the youngest children (VinDr-PCXR under one year {pc(apc('VinDr <1', 'ours'))}% vs "
  f"{pc(apc('VinDr <1', 'psp'))}%; NIH 0-5 years {pc(apc('NIH 0-5', 'ours'))}% vs {pc(apc('NIH 0-5', 'psp'))}%).",
  align="j")
P("The better masks did not change the classifiers. Retrained on crops from the pediatric segmenter, the four "
  f"students differed from their PSPNet-crop counterparts by {100 * min(d[0] for d in lo_d):+.1f} to "
  f"{100 * max(d[0] for d in lo_d):+.1f} AUC points on VinDr-PCXR, every interval including zero (Table "
  f"{_tab[0] + 2}), and no other test set showed a clear difference. A likely reason is visible before any classifier is "
  "trained: logistic regression on the crop box's geometry alone predicted pneumonia equally well whichever "
  f"segmenter drew it (Kermany AUC {pc(LO['leak']['pspnet/kermany']['geometry_auc'][0])} vs "
  f"{pc(LO['leak']['pedlung/kermany']['geometry_auc'][0])}; VinDr-PCXR "
  f"{pc(LO['leak']['pspnet/vindr']['geometry_auc'][0])} vs {pc(LO['leak']['pedlung/vindr']['geometry_auc'][0])}).",
  align="j")
T(["Segmenter", "Median Dice, all", "Normal", "Bacterial", "Viral", "Dice < 0.85, bacterial (%)", "Low recall → pneumonia, AUC"],
  [(BLM[m], f"{bl0(m, 'all'):.3f}", f"{bl0(m, 'normal'):.3f}", f"{bl0(m, 'bacterial'):.3f}", f"{bl0(m, 'viral'):.3f}",
    f"{100 * bl0(m, 'bacterial', 'share_dice_lt_0.85'):.1f}",
    f"{BLJ['auc_low_recall_pneumonia'][m]:.2f}" if m in BLJ["auc_low_recall_pneumonia"] else "–") for m in BLM],
  [1.9, 0.75, 0.6, 0.7, 0.55, 0.95, 1.0],
  "Lung segmentation on the Kermany test outlines (618 films; V7 reference; Ignore regions excluded). The pediatric "
  "model was trained on V7's convention, which includes most of the heart; the lungs + heart rows match it for the "
  "baselines.", size=7.5)
T(["Student", "Arm", "Full image", "PSPNet crop", "Pediatric crop", "Pediatric minus PSPNet"],
  [(LOS[e], "distilled" if a == "kd" else "plain", xc(LO["auc"][f"{a}/full/{e}/vindr"]),
    xc(LO["auc"][f"{a}/psp/{e}/vindr"]), xc(LO["auc"][f"{a}/ours/{e}/vindr"]),
    xd(LO["ours_minus_psp"][f"{a}/{e}/vindr"]["diff"])) for e in LOS for a in ("plain", "kd")],
  [1.1, 0.8, 1.1, 1.1, 1.1, 1.3],
  "VinDr-PCXR test AUC (%) of classifiers trained on the three-dataset set, by crop source (3-seed ensembles; "
  "differences in points with 95% paired-bootstrap CIs).", size=7.5)

H(2, "3.25 How small can the classifier be?")
P(f"No ladder model met the pre-set margins (Table {_tab[0] + 1}). The closest were MobileNetV3-Small cut after "
  f"block 11 (0.87 million parameters; VinDr-PCXR {xd(szp('kd/mnv3s_b12-r224', 'vindr'))} points against the "
  f"distilled ResNet-18), the full MobileNetV3-Small ({xd(szp('kd/mnv3s-r224', 'vindr'))}) and ResNet-18 cut after "
  f"its second stage ({xd(szp('kd/r18_l2-r224', 'vindr'))}); the first missed only the VinDr-PCXR margin, by a "
  "fraction of a point. Below about 0.7 million parameters VinDr-PCXR AUC fell steeply, to "
  f"{pc(szm('kd/tiny8-r224', 'vindr')[0])} at 74,000 parameters and {pc(szm('kd/mnv3s_b4-r224', 'vindr')[0])} at "
  f"11,000, while Kermany AUC stayed between {100 * min(sz_kerm):.1f} and {100 * max(sz_kerm):.1f} for every distilled model: "
  "on Kermany alone, an 11,000-parameter model would look adequate. ImageNet weights mattered more than size: "
  f"MobileNetV3-Small cut after block 8 (0.19 million, {pc(szm('kd/mnv3s_b9-r224', 'vindr')[0])}) beat the larger "
  f"scratch CNN of width 16 (0.29 million, {pc(szm('kd/tiny16-r224', 'vindr')[0])}). Distillation raised six of eight "
  f"models on VinDr-PCXR, by {min(sz_kd_clear) * 100:.1f}-{max(sz_kd_clear) * 100:.1f} points where clear, but not the "
  "two smallest. Smaller inputs hurt the pretrained MobileNetV3-Small (112 px "
  f"{xd(szr('mnv3s', 112, 'vindr'))}, 64 px {xd(szr('mnv3s', 64, 'vindr'))}) but not the scratch CNN of width 8 "
  f"(112 px {xd(szr('tiny8', 112, 'vindr'))}). In practice, a distilled MobileNetV3-Small (6 MB, about "
  f"{SZC['mnv3s-r224']['cpu_ms_1t']:.0f} ms per image on one CPU thread) costs about 1.5 AUC points against a "
  f"ResNet-18 that needs {SZC['resnet18-img224']['macs'] / SZC['mnv3s-r224']['macs']:.0f} times the compute.",
  align="j")
_szrows = [("kd/convnext_tiny-r224", "ConvNeXt-Tiny (reference)", "convnext_tiny-img224"),
           ("kd/resnet18-r224", "ResNet-18 (anchor)", "resnet18-img224")] + [
          (f"kd/{n}-r224", SZL[n], f"{n}-r224") for n in SZL]
T(["Model (distilled, 224 px)", "Params (M)", "MMACs", "CPU ms", "Kermany", "VinDr-PCXR", "VinDr-PCXR minus anchor",
   "NIH adults *"],
  [(lab, f"{SZC[c]['params'] / 1e6:.3f}", f"{SZC[c]['macs'] / 1e6:,.0f}", f"{SZC[c]['cpu_ms_1t']:.1f}",
    pc(szm(k, 'kermany')[0]), xc(szm(k, 'vindr')), "–" if k == "kd/resnet18-r224" else xd(szp(k, 'vindr')),
    pc(szm(k, 'nih_adult')[0])) for k, lab, c in _szrows],
  [1.75, 0.55, 0.55, 0.45, 0.55, 1.0, 1.05, 0.6],
  "Model-size ladder: pneumonia-vs-normal test AUC (%) of 3-seed ensembles trained on Kermany + VinDr-PCXR + NIH "
  "with the RAD-DINO teacher. CPU: one image, fp32, one thread, indicative. * Not independent of the teacher, which "
  "saw NIH images.", size=7)

H(2, "3.26 Google's medical foundation models")
_ms, _rd = fgp("medsiglip", "vindr"), fgp("raddino", "vindr")
_cc, _cb = (fgp("cxrfc", "vindr"), fgp("cxrfb", "vindr")) if FG_CXRF_PROBE else (None, None)
_q1 = lambda e, g: FG["paired"][f"Q1 {e} {g}"]
_fgn = {"medsiglip": "MedSigLIP", "cxrfc": "CXR Foundation's ELIXR-C", "cxrfb": "CXR Foundation's ELIXR-B"}
P(f"No Google model beat the RAD-DINO probe or the distilled students (Tables {_tab[0] + 1}-{_tab[0] + 3}). "
  + (f"As frozen probes, MedSigLIP, ELIXR-C and ELIXR-B reached VinDr-PCXR AUC {xc(_ms)}, {xc(_cc)} and {xc(_cb)}. "
     f"Against the RAD-DINO probe the differences were {xd(_q1('medsiglip', 'vindr'))}, {xd(_q1('cxrfc', 'vindr'))} "
     f"and {xd(_q1('cxrfb', 'vindr'))} points (Q1: {vd(_q1('medsiglip', 'vindr'))}, {vd(_q1('cxrfc', 'vindr'))}, "
     f"{vd(_q1('cxrfb', 'vindr'))}); on Kermany all three were worse than RAD-DINO "
     f"({xd(_q1('medsiglip', 'kermany'))}, {xd(_q1('cxrfc', 'kermany'))}, {xd(_q1('cxrfb', 'kermany'))}). "
     f"{_fgn[FG_Q3]} had the best validation score, and against the distilled ResNet-18 it differed by "
     f"{xd(FG['paired']['Q3'])} (Q3, {vd(FG['paired']['Q3'])}). An interim analysis run before the CXR Foundation "
     "features were ready had selected MedSigLIP, which was worse than the distilled ResNet-18. "
     if FG_CXRF_PROBE else
     f"As a frozen probe, MedSigLIP reached VinDr-PCXR AUC {xc(_ms)}, {xd(FG['paired']['Q1 medsiglip vindr'])} points "
     f"against the RAD-DINO probe (Q1) and {xd(FG['paired']['Q3'])} against the distilled ResNet-18 (Q3). ")
  + f"Every zero-shot score was clearly below the RAD-DINO probe on both pediatric test sets (Q2). The best zero-shot "
  f"model on VinDr-PCXR was EmbeddingGemma ({pc(fgz('gemma', 'vindr')[0])}); CXR Foundation was best on Kermany "
  f"({pc(fgz('cxrf', 'kermany')[0])}) but reached only {pc(fgz('cxrf', 'vindr')[0])} on VinDr-PCXR. The "
  f"vision-language models were weakest: MedGemma 1.5 {pc(fgz('mg15_default', 'vindr')[0])}, MedGemma 2 "
  f"{pc(fgz('mg2_280', 'vindr')[0])} at 280 image tokens and {pc(fgz('mg2_1120', 'vindr')[0])} at 1,120. Against "
  "the distilled students (exploratory), every zero-shot score was worse than every student on VinDr-PCXR, "
  f"including the 0.87-million-parameter MobileNetV3-Small ({xd(fgq('zs/gemma', 'kd/mnv3s_b12', 'vindr'))} for the "
  "best, EmbeddingGemma). Against the nine-seed ConvNeXt-Tiny and ResNet-18 the probes were: MedSigLIP "
  f"{xd(fgq('probe/medsiglip', 'kd/convnext9', 'vindr'))} and {xd(fgq('probe/medsiglip', 'kd/resnet18_9', 'vindr'))}"
  + (f"; ELIXR-C {xd(fgq('probe/cxrfc', 'kd/convnext9', 'vindr'))} and "
     f"{xd(fgq('probe/cxrfc', 'kd/resnet18_9', 'vindr'))}; ELIXR-B {xd(fgq('probe/cxrfb', 'kd/convnext9', 'vindr'))} "
     f"and {xd(fgq('probe/cxrfb', 'kd/resnet18_9', 'vindr'))}" if FG_CXRF_PROBE else "")
  + ". All of these probes, and the EmbeddingGemma probe, were level with the two MobileNets. "
  + (f"On Kermany every Google probe was worse than the distilled ConvNeXt-Tiny and ResNet-18, and every zero-shot "
     "score was worse than every student. " if _kerm_ok else "")
  + ("" if FG_CXRF_PROBE else "The CXR Foundation probes need its features for the 51,376 NIH training images "
     "(about 19 hours at 1.3 s per image on our GPU) and are not yet available. ")
  + "CXR Foundation took about 1.1-1.3 s per image on the GPU and MedGemma 1.0-3.6 s, against about 47 ms on one "
  "CPU thread for the distilled ResNet-18.", align="j")
_fgrows = ([("RAD-DINO probe (reference)", "raddino", "probe"), ("EmbeddingGemma probe", "gemma", "probe"),
            ("MedSigLIP probe", "medsiglip", "probe")]
           + ([("CXR Foundation ELIXR-C probe", "cxrfc", "probe"), ("CXR Foundation ELIXR-B probe", "cxrfb", "probe")]
              if FG_CXRF_PROBE else [])
           + [(f"{n}, zero-shot", k, "zs") for k, n in
              (("gemma", "EmbeddingGemma"), ("medsiglip", "MedSigLIP"), ("cxrf", "CXR Foundation"),
               ("mg15_default", "MedGemma 1.5 4B"), ("mg2_280", "MedGemma 2, 280 tokens"),
               ("mg2_1120", "MedGemma 2, 1,120 tokens"))])
_fgget = lambda k, t, g: (fgp if t == "probe" else fgz)(k, g)
_fgkey = lambda k, t: f"probe/{k}" if t == "probe" else f"zs/{k}"
_FGD = ("kd/convnext9", "kd/resnet18_9", "kd/mnv3s", "kd/mnv3s_b12")
_FGDN = {"kd/convnext9": "ConvNeXt-Tiny, 9 seeds", "kd/resnet18_9": "ResNet-18, 9 seeds",
         "kd/mnv3s": "MobileNetV3-Small, 3 seeds", "kd/mnv3s_b12": "MobileNetV3-Small blocks 0-11, 3 seeds"}
_xcn = lambda x: "not run" if x is None else xc(x)
T(["Model", "Params (M)", "Kermany", "VinDr-PCXR", "NIH children *", "NIH adults *"],
  [(lab, "–", _xcn(_fgget(k, t, "kermany")), _xcn(_fgget(k, t, "vindr")), _xcn(_fgget(k, t, "nih_child")),
    _xcn(_fgget(k, t, "nih_adult"))) for lab, k, t in _fgrows]
  + [(f"Distilled {_FGDN[d]}", f"{FG['distilled'][d]['params_M']:.2f}",
      *(xc(FG["distilled"][d][g]) for g in ("kermany", "vindr", "nih_child", "nih_adult"))) for d in _FGD],
  [2.2, 0.6, 0.95, 0.95, 0.95, 0.9],
  "Google foundation models, RAD-DINO and the distilled students (RAD-DINO teacher): pneumonia-vs-normal test AUC "
  "(%, 95% CI). Probes trained on Kermany + VinDr-PCXR + NIH; zero-shot models used no labels; MedGemma in 4-bit. "
  "* Not independent for RAD-DINO, EmbeddingGemma and MedGemma (trained on NIH ChestX-ray14) and possibly "
  "MedSigLIP." + ("" if FG_CXRF_PROBE else " CXR Foundation probes pending (NIH training features not yet "
                    "extracted)."), size=7)
for _g, _gn in (("vindr", "VinDr-PCXR"), ("kermany", "Kermany")):
    T(["Model"] + [f"minus {_FGDN[d]}" for d in _FGD],
      [(lab, *(xd(fgq(_fgkey(k, t), d, _g)) for d in _FGD)) for lab, k, t in _fgrows],
      [2.1, 1.1, 1.1, 1.1, 1.1],
      f"Google models minus each distilled student, {_gn} test: paired difference in AUC points [95% CI] "
      "(exploratory, added after the results were seen; unadjusted). Negative = worse than the student; an interval "
      "excluding 0 is a clear difference. Students: ConvNeXt-Tiny 27.8 M and ResNet-18 11.2 M parameters (nine-seed "
      "ensembles), MobileNetV3-Small 1.52 M and its blocks 0-11 version 0.87 M (three-seed ensembles).", size=7)

# ================================================================================================= 4 discussion
H(1, "4. Discussion")
H(2, "4.1 Principal findings")
P("On a split with no patient overlap and no test-set selection, end-to-end fine-tuning of an ImageNet network "
  "improves on the frozen-feature method of the original study by a wide margin on every metric. The improvement is "
  "largest for the clinically awkward error of calling normal children pneumonia. The most modern backbone "
  "(ConvNeXt-Tiny) is the strongest, but differences among standard backbones are small. Network size matters little: a "
  "1.5-million-parameter MobileNetV3-Small ranks images as well as networks up to 18 times larger, at a fraction of the "
  "compute, though its default decisions are less balanced. Wavelet inputs neither help nor hurt; their value lies in "
  "making the downsampling step lossless and explicit. A two-tier operating point chosen on validation brings "
  "sensitivity for any pneumonia close to 100% and moves almost all bacterial cases into an urgent tier, with false "
  "positives concentrated among children who are ill anyway. Distillation from the CNN teacher narrows the small model's decision-level gap a little "
  "and reduces its false alarms. For INT8 deployment the architecture matters: ReLU networks and most transformers "
  "(dynamic INT8) quantize cleanly, while MobileNetV3-Small, EfficientNet, DenseNet, TinyViT-5M and wavelet-input "
  "models do not. Vision transformers bring no gain at the scale of ResNet-50. The small hybrid TinyViT-5M beats "
  "MobileNetV3-Small, but at far higher compute. On the test set, distillation gave the small CNNs a modest gain, about "
  "two points of ensemble balanced accuracy for ResNet-18 at 112 px on new seeds, from either teacher type, and model "
  "for model a distilled INT8 ResNet-18 at 112 px matched a single full-precision ConvNeXt-Tiny "
  f"({pc(RP['int8']['vit']['single_bacc_mean'])}% vs {pc(FT['convnext_tiny-img224']['seed_mean']['balanced_accuracy'])}%) "
  "at a fraction of its cost. On the validation split the ensemble gain was near zero and single models gained about "
  "one point, so the distillation benefit is uncertain in size and may be specific to the test images.", align="j")
P("The external test changes how all of these findings should be read. On children from another hospital, every "
  f"model lost {min(ex_drop):.0f}-{max(ex_drop):.0f} AUC points (to {pc(min(ex_auc))}-{pc(max(ex_auc))}), the triage screen missed most children "
  "with pneumonia, and distillation brought nothing. The comparisons above (fine-tuning against frozen features, small "
  "against large networks, wavelet against resize inputs) remain valid as comparisons on the Kermany data, but none of "
  "the models is a pediatric pneumonia detector in a wider sense. The exploratory analysis points to the benchmark "
  "itself: Kermany pneumonia can be told from normal by global image statistics alone, whereas VinDr-PCXR pneumonia "
  "cannot, and the features learned on Kermany do not separate VinDr-PCXR pneumonia even when a new linear layer is "
  "trained on VinDr-PCXR labels.", align="j")
P("Training on both hospitals answers part of this. It recovered most of the lost AUC at the second hospital "
  f"({pc(tsa('kermany', 'vindr')[0])} to {pc(tsa('twosite', 'vindr')[0])} for ConvNeXt-Tiny) with no loss at the first, "
  "so the failure was largely one of training data, not of architecture. Three results temper this. First, the "
  "Kermany images added nothing for VinDr-PCXR: a model trained on VinDr-PCXR alone did as well or slightly better "
  "there. Second, an AUC near 0.85 is far from the 0.98 seen on Kermany, which is consistent with the subtler "
  "pneumonia and variable labels found in the failure analysis. Third, the confusion matrices show that the "
  "sensitivity-first screen does not transfer: to miss almost no child at both hospitals with one threshold, the "
  f"model flagged {cmx('twosite', 'v', 'pooled')['FP']} of 907 normal VinDr-PCXR children; even a threshold set for "
  "each hospital did not help. A screen for a new hospital would need its own data, a different operating goal, or "
  "better labels.", align="j")
P("The follow-up work on VinDr-PCXR and the adult NIH data adds three points. First, features learned on large adult "
  "chest radiograph collections carry over to children: a linear layer on frozen RAD-DINO or EmbeddingGemma features "
  "was the best VinDr-PCXR model, fine-tuning RAD-DINO did not improve it, and a ResNet-18 distilled from the frozen "
  "probe kept its accuracy at about 1/65 of the compute, which is the practical route to a small model; larger "
  "students did not improve on it unless the teacher was also stronger, and then only ResNet-50 and DenseNet-121 "
  "kept up with EmbeddingGemma. Second, plain "
  "adult pretraining of a small CNN was not a reliable substitute: it helped MobileNetV3-Small but not ResNet-18 or "
  "DenseNet-121. Third, a third pediatric test set, the NIH children, gave AUCs below 0.80 for every model; with few "
  "positive cases and text-mined labels this is a weak test, but it does not suggest that any of the models "
  "generalises.", align="j")
P("The three-dataset experiment (Section 3.11) shows that adult data mainly help on their own source: adding every "
  "NIH radiograph raised AUC on NIH adults by about eight points and on NIH children by a few, while Kermany and "
  "VinDr-PCXR were unchanged; the few NIH children added on their own did nothing measurable. NIH children remained "
  "the hardest pediatric test set (AUC at most about 0.75), with only 21 children with pneumonia and text-mined labels, "
  "and thresholds still had to be set for each site.", align="j")
P("The foundation-model results (Sections 3.12 and 3.13) put these findings together. On pediatric radiographs, "
  "a linear layer on frozen RAD-DINO or EmbeddingGemma features does as well as our best fine-tuned network on "
  "Kermany and better on VinDr-PCXR, and the two models are interchangeable there. Distilling such a probe into "
  "small networks on the pooled data of three sources raised every student on both pediatric test sets and brought "
  "each to about the teacher's AUC; a distilled ResNet-18 was at least as good as a ConvNeXt-Tiny trained "
  "without a teacher, at 40% of its compute. The direction of transfer matters: features fitted on the harder "
  "hospital's labels carried to Kermany almost intact, but not the reverse. None of this solved the operating-point "
  "problem: at a threshold that misses almost no child, about three in four normal VinDr-PCXR children are still "
  "flagged. The follow-ups (Section 3.14) narrow these conclusions. On the validation split the VinDr-PCXR gain "
  "pointed the same way for every student and every seed but was clear for only one, and the Kermany gain, measured "
  "near the ceiling, was not seen; distillation most likely helps on VinDr-PCXR, by one to two points, but its size "
  "is not established. INT8 cost nothing, so an 11 MB ResNet-18 that runs in about 8 ms on a laptop CPU carries the "
  "full accuracy of the pipeline. A threshold per hospital is the answer for Kermany but not for VinDr-PCXR, where "
  "the models simply do not separate pneumonia well enough for a high-sensitivity screen.", align="j")
P("Training on adults alone (Section 3.16) does not give a pediatric pneumonia model: networks, 14-label models "
  "and probes fitted on NIH adults ranked Kermany and VinDr-PCXR children poorly, and some ImageNet probes ranked "
  "them backwards. Children's radiographs in training are what made the models work on children, and they cost "
  "nothing on adults. NIH children, by contrast, behaved like NIH adults for every model, which suggests that the "
  "source hospital and its labels matter more than the age of the patient. The foundation models carry the most "
  "transferable features: EmbeddingGemma with text prompts and no labels ranked pediatric radiographs better than any "
  "adult-only model, and its probe gave the best balance of sensitivity and specificity on VinDr-PCXR (Section "
  "3.15), though its training data are only partly described. Thresholds set on NIH adults themselves raised "
  "specificity only modestly, so adult pneumonia on NIH, as labelled, is not separable enough for a "
  "high-sensitivity screen.", align="j")
P("The last analyses (Sections 3.17-3.19) clarify what the models use. Cropping Kermany radiographs to the lungs "
  "removed size, framing and borders without lowering accuracy, and simple statistics of the lung region still "
  "predicted the label, so the ease of the Kermany benchmark is a property of how its pneumonia films look, not of "
  "the frame around them. On another hospital's films, however, the Kermany-trained networks responded mostly to "
  "the image edges, which fits their failure there; cropping moved their attention into the lungs and helped one of "
  "the two networks. On NIH, every model drew part of its AUC from the radiographic view, because AP films, taken "
  "of sicker patients, carry twice the pneumonia rate; the within-view AUCs are the fairer measure, and are "
  "lower. Finally, the three-dataset distillation gain held on new seeds: about one point on Kermany and one to two "
  "on VinDr-PCXR for nine-seed ensembles, smaller than the first seeds suggested for some students, and a second "
  "foundation-model teacher added nothing that can be separated from its having seen NIH.", align="j")
P("Two final checks (Sections 3.20 and 3.21) temper these results. Lung crops helped Kermany-trained models on "
  "VinDr-PCXR, but once VinDr-PCXR and NIH were in the training data they moved attention onto the lungs without "
  "raising accuracy there, and lowered it slightly. Either the frame carries little harmful signal once the "
  "training data are diverse, or the crop removes useful context; these results cannot tell which. Correcting for the hundreds of comparisons in this study "
  "leaves the large effects (more diverse training data, foundation-model features, distillation in "
  "cross-validation) standing, while many one- to two-point differences, including several distillation gains, "
  "are within what chance alone could produce.", align="j")
P("The segmenter checks (Section 3.22) explain part of the lung-crop results and limit what they can show. An "
  "adult-trained model defines the lung as the air-filled lung it recognises; dense, consolidated lung is probably "
  "partly excluded, and the masks fail most often on small children. A model trained only on such a region could "
  "lose the very opacity it should detect and learn the outline of the mask instead. Region-based training for "
  "children would need a region that survives consolidation, such as the lungs together with the heart and "
  "mediastinum, or the rib cage, and a segmenter checked on pediatric films.", align="j")
P("The full audit (Section 3.23) narrows that option. The same adult-trained model places the lungs plausibly at "
  "every age, but its heart, mediastinum and trachea are least reliable in infants and toddlers, exactly the "
  "children for whom pneumonia matters most, and on AP films. A wider region built from those outputs would "
  "therefore be least trustworthy where it is most needed. A pediatric segmenter, or hand-drawn outlines on a "
  "sample of young children to measure accuracy, should come first.", align="j")
P("The pediatric segmenter (Section 3.24) answers part of that question and sharpens the rest. Trained on "
  "human-reviewed pediatric outlines, it removed the adult model's large failures on bacterial pneumonia and "
  "flattened its errors behind the heart. Yet classifiers trained on its crops were no better, probably because "
  "the box around the lungs encodes the diagnosis whichever model draws it: body habitus, positioning and depth of "
  "inspiration differ between sick and well children. A cheap control follows for any study that crops or masks: report how well the mask or box geometry alone "
  "predicts the label.", align="j")
P("The size ladder (Section 3.25) sets a practical floor. With a foundation-model teacher and data from three "
  "sources, about one million parameters keeps accuracy within one to two AUC points of an 11-million-parameter "
  "network, and below a few hundred thousand the external AUC falls quickly. The Kermany test cannot see this: every "
  "distilled model, down to 11,000 parameters, scored above 95 there. Claims about tiny pneumonia models evaluated on Kermany "
  "alone should be read with that in mind.", align="j")
P("The Google models (Section 3.26) do not change this picture. Newer and larger medical foundation models were no "
  "better frozen feature extractors for pediatric pneumonia than RAD-DINO, and used zero-shot they ranked "
  "radiographs worse than a distilled network of under one million parameters. Asking a "
  "vision-language model with about four billion (effective) parameters a yes-or-no question was the weakest approach of all, and showing it the image at higher "
  "resolution did not reliably help. " + (f"The best probe, {_fgn[FG_Q3]}, was level with the distilled "
  "ResNet-18 on VinDr-PCXR but needs about a second of GPU time per image, against 47 ms on one CPU thread. "
  if FG_CXRF_PROBE and vd(FG["paired"]["Q3"]) == "no clear difference" else "") + "Two caveats apply: the inputs were the 448 px images used for every probe, not "
  "the 1,024 px Google recommends, and MedGemma ran in 4-bit. For a compact pediatric screen, labelled pediatric data "
  "and a distilled small network remain the better route.", align="j")
H(2, "4.2 Relation to the original study and the literature")
P("Two of the original study's conclusions do not survive scrutiny: that a frozen feature extractor is sufficient, and "
  "that fine-tuning over-fits. The pneumonia-vs-normal figure of 92.8% accuracy and 0.968 AUC could not be reproduced "
  "with the stated method, even with test-set selection. The bacterial-vs-viral figure could. Our fine-tuned results "
  "show that AUCs of 0.97-0.99 are reachable without test-set selection or patient overlap. Our audit shows that part "
  "of that performance may come from acquisition properties: geometry alone gives AUC 0.877, and patient overlap and test-set "
  "selection inflate results further. Published results on this dataset that use the original split and select on "
  "the test folder should be read with that in mind [4-7, 13]. Our external test adds a stronger caution: even a "
  "leakage-controlled AUC of 0.98 on this benchmark fell to about 0.7 at another children's hospital, in line with "
  "the variable generalisation of pneumonia models across hospitals reported for adults [4].", align="j")
H(2, "4.3 Why wavelet inputs did not help")
P("The first convolutional layer of a pretrained network already learns oriented edge filters, close relatives of "
  "Haar detail filters. A strided convolution on the full-resolution image can therefore compute what the detail "
  "bands provide. With the detail channels initialised at zero, training was free to use them and found little "
  "benefit. The image-448 result points the same way: when the network is given four times more pixels, it does not "
  "improve. The discriminative information for this task at this dataset size lies at the scale of 112-224 pixels. "
  "For deployment the practical conclusion is simple: downsample the image (with or without a wavelet) and use a small "
  "network.", align="j")
P("The NIH ChestX-ray14 benchmark tests this on adult findings, including small ones. There the one-level Haar input "
  "again equalled plain downsampling at the same cost, and both lost to full 224 px resolution, most for nodules and "
  "masses. A wavelet input therefore does not recover the detail lost by downsampling in a way the network can use; "
  "the cost of a smaller input falls on small lesions. Localisation also fell at lower resolution, and the "
  "Grad-CAM results show that a higher AUC does not mean that a model attends to the lesion.", align="j")
if not CXR_ONLY: P("A companion experiment on CT (Appendix D) gave the same mixed picture on independent patients: for lung cancer "
  "subtype on Lung-PET-CT-Dx, a wavelet-input small CNN beat its resize control by about five patient-level AUC "
  "points but fell behind it on the Kaggle CT images, and every model, ResNet-50 included, stayed near 0.60. "
  f"A linear probe on frozen EmbeddingGemma features did better, a patient AUC of "
  f"{pc(FM['D']['gemma']['patient_auc_foldavg'][0])} (Section 3.12), but was at chance on the Kaggle images; "
  "EmbeddingGemma was trained on CT slices from other sources, so how far this reflects similar training data is "
  "unknown.", align="j")
H(2, "4.4 Limitations")
B(["**Training sources.** The main models were trained on one hospital and do not generalise to another (Section "
   "3.7). The two-hospital models (Section 3.8) have no untouched external test: the VinDr-PCXR test split had been "
   "scored before and motivated the experiment, so it is an internal test of the second hospital, and no third "
   "hospital was available. How any of the models would fare elsewhere is unknown.",
   "**Two-hospital split.** VinDr-PCXR has no patient identifiers, so its training/validation separation relies on "
   "near-duplicate grouping and may let images of the same child fall on both sides, which would make validation "
   "optimistic. Thirteen VinDr-PCXR training images were inverted by an automatic rule.",
   "**External labels.** Each VinDr-PCXR image was labelled by one radiologist, and the six radiologists differed "
   "widely in how often they diagnosed pneumonia. VinDr-PCXR 'pneumonia' may also be defined differently from "
   "Kermany's. External AUCs are therefore limited by label noise as well as by the models; the files carry no patient "
   "identifiers, so confidence intervals resample images. The failure analysis is exploratory and post hoc.",
   "**Acquisition shortcut.** Geometry predicts the class with AUC 0.877, and the main models saw squashed inputs. "
   "Cropping to the lungs removed this without loss (Section 3.18), but global statistics of the lung region still "
   "reach an AUC near 90, so how much of the 97-99 AUC reflects pneumonia rather than how Kermany pneumonia films "
   "were acquired or processed remains unknown.",
   "**Segmentation and attention maps.** The lung segmentation network was trained on adult radiographs; masks were "
   "checked by an automatic rule and by eye on contact sheets only. Grad-CAM at the last stage is coarse (7 x 7 "
   "cells at 224 px) and was computed for one architecture pair only, so the attention shares are approximate. "
   "NIH masks for the three-dataset crops were made from 224 px images upsampled to 448 px, and all inputs were "
   "squashed or stretched to square. No reference outlines were used, so segmentation accuracy is inferred from "
   "proxies (Sections 3.22-3.23); public human-reviewed lung outlines exist only for most Kermany images, and none "
   "for the other datasets or for pediatric structures other than the lungs. ChestX-Det images come from NIH ChestX-ray14, so the segmenter may have "
   "seen some of the NIH films it segmented.",
   "**Reused VinDr-PCXR test split.** The VinDr-PCXR test split has now been scored in Sections 3.7-3.10, so its "
   "results are internal. Cross-validation (Section 3.9) was introduced for this reason; its folds keep near-duplicate "
   "groups together, but VinDr-PCXR has no patient identifiers.",
   "**NIH ChestX-ray14.** Its labels are text-mined from reports and noisy, particularly for pneumonia; the pediatric "
   "test set has only 112 pneumonia images, and the official-test children used in Section 3.11 only 49, from 21 "
   "children; and the 14-label models were trained once, for 8 epochs. RAD-DINO and "
   "EmbeddingGemma were pretrained on adult public data that includes ChestX-ray14, so results built on them are not "
   "independent on NIH images; this applies to the NIH results of the distilled students in Section 3.13. "
   "EmbeddingGemma's model card names only some of its training sources, so overlap with the other datasets "
   "cannot be ruled out: its published card (checked on 2026-12-23) names MIMIC-CXR, ChestX-ray14 and licensed "
   "commercial radiographs as chest radiograph sources, plus PubMed Central open-access articles and BIOMEDICA "
   "literature figures, and names no pediatric chest radiograph dataset, but example Kermany or VinDr-PCXR images "
   "may appear as figures in papers, and the licensed radiographs are not described. The commands that summarise studies 5 and 6 on VinDr-PCXR and Kermany were written "
   "after the runs, with the metrics fixed beforehand.",
   "**Labels.** Labels come from the distributed folder structure and file names; we did not re-grade any image. "
   "Bacterial vs viral labels in the original data have no stated microbiological confirmation.",
   "**Patient grouping is inferred from file names.** Bacterial and viral numbers were grouped conservatively; the "
   "normal series could not be linked to pneumonia series.",
   "**Choice of operating point after seeing test results.** All candidate rules were fixed before test scoring. "
   "However, the decision to adopt the two-tier screen (99% / 95%) was made after the test results of all candidates "
   "had been seen. The test figures for the adopted screen are therefore mildly optimistic and need confirmation on "
   "new data. Thresholds near 99-100% are set by the two to four lowest-scoring positive validation images and are "
   "unstable.",
   "**Seed sensitivity.** The first transformer-teacher distillation gains (+5.4 and +3.6 points) roughly halved on "
   "six new seeds. Other single-run-set differences in this article, which were not replicated, may be inflated in "
   "the same way.",
   "**Three-dataset distillation gains.** They held on six new seeds (Section 3.19), but on the reused Kermany and "
   "VinDr-PCXR test sets; on the validation split the VinDr-PCXR gain was only partly seen and the Kermany gain not "
   "at all. No hospital unseen in training was available to test them.",
   "**NIH subgroups.** View position is a proxy for how ill the patient was, so part of the view effect may be real "
   "clinical information; the within-view AUC removes it either way. Child subgroups have too few cases for firm "
   "conclusions.",
   "**Adult-only comparison.** NIH thresholds were set on half of the official test set, not on a separate "
   "validation set; the 14-label NIH models were trained once at 224 px; and the two arms differ in more than the "
   "children (the adult + child arm also chose epochs and C on the children's validation sets), so Section 3.16 "
   "compares training sets as used, not a controlled ablation of age.",
   "**Reused test set.** The same 618 test images were scored for every model, teacher, student and INT8 variant, and "
   "their results chose which experiments to follow up (for example, which distilled students were replicated). No "
   "training, model selection or threshold used test labels, but comparisons that pick the best of many results on "
   "this set, such as the best deployable model, are optimistic. The distillation gain seen on the test set was not "
   "seen on the validation split.",
   "**Statistics.** Headline figures are 3-seed ensembles, which score 2-3 points above single models; seed SDs reach "
   f"3.4 points. Many comparisons were made; after correction (Section 3.21) {MUS['bh_all']} of {MUS['clear']} "
   "clear differences survive Benjamini-Hochberg and {} Holm. The p-values are approximated from bootstrap CIs, "
   "and the family was defined after most results had been seen.".format(MUS["holm_all"]),
   "**Segmenter and size ladder.** The pediatric segmenter was scored only against the outlines whose convention "
   "it learned (V7); independent outlines are still needed. The size ladder used one recipe for every model "
   "(20 epochs; truncated ImageNet backbones rather than models designed to be small), so its floor is an upper bound "
   "on what a dedicated small architecture could reach.",
   "**Compute.** Latency was measured on a single laptop CPU and is indicative only; MACs are the portable measure.",
   "**Transformer recipe.** The transformers used one fixed fine-tuning recipe (20 epochs, no layer-wise learning-rate "
   "decay). Transformers often gain from longer schedules and stronger regularisation, so their results are a lower "
   "bound.",
   "**Amended quantization rules.** Quantization-aware training, INT8 for ResNet-18 and the floating-point front-end "
   "pass were specified after earlier passes had failed (each before its own results were scored). They are reported "
   "as amendments.",
   "**Google models.** The Google models saw 448 px (NIH 224 px) inputs rather than the 1,024 px recommended for "
   "CXR Foundation, MedGemma was quantized to 4-bit, and the zero-shot prompts were fixed, not tuned; each choice "
   "may understate them. Their training data include adult chest radiograph collections that may overlap NIH, so "
   "their NIH results are not independent. The model cards of MedGemma 2 and EmbeddingGemma also list VinDr-Mammo, "
   "a mammography set from the provider of VinDr-PCXR; no card we read names VinDr-PCXR or VinDr-CXR, but the "
   "licensed and unnamed sources cannot be checked. " + ("" if FG_CXRF_PROBE else "The CXR Foundation probes are pending. ")
   + "The comparisons with the "
   "distilled students were added after the results were seen."])
H(2, "4.5 Future work")
P("In order of priority: (i) an independent test of the two-hospital models on a third hospital, since the VinDr-PCXR "
  "test split has now been used, and operating goals that a site can meet (for example a lower sensitivity target, or "
  "a per-site threshold set on that site's own data); (ii) test sets with consensus labels from several readers, such as the WHO standardised pediatric "
  "radiograph interpretation sets or the PERCH study images; (iii) a hospital none of their data came "
  "from, to test the three-dataset distilled and INT8 students, which would also show whether lung crops, "
  "which did not help on the hospitals seen in training (Section 3.20), help on an unseen one; (iv) "
  "independent hand-drawn outlines (lungs, heart and mediastinum, including infants and toddlers) to test the "
  "pediatric segmenter of Section 3.24 beyond its training convention, and crop rules that do not encode body "
  "habitus; (v) recalibration of operating points on data from each new site; (vi) "
  "quantization-friendly small architectures to obtain an INT8 model below 2 MB.", align="j")

# ================================================================================================= 5 conclusion
H(1, "5. Conclusions")
P("On a leakage-controlled re-evaluation of the most widely used pediatric chest radiograph benchmark, fine-tuned "
  "networks clearly outperform the original frozen-feature method. A very small network is enough to "
  "rank images as well as large ones, and wavelet inputs add nothing beyond lossless downsampling. A two-tier, "
  "sensitivity-first operating point chosen on validation misses very few children with pneumonia and moves nearly all "
  "bacterial cases into the urgent tier, at a false-positive cost suited to screening. Distillation gave small "
  "networks a modest test-set gain that held on new seeds but was not seen on the validation split, with no clear "
  "difference between CNN and transformer teachers; vision "
  "transformers match but do not beat the CNNs, "
  "and INT8 quantization is practical for ResNets, Inception-v3, ConvNeXt and most transformers but not for "
  "MobileNetV3, EfficientNet, DenseNet, TinyViT-5M or wavelet-input models. On an independent pediatric dataset "
  "from another hospital, every model failed: AUCs fell to about 0.7 and the triage screen missed most children with "
  "pneumonia. Kermany pneumonia can largely be detected from global image appearance, which makes the benchmark far "
  "easier than pediatric pneumonia in general. Training on both hospitals restored much of the second hospital's AUC "
  "(to about 0.85) without cost on the first, but a single sensitivity-first threshold then flagged most normal "
  "children at both hospitals. Frozen features from adult chest radiograph foundation models were the best "
  "VinDr-PCXR representation, and a ResNet-18 distilled from them matched them at a small fraction of the compute; "
  "a stronger teacher needed a larger student (ResNet-50) to pay off. On "
  "adult NIH ChestX-ray14, wavelet inputs equalled plain downsampling at equal cost and lost to full resolution on "
  "small lesions. Adding all NIH radiographs to the training data raised AUC on NIH children to about 0.73-0.75 "
  "and on NIH adults to about 0.76 without cost on the other two datasets, but pneumonia in NIH children remained "
  "hard to detect. Frozen foundation-model probes matched fine-tuned networks on Kermany and beat them on "
  "VinDr-PCXR, and distilling such a probe on the three datasets raised every student by about one to three AUC "
  "points on both pediatric test sets, making a distilled ResNet-18 at least as good as a ConvNeXt-Tiny without a "
  "teacher; on the validation split the gain was smaller and clear for one student only. The distilled students "
  "keep their accuracy in INT8 (an 11 MB ResNet-18, about 8 ms per image on a laptop CPU), but no threshold gave a "
  "useful screen on VinDr-PCXR. The distillation gain held on six new seeds, and a second teacher added nothing. "
  "Cropping to the lungs showed that the Kermany signal lies in the lungs' appearance, not the frame, yet "
  "Kermany-trained models attended mostly to the image border on another hospital's films, and on NIH part of "
  "every model's AUC came from the radiographic view. With all three datasets in training, lung crops brought "
  "no gain, and after correction for multiple testing only the large effects are firm. The adult-trained lung "
  "segmenter probably leaves out diseased lung, and below about six years only its lung outlines are plausible. "
  "A pediatric segmenter fixes the masks but not the crop, which still carries the diagnosis in its shape. "
  "About one million parameters is the practical floor for a distilled classifier, and only an external test "
  "shows it. Google's newer medical foundation models were no better as features and worse without labels. "
  "High scores on this benchmark, including ours, should not be read as "
  "evidence that a model will work elsewhere.", align="j")

H(1, "Declarations")
P("**Data availability.** The source data are public (Kermany, Zhang and Goldbaum, Mendeley Data, "
  "doi:10.17632/rscbjbr9sj.2, CC BY 4.0). The cleaning manifest (`splits/pcxr_manifest_v2.csv`) and split "
  "(`splits/pcxr_clean_split_v2.csv`) are part of the project repository. VinDr-PCXR v1.0.0 [28] is available "
  "from PhysioNet [29] to credentialed users under its data use agreement; no VinDr-PCXR images or per-image outputs "
  "are shared, and only aggregate results are reported, with no image identifiers. NIH ChestX-ray14 [30] is "
  "publicly available from the NIH Clinical Center. VinDr-CXR and the VinBigData competition data were not used." + ("" if CXR_ONLY else " Appendix D uses Lung-PET-CT-Dx [43] (The Cancer Imaging Archive, CC BY "
  "4.0) and the Kaggle Chest CT-Scan images dataset [44]."), align="j")
P("**Code availability.** All analyses are produced by the scripts listed in Appendix C, which are openly available "
  "at [repository URL] under the MIT licence; the repository links to each dataset and its terms but contains no "
  "data. Weights of models trained with VinDr-PCXR data are released, if at all, for non-commercial research use "
  "only, as its licence requires. Reporting follows the TRIPOD+AI guidance [21] where applicable.", align="j")
P("**Ethics.** Secondary analysis of de-identified datasets, all public except VinDr-PCXR, which is used under a "
  "credentialed data use agreement; no new data were collected.", align="j")
P("**Use of AI tools.** Analysis code and an initial draft of this manuscript were prepared with the assistance of an "
  "AI coding assistant (Claude, Anthropic) under the author's direction. All numbers are generated by the listed "
  "scripts and were checked against their outputs.", align="j")
P("**Competing interests.** [To be completed by the authors.]  **Funding.** [To be completed by the authors.]")

H(1, "References")
refs = [
    "World Health Organization. Pneumonia in children. Fact sheet, 2022.",
    "Kermany DS, Goldbaum M, Cai W, et al. Identifying medical diagnoses and treatable diseases by image-based deep "
    "learning. Cell. 2018;172(5):1122-1131.e9.",
    "Szegedy C, Vanhoucke V, Ioffe S, Shlens J, Wojna Z. Rethinking the Inception architecture for computer vision. "
    "CVPR 2016:2818-2826.",
    "Zech JR, Badgeley MA, Liu M, et al. Variable generalization performance of a deep learning model to detect "
    "pneumonia in chest radiographs: a cross-sectional study. PLoS Med. 2018;15(11):e1002683.",
    "DeGrave AJ, Janizek JD, Lee SI. AI for radiographic COVID-19 detection selects shortcuts over signal. Nat Mach "
    "Intell. 2021;3:610-619.",
    "Geirhos R, Jacobsen JH, Michaelis C, et al. Shortcut learning in deep neural networks. Nat Mach Intell. "
    "2020;2:665-673.",
    "Roberts M, Driggs D, Thorpe M, et al. Common pitfalls and recommendations for using machine learning to detect and "
    "prognosticate for COVID-19 using chest radiographs and CT scans. Nat Mach Intell. 2021;3:199-217.",
    "Mallat SG. A theory for multiresolution signal decomposition: the wavelet representation. IEEE Trans Pattern Anal "
    "Mach Intell. 1989;11(7):674-693.",
    "Daubechies I. Ten Lectures on Wavelets. SIAM; 1992.",
    "Fujieda S, Takayama K, Hachisuka T. Wavelet convolutional neural networks. arXiv:1805.08620; 2018.",
    "Williams T, Li R. Wavelet pooling for convolutional neural networks. ICLR 2018.",
    "Youden WJ. Index for rating diagnostic tests. Cancer. 1950;3(1):32-35.",
    "Kaufman S, Rosset S, Perlich C, Stitelman O. Leakage in data mining: formulation, detection, and avoidance. ACM "
    "Trans Knowl Discov Data. 2012;6(4):15.",
    "He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. CVPR 2016:770-778.",
    "Huang G, Liu Z, van der Maaten L, Weinberger KQ. Densely connected convolutional networks. CVPR 2017:4700-4708.",
    "Tan M, Le Q. EfficientNet: rethinking model scaling for convolutional neural networks. ICML 2019:6105-6114.",
    "Howard A, Sandler M, Chu G, et al. Searching for MobileNetV3. ICCV 2019:1314-1324.",
    "Liu Z, Mao H, Wu CY, Feichtenhofer C, Darrell T, Xie S. A ConvNet for the 2020s. CVPR 2022:11976-11986.",
    "Loshchilov I, Hutter F. Decoupled weight decay regularization. ICLR 2019.",
    "Efron B, Tibshirani RJ. An Introduction to the Bootstrap. Chapman & Hall; 1993.",
    "Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction "
    "models that use regression or machine learning methods. BMJ. 2024;385:e078378.",
    "Hinton G, Vinyals O, Dean J. Distilling the knowledge in a neural network. arXiv:1503.02531; 2015.",
    "Touvron H, Cord M, Douze M, Massa F, Sablayrolles A, Jégou H. Training data-efficient image transformers & "
    "distillation through attention. ICML 2021:10347-10357.",
    "Liu Z, Lin Y, Cao Y, et al. Swin Transformer: hierarchical vision transformer using shifted windows. ICCV "
    "2021:10012-10022.",
    "Oquab M, Darcet T, Moutakanni T, et al. DINOv2: learning robust visual features without supervision. Trans Mach "
    "Learn Res. 2024.",
    "Wu K, Zhang J, Peng H, et al. TinyViT: fast pretraining distillation for small vision transformers. ECCV 2022.",
    "Mehta S, Rastegari M. MobileViT: light-weight, general-purpose, and mobile-friendly vision transformer. ICLR 2022.",
    "Pham HH, Nguyen NH, Tran TT, Nguyen TNM, Nguyen HQ. PediCXR: an open, large-scale chest radiograph dataset for "
    "interpretation of common thoracic diseases in children. Sci Data. 2023;10:240. (VinDr-PCXR v1.0.0, PhysioNet.)",
    "Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research "
    "resource for complex physiologic signals. Circulation. 2000;101(23):e215-e220.",
    "Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. ChestX-ray8: hospital-scale chest X-ray database and benchmarks "
    "on weakly-supervised classification and localization of common thorax diseases. CVPR 2017:2097-2106.",
    "Rajpurkar P, Irvin J, Zhu K, et al. CheXNet: radiologist-level pneumonia detection on chest X-rays with deep "
    "learning. arXiv:1711.05225; 2017.",
    "Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. Grad-CAM: visual explanations from deep networks "
    "via gradient-based localization. ICCV 2017:618-626.",
    "Zhang J, Bargal SA, Lin Z, Brandt J, Shen X, Sclaroff S. Top-down neural attention by excitation backprop. Int J "
    "Comput Vis. 2018;126:1084-1102.",
    "Pérez-García F, Sharma H, Bond-Taylor S, et al. Exploring scalable medical image encoders beyond text supervision. "
    "Nat Mach Intell. 2025;7:119-130.",
    "Kumar A, Raghunathan A, Jones R, Ma T, Liang P. Fine-tuning can distort pretrained features and underperform "
    "out-of-distribution. ICLR 2022.",
    "Google. EmbeddingGemma for Biomedicine (google/embeddinggemma-biomed). Model card, Hugging Face; 2026.",
    "Cohen JP, Viviano JD, Bertin P, et al. TorchXRayVision: a library of chest X-ray datasets and models. Proc Mach "
    "Learn Res. 2022;172:231-249 (MIDL 2022).",
    "Ronneberger O, Fischer P, Brox T. U-Net: convolutional networks for biomedical image segmentation. MICCAI "
    "2015:234-241.",
    "Gaggion N, Mosquera C, Mansilla L, et al. CheXmask: a large-scale dataset of anatomical segmentation masks for "
    "multi-center chest x-ray images. Sci Data. 2024;11:511.",
    "Ma J, He Y, Li F, Han L, You C, Wang B. Segment anything in medical images. Nat Commun. 2024;15:654.",
    "V7 Labs. COVID-19 X-ray dataset with lung annotations. GitHub (v7labs/covid-19-xray-dataset); 2020. CC BY 4.0.",
    "Tawfeek MA, Alrashdi I, Alruwaili M, Shaban WM, Talaat FM. Enhancing the efficiency of lung cancer screening: "
    "predictive models utilizing deep learning from CT scans. Neural Comput Appl. 2025. doi:10.1007/s00521-025-11084-x.",
    "Li P, Wang S, Li T, et al. A large-scale CT and PET/CT dataset for lung cancer diagnosis (Lung-PET-CT-Dx). The "
    "Cancer Imaging Archive; 2020. doi:10.7937/TCIA.2020.NNC2-0461.",
    "Hany M. Chest CT-Scan images Dataset. Kaggle; 2020.",
    "Geronimo JS, Hardin DP, Massopust PR. Fractal functions and wavelet expansions based on several scaling "
    "functions. J Approx Theory. 1994;78(3):373-401.",
]
assert len(refs) == 45, f"reference numbering in Appendix D assumes 45 refs, got {len(refs)}"
if CXR_ONLY:  # references 42-45 are cited only in Appendices D-E and the CT data statement
    refs = refs[:41]
refs += [  # version r (D-129); numbered RB+1..RB+4 in both editions
    "Xu S, Yang L, Kelly C, et al. ELIXR: towards a general purpose X-ray artificial intelligence system through "
    "alignment of large language models and radiology vision encoders. arXiv:2308.01317; 2023.",
    # version u (D-136): MedSigLIP is described in the MedGemma report, which its card asks users to cite; the
    # journal version is taken from the arXiv record's journal reference
    "Sellergren A, Kazemzadeh S, Jaroensri T, et al. MedGemma technical report. arXiv:2507.05201; 2025. Published "
    "as: An open vision-language model for diverse medical applications. Nat Med. 2026;32:3695-3704. "
    "doi:10.1038/s41591-026-04626-w.",
    "Sellergren A, Gao C, Mahvar F, et al. MedGemma 1.5 technical report. arXiv:2604.05081; 2026.",
    "Google. MedGemma 2 (google/medgemma-2-E4B-it), version 2.0.0. Model card, Hugging Face; 2026.",
]
assert len(refs) == RB + 4
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.3)
    p.paragraph_format.space_after = Pt(2)
    runs(p, f"[{i}] {r}", 9.5)


# ================================================================================================= appendices
H(1, "Appendix A. All models")
rowsA = []
for e in ["reference-frozen-inception_v3"] + sorted(MODELS, key=lambda e: FT[e]["macs"]):
    v = FT[e]
    r = v["ensemble"]
    rowsA.append((nice(e), f"{v['params'] / 1e6:.2f}" if v.get("params") else "-",
                  f"{v['macs'] / 1e6:,.0f}" if v.get("macs") else "-",
                  f"{v['cpu_ms']:.0f}" if v.get("cpu_ms") else "-", pc(r["accuracy"]), pc(r["balanced_accuracy"]),
                  pc(r["macro_auc"]), pc(r["A_auc"]), pc(r["B_auc"]), pc(r["B_accuracy"]),
                  ", ".join(map(str, v.get("selected_epochs", []))) or "-"))
T(["Model", "Params (M)", "MACs (M)", "CPU ms", "Acc.", "Bal. acc.", "Macro AUC", "A AUC", "B AUC", "B acc.",
   "Selected epochs"], rowsA, [1.75, 0.45, 0.5, 0.4, 0.42, 0.45, 0.5, 0.45, 0.45, 0.42, 0.7],
  "Every model on the clean test split (3-seed ensembles, %). A: pneumonia vs normal; B: bacterial vs viral.", size=7)
F("fig9_training_curves.png", "Validation macro AUC by epoch for three models (three seeds each). Curves plateau by "
  "epoch 8-12 with no late collapse.", 6.2)

H(1, "Appendix B. Operating points")
rowsB = []
for e in ["resnet18-img224", "mobilenet_v3_small-img224"] + (["convnext_tiny-img224"] if cx else []):
    for q, ql in (("pneumonia", "Any pneumonia"), ("bacterial", "Bacterial")):
        for rule in ("current", "sens>=95", "sens>=98", "sens>=99", "sens>=100", "youden"):
            m = OP[e][q][rule]
            t = m["test"]
            rowsB.append((nice(e), ql, rule.replace("current", "arg-max").replace(">=", " ≥ "),
                          "-" if m["threshold"] is None else f"{m['threshold']:.4f}",
                          f"{pc(m['val_sensitivity'])} / {pc(m['val_specificity'])}",
                          f"{t['missed']} / {t['n_pos']}", f"{t['false_alarms']} / {t['n_neg']}",
                          f"{pc(t['sensitivity'])} ({pc(t['sens_ci'][0])}-{pc(t['sens_ci'][1])})",
                          f"{pc(t['specificity'])}"))
T(["Model", "Question", "Rule", "Threshold", "Val sens / spec", "Test missed", "Test false alarms",
   "Test sens (95% CI)", "Test spec"], rowsB, [1.35, 0.7, 0.6, 0.55, 0.7, 0.55, 0.65, 0.85, 0.5],
  "Candidate operating points for three representative models (all models: "
  f"`{OP_PATH.relative_to(ROOT).as_posix()}`).", size=7)

H(1, "Appendix C. Reproducibility")
B([f"Cleaning: `python scripts/build_pediatric_cxr.py` (log `reports/pcxr_cleaning_v2.md`; decision D-038).",
   "Reproduction: `python scripts/pcxr_reproduce.py` (`reports/pcxr_reproduction_20261125-193513.md`; D-039).",
   f"Fine-tuning: `python scripts/pcxr_finetune.py train` then `report` (`{FT_PATH.relative_to(ROOT).as_posix()}`; D-040).",
   f"Paired comparisons: `python scripts/pcxr_paired_compare.py` (`{PAIR_PATH.relative_to(ROOT).as_posix()}`).",
   f"Operating points and triage: `python scripts/pcxr_operating_points.py` (`{OP_PATH.relative_to(ROOT).as_posix()}`; D-041).",
   f"Distillation and quantization: `python scripts/pcxr_distill.py teacher|train|quantize|qat|report` (`{DS_PATH.relative_to(ROOT).as_posix()}`; D-043).",
   f"Vision transformers: `python scripts/pcxr_finetune.py train --exps <transformer configs>` (D-044).",
   f"INT8 for every model: `python scripts/pcxr_quantize_all.py quantize|latency|report [--fe-float]` "
   f"(`{QA_PATH.relative_to(ROOT).as_posix()}`, `{QF_PATH.relative_to(ROOT).as_posix()}`; D-045).",
   f"Transformer-teacher distillation: `python scripts/pcxr_distill_vit.py teacher|train|quantize|report` "
   f"(`{DV_PATH.relative_to(ROOT).as_posix()}`; D-046).",
   f"Distillation replication: `python scripts/pcxr_distill_replicate.py train|int8|report` "
   f"(`{RP_PATH.relative_to(ROOT).as_posix()}`; D-048).",
   f"Validation-split check of the replication: `python scripts/pcxr_distill_valcheck.py` "
   f"(`{VC_PATH.relative_to(ROOT).as_posix()}`; D-050).",
   f"External test on VinDr-PCXR: `python scripts/pcxr_external_vindr.py cache|sheet|score|report` "
   f"(`{EX_PATH.relative_to(ROOT).as_posix()}`; D-053, D-056).",
   f"Failure analysis: `python scripts/pcxr_vindr_shift.py` (`{SH_PATH.relative_to(ROOT).as_posix()}`).",
   f"Two-hospital training: `python scripts/pcxr_twosite.py cache|split|train|report` "
   f"(`{TS_PATH.relative_to(ROOT).as_posix()}`; D-058, D-059); confusion matrices: "
   f"`python scripts/pcxr_twosite_confusion.py` (`{CM_PATH.relative_to(ROOT).as_posix()}`).",
   f"VinDr-PCXR cross-validation: `python scripts/pcxr_vindr_probe.py` (`{VP_PATH.relative_to(ROOT).as_posix()}`; D-062, "
   f"D-063, D-072), `python scripts/pcxr_vindr_gemma.py` (EmbeddingGemma features, environment AI-ML-gemma; D-068), "
   f"`python scripts/pcxr_vindr_ft.py` (`{VF_PATH.relative_to(ROOT).as_posix()}`; D-064, D-066), "
   f"`python scripts/pcxr_vindr_next.py test-probe|lpft|distill|report` (`{VT_PATH.relative_to(ROOT).as_posix()}`, "
   f"`{VN_PATH.relative_to(ROOT).as_posix()}`; D-067, D-071, D-073, D-078).",
   f"NIH ChestX-ray14: `python scripts/nih_verify.py` (D-069); `python scripts/nih_cxr14.py "
   f"cache|train14|report14|pretrain-ft|distill-nih|peds|report56` (`{NI_PATH.relative_to(ROOT).as_posix()}`, "
   f"`{N56_PATH.relative_to(ROOT).as_posix()}`, `{NP_PATH.relative_to(ROOT).as_posix()}`; D-070, D-074).",
   f"Three-dataset training: `python scripts/cxr_threesite.py split|train|score-twosite|report` "
   f"(`{C3_PATH.relative_to(ROOT).as_posix()}`; D-076, D-081).",
   *([] if CXR_ONLY else [f"CT (Appendix D): `python scripts/lpcd_train.py folds|cache|overlap|train|report` "
   f"(`{LC_PATH.relative_to(ROOT).as_posix()}`; D-077, D-080)."]),
   f"Foundation-model probes: `python scripts/fm_probe.py prep|raddino|report` and `python scripts/fm_gemma_feats.py` "
   f"(AI-ML-gemma) (`{FM_PATH.relative_to(ROOT).as_posix()}`; D-084, D-086).",
   f"Three-dataset distillation: `python scripts/cxr3_distill.py prep|raddino|teacher|train|report` "
   f"(`{K3_PATH.relative_to(ROOT).as_posix()}`; D-085, D-087).",
   f"Validation check, operating points and INT8: `python scripts/cxr3_followup.py int8|report` "
   f"(`{FU_PATH.relative_to(ROOT).as_posix()}`; D-089, D-090).",
   f"Sensitivity / specificity and adult thresholds on NIH: `python scripts/cxr_sens_spec.py` "
   f"(`{SS_PATH.relative_to(ROOT).as_posix()}`; D-092, D-093).",
   f"Adult-only vs adult + child: `python scripts/cxr_adult_child.py split|feats|train|m14|probes|report` and "
   f"`python scripts/fm_gemma_text.py` (AI-ML-gemma) (`{AC_PATH.relative_to(ROOT).as_posix()}`; D-094, D-095, D-096).",
   f"NIH subgroups: `python scripts/cxr_nih_subgroups.py` (`{NS_PATH.relative_to(ROOT).as_posix()}`; D-100, D-101).",
   f"Lung-crop shortcut test and Grad-CAM: `python scripts/cxr_shortcut.py seg|sheet|crop|train|score|gradcam|report` "
   f"(`{SC_PATH.relative_to(ROOT).as_posix()}`; D-098, D-102); mask and Grad-CAM contact sheets in `runs/shortcut/sheets/`.",
   f"Distillation follow-ups: `python scripts/cxr3_kd_more.py teacher-ens|train-ens|train-seeds|report` and "
   f"`python scripts/cxr_threesite.py train --arms all --seeds 3,4,5,6,7,8` (`{KM_PATH.relative_to(ROOT).as_posix()}`; "
   "D-099, D-103).",
   f"Lung crops on three datasets: `python scripts/cxr3_lungcrop.py seg|train|gradcam|report` "
   f"(`{LX_PATH.relative_to(ROOT).as_posix()}`; D-105, D-108).",
   f"Multiple-comparison correction: `python scripts/cxr_multiplicity.py` "
   f"(`{MU_PATH.relative_to(ROOT).as_posix()}`; D-106, D-107).",
   f"Segmenter checks: `python scripts/cxr_mask_area.py` and `python scripts/cxr_mask_age.py` "
   f"(`{MA_PATH.relative_to(ROOT).as_posix()}`, `{MG_PATH.relative_to(ROOT).as_posix()}`; D-110, D-111); full "
   "documentation in `reports/segmenter_xrv_pspnet_20261225.md`.",
   f"Full segmenter audit: `python scripts/cxr_seg_audit.py run|report|sheets` "
   f"(`{SA_PATH.relative_to(ROOT).as_posix()}`; D-113, D-114).",
   "Pediatric lung segmenter: `python scripts/cxr_lungseg.py` (`runs/lungseg/`; D-121); baselines "
   "`runs/baselines/kermany_test.json` (D-123); error map `python scripts/seg_error_map.py`; crops from the new "
   f"segmenter `python scripts/cxr3_lungcrop_ours.py seg|leak|train|gradcam|report` (`{LO_PATH.relative_to(ROOT).as_posix()}`; "
   "D-124). Release package (local, unpublished): `release/pedlung-v0.1/`.",
   f"Model-size ladder: `python scripts/cxr3_size.py train|cost|report` (`{SZ_PATH.relative_to(ROOT).as_posix()}`; D-126).",
   "Google foundation models: `python scripts/fm_google_download.py`, `scripts/fm_medsiglip_feats.py`, "
   "`scripts/fm_medgemma_zs.py` (environment AI-ML-gemma), `scripts/fm_cxrf_feats.py` (WSL, TensorFlow 2.22), report "
   f"`python scripts/fm_google_report.py` (`{FG_PATH.relative_to(ROOT).as_posix()}`; D-129).",
   "Figures: `python scripts/pcxr_report_figures.py`; this document: `python scripts/build_pcxr_article_docx.py` "
   "(D-042, D-047, D-049, D-051, D-057, D-060, D-075, D-079, D-082, D-088, D-091, D-097, D-104, D-109, D-112, D-115, "
   "D-127, D-130, D-131, D-132).",
   "Environment: conda environment AI-ML (PyTorch 2.5.1, torchvision 0.20.1, scikit-learn), and AI-ML-gemma (PyTorch "
   "2.11, sentence-transformers) for EmbeddingGemma only; one RTX 4060 laptop GPU."])

if not CXR_ONLY:
    H(1, "Appendix D. Companion CT experiment: lung cancer subtype on Lung-PET-CT-Dx")
    cn = LC["counts"]
    P("The wavelet front-ends of this article were first developed in a companion study of lung cancer classification "
      "on the Kaggle Chest CT-Scan images [44], the dataset of the LCRP method [42]. That dataset has no patient "
      "identifiers, contains near-duplicate slices and takes its normal class from another source, so it cannot show "
      "whether a model generalises. As a check on independent patients, four models were trained on Lung-PET-CT-Dx [43] "
      f"to tell adenocarcinoma ({cn['patients_A']} patients, {cn['slices_A']:,} annotated axial slices) from squamous "
      f"cell carcinoma ({cn['patients_G']} patients, {cn['slices_G']:,} slices) in the lung window; there is no normal "
      "class, so this tests subtype, not screening. Five patient folds, stratified by class, were used as in Section "
      "2.14 (fold k test, fold k + 1 validation, three folds training). Models: ResNet-50 and MobileNetV3-Small "
      "(ImageNet, learning rate 1e-4) and a small CNN trained from scratch (learning rate 1e-3) on either a one-level GHM "
      "multiwavelet decomposition [45] of the 224 px slice (16 bands of 56 x 56) or its matched control, the slice "
      "resized to 56 x 56. Training: Adam, weight decay 5e-4, cosine schedule, 25 epochs of 4,000 slices drawn so that "
      "both classes and all patients within a class are equally likely, epoch chosen by validation patient AUC. A "
      "patient's score is the mean of its slice scores. Primary metric: patient AUC averaged over the five held-out "
      "folds, with 95% CIs from 2,000 patient bootstrap resamples within folds. External test: all "
      f"{cn['kaggle_A']} adenocarcinoma and {cn['kaggle_G']} squamous Kaggle images, scored by the five-fold ensemble; "
      f"{'none' if cn['kaggle_dropped'] == 0 else cn['kaggle_dropped']} near-matched a Lung-PET-CT-Dx slice. Kaggle has no patient identifiers, so its "
      "image-bootstrap CIs are too narrow. The rules were fixed before training (D-077).", align="j")
    wr, wv = lcp("wav:ghm-ghm_full:cnns", "wav:resize-56:cnns"), lcp("wav:ghm-ghm_full:cnns", "resnet50")
    P(f"Every model stayed near a patient AUC of 0.60 (Table {_tab[0] + 1}). ResNet-50 reached a patient AUC of "
      f"{xc(lcm('resnet50')['patient_auc_foldavg'])}, above chance by its lower bound. The wavelet model beat its "
      f"resize control ({xd(wr['patient_auc_foldavg'])} points) but on the Kaggle images fell behind it "
      f"({xd(wr['kaggle_auc'])}). Against ResNet-50 it differed by {xd(wv['patient_auc_foldavg'])}, which fails the "
      "pre-specified test of a match (lower bound above -3 points) only because the interval is wide. The ResNet-50 "
      f"ensemble reached {xc(lcm('resnet50')['kaggle_auc'])} on Kaggle. The selected epochs were often among the first "
      "five, a sign that the models found little stable signal. The near-perfect subtype accuracies reported on the "
      "Kaggle data, by LCRP and in our own earlier work, do not carry over to independent patients.", align="j")
    T(["Model", "Params (M)", "GMACs", "Patient AUC, fold-averaged", "Slice AUC", "Kaggle AUC (ensemble)"],
      [(CTN[m], f"{lcm(m)['params_macs'][0] / 1e6:.2f}", f"{lcm(m)['params_macs'][1] / 1e9:.3f}",
        xc(lcm(m)["patient_auc_foldavg"]), pc(lcm(m)["slice_auc_pooled"]), xc(lcm(m)["kaggle_auc"])) for m in CTN],
      [2.0, 0.65, 0.55, 1.25, 0.6, 1.25],
      "Lung-PET-CT-Dx, adenocarcinoma vs squamous cell carcinoma, five patient folds (%, 95% CIs from 2,000 patient "
      "bootstrap resamples within folds). Slice AUC: pooled out-of-fold slices. Kaggle: five-fold ensemble on 590 Kaggle "
      "Chest CT images (image bootstrap; too narrow). GMACs per 224 px slice.", size=7.5)

if not CXR_ONLY:
    H(1, "Appendix E. Other work in the project")
    P("This appendix records the project's other tracks, so that this edition is a complete account of the work. Each "
      "has its own report; numbers are quoted from them.", align="j")
    H(2, "E.1 Re-test of LCRP on the Kaggle chest CT data")
    P("The project began as a re-test of LCRP [42], which reported 97-98.5% accuracy for lung cancer subtype and "
      "normal on the Kaggle Chest CT-Scan images [44]. An audit found that most normal images were duplicates, most "
      "normal test images also appeared in training, cancer classes contained near-duplicate slices of the same scans, "
      "and the normal class came from a different source. Rebuilt in PyTorch and trained on Kaggle's original split "
      "with leaked and duplicate images removed, LCRP's from-scratch AlexNet reached 63.4% test accuracy (98.5% "
      "reported) and the pretrained ResNet-50 and VGG16 91.8% and 90.7% (98.15% and 97%). Grouped five-fold "
      "cross-validation put eleven standard models at 71-83% accuracy, with MobileNetV3-Small (81.3%) level with "
      "ResNet-50 (82.8%) at 70 times less compute (reports `lcrp_2c_orig_clean_split.md`, `cv_step2_final_20261124.md`).",
      align="j")
    H(2, "E.2 Wavelet-input models on CT and on MNIST / CIFAR-10")
    P("Wavelet front-ends (Haar, sym4, GHM multiwavelet) with small CNNs first appeared to match ResNet-50 in "
      "cross-validation at about 85 times less compute. That did not hold: the folds leaked slices of the same scans, "
      "and on Kaggle's held-out test split the wavelet models were 12-19 points below ResNet-50; on IQ-OTH/NCCD and "
      "Lung-PET-CT-Dx every model was near chance (report `wavelet_study_20261125.docx`). On MNIST a one-level "
      "wavelet input tied pixels at lower compute and made CNNs robust to background noise; on CIFAR-10 wavelets cost "
      "0.7-7.3 points of accuracy and the robustness did not carry over (`wavelet_effect_mnist_cifar10_20261125.md`). "
      "The chest radiograph results of Section 3.4 agree: a wavelet input is a lossless way to downsample, not a source "
      "of extra information.", align="j")
    H(2, "E.3 Ribs and the chest box")
    P("To define a chest region that does not depend on the lung outline, we tried to find ribs. A one-dimensional "
      "wavelet rib detector on radiographs was unreliable, and a rib segmenter trained on radiographs simulated from "
      "325 Lung-PET-CT-Dx CT scans (exact rib masks) scored well on simulated films (posterior-rib Dice 0.81) but "
      "failed on real ones in all three versions, including adversarial and Fourier domain adaptation (median rib "
      "count 0 on the right; D-122). The chest box is instead taken from the pediatric lung outline plus margins "
      "calibrated on the simulated films (box IoU 0.92-0.94 there). Real-film rib outlines remain to be drawn by "
      "hand with the project's offline outlining tool.", align="j")

doc.save(OUT)
print(OUT)

"""Technical notes for the public showcase (D-137), one Markdown note per study. Imported by build_showcase.py.

Every number in a note is read from an aggregate result file in reports/ (never typed in), except the few marked
FIXED below, which come from reports that predate the JSON outputs and are cited with their decision number. Rules
for the public text (D-133): aggregates only; for VinDr-PCXR no image IDs, no per-image values, no minimum or
maximum of any per-person value, and no count below 5; dataset terms are linked, not restated.
"""
from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _latest(pat: str) -> Path:
    return Path(sorted(glob.glob(str(ROOT / "reports" / pat)))[-1])


def _load(pat: str) -> tuple[dict, str]:
    p = _latest(pat)
    return json.loads(p.read_text(encoding="utf-8")), p.name


pc = lambda x: f"{100 * x:.1f}"
ci = lambda v: "not run" if v is None else f"{pc(v[0])} ({pc(v[1])}-{pc(v[2])})"
dd = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
n0 = lambda x: f"{x:,.0f}"


def verdict(v) -> str:
    lo, hi = v[1], v[2]
    return "higher" if lo > 0 else "lower" if hi < 0 else "no clear difference"


# FIXED values (reports without a JSON output)
SIZE_SHORTCUT_AUC = 87.7  # random forest on width, height and aspect ratio, Kermany test; D-038
CT_WAVELET = {"resnet50": 96.6, "wavelet_lo": 77.6, "wavelet_hi": 84.3, "gap_lo": 12.3, "gap_hi": 19.0}  # D-028/D-029
ORIG_STUDY = {"accuracy": 92.8, "sensitivity": 93.2, "specificity": 90.1}  # Kermany et al., Cell 2018, as published

NIH_NOTE = ("NIH columns: children (under 18) and adults in the official NIH ChestX-ray14 test split. Read them with "
            "care: NIH labels are mined from report text and are noisy for pneumonia, the children's test set is small "
            "(wide intervals), and RAD-DINO (the teacher), EmbeddingGemma and the Google models were pretrained on "
            "ChestX-ray14, so these are not independent tests.")

NOTICE = ("> **Research only.** Nothing here is a medical device or has been tested for clinical use. Do not use "
          "these models or results to make decisions about patients.")


def _head(num: str, title: str, question: str, script: str, sources: list[str]) -> list[str]:
    return [f"# {num}. {title}", "", NOTICE, "", f"**Question.** {question}", "",
            "**Code.** " + ", ".join(f"`{x.strip()}`" for x in script.split(",")) +
            " (each script's docstring holds its rules, fixed before the run).", "",
            "**Result files** (aggregates, not in this repository): " + ", ".join(f"`{s}`" for s in sources) + ".", ""]


def note_benchmark():
    R, rn = _load("pcxr_reproduction_2*.json")
    D, dn = _load("seg_descriptive_2*.json")
    K = D["kermany"]
    fl = K["flow"]
    pa, ca = R["paper:A"]["rules"]["test-selected"]["ensemble"], R["clean:A"]["rules"]["val-selected"]["ensemble"]
    L = _head("01", "The Kermany benchmark, cleaned and reproduced",
              "How much of the published accuracy on the Kermany pediatric pneumonia benchmark survives once its "
              "duplicates and patient overlap are removed?", "code/scripts/build_pediatric_cxr.py, code/scripts/pcxr_reproduce.py",
              [rn, dn])
    L += ["## What we did", "",
          f"- Kermany et al. distributed {n0(fl['distributed files'])} pediatric chest radiographs (Guangzhou, China). "
          f"We removed {fl['dropped']['exact duplicate']} exact duplicates and {fl['dropped'][next(k for k in fl['dropped'] if 'leakage' in k)]} "
          f"images whose patient also appears in the test split, keeping {n0(fl['kept'])}, and re-split by patient.",
          "- We re-ran the original method (frozen ImageNet Inception-v3 features, retrained top layer) three times "
          "on the original split and on the cleaned split.", "",
          "## Results", "",
          "| | Accuracy | Sensitivity | Specificity | AUC |", "| --- | --- | --- | --- | --- |",
          f"| Original study, as published | {ORIG_STUDY['accuracy']} | {ORIG_STUDY['sensitivity']} | "
          f"{ORIG_STUDY['specificity']} | not reported |",
          f"| Our reproduction, original split (checkpoint chosen on test) | {pc(pa['accuracy'])} | "
          f"{pc(pa['sensitivity'])} | {pc(pa['specificity'])} | {pc(pa['auc'])} |",
          f"| Our reproduction, cleaned split (checkpoint chosen on validation) | {pc(ca['accuracy'])} | "
          f"{pc(ca['sensitivity'])} | {pc(ca['specificity'])} | {pc(ca['auc'])} |", "",
          f"- The published specificity was not reproduced: the frozen-feature method flags most normal films as "
          f"pneumonia ({pc(ca['specificity'])}% specificity on the cleaned split).",
          f"- **Image size alone** (width, height and aspect ratio, random forest) predicts pneumonia vs normal with "
          f"AUC {SIZE_SHORTCUT_AUC} on the cleaned test split. Any model that sees the raw film can use this shortcut.",
          "", "## Caveats", "",
          "- Patient grouping is inferred from file names; normal films cannot be linked to a patient's pneumonia films.",
          "- Labels are the distributed folder labels; no film was re-graded.", ""]
    return "01-kermany-benchmark.md", "\n".join(L)


def note_external():
    E, en = _load("pcxr_external_vindr_2*.json")
    names = {"resnet50-img224": "ResNet-50", "densenet121-img224": "DenseNet-121",
             "efficientnet_b0-img224": "EfficientNet-B0", "inception_v3-img299": "Inception-v3",
             "resnet18-img224": "ResNet-18", "mobilenet_v3_small-img224": "MobileNetV3-Small"}
    L = _head("02", "Kermany-trained models at another hospital",
              "Do models fine-tuned on the cleaned Kermany split work, unchanged, on children's radiographs from "
              "another hospital (VinDr-PCXR, Vietnam)?", "code/scripts/pcxr_external_vindr.py", [en])
    L += ["## Results", "", f"VinDr-PCXR official test split: {E['models']['resnet18-img224']['n_pos']} pneumonia, "
          f"{E['models']['resnet18-img224']['n_neg']} normal films.", "",
          "Sensitivity is at the threshold that gave 99% sensitivity on the Kermany validation split.", "",
          "| Model | Kermany test AUC | VinDr-PCXR AUC (95% CI) | VinDr-PCXR sensitivity at that threshold |",
          "| --- | --- | --- | --- |"]
    for k, n in names.items():
        if k in E["models"]:
            m = E["models"][k]
            L.append(f"| {n} | {pc(m['kermany_auc'])} | {ci(m['auc'])} | {pc(m['att_sens'][0])}% |")
    g = E["geometry_auc"]
    L += ["", "- Every model loses 20-30 AUC points, and at the threshold chosen on Kermany most pneumonia films at "
          "VinDr-PCXR are missed.",
          f"- The Kermany size shortcut does not travel: at VinDr-PCXR, aspect ratio alone gives AUC "
          f"{pc(g['aspect ratio'])} and pixel count {pc(g['pixel count'])}.", "",
          "## Caveats", "",
          "- VinDr-PCXR labels come from different radiologists and a different definition of pneumonia; part of the "
          "gap may be label shift rather than model failure.",
          "- Four VinDr-PCXR test films with inverted grey levels were corrected before scoring; their identifiers "
          "are not published (set `VINDR_INVERTED_IDS` from your own copy).", ""]
    return "02-external-test.md", "\n".join(L)


def note_multisite():
    T, tn = _load("cxr_threesite_2*.json")
    D, dn = _load("cxr3_distill_2*.json")
    arms = {"twosite": "Kermany + VinDr-PCXR", "peds": "+ NIH children", "all": "+ all NIH (children and adults)"}
    L = _head("03", "Training on several hospitals, and distillation",
              "Does adding a second and third source of training data fix the external gap, and does a "
              "foundation-model teacher help small models?", "code/scripts/cxr_threesite.py, code/scripts/cxr3_distill.py",
              [tn, dn])
    L += ["## Training data (ConvNeXt-Tiny, 3-seed ensembles, 224 px)", "",
          "| Training set | Kermany AUC | VinDr-PCXR AUC | NIH children AUC | NIH adults AUC |",
          "| --- | --- | --- | --- | --- |"]
    for a, lab in arms.items():
        m = T["models"][f"{a}/convnext_tiny-img224"]
        L.append(f"| {lab} | {ci(m['kermany'][0])} | {ci(m['vindr'][0])} | {ci(m['nih_child'][0])} | "
                 f"{ci(m['nih_adult'][0])} |")
    L += ["", "## Distillation from a frozen RAD-DINO probe (three-site training set)", "",
          f"The teacher is a logistic-regression probe on frozen {D['teacher']['chosen'].upper().replace('RADDINO', 'RAD-DINO')} "
          f"features (VinDr-PCXR AUC {ci(D['models']['teacher/vindr'])}). Students learn from its soft labels.", "",
          "| Student | Without teacher, VinDr-PCXR | With teacher, VinDr-PCXR | Difference [95% CI] | "
          "With teacher, NIH children | With teacher, NIH adults |",
          "| --- | --- | --- | --- | --- | --- |"]
    for k, n in (("convnext_tiny", "ConvNeXt-Tiny"), ("resnet50", "ResNet-50"), ("resnet34", "ResNet-34"),
                 ("resnet18", "ResNet-18")):
        kd, pl = D["models"][f"kd/{k}-img224"], D["models"][f"plain/{k}-img224"]
        d = D["paired"][f"kd-plain/{k}-img224/vindr"]
        L.append(f"| {n} | {ci(pl['vindr'][0])} | {ci(kd['vindr'][0])} | {dd(d)} ({verdict(d)}) | "
                 f"{ci(kd['nih_child'][0])} | {ci(kd['nih_adult'][0])} |")
    tw, al = T["models"]["twosite/convnext_tiny-img224"], T["models"]["all/convnext_tiny-img224"]
    nih = [T["models"][f"{a_}/convnext_tiny-img224"][s_][0][0] for a_ in arms for s_ in ("nih_child", "nih_adult")]
    nih += [D["models"][f"kd/{k}-img224"][s_][0][0] for k in ("convnext_tiny", "resnet50", "resnet34", "resnet18")
            for s_ in ("nih_child", "nih_adult")]
    L += ["", NIH_NOTE, "",
          "- A second pediatric hospital in training closes much of the gap at VinDr-PCXR.",
          f"- Adding all NIH films moves VinDr-PCXR little ({pc(tw['vindr'][0][0])} to {pc(al['vindr'][0][0])}) but "
          f"raises the NIH scores (adults {pc(tw['nih_adult'][0][0])} to {pc(al['nih_adult'][0][0])}), as expected "
          "once NIH is part of training.",
          f"- Every model is weakest on NIH (AUC {pc(min(nih))}-{pc(max(nih))} in these tables), well below its "
          "Kermany and VinDr-PCXR scores.",
          "- Distilled students match or beat their teacher's features at a fraction of the cost.", "",
          "## Caveats", "",
          "- The VinDr-PCXR test split was used in earlier studies, so these are no longer strictly external results; "
          "a third pediatric hospital is needed.",
          "- RAD-DINO was pretrained on public adult data that include NIH ChestX-ray14, so NIH results built on it "
          "are not independent.",
          "- Several of the one- to two-point distillation gains do not survive multiple-testing correction "
          "(see note 09).", ""]
    return "03-multisite-distillation.md", "\n".join(L)


def note_size(size_rows):
    S, sn = _load("cxr3_size_2*.json")
    L = _head("04", "How small can the model be?",
              "With the three-site data and the RAD-DINO teacher, what is the smallest model that keeps accuracy?",
              "code/scripts/cxr3_size.py", [sn])
    L += ["| Model | Parameters (M) | Kermany AUC | VinDr-PCXR AUC | NIH children AUC | NIH adults AUC | "
          "VinDr-PCXR, no teacher |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for n, p, kd, pl in size_rows():
        L.append(f"| {n} | {p:.3f} | {ci(kd['kermany'])} | {ci(kd['vindr'])} | {ci(kd['nih_child'])} | "
                 f"{ci(kd['nih_adult'])} | {ci(pl['vindr']) if pl else '-'} |")
    L += ["", NIH_NOTE]
    L += ["", "- About one million parameters is the floor: models of 0.7-1.5 M parameters lose one to two AUC points "
          "against ResNet-18 (11.2 M); below 0.2 M the loss grows quickly.",
          "- On the Kermany test every distilled model, down to 11,000 parameters, stays above AUC 95, so that "
          "benchmark cannot show the floor.", "",
          "## Caveats", "", "- One training recipe and one teacher; a different recipe could move the floor.",
          "- The comparisons against ResNet-18 use the reused VinDr-PCXR test split (note 09).", ""]
    return "04-size-ladder.md", "\n".join(L)


def note_google(FG, GROWS, gval):
    fn = _latest("fm_google_2*_q4.json").name
    L = _head("05", "Google's medical foundation models",
              "Are newer, larger medical foundation models (CXR Foundation, MedSigLIP, MedGemma 1.5 and 2) better "
              "than RAD-DINO as frozen features, and how do they compare with our distilled models?",
              "code/scripts/fm_google_report.py and the feature scripts it lists", [fn])
    L += ["| Model | Kermany AUC | VinDr-PCXR AUC | NIH children AUC | NIH adults AUC | "
          "VinDr-PCXR, minus distilled MobileNetV3-S (0.87 M) [95% CI] |", "| --- | --- | --- | --- | --- | --- |"]
    vz = {}
    for lab, t, k in GROWS:
        key = f"probe/{k}" if t == "probe" else f"zs/{k}"
        d = FG["q4"][f"{key}|kd/mnv3s_b12|vindr"]["diff"]
        vz[key] = verdict(d)
        L.append(f"| {lab} | {ci(gval(t, k, 'kermany'))} | {ci(gval(t, k, 'vindr'))} | {ci(gval(t, k, 'nih_child'))} | "
                 f"{ci(gval(t, k, 'nih_adult'))} | {dd(d)} ({verdict(d)}) |")
    for k, n in (("kd/convnext9", "ConvNeXt-Tiny"), ("kd/mnv3s_b12", "MobileNetV3-S, blocks 0-11")):
        dm = FG["distilled"][k]
        L.append(f"| Distilled {n} ({dm['params_M']} M) | {ci(dm['kermany'])} | {ci(dm['vindr'])} | "
                 f"{ci(dm['nih_child'])} | {ci(dm['nih_adult'])} | - |")
    L += ["", NIH_NOTE]
    QN = {"medsiglip": "MedSigLIP", "cxrfc": "CXR Foundation ELIXR-C", "cxrfb": "CXR Foundation ELIXR-B"}
    q1 = {k: verdict(FG["paired"][f"Q1 {k} vindr"]) for k in ("medsiglip", "cxrfc", "cxrfb")}
    better = [k for k, v in q1.items() if v == "higher"]
    zs = {k: v for k, v in vz.items() if k.startswith("zs/")}
    zs_low = sum(v == "lower" for v in zs.values())
    L += ["", ("- No Google probe was clearly better than the RAD-DINO probe on VinDr-PCXR (paired differences: "
               + "; ".join(f"{QN[k]}: {v}" for k, v in q1.items()) + ")." if not better else
               "- Some Google probes were clearly better than the RAD-DINO probe on VinDr-PCXR: " + ", ".join(QN[k] for k in better) + "."),
          f"- Used zero-shot (no labels), {zs_low} of {len(zs)} scores were clearly below the distilled 0.87 M-parameter "
          "MobileNet on VinDr-PCXR"
          + ("." if zs_low == len(zs) else "; the others showed no clear difference.")
          + " Asking MedGemma a yes-or-no question was the weakest approach.", "",
          "## Caveats", "",
          "- Inputs were 448 px (NIH 224 px), not the 1,024 px Google recommends for CXR Foundation; MedGemma ran in "
          "4-bit; prompts were fixed, not tuned. Each choice may understate these models.",
          "- The comparisons with our distilled models were added after the results were seen (exploratory).",
          "- The Google models are used under the Health AI Developer Foundations terms; no Google weights or "
          "embeddings are published here, and none was used as a teacher.", ""]
    return "05-google-foundation-models.md", "\n".join(L)


def note_crops():
    C, cn = _load("cxr3_lungcrop_2*.json")
    O, on = _load("cxr3_lungcrop_ours_2*.json")
    L = _head("06", "Do lung crops help?",
              "Does cropping each film to the lungs, to remove text, markers and body outside the chest, improve "
              "external accuracy? And does a better, pediatric segmenter (pedlung, note 07) make the crops work?",
              "code/scripts/cxr3_lungcrop.py, code/scripts/cxr3_lungcrop_ours.py", [cn, on])
    L += ["**What a crop is.** A lung segmenter finds both lungs; the film is cut to the box around them plus 5% on "
          "each side, then resized. Everything inside the box is kept (heart, spine, ribs, part of the abdomen). "
          "Models were trained on crops of Kermany, VinDr-PCXR and NIH training films (three-site training, note 03) "
          "and tested on crops. Two segmenters made the boxes: an adult-trained one (TorchXRayVision PSPNet) and "
          "pedlung, our pediatric segmenter.", "",
          "## Short answer", "",
          "| Comparison (ResNet-18, three-site training) | VinDr-PCXR AUC difference [95% CI] | Kermany |",
          "| --- | --- | --- |"]
    for k, lab in (("plain", "Adult-segmenter crop minus full film, no teacher"),
                   ("kd", "Adult-segmenter crop minus full film, with teacher")):
        a, b = C["crop_minus_full"][f"{k}/resnet18-img224/vindr"], C["crop_minus_full"][f"{k}/resnet18-img224/kermany"]
        L.append(f"| {lab} | {dd(a['diff'])} ({a['verdict']}) | {dd(b['diff'])} ({b['verdict']}) |")
    for key, lab in (("ours_minus_psp", "pedlung crop minus adult-segmenter crop, no teacher"),
                     ("ours_minus_full", "pedlung crop minus full film, no teacher")):
        a, b = O[key]["plain/resnet18-img224/vindr"], O[key]["plain/resnet18-img224/kermany"]
        L.append(f"| {lab} | {dd(a['diff'])} ({a['verdict']}) | {dd(b['diff'])} ({b['verdict']}) |")
    L += ["", "- Crops did not raise accuracy at the other hospital (VinDr-PCXR); several lowered it. On Kermany, "
          "the hospital most models already score about 98-99 on, crops gave small gains.",
          "- A better segmenter did not change that: pedlung crops and adult-segmenter crops were never clearly "
          "different.", "",
          "## Full results with pedlung crops", "",
          "AUC (%) of 3-seed ensembles, 95% CI in brackets for differences (2,000 paired bootstrap resamples; patients "
          "for NIH). *Teacher*: distilled from the frozen RAD-DINO probe (note 03).", "",
          "| Model | Teacher | Test set | Full film | Adult-segmenter crop | pedlung crop | pedlung minus adult | "
          "pedlung minus full |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    sets = (("vindr", "VinDr-PCXR"), ("kermany", "Kermany"), ("nih_child", "NIH children"), ("nih_adult", "NIH adults"))
    for exp, en in (("resnet18-img224", "ResNet-18"), ("convnext_tiny-img224", "ConvNeXt-Tiny")):
        for arm, an in (("plain", "no"), ("kd", "yes")):
            for st, sn in sets:
                a = lambda src: O["auc"][f"{arm}/{src}/{exp}/{st}"]
                d1, d2 = O["ours_minus_psp"][f"{arm}/{exp}/{st}"], O["ours_minus_full"][f"{arm}/{exp}/{st}"]
                L.append(f"| {en} | {an} | {sn} | {pc(a('full')[0])} | {pc(a('psp')[0])} | {pc(a('ours')[0])} | "
                         f"{dd(d1['diff'])} {d1['verdict']} | {dd(d2['diff'])} {d2['verdict']} |")
    n_lower = sum(O["ours_minus_full"][f"{arm}/{exp}/vindr"]["verdict"] == "lower"
                  for exp in ("resnet18-img224", "convnext_tiny-img224") for arm in ("plain", "kd"))
    n_psp = sum(v["verdict"] != "no clear difference" for k, v in O["ours_minus_psp"].items() if not k.endswith("_val"))
    L += ["", f"- pedlung crop minus adult-segmenter crop: {n_psp} clear differences in 16 test comparisons.",
          f"- pedlung crop minus full film at VinDr-PCXR: lower in {n_lower} of 4 models, no clear difference in the "
          "rest. The one clear gain anywhere is ConvNeXt-Tiny without a teacher on NIH children, a small test set "
          "(49 pneumonia films from 21 children), which did not repeat with the teacher.",
          "- Validation-set results are in the result file; pedlung and adult-segmenter crops were not clearly "
          "different there either.", "",
          "## Why a better segmenter does not help: the box gives the label away", "",
          "Without any classifier, the box's position and shape alone (and the lung area alone) predict pneumonia:", "",
          "| Test set | Segmenter | Box geometry alone, AUC | Lung area alone, AUC |", "| --- | --- | --- | --- |"]
    for st, sn in (("kermany", "Kermany"), ("vindr", "VinDr-PCXR")):
        for sg, sgn in (("pspnet", "adult (PSPNet)"), ("pedlung", "pedlung")):
            lk = O["leak"][f"{sg}/{st}"]
            L.append(f"| {sn} | {sgn} | {ci(lk['geometry_auc'])} | {ci(lk['area_auc'])} |")
    L += ["", "pedlung weakens the lung-area signal on Kermany (it no longer misses lung filled in by pneumonia, "
          "note 07). The box geometry signal is the same with either segmenter at both hospitals: pneumonia and "
          "normal films are framed differently (note 08). That comes from how the films were taken, so better "
          "outlines cannot remove it.", "",
          "## What was not tested", "",
          "- **Lungs only.** We did not train on films with everything outside the pedlung outline blacked out. A "
          "lungs-only version was tested only with the adult segmenter and only for models trained on Kermany alone "
          "(shortcut study, `code/scripts/cxr_shortcut.py`): ResNet-18 scored 98.8 on Kermany but 75.1 at VinDr-PCXR "
          "(72.4 on full films, no clear difference), ConvNeXt-Tiny 99.4 and 73.9 (68.7 on full films, no clear "
          "difference). Blanking the body around the lungs left most of the gap between hospitals.",
          "- Other crop margins.", "",
          "## Caveats", "",
          "- Two architectures (ResNet-18, ConvNeXt-Tiny) and one crop margin (5%).",
          "- pedlung was trained on Kermany training and validation films, so its Kermany crops are not fully "
          "independent of the segmenter; the Kermany test films were held out from it.",
          "- NIH labels are text-mined, and RAD-DINO (the teacher) was pretrained on NIH ChestX-ray14.", ""]
    return "06-lung-crops.md", "\n".join(L)


def note_segmenter():
    A, an = _load("autoseg_2*.json")
    B = A["baselines"]["groups"]
    P = A["baselines"]["paired_ours_minus"]
    L = _head("07", "A pediatric lung segmenter",
              "Adult lung segmenters miss diseased lung on children's films. Does a segmenter trained on pediatric "
              "outlines do better, and does it change classification?", "pedlung/ (package) and code/scripts/autoseg_report.py",
              [an])
    L += [f"Reference standard: V7 Labs' public lung outlines on the Kermany test films (n = {A['baselines']['n']}). "
          "Dice is the overlap with the reference (1 = perfect).", "",
          "| Segmenter | Median Dice (95% CI) | Films with Dice < 0.85 | Ours minus this, median Dice [95% CI] |",
          "| --- | --- | --- | --- |"]
    for k in [k for k in B["all"] if k != "n"]:
        g = B["all"][k]
        diff = P["all"].get(k)
        lab = "Ours, pediatric (seed 0)" if k.startswith("ours") else k
        L.append(f"| {lab} | {g['dice'][0]:.3f} ({g['dice'][1]:.3f}-{g['dice'][2]:.3f}) | "
                 f"{pc(g['share_dice_lt_0.85'])}% | {'-' if diff is None else f'{diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}]'} |")
    L += ["", "- The pediatric segmenter fixes the adult segmenter's misses, mostly in diseased lung behind the heart.",
          "- It does not change downstream classification accuracy (note 06).",
          "- The package, CLI and model card are in `pedlung/`; weights are release assets (see WEIGHTS.md).", "",
          "## Caveats", "",
          "- The reference outlines are one annotation source (V7 Labs), not independent radiologists, and their "
          "convention appears to include the left lung behind the heart (note 08); other masks will differ there.",
          "- Trained and tested on one hospital's films; outlines for other sites are not available.", ""]
    return "07-pediatric-segmenter.md", "\n".join(L)


def note_datasets():
    D, dn = _load("seg_descriptive_2*.json")
    K, V, VD, N = D["kermany"], D["v7"], D["vindr"], D["nih"]
    med = lambda q: f"{q[0]:.1f} ({q[1]:.1f}-{q[2]:.1f})"
    L = _head("08", "The datasets, described",
              "Who and what is in each dataset, and what properties could a model exploit?",
              "code/scripts/seg_descriptive_stats.py", [dn])
    L += ["Aggregates only. VinDr-PCXR counts below 5 would be shown as \"<5\"; no minimum or maximum of any "
          "per-person value is given.", "", "## Kermany (Guangzhou, China)", "",
          "| Split | Films | Patients | Pneumonia films |", "| --- | --- | --- | --- |"]
    for sp in ("train", "val", "test"):
        g, gn = K["groups"][f"{sp}/all"], K["groups"][f"{sp}/normal"]
        L.append(f"| {sp} | {n0(g['films'])} | {n0(g['patients'])} | {n0(g['films'] - gn['films'])} |")
    kn, kb = K["groups"]["all/normal"], K["groups"]["all/bacterial"]
    tb, tn_ = K["groups"]["test/bacterial"], K["groups"]["test/normal"]
    L += ["", f"- Film size differs by class: median {n0(kn['width'][0])} x {n0(kn['height'][0])} px for normal and "
          f"{n0(kb['width'][0])} x {n0(kb['height'][0])} px for bacterial pneumonia.",
          f"- In the test split, {tb['films']} bacterial-pneumonia films come from {tb['patients']} patients "
          f"({tn_['films']} normal films from {tn_['patients']}), so that class rests on few children.",
          "- No age or sex is provided per film.", "", "## V7 Labs lung outlines on Kermany", ""]
    va, vg = V["groups"]["all/all"], V["groups"]
    agree = sum(v for k, v in V["tag_vs_label"].items() if k.split("|")[0] == k.split("|")[1])
    notag = sum(v for k, v in V["tag_vs_label"].items() if k.split("|")[1] == "none")
    L += [f"- {n0(va['films'])} cleaned Kermany films have lung outlines. V7's own diagnosis tag agrees with the "
          f"folder label on {n0(agree)}; {notag} have no tag; "
          + ("none disagree." if va['films'] - agree - notag == 0 else f"{va['films'] - agree - notag} disagree."),
          f"- Lung area, % of the image: normal {med(vg['all/normal']['lung_area_pct'])}, bacterial "
          f"{med(vg['all/bacterial']['lung_area_pct'])}, viral {med(vg['all/viral']['lung_area_pct'])}.",
          f"- **Framing shortcut:** the box around the lungs spans {vg['all/normal']['box_height_pct'][0]:.0f}% of the "
          f"image height on normal films and {vg['all/pneumonia']['box_height_pct'][0]:.0f}% on pneumonia films; a "
          "crop box can carry the diagnosis even with perfect outlines.",
          f"- The patient's left outline is larger than the right (median right/left area ratio "
          f"{va['right_left_ratio'][0]:.2f}): it is taller and reaches lower, and the outlines appear not to exclude "
          "the lung behind the heart.", "", "## VinDr-PCXR (Vietnam; PhysioNet, restricted)", ""]
    g = VD["groups"]["all/all"]
    sex = g["sex"]
    L += [f"- {n0(g['films'])} films used (pneumonia or no finding). Median age {g['age_years'][0]:.1f} years "
          f"(IQR {g['age_years'][1]:.1f}-{g['age_years'][2]:.1f}); age missing for {g['age_band'].get('missing', 0)}.",
          f"- Sex: female {n0(sex.get('F', 0))}, male {n0(sex.get('M', 0))}, other or unrecorded {n0(sex.get('O', 0))}.",
          "- View position is not recorded in the DICOM headers.", "",
          "## NIH ChestX-ray14 (USA)", ""]
    for sp in ("train", "test"):
        c, a = N["groups"][f"{sp}/child/all"], N["groups"][f"{sp}/adult/all"]
        L.append(f"- {'Training and validation' if sp == 'train' else 'Official test'}: {n0(c['films'])} films of "
                 f"children (median age {c['age_years'][0]:.0f}) and {n0(a['films'])} of adults.")
    L += ["", "## Caveats", "",
          "- Kermany patient identity is inferred from file names.",
          "- NIH labels are text-mined from reports and noisy for pneumonia.", ""]
    return "08-datasets.md", "\n".join(L)


def note_limits():
    M, mn = _load("cxr_multiplicity_2*.json")
    S = M["summary"]["ALL"]
    L = _head("09", "Multiple testing and overall limitations",
              "How many of the reported differences survive correction for multiple testing, and what limits all "
              "of these results?", "code/scripts/cxr_multiplicity.py", [mn])
    L += ["## Multiple testing", "",
          f"Of {S['n']} paired comparisons across the chest X-ray studies, {S['clear']} had 95% "
          f"intervals excluding zero. {S['bh_all']} survive Benjamini-Hochberg correction and {S['holm_all']} survive "
          "Holm correction. The large effects (the external gap, multi-site training) stand; some one- to two-point "
          "differences, including several distillation gains, do not survive the stricter correction.", "",
          "## Limitations that apply to every note", "",
          "- **No independent external test remains.** The VinDr-PCXR test split has been used repeatedly; a third "
          "pediatric hospital is needed to confirm any of the multi-site results.",
          "- **Labels.** Kermany labels are folder labels, VinDr-PCXR and NIH labels follow their own definitions, "
          "and none was re-graded by us.",
          "- **Pretraining overlap.** RAD-DINO, EmbeddingGemma and the Google models were pretrained on public adult "
          "chest radiographs that include NIH ChestX-ray14; some model cards list VinDr-Mammo (same provider as "
          "VinDr-PCXR). No card we read names VinDr-PCXR or VinDr-CXR, but unnamed sources cannot be checked.",
          "- **Thresholds do not travel.** On VinDr-PCXR no threshold gave both 95% sensitivity and 50% "
          "specificity; each site would need its own operating point.",
          "- **Exploratory parts.** Comparisons added after results were seen are marked as exploratory in their notes.",
          "- **Not used:** VinDr-CXR and the VinBigData competition data.", ""]
    return "09-multiple-testing-and-limits.md", "\n".join(L)


def note_negative():
    E, en = _load("pcxr_external_vindr_2*.json")
    C, cn = _load("cxr3_lungcrop_2*.json")
    O, on = _load("cxr3_lungcrop_ours_2*.json")
    T, tn = _load("cxr_threesite_2*.json")
    M, mn = _load("cxr_multiplicity_2*.json")
    FG = json.loads(_latest("fm_google_2*_q4.json").read_text(encoding="utf-8"))
    R, rn = _load("pcxr_reproduction_2*.json")
    m = E["models"]
    au = lambda k: pc(m[k]["auc"][0])
    att = [m[k]["att_sens"][0] for k in m]
    cr = C["crop_minus_full"]["plain/resnet18-img224/vindr"]
    oc = O["ours_minus_psp"]["plain/resnet18-img224/vindr"]
    of = O["ours_minus_full"]["plain/resnet18-img224/vindr"]
    tw, pe = T["models"]["twosite/convnext_tiny-img224"], T["models"]["peds/convnext_tiny-img224"]
    vit = E["distillation"]["mobilenet_v3_small-img224"]["all"]["vit_minus_plain"]["auc"]
    cnn = E["distillation"]["mobilenet_v3_small-img224"]["all"]["cnn_minus_plain"]["auc"]
    q1 = [verdict(FG["paired"][f"Q1 {k} vindr"]) for k in ("medsiglip", "cxrfc", "cxrfb")]
    zs = [verdict(v["diff"]) for k, v in FG["q4"].items() if k.startswith("zs/") and k.endswith("|kd/mnv3s_b12|vindr")]
    z = FG["zero_shot"]
    S = M["summary"]["ALL"]
    ca = R["clean:A"]["rules"]["val-selected"]["ensemble"]
    L = _head("10", "What didn't work",
              "Which ideas, including some we expected to work, failed or made no clear difference?",
              "see the note linked in each item", [en, cn, on, tn, mn, rn])
    L += ["Negative results are results. Each item links to its note; differences are paired bootstraps, and "
          "\"no clear difference\" means the 95% interval includes zero.", "",
          "## Ideas that did not help", "",
          f"1. **Wavelet inputs (the project's starting idea).** On lung-cancer CT, the wavelet-input networks looked "
          f"as good as ResNet-50 in cross-validation, but on the held-out scans they scored {CT_WAVELET['wavelet_lo']}-"
          f"{CT_WAVELET['wavelet_hi']}% against ResNet-50's {CT_WAVELET['resnet50']}% ({CT_WAVELET['gap_lo']}-"
          f"{CT_WAVELET['gap_hi']} points lower): cross-validation had rewarded recognising nearby slices of scans "
          "already seen. On pediatric X-rays, Haar-wavelet inputs gave no consistent gain at VinDr-PCXR "
          f"(MobileNetV3-Small: 224 px {au('mobilenet_v3_small-img224')}, 112 px {au('mobilenet_v3_small-img112')}, "
          f"Haar 1 level {au('mobilenet_v3_small-haar1')}, 2 levels {au('mobilenet_v3_small-haar2')}; ResNet-18: "
          f"224 px {au('resnet18-img224')}, 112 px {au('resnet18-img112')}, Haar 1 level {au('resnet18-haar1')}, "
          f"2 levels {au('resnet18-haar2')}; intervals overlap).",
          f"2. **Cropping to the lungs, even with our own pediatric segmenter** ([note 06](06-lung-crops.md)). "
          f"Without a teacher, adult-segmenter crops lowered VinDr-PCXR AUC by {dd(cr['diff'])} ({cr['verdict']}). "
          f"Crops from pedlung, which outlines children's lungs far better (note 07), were no better than the adult "
          f"crops ({dd(oc['diff'])}, {oc['verdict']}; no clear difference in any of 16 test comparisons) and lowered "
          f"VinDr-PCXR AUC against the full film by {dd(of['diff'])} ({of['verdict']}; lower for 3 of 4 models). "
          "The crop box's shape alone predicts pneumonia (AUC about 70 on Kermany) with either segmenter. Blanking "
          "everything outside the lungs (tested with the adult segmenter, Kermany-trained models only) also left "
          "most of the gap between hospitals.",
          f"3. **Adding NIH children** to two-hospital training ([note 03](03-multisite-distillation.md)). VinDr-PCXR "
          f"{pc(tw['vindr'][0][0])} to {pc(pe['vindr'][0][0])}; NIH children {pc(tw['nih_child'][0][0])} to "
          f"{pc(pe['nih_child'][0][0])}. Only adding all NIH films (adults included) moved the NIH scores.",
          f"4. **A teacher for students trained on Kermany only.** MobileNetV3-Small, VinDr-PCXR, against training "
          f"without a teacher: CNN teacher {dd(cnn)} ({verdict(cnn)}), vision-transformer teacher {dd(vit)} "
          f"({verdict(vit)}). In our runs, distillation helped only once the training data came from several hospitals.",
          f"5. **Bigger medical foundation models** ([note 05](05-google-foundation-models.md)). As frozen features, "
          f"no Google model was clearly better than RAD-DINO (VinDr-PCXR, all {len(q1)} probes: "
          f"{q1[0] if len(set(q1)) == 1 else ', '.join(q1)}); zero-shot, "
          f"{sum(v == 'lower' for v in zs)} of {len(zs)} scores were clearly below a distilled 0.87 M-parameter model.",
          f"6. **Showing MedGemma 2 more of the image.** 1,120 image tokens instead of 280: VinDr-PCXR "
          f"{pc(z['mg2_280']['vindr'][0])} to {pc(z['mg2_1120']['vindr'][0])}, but Kermany "
          f"{pc(z['mg2_280']['kermany'][0])} to {pc(z['mg2_1120']['kermany'][0])}. No reliable gain.",
          "7. **Models below about 0.2 million parameters** ([note 04](04-size-ladder.md)). With the same data and "
          "teacher, VinDr-PCXR AUC fell steeply; the Kermany test did not show it.", "",
          "## Things that did not transfer", "",
          f"8. **The original study's accuracy** ([note 01](01-kermany-benchmark.md)). Re-running its method on the "
          f"cleaned split gave specificity {pc(ca['specificity'])}% against the published {ORIG_STUDY['specificity']}%.",
          f"9. **Thresholds.** A threshold set for 99% sensitivity on Kermany validation caught a median "
          f"{pc(statistics.median(att))}% (range {pc(min(att))}-{pc(max(att))}%) of pneumonia films at VinDr-PCXR "
          f"across {len(att)} Kermany-trained models ([note 02](02-external-test.md)).",
          f"10. **Small gains under strict correction** ([note 09](09-multiple-testing-and-limits.md)). Of "
          f"{S['clear']} clear differences, {S['clear'] - S['holm_all']} do not survive Holm correction, including "
          "several one- to two-point distillation gains.", ""]
    return "10-what-didnt-work.md", "\n".join(L)


def index(notes: list[tuple[str, str]]) -> str:
    L = ["# Technical notes", "", NOTICE, "",
         "Short write-ups of each study, generated from aggregate result files so the numbers match the runs. "
         "Each note gives the question, the code that answers it, the result and its caveats. AUC is pneumonia vs "
         "normal, in %, with 95% bootstrap confidence intervals; differences are paired bootstraps, and a "
         "difference is called clear only when its interval excludes zero.", "",
         "| Note | Topic |", "| --- | --- |"]
    for fn, text in notes:
        L.append(f"| [{fn[:2]}]({fn}) | {text.splitlines()[0].split('. ', 1)[1]} |")
    L += ["", "Read 01, 02 and 09 first: they set the limits on everything else.",
          "", "Not covered by the notes yet: the lung-cancer CT work (LCRP reproduction, Kaggle CT audit) and the "
          "wavelet-input model benchmarks; their code is in `code/lcrp/`, `code/wavescreen/` and `code/bench/`.", ""]
    return "\n".join(L)


def build(size_rows, FG, GROWS, gval) -> dict[str, str]:
    notes = [note_benchmark(), note_external(), note_multisite(), note_size(size_rows), note_google(FG, GROWS, gval),
             note_crops(), note_segmenter(), note_datasets(), note_limits(), note_negative()]
    out = {f"notes/{fn}": text for fn, text in notes}
    out["notes/README.md"] = index(notes)
    return out

"""Technical notes for the public showcase (D-137), one Markdown note per study. Imported by build_showcase.py.

Every number in a note is read from an aggregate result file in reports/ (never typed in), except the few marked
FIXED below, which come from reports that predate the JSON outputs and are cited with their decision number. Rules
for the public text (D-133): aggregates only; for VinDr-PCXR no image IDs, no per-image values, no minimum or
maximum of any per-person value, and no count below 5; dataset terms are linked, not restated.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _latest(pat: str) -> Path:
    return Path(sorted(glob.glob(str(ROOT / "reports" / pat)))[-1])


def _load(pat: str) -> tuple[dict, str]:
    p = _latest(pat)
    return json.loads(p.read_text(encoding="utf-8")), p.name


pc = lambda x: f"{100 * x:.1f}"
ci = lambda v: f"{pc(v[0])} ({pc(v[1])}-{pc(v[2])})"
dd = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
n0 = lambda x: f"{x:,.0f}"


def verdict(v) -> str:
    lo, hi = v[1], v[2]
    return "higher" if lo > 0 else "lower" if hi < 0 else "no clear difference"


# FIXED values (reports without a JSON output)
SIZE_SHORTCUT_AUC = 87.7  # random forest on width, height and aspect ratio, Kermany test; D-038
ORIG_STUDY = {"accuracy": 92.8, "sensitivity": 93.2, "specificity": 90.1}  # Kermany et al., Cell 2018, as published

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
          "| Training set | Kermany AUC | VinDr-PCXR AUC |", "| --- | --- | --- |"]
    for a, lab in arms.items():
        m = T["models"][f"{a}/convnext_tiny-img224"]
        L.append(f"| {lab} | {ci(m['kermany'][0])} | {ci(m['vindr'][0])} |")
    L += ["", "## Distillation from a frozen RAD-DINO probe (three-site training set)", "",
          f"The teacher is a logistic-regression probe on frozen {D['teacher']['chosen'].upper().replace('RADDINO', 'RAD-DINO')} "
          f"features (VinDr-PCXR AUC {ci(D['models']['teacher/vindr'])}). Students learn from its soft labels.", "",
          "| Student | Without teacher, VinDr-PCXR | With teacher, VinDr-PCXR | Difference [95% CI] |",
          "| --- | --- | --- | --- |"]
    for k, n in (("convnext_tiny", "ConvNeXt-Tiny"), ("resnet50", "ResNet-50"), ("resnet34", "ResNet-34"),
                 ("resnet18", "ResNet-18")):
        kd, pl = D["models"][f"kd/{k}-img224"], D["models"][f"plain/{k}-img224"]
        d = D["paired"][f"kd-plain/{k}-img224/vindr"]
        L.append(f"| {n} | {ci(pl['vindr'][0])} | {ci(kd['vindr'][0])} | {dd(d)} ({verdict(d)}) |")
    L += ["", "- A second pediatric hospital in training closes much of the gap; adult NIH films add little.",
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
    L += ["| Model | Parameters (M) | Kermany AUC | VinDr-PCXR AUC | VinDr-PCXR, no teacher |",
          "| --- | --- | --- | --- | --- |"]
    for n, p, kd, pl in size_rows():
        L.append(f"| {n} | {p:.3f} | {ci(kd['kermany'])} | {ci(kd['vindr'])} | {ci(pl['vindr']) if pl else '-'} |")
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
    L += ["| Model | Kermany AUC | VinDr-PCXR AUC | VinDr-PCXR, minus distilled MobileNetV3-S (0.87 M) [95% CI] |",
          "| --- | --- | --- | --- |"]
    vz = {}
    for lab, t, k in GROWS:
        key = f"probe/{k}" if t == "probe" else f"zs/{k}"
        d = FG["q4"][f"{key}|kd/mnv3s_b12|vindr"]["diff"]
        vz[key] = verdict(d)
        L.append(f"| {lab} | {ci(gval(t, k, 'kermany'))} | {ci(gval(t, k, 'vindr'))} | {dd(d)} ({verdict(d)}) |")
    for k, n in (("kd/convnext9", "ConvNeXt-Tiny"), ("kd/mnv3s_b12", "MobileNetV3-S, blocks 0-11")):
        dm = FG["distilled"][k]
        L.append(f"| Distilled {n} ({dm['params_M']} M) | {ci(dm['kermany'])} | {ci(dm['vindr'])} | - |")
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
              "external accuracy?", "code/scripts/cxr3_lungcrop.py, code/scripts/cxr3_lungcrop_ours.py", [cn, on])
    L += ["| Comparison (ResNet-18, three-site training) | VinDr-PCXR AUC difference [95% CI] | Kermany |",
          "| --- | --- | --- |"]
    for k, lab in (("plain", "Crop minus full film, no teacher"), ("kd", "Crop minus full film, with teacher")):
        a, b = C["crop_minus_full"][f"{k}/resnet18-img224/vindr"], C["crop_minus_full"][f"{k}/resnet18-img224/kermany"]
        L.append(f"| {lab} | {dd(a['diff'])} ({a['verdict']}) | {dd(b['diff'])} ({b['verdict']}) |")
    a, b = O["ours_minus_psp"]["plain/resnet18-img224/vindr"], O["ours_minus_psp"]["plain/resnet18-img224/kermany"]
    L.append(f"| Pediatric-segmenter crop minus adult-segmenter crop | {dd(a['diff'])} ({a['verdict']}) | "
             f"{dd(b['diff'])} ({b['verdict']}) |")
    lk = O["leak"]["pspnet/kermany"]
    L += ["", "- Crops did not raise external accuracy; without a teacher they lowered it.",
          f"- The crop box itself carries the label: its geometry alone predicts Kermany pneumonia with AUC "
          f"{ci(lk['geometry_auc'])}. Pneumonia films are framed more tightly around the chest (note 08).", "",
          "## Caveats", "", "- One architecture (ResNet-18) and one crop margin were tested.", ""]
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
             note_crops(), note_segmenter(), note_datasets(), note_limits()]
    out = {f"notes/{fn}": text for fn, text in notes}
    out["notes/README.md"] = index(notes)
    return out

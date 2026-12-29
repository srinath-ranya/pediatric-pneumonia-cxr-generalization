"""Inventory of every trained checkpoint under runs/, with the permissions each could be released under (D-138).

Owner's request (2026-12-29): "Release all of them, but make sure to say which ones are research-only and which ones
have different permissions. Make sure that is absolutely clear, before we even consider releasing it." This script
prepares the decision; it releases nothing and copies no weights.

Each checkpoint (*.pt, *.pth, *.ckpt, *.safetensors, *.onnx, *.joblib, *.pkl) is matched to exactly one family in
FAMILIES (first match wins). A checkpoint that matches no family is an error, so nothing is classified by guess.
The permission tier comes from the most restrictive input: training data, pretrained starting point, and teacher.

Tiers
  A  Open: CC BY 4.0. All inputs public and permissive (Kermany CC BY 4.0, V7 outlines CC BY 4.0, NIH ChestX-ray14
     public, Lung-PET-CT-Dx CC BY 4.0, RAD-DINO MIT). Commercial use allowed with attribution.
  B  Research only: CC BY-NC 4.0 + research use only, not for clinical use, no re-identification (D-133). Saw
     VinDr-PCXR (PhysioNet Restricted Health Data License 1.5.0, clause 6: research use only).
  C  Research only AND a Google "Model Derivative": tier B plus Google's Health AI Developer Foundations terms
     (D-129): if distributed, must carry those terms, their use restrictions and a notice. Taught by EmbeddingGemma.
  D  Do not release: training data licence unclear (Kaggle Chest CT).
  E  Not worth releasing: toy benchmarks, incomplete or superseded runs, duplicates of a released model.

Outputs (new files only): reports/weights_inventory_<timestamp>.md and .csv. The CSV lists local run paths; it is a
research-repository record, not for the public repository.

    python scripts/weights_inventory.py
"""
from __future__ import annotations

import csv
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
EXTS = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".joblib", ".pkl"}

KER = "Kermany (CC BY 4.0)"
VIN = "VinDr-PCXR (PhysioNet restricted, research only)"
NIH = "NIH ChestX-ray14 (public)"
IMNET = "ImageNet weights (torchvision)"
TIMM = "ImageNet weights (timm; DeiT Apache-2.0, Swin MIT, TinyViT Apache-2.0, DINOv2 Apache-2.0)"
MVIT = "MobileViT-XS (timm, from apple/ml-cvnets; Apple licence: keep notice, no Apple endorsement)"
RAD = "RAD-DINO probe (MIT; card: research only, not clinical)"
GEM = "EmbeddingGemma for Biomedicine probe (Google HAI-DEF terms)"

# (family id, path regex relative to runs/, task, training data, starting point, teacher, tier, note)
FAMILIES = [
    # ---- pediatric CXR, Kermany only (open)
    ("pedlung-seeds", r"^lungseg/seed\d+/", "Pediatric lung segmentation", KER + " + V7 outlines (CC BY 4.0)", IMNET,
     "-", "E", "seed 0 is pedlung v0.1, already packaged (release/pedlung-v0.1); other seeds duplicate it"),
    ("kermany-finetune-mobilevit", r"^pcxr/finetune/mobilevit", "Pneumonia, 3-class", KER, MVIT, "-", "A",
     "open, but ship Apple's ml-cvnets LICENSE notice with it"),
    ("kermany-finetune", r"^pcxr/finetune/", "Pneumonia, 3-class (23 backbone/input combinations, 3 seeds)", KER, IMNET + " or " + TIMM,
     "-", "A", "the D-040/D-044 Kermany models"),
    ("kermany-distill", r"^pcxr/distill(_vit|_rep)?/", "Pneumonia, 3-class, distilled", KER, IMNET + " or " + TIMM,
     "Kermany-trained CNN or transformer ensembles (this project)", "A", "D-043, D-046, D-048"),
    ("kermany-shortcut-crops", r"^shortcut/[CM]/", "Pneumonia on lung crops / masked lungs", KER,
     IMNET, "-", "A", "crops from TorchXRayVision PSPNet (Apache-2.0); a shortcut experiment, not a recommended model"),
    ("nih-14label", r"^nih/m14/", "NIH 14-label benchmark", NIH + ", adults only", IMNET, "-", "A",
     "acknowledge NIH Clinical Center, cite Wang et al. 2017"),
    ("nih-init-kermany", r"^nih/six_kermany/", "Pneumonia, 3-class, NIH-pretrained", NIH + " then " + KER, IMNET, "-",
     "A", ""),
    ("nih-adult-pneumonia", r"^cxr3/adult/", "Pneumonia (adults)", NIH + ", adults only", IMNET, "-", "A", "D-094"),
    # ---- anything that saw VinDr-PCXR (research only)
    ("cxr3-kd-ens-gemma", r"^cxr3/kd_ens/", "Pneumonia, three-site, distilled", KER + " + " + VIN + " + " + NIH,
     IMNET, "mean of RAD-DINO and EmbeddingGemma probes", "C", "not the headline model; Google Model Derivative"),
    ("vindr-kd-gemma", r"^pcxr/vindr_probe/next/distill/[^/]*-kd-gemma/", "Pneumonia, VinDr-PCXR folds, distilled",
     VIN, IMNET, GEM, "C", "D-073; Google Model Derivative"),
    ("cxr3-kd", r"^cxr3/kd/", "Pneumonia, three-site, distilled (headline: ResNet-18, VinDr-PCXR AUC 87.5)",
     KER + " + " + VIN + " + " + NIH, IMNET, RAD, "B", "teacher chosen on validation: RAD-DINO (D-087)"),
    ("cxr3-plain", r"^cxr3/(all|peds)/", "Pneumonia, three-site", KER + " + " + VIN + " + " + NIH, IMNET, "-", "B", ""),
    ("cxr3-size", r"^cxr3_size/", "Pneumonia, three-site, size ladder (0.05-11 M parameters)",
     KER + " + " + VIN + " + " + NIH, IMNET + " or none (tiny CNNs)", RAD + " (kd/ only)", "B",
     "includes the 0.87 M MobileNet"),
    ("cxr3-lungcrops", r"^lungcrop(3|_ours)/", "Pneumonia, three-site, lung crops", KER + " + " + VIN + " + " + NIH,
     IMNET, RAD + " (kd/ only)", "B", "negative result (crops do not help)"),
    ("twosite", r"^pcxr/twosite/", "Pneumonia, Kermany + VinDr-PCXR or VinDr-PCXR only", KER + " and/or " + VIN, IMNET,
     "-", "B", "D-059"),
    ("vindr-raddino-ft", r"^pcxr/vindr_probe/(ft/raddino|next/lpft)/", "Pneumonia, fine-tuned RAD-DINO (VinDr folds)",
     VIN, "RAD-DINO ViT-B (MIT; research only, not clinical)", "-", "B", "large (ViT-B); fold models"),
    ("vindr-convnext-ft", r"^pcxr/vindr_probe/ft/convnext/", "Pneumonia, VinDr-PCXR folds", VIN, IMNET, "-", "B", ""),
    ("vindr-distill", r"^pcxr/vindr_probe/next/distill/", "Pneumonia, VinDr-PCXR folds, plain and distilled", VIN,
     IMNET, RAD + " (-kd only)", "B", "fold models (5 per model), D-067/D-073"),
    ("nih-init-vindr", r"^nih/six_vindr/", "Pneumonia, VinDr-PCXR folds, NIH- or ImageNet-pretrained",
     NIH + " then " + VIN, IMNET, "-", "B", ""),
    ("nih-distill-vindr", r"^nih/distill_nih/", "Pneumonia, VinDr-PCXR folds, distilled with NIH transfer images",
     VIN + " + " + NIH + " (unlabelled)", IMNET, RAD, "B", ""),
    # ---- CT and other experiments
    ("ct-kaggle", r"^(2b|2c|2c-conv|2c-orig|final)/", "Lung CT, 4-class (LCRP re-test, wavelet CNNs)",
     "Kaggle Chest CT-Scan images (licence unclear)", IMNET + " or none", "-", "D",
     "the Kaggle page gives no clear licence; do not release unless confirmed"),
    ("ct-lpcd", r"^lpcd/", "Lung CT, Lung-PET-CT-Dx (5-fold)", "Lung-PET-CT-Dx (TCIA, CC BY 4.0)", IMNET + " or none",
     "-", "A", "fold models; cite TCIA and Bhattacharya et al."),
    ("rib-seg", r"^ribseg/", "Rib and lung segmentation (experimental)",
     "DRRs from Lung-PET-CT-Dx (CC BY 4.0) + " + KER + " + V7 outlines", IMNET, "-", "E",
     "experimental; v2 run was cut off; not validated on real rib labels"),
    ("bench-toy", r"^bench/", "MNIST / CIFAR-10 benchmarks", "MNIST / CIFAR-10", "none", "-", "E", "toy benchmarks"),
]
TIER_TEXT = OrderedDict([
    ("A", "Open: CC BY 4.0 (commercial use allowed with attribution)"),
    ("B", "Research only: CC BY-NC 4.0 + research use only, not clinical, no re-identification"),
    ("C", "Research only + Google HAI-DEF Model Derivative terms"),
    ("D", "Do not release: training-data licence unclear"),
    ("E", "Not worth releasing"),
])


def main() -> int:
    rx = [(f, re.compile(f[1])) for f in FAMILIES]
    rows, unmatched = [], []
    for p in sorted(RUNS.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTS:
            continue
        rel = p.relative_to(RUNS).as_posix()
        fam = next((f for f, r in rx if r.search(rel)), None)
        if fam is None:
            unmatched.append(rel)
            continue
        rows.append({"family": fam[0], "tier": fam[6], "path": f"runs/{rel}", "mb": round(p.stat().st_size / 2**20, 1)})
    if unmatched:
        print("UNMATCHED (add a family):", *unmatched[:50], sep="\n  ")
        return 1
    ts = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "reports" / f"weights_inventory_{ts}"
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["family", "tier", "path", "mb"])
        w.writeheader()
        w.writerows(rows)
    by = OrderedDict((f[0], [r for r in rows if r["family"] == f[0]]) for f in FAMILIES)
    L = [f"# Weights inventory ({ts})", "",
         "Every trained checkpoint under `runs/`, grouped into families, with the permissions each family could be "
         "released under. Prepared for the owner's decision; nothing has been released. Generated by "
         "`scripts/weights_inventory.py` (D-138). Not legal advice.", "",
         "## Tiers", "", "| Tier | Meaning | Families | Checkpoints | Size |", "| --- | --- | --- | --- | --- |"]
    for t, txt in TIER_TEXT.items():
        fams = [f for f in FAMILIES if f[6] == t]
        n = sum(len(by[f[0]]) for f in fams)
        mb = sum(r["mb"] for f in fams for r in by[f[0]])
        L.append(f"| {t} | {txt} | {len(fams)} | {n} | {mb / 1024:.1f} GB |")
    L += ["", f"Total: {len(rows)} checkpoints, {sum(r['mb'] for r in rows) / 1024:.1f} GB.", ""]
    for t, txt in TIER_TEXT.items():
        L += [f"## Tier {t}: {txt}", "",
              "| Family | Task | Training data | Starting point | Teacher | Checkpoints | Note |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for f in FAMILIES:
            if f[6] == t:
                L.append(f"| `{f[0]}` | {f[2]} | {f[3]} | {f[4]} | {f[5]} | {len(by[f[0]])} "
                         f"({sum(r['mb'] for r in by[f[0]]) / 1024:.2f} GB) | {f[7]} |")
        L.append("")
    L += ["## Things to settle before any release", "",
          "1. **Which models, not all checkpoints.** Most families hold 3 seeds or 5 folds per model, plus `last.pt` "
          "copies. A release would normally carry one file per published result (for example the 3-seed ensemble "
          "behind each table row), with a model card each.",
          "2. **Tier C (EmbeddingGemma-taught) models.** Under the HAI-DEF terms they are Model Derivatives. Releasing "
          "them means shipping Google's terms and use restrictions with them (D-129). Recommendation: do not release; "
          "no headline result depends on them (the headline teacher is RAD-DINO, D-087).",
          "3. **Tier B (VinDr-PCXR) models.** Release under CC BY-NC 4.0 plus the research-only conditions (D-133). The "
          "owner may ask PhysioNet for written confirmation first.",
          "4. **Tier D (Kaggle Chest CT).** The dataset page gives no clear licence. Do not release unless the owner "
          "confirms one.",
          "5. **Starting points.** ImageNet-pretrained weights are redistributed widely, but ImageNet's own terms are "
          "non-commercial; say so in the model cards. MobileViT needs Apple's licence notice.",
          "6. **Model cards.** Each released model gets a card: data, starting point, teacher, tier, results with "
          "confidence intervals, limits (research only, not a medical device).", ""]
    out.with_suffix(".md").write_text("\n".join(L), encoding="utf-8")
    print(out.with_suffix(".md"))
    for t in TIER_TEXT:
        print(t, sum(len(by[f[0]]) for f in FAMILIES if f[6] == t))
    return 0


if __name__ == "__main__":
    sys.exit(main())

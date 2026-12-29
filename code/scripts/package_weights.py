"""Package the release weights (D-139): the Open and Research-only models recommended in D-138, one package per result.

Owner's go-ahead 2026-12-29: "release the open and research-only weights as you recommended". This script prepares the
files; the owner uploads them (GitHub release assets and/or Zenodo). Nothing is published from here.

Selection (one package per published result; all seeds of that result's ensemble):
  Open (CC BY 4.0)        pedlung v0.1; the nine Kermany-only models of the external test (note 02), 3 seeds each.
  Research only (D-140: Research-Only Model Licence 1.0, docs/RESEARCH_ONLY_MODEL_LICENCE.md)
                          the two distilled three-site models shown in the figures (ResNet-18, ConvNeXt-Tiny; 9 seeds,
                          seeds 0-2 = the original 3-seed result) and the eight distilled size-ladder models (note 04),
                          3 seeds each. All saw VinDr-PCXR in training.
  Not packaged            level C (EmbeddingGemma-taught), D (Kaggle CT), E (D-138).

For each package: every seed file is loaded with torch.load(weights_only=True) into the architecture built by the
public code (strict), re-saved as a plain state_dict, and listed with its SHA-256. A model card (results drawn from the
aggregate result files), a licence file and model.json (for code/scripts/load_released.py) are written, and the folder
is zipped (stored). Output: a new versioned folder; refuses to overwrite.

    python scripts/package_weights.py --out <new folder, e.g. on a data drive>/release-weights/v0.2
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch"))
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: E402

import cxr3_size as cs  # noqa: E402
import pcxr_finetune as f  # noqa: E402

VERSION = "0.2"
REPO = "https://github.com/srinath-ranya/pediatric-pneumonia-cxr-generalization"
L = lambda p: json.loads(Path(sorted(glob.glob(str(ROOT / "reports" / p)))[-1]).read_text())
EXT, SZ, FG = L("pcxr_external_vindr_2*.json"), L("cxr3_size_2*.json"), L("fm_google_2*_q4.json")

KER_NAMES = {"resnet50-img224": "ResNet-50", "densenet121-img224": "DenseNet-121",
             "efficientnet_b0-img224": "EfficientNet-B0", "resnet18-img224": "ResNet-18",
             "mobilenet_v3_small-img224": "MobileNetV3-Small", "convnext_tiny-img224": "ConvNeXt-Tiny",
             "swin_tiny-img224": "Swin-Tiny", "deit_small-img224": "DeiT-Small", "dinov2_small-img224": "DINOv2-S"}
START = {"swin_tiny-img224": "timm swin_tiny_patch4_window7_224.ms_in1k (MIT)",
         "deit_small-img224": "timm deit_small_patch16_224.fb_in1k (Apache-2.0)",
         "dinov2_small-img224": "timm vit_small_patch14_dinov2.lvd142m (Apache-2.0)"}
LADDER = {"mnv3s": "MobileNetV3-Small", "mnv3s_b12": "MobileNetV3-Small, blocks 0-11", "r18_l2": "ResNet-18 to layer 2",
          "tiny16": "Small CNN, width 16 (no pretraining)", "mnv3s_b9": "MobileNetV3-Small, blocks 0-8",
          "tiny8": "Small CNN, width 8 (no pretraining)", "tiny4": "Small CNN, width 4 (no pretraining)",
          "mnv3s_b4": "MobileNetV3-Small, blocks 0-3"}
KER_DATA = "Kermany et al. (2018) pediatric chest X-rays, cleaned and split by patient (CC BY 4.0)"
THREE = ("Kermany (CC BY 4.0) + VinDr-PCXR training split (PhysioNet Restricted Health Data License 1.5.0) + "
         "NIH ChestX-ray14 training images, children and adults (public)")
TEACHER = "frozen RAD-DINO (microsoft/rad-dino, MIT) features + a logistic-regression probe fitted on the same training data"


def models():
    M = []
    for exp, nm in KER_NAMES.items():
        r = EXT["models"][exp]
        M.append(dict(id=f"kermany-{exp.replace('-img224', '')}", tier="open", title=f"{nm}, trained on Kermany only",
                      builder={"kind": "finetune", "exp": exp}, files=[ROOT / f"runs/pcxr/finetune/{exp}/s{s}.pt" for s in range(3)],
                      data=KER_DATA, start=START.get(exp, "torchvision ImageNet-1k weights"), teacher="none",
                      results=[("Kermany test (618 films, held out by patient)", "3-seed ensemble", (r["kermany_auc"],)),
                               ("VinDr-PCXR test (another hospital, never seen)", "3-seed ensemble", r["auc"])],
                      note="note 02 (external test)"))
    for exp, nm, k9, k3 in (("resnet18-img224", "ResNet-18", "kd/resnet18_9", "kd/resnet18-r224"),
                            ("convnext_tiny-img224", "ConvNeXt-Tiny", "kd/convnext9", "kd/convnext_tiny-r224")):
        a, b = SZ["models"][k3], FG["distilled"][k9]
        M.append(dict(id=f"threesite-distilled-{exp.replace('-img224', '')}", tier="research",
                      title=f"{nm}, three-site training, distilled from RAD-DINO",
                      builder={"kind": "finetune", "exp": exp}, files=[ROOT / f"runs/cxr3/kd/{exp}/s{s}.pt" for s in range(9)],
                      data=THREE, start="torchvision ImageNet-1k weights", teacher=TEACHER,
                      results=[(t, "seeds 0-2 ensemble", a[g]) for t, g in SETS if g in a] +
                              [(t, "seeds 0-8 ensemble", b[g]) for t, g in SETS if b.get(g)],
                      note="notes 03 and 05"))
    for n, nm in LADDER.items():
        a = SZ["models"][f"kd/{n}-r224"]
        M.append(dict(id=f"threesite-distilled-size-{n}", tier="research", title=f"{nm}, three-site training, distilled",
                      builder={"kind": "size", "name": n, "res": 224},
                      files=[ROOT / f"runs/cxr3_size/kd/{n}-r224/s{s}.pt" for s in range(3)],
                      data=THREE, start="none (random initialisation)" if n.startswith("tiny") else
                      "torchvision ImageNet-1k weights", teacher=TEACHER,
                      results=[(t, "3-seed ensemble", a[g]) for t, g in SETS if g in a], note="note 04 (size ladder)"))
    return M


SETS = (("Kermany test", "kermany"), ("VinDr-PCXR test (same hospital as part of the training data)", "vindr"),
        ("NIH ChestX-ray14 test, children (text-mined labels; RAD-DINO was pretrained on NIH)", "nih_child"),
        ("NIH ChestX-ray14 test, adults (text-mined labels; RAD-DINO was pretrained on NIH)", "nih_adult"))

LIC_OPEN = """# Licence: CC BY 4.0 (Open)

These weights are licensed under the Creative Commons Attribution 4.0 International licence
(https://creativecommons.org/licenses/by/4.0/). You may share and adapt them for any purpose, including
commercially, if you give appropriate credit:

- this work: {repo} (see its CITATION.cff);
- the training data: Kermany D, Zhang K, Goldbaum M (2018), Labeled Optical Coherence Tomography (OCT) and Chest
  X-Ray Images for Classification, Mendeley Data v2, doi:10.17632/rscbjbr9sj.2 (CC BY 4.0).

Starting weights: {start}. ImageNet-pretrained weights are widely redistributed, but ImageNet's own terms are for
non-commercial research; check this yourself before commercial use.

No warranty. Not a medical device; not for clinical use.
"""
LIC_RESEARCH = (ROOT / "docs" / "RESEARCH_ONLY_MODEL_LICENCE.md").read_text(encoding="utf-8")  # D-140


def pct(v):
    return f"{100 * v[0]:.1f}" + (f" ({100 * v[1]:.1f}-{100 * v[2]:.1f})" if len(v) == 3 else " (point estimate)")


def card(m, n_params, shas):
    level = ("🟢 **Open** (CC BY 4.0): commercial use allowed with attribution." if m["tier"] == "open" else
             "🟠 **Research only** (Research-Only Model Licence 1.0): scientific research only, not commercial, not "
             "for clinical use, no re-identification; share only under the same licence. "
             "Read LICENSE.md.")
    rows = "\n".join(f"| {t} | {e} | {pct(v)} |" for t, e, v in m["results"])
    files = "\n".join(f"| `{n}` | `{h}` |" for n, h in shas)
    return f"""# {m['title']}

> {level}
>
> **Not a medical device.** Research model; it has not been tested for clinical use.

Package `{m['id']}` from {REPO} (release v{VERSION}). Details: {m['note']} in the repository.

## What it does

Input: a frontal chest X-ray of a child, greyscale, resized to 448 x 448 pixels (aspect ratio not kept), values in
[0, 1]. Output: probabilities for normal, bacterial pneumonia and viral pneumonia. Pneumonia score = 1 - P(normal).
Each seed file is one trained network; the published results average the seeds' probabilities (an ensemble).

## How it was made

| | |
| --- | --- |
| Training data | {m['data']} |
| Starting weights | {m['start']} |
| Teacher (distillation) | {m['teacher']} |
| Parameters | {n_params / 1e6:.2f} M per network |
| Seeds in this package | {len(shas)} |

## Results (pneumonia vs normal AUC, %, 95% bootstrap CI)

| Test set | Ensemble | AUC |
| --- | --- | --- |
{rows}

## Load it

```python
# from the repository's code/ folder
from scripts.load_released import load, score
nets = load("path/to/{m['id']}")          # one network per seed file
p = score(nets, "chest.png")              # pneumonia score of the ensemble, 0-1
```

Building the architecture downloads the ImageNet starting weights once (torchvision or timm); they are then
replaced by these weights.

## Limits

- Tested only on the datasets above. Accuracy fell sharply at a hospital the models had not seen (note 02).
- Thresholds do not transfer between hospitals; choose one on your own data.
- Kermany labels are folder labels; NIH labels are text-mined and noisy.

## Files (SHA-256)

| File | SHA-256 |
| --- | --- |
{files}
"""


def build_net(b):
    return f.build(b["exp"])[0] if b["kind"] == "finetune" else cs.SmallNet(b["name"], b["res"])


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="new folder for the release assets (must not exist)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        sys.exit(f"{out} exists; not overwriting (use a new version folder)")
    out.mkdir(parents=True)
    index = []
    # pedlung: shipped as is (its own SHA256SUMS and model card are in the repository's pedlung/ folder)
    pw = ROOT / "release" / "pedlung-v0.1" / "weights" / "pedlung_v0.1_seed0.pt"
    shutil.copy2(pw, out / pw.name)
    index.append(("pedlung v0.1 (pediatric lung segmenter)", pw.name, "open", 1, pw.stat().st_size, sha(out / pw.name)))
    for m in models():
        d = out / m["id"]
        d.mkdir()
        shas, n_params = [], 0
        for k, src in enumerate(m["files"]):
            sd = torch.load(src, map_location="cpu", weights_only=True)
            net = build_net(m["builder"])
            net.load_state_dict(sd, strict=True)
            n_params = sum(p.numel() for p in net.parameters())
            dst = d / f"{m['id']}_seed{k}.pt"
            torch.save({kk: v.clone() for kk, v in sd.items()}, dst)
            shas.append((dst.name, sha(dst)))
        (d / "model.json").write_text(json.dumps({"id": m["id"], "builder": m["builder"], "tier": m["tier"],
                                                  "classes": list(f.CLASSES), "input": [1, 448, 448],
                                                  "version": VERSION}, indent=2), encoding="utf-8")
        (d / "MODEL_CARD.md").write_text(card(m, n_params, shas), encoding="utf-8")
        (d / "LICENSE.md").write_text((LIC_OPEN.format(repo=REPO, start=m["start"]) if m["tier"] == "open"
                                       else LIC_RESEARCH), encoding="utf-8")
        (d / "SHA256SUMS").write_text("".join(f"{h} *{n}\n" for n, h in shas), encoding="utf-8")
        z = out / f"{m['id']}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
            for p in sorted(d.iterdir()):
                zf.write(p, f"{m['id']}/{p.name}")
        index.append((m["title"], z.name, m["tier"], len(shas), z.stat().st_size, sha(z)))
        print(f"{m['id']}: {len(shas)} seeds, {n_params / 1e6:.2f} M parameters, {z.stat().st_size / 2**20:.0f} MB",
              flush=True)
    lines = [f"# Release assets, v{VERSION}", "", "| Model | Asset | Level | Seeds | Size | SHA-256 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for t, n, tier, k, size, h in index:
        lines.append(f"| {t} | `{n}` | {'Open (CC BY 4.0)' if tier == 'open' else 'Research only'} | {k} | "
                     f"{size / 2**20:.0f} MB | `{h}` |")
    (out / "RELEASE_ASSETS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "SHA256SUMS").write_text("".join(f"{h} *{n}\n" for _, n, _, _, _, h in index), encoding="utf-8")
    print(out / "RELEASE_ASSETS.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())

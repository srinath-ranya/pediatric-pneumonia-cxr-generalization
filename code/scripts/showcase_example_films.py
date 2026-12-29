"""Example-film figure for the public showcase (D-137): one normal, one bacterial and one viral Kermany test film, each
with the adult lung segmenter's outline (TorchXRayVision PSPNet) and pedlung's outline. Owner's go-ahead 2026-12-29
("build the example-film figure and the one-image summary").

Rules (fixed before running; Claude does not view images, so the owner checks the figure):
  Source    Kermany cleaned test split only (CC BY 4.0; datasets/Pediatric-CXR-v2/test/). Never VinDr-PCXR or NIH.
  Choice    For each class, d = pedlung Dice - PSPNet Dice against the V7 reference, from runs/lungseg/test_per_image.csv
            (the evaluated test results, seed-0 model = pedlung v0.1). The film whose d is closest to the class median
            d is shown (ties: first file name in sort order). Typical films, not the best or worst cases.
  Outlines  PSPNet: the film resized to 448 x 448 (as in the evaluation), lungs = channels 4 (left) and 5 (right),
            probability upsampled to the film's size, threshold 0.5. pedlung: the released package (pedlung.load()),
            masks at the film's size. Each panel's subtitle gives the evaluated Dice from the CSV; the Dice of the
            drawn masks is printed to the log as a consistency check (should be close).
  Output    reports/figures/showcase_examples_<stamp>/example_films.png and a JSON with the chosen file names, Dice
            values and the consistency check. The showcase builder copies the latest PNG into figures/.

    python scripts/showcase_example_films.py
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "release" / "pedlung-v0.1"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

C1, C2, INK, MUTED = "#0072B2", "#D55E00", "#1f2937", "#6b7280"  # validated palette (build_showcase.py)
STAMP = time.strftime("%Y%m%d-%H%M%S")
OUT = ROOT / "reports" / "figures" / f"showcase_examples_{STAMP}"
TITLES = {"normal": "Normal", "bacterial": "Bacterial pneumonia", "viral": "Viral pneumonia"}


def choose() -> dict[str, dict]:
    rows = list(csv.DictReader(open(ROOT / "runs" / "lungseg" / "test_per_image.csv", newline="")))
    out = {}
    for cl in TITLES:
        R = sorted([r for r in rows if r["label"] == cl], key=lambda r: r["key"])
        d = [float(r["s0_dice"]) - float(r["psp_dice"]) for r in R]
        med = statistics.median(d)
        i = min(range(len(R)), key=lambda j: (abs(d[j] - med), j))
        out[cl] = {"key": R[i]["key"], "psp_dice": float(R[i]["psp_dice"]), "ped_dice": float(R[i]["s0_dice"]),
                   "d": d[i], "class_median_d": med, "n_class": len(R)}
    return out


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


def main() -> int:
    import cxr_seg_audit as S
    import cxr_v7_lung_check as V7
    import pedlung

    pick = choose()
    ref = {m["key"]: m for m in V7.match()}
    psp = S.load_net()
    seg = pedlung.load()
    OUT.mkdir(parents=True)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.6), dpi=150)
    for ax, (cl, p) in zip(axs, pick.items()):
        img = Image.open(ROOT / p["key"]).convert("L")
        w, h = img.size
        x = torch.from_numpy(np.asarray(img.resize((448, 448), Image.BILINEAR), np.float32) / 255)[None, None].cuda()
        with torch.no_grad(), torch.autocast("cuda"):
            y = torch.sigmoid(psp(x * 2048 - 1024).float())
        pr = F.interpolate(y[:, [5, 4]], size=(h, w), mode="bilinear", align_corners=False)[0].cpu().numpy() > 0.5
        r = seg.predict(img, qc=False)
        ours = np.stack([r.right_lung, r.left_lung])
        m = ref[p["key"]]
        from PIL import ImageDraw  # noqa: PLC0415
        vm = Image.new("L", (w, h), 0)
        for poly in m["lungs"]:
            if len(poly) >= 3:
                ImageDraw.Draw(vm).polygon([tuple(q) for q in poly], fill=1)
        vm = np.array(vm, bool)
        p["drawn_psp_dice"] = dice(pr.any(0), vm)
        p["drawn_ped_dice"] = dice(ours.any(0), vm)
        ax.imshow(np.asarray(img), cmap="gray", interpolation="lanczos")
        for k in range(2):
            ax.contour(pr[k].astype(float), levels=[0.5], colors=[C2], linewidths=1.6)
            ax.contour(ours[k].astype(float), levels=[0.5], colors=[C1], linewidths=1.6)
        ax.set_title(TITLES[cl], loc="left", fontsize=10.5, color=INK, pad=18)
        ax.text(0, 1.015, f"Dice vs reference: adult {p['psp_dice']:.2f}, pediatric {p['ped_dice']:.2f}",
                transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        print(f"{cl}: evaluated Dice psp {p['psp_dice']:.3f} ped {p['ped_dice']:.3f}; drawn masks psp "
              f"{p['drawn_psp_dice']:.3f} ped {p['drawn_ped_dice']:.3f}")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=C2, lw=2), Line2D([], [], color=C1, lw=2)],
               ["Adult-trained segmenter (TorchXRayVision PSPNet)", "Pediatric segmenter (pedlung)"],
               loc="lower center", ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle("Lung outlines on children's chest X-rays: adult-trained vs pediatric segmenter", x=0.01, ha="left",
                 fontsize=11.5, color=INK)
    fig.text(0.01, 0.005, "Films: Kermany et al., Mendeley Data, doi:10.17632/rscbjbr9sj.2, CC BY 4.0. Typical films "
             "(median Dice gain in each class), not best cases. Research only.", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.canvas.draw()
    rr, fb = fig.canvas.get_renderer(), fig.bbox
    B = [(t.get_text(), t.get_window_extent(rr)) for t in fig.findobj(matplotlib.text.Text)
         if t.get_visible() and t.get_text().strip()]
    bad = [s_ for s_, b_ in B if b_.x0 < fb.x0 - 1 or b_.x1 > fb.x1 + 1 or b_.y0 < fb.y0 - 1 or b_.y1 > fb.y1 + 1]
    bad += [f"{B[i][0]!r}/{B[j][0]!r}" for i in range(len(B)) for j in range(i + 1, len(B)) if B[i][1].overlaps(B[j][1])]
    print(f"layout: {len(B)} texts, " + ("OK" if not bad else "PROBLEMS: " + "; ".join(bad)))
    fig.savefig(OUT / "example_films.png")
    plt.close(fig)
    (OUT / "example_films.json").write_text(json.dumps(pick, indent=1))
    print(f"wrote {OUT.relative_to(ROOT).as_posix()}/example_films.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

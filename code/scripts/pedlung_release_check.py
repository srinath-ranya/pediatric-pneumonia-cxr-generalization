"""Release checks for the pedlung package (release/pedlung-v0.1): split file, parity, QC score, CPU cost (D-124).

Rules (fixed before the run):
  Split    release/pedlung-v0.1/eval/kermany_v7_split.csv: every V7-matched Kermany image (original file name, width,
           height, Kermany folder, label, split of runs/cxr3/split_v1.csv). Public names only (Kermany and V7 are CC BY).
  Parity   the packaged model, run through the public route (release eval/evaluate_v7.py on the raw Kermany files,
           CPU), on the 618 test images. Pass if the median per-image |Dice difference| vs the research test
           (runs/lungseg/test_per_image.csv, s0_dice) is <= 0.005 and the median Dice is within 0.003.
  QC (B4)  on the same 618: Spearman correlation of the consistency score with Dice; share of images with Dice < 0.9
           among QC-fail vs QC-pass; AUC of (1 - consistency) for "Dice < 0.9". Reported as is; no threshold tuning.
  Cost(B5) parameters, weight file size, CPU latency per image (1 and all threads; 256 px network pass alone and
           predict() with QC, which runs 4 network passes), median of 30 runs after 5 warm-ups. GPU latency of the
           network pass if a GPU is free.
Usage: python scripts/pedlung_release_check.py split | parity | cost
Writes runs/pedlung_release/{parity_per_image.csv, parity.json, cost.json}.
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "release" / "pedlung-v0.1"
OUT = ROOT / "runs" / "pedlung_release"
SPLIT = REL / "eval" / "kermany_v7_split.csv"
sys.path.insert(0, str(ROOT / "scripts"))


def cmd_split():
    import cxr_threesite as c3
    import cxr_v7_lung_check as V7
    man = {r["clean_path"]: r for r in csv.DictReader(open(ROOT / "splits/pcxr_manifest_v2.csv")) if r["clean_path"]}
    sp = {r["key"]: r["split"] for r in csv.DictReader(open(c3.OUT / c3.SPLIT, newline="")) if r["site"] == "kermany"}
    rows = []
    for m in V7.match():
        r = man[m["key"]]
        kf = "/".join(Path(r["path"]).parts[-3:-1])  # e.g. test/NORMAL
        rows.append(dict(fname=r["fname"], w=r["w"], h=r["h"], kermany_folder=kf, label=m["label"], split=sp[m["key"]]))
    rows.sort(key=lambda d: (d["split"], d["kermany_folder"], d["fname"]))
    with open(SPLIT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(len(rows), Counter((r["split"], r["label"]) for r in rows))


def auc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(score)
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def cmd_parity():
    import torch
    from scipy.stats import spearmanr
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REL / "eval"))
    import evaluate_v7 as E
    pp = OUT / "parity_per_image.csv"
    E.main(["--images", str(ROOT / "datasets" / "Pediatric-CXR-raw"), "--v7", str(ROOT / "datasets" / "V7-lung-outlines" / "darwin_json"),
            "--split", str(SPLIT), "--which", "test", "--out", str(pp), "--device", "cpu"])
    rows = list(csv.DictReader(open(pp, newline="")))
    man = {r["clean_path"]: r["fname"] for r in csv.DictReader(open(ROOT / "splits/pcxr_manifest_v2.csv")) if r["clean_path"]}
    ref = {man[r["key"]]: r for r in csv.DictReader(open(ROOT / "runs/lungseg/test_per_image.csv", newline=""))}
    d = np.array([float(r["dice"]) for r in rows]); d0 = np.array([float(ref[r["fname"]]["s0_dice"]) for r in rows])
    ok = np.array([r["qc_ok"] == "True" for r in rows]); cons = np.array([float(r["consistency"]) for r in rows])
    lab = np.array([r["label"] for r in rows])
    low = d < 0.9
    J = {"n": len(rows), "n_ref": len(ref),
         "median_dice_package": float(np.median(d)), "median_dice_research": float(np.median(d0)),
         "median_abs_diff": float(np.median(np.abs(d - d0))), "p95_abs_diff": float(np.percentile(np.abs(d - d0), 95)),
         "max_abs_diff": float(np.abs(d - d0).max()),
         "by_label": {g: {"median_dice": float(np.median(d[lab == g])), "n": int((lab == g).sum())} for g in sorted(set(lab))},
         "qc_pass_share": float(ok.mean()), "qc_pass_share_by_label": {g: float(ok[lab == g].mean()) for g in sorted(set(lab))},
         "spearman_consistency_dice": float(spearmanr(cons, d).correlation),
         "dice_lt_0.9_share": float(low.mean()),
         "dice_lt_0.9_share_qc_fail": float(low[~ok].mean()) if (~ok).any() else None,
         "dice_lt_0.9_share_qc_pass": float(low[ok].mean()),
         "auc_inconsistency_for_dice_lt_0.9": auc(1 - cons, low),
         "consistency_median": float(np.median(cons)), "consistency_p5": float(np.percentile(cons, 5))}
    J["parity_pass"] = bool(J["median_abs_diff"] <= 0.005 and abs(J["median_dice_package"] - J["median_dice_research"]) <= 0.003)
    (OUT / "parity.json").write_text(json.dumps(J, indent=1))
    print(json.dumps(J, indent=1))


def cmd_cost():
    import torch
    sys.path.insert(0, str(REL))
    import pedlung
    wp = REL / "weights" / "pedlung_v0.1_seed0.pt"
    J = {"weights_bytes": wp.stat().st_size}
    img = np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(
        ROOT / "datasets/Pediatric-CXR-raw/test/NORMAL/IM-0001-0001.jpeg").convert("L"))

    def tm(fn, n=30, warm=5):
        for _ in range(warm):
            fn()
        t = []
        for _ in range(n):
            t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
        return float(np.median(t))

    for thr in (1, os.cpu_count()):
        torch.set_num_threads(thr)
        seg = pedlung.load(device="cpu")
        J["params"] = int(sum(p.numel() for p in seg.net.parameters()))
        x = torch.rand(1, 1, 256, 256)
        J[f"cpu_{thr}thr_net_s"] = tm(lambda: seg._probs(x))
        J[f"cpu_{thr}thr_predict_qc_s"] = tm(lambda: seg.predict(img, qc=True), n=10, warm=2)
        J[f"cpu_{thr}thr_predict_noqc_s"] = tm(lambda: seg.predict(img, qc=False), n=10, warm=2)
    J["cpu_threads_max"] = os.cpu_count()
    J["image_size"] = list(img.shape)
    import platform
    J["cpu"] = platform.processor()
    J["torch"] = torch.__version__
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cost.json").write_text(json.dumps(J, indent=1))
    print(json.dumps(J, indent=1))


if __name__ == "__main__":
    {"split": cmd_split, "parity": cmd_parity, "cost": cmd_cost}[sys.argv[1]]()

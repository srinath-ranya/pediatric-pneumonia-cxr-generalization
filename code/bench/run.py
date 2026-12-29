"""Run the whole benchmark (docs/benchmark_plan.md): learning-rate grid on validation -> selection -> final models
(E1, with noise robustness E3) -> low-data runs (E2). Resumable: finished runs (metrics.json present) are skipped;
an interrupted run's folder is renamed *_incomplete_<k> (kept, never deleted) and the run is repeated.

    python -m bench.run --root runs/bench/20261124 [--datasets mnist cifar10] [--phases grid final low]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

FES = ["pix", "resize16", "resize8", "haar-p1", "sym4-p1", "haar-p2", "sym4-p2", "ghm", "ghm2", "scat"]
RES_FES = ["pix", "haar-p1", "sym4-p1", "haar-p2", "sym4-p2", "ghm", "scat"]
LOW_MODELS = [f"{f}:cnn" for f in ["pix", "resize8", "haar-p2", "sym4-p2", "ghm", "scat"]] + ["pix:lin", "scat:lin"]
SEEDS = [0, 100, 200]


def models():
    out = ["lenet5"]
    for bb in ("lin", "mlp", "cnn"):
        out += [f"{f}:{bb}" for f in FES]
    out += [f"{f}:resnet18" for f in RES_FES]
    return out


def bb(m):
    return "lenet5" if m == "lenet5" else m.split(":")[1]


def grid_lrs(m):
    return [0.03, 0.1] if bb(m) == "resnet18" else [0.01, 0.03, 0.1]


def epochs(ds, m, short=False):
    if short:
        return 5 if ds == "mnist" else 15
    if ds == "mnist":
        return 15
    return 50 if bb(m) in ("cnn", "resnet18") else 30


def tag(m):
    return m.replace(":", "_")


def run(args, out: Path, log):
    if (out / "metrics.json").exists():
        return json.loads((out / "metrics.json").read_text())
    if out.exists():
        k = 1
        while out.with_name(f"{out.name}_incomplete_{k}").exists():
            k += 1
        out.rename(out.with_name(f"{out.name}_incomplete_{k}"))
    cmd = [sys.executable, "-W", "ignore", "-m", "bench.train", *map(str, args), "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    line = (r.stdout.strip().splitlines() or [""])[-1]
    print(time.strftime("%H:%M"), out.name, line if r.returncode == 0 else "FAILED " + r.stderr[-800:], file=log,
          flush=True)
    return json.loads((out / "metrics.json").read_text()) if r.returncode == 0 else None


def select(root: Path, ds: str, m: str):
    res = []
    for lr in grid_lrs(m):
        p = root / "grid" / f"{ds}_{tag(m)}_lr{lr}_s0" / "metrics.json"
        if p.exists():
            res.append((json.loads(p.read_text())["eval_acc"], lr))
    if not res:
        return None
    best = max(a for a, _ in res)
    return min(lr for a, lr in res if a >= best - 0.001)  # ties within 0.1 point -> smaller rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--datasets", nargs="+", default=["mnist", "cifar10"])
    ap.add_argument("--phases", nargs="+", default=["grid", "final", "low"])
    a = ap.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    log = open(a.root / "run.log", "a", encoding="utf-8")
    for ds in a.datasets:
        if "grid" in a.phases:
            for m in models():
                for lr in grid_lrs(m):
                    run(["--dataset", ds, "--model", m, "--lr", lr, "--epochs", epochs(ds, m, True), "--seed", 0,
                         "--split", "val"], a.root / "grid" / f"{ds}_{tag(m)}_lr{lr}_s0", log)
            sel = {m: select(a.root, ds, m) for m in models()}
            (a.root / f"selected_lr_{ds}.json").write_text(json.dumps(sel, indent=1))
            print(time.strftime("%H:%M"), f"selected {ds}", json.dumps(sel), file=log, flush=True)
        sel = json.loads((a.root / f"selected_lr_{ds}.json").read_text())
        if "final" in a.phases:
            for m in models():
                for s in SEEDS:
                    run(["--dataset", ds, "--model", m, "--lr", sel[m], "--epochs", epochs(ds, m), "--seed", s,
                         "--split", "test"], a.root / "final" / f"{ds}_{tag(m)}_s{s}", log)
        if "low" in a.phases:
            steps = 1500 if ds == "mnist" else 3000
            for frac in (0.01, 0.1):
                for m in LOW_MODELS:
                    for s in SEEDS:
                        run(["--dataset", ds, "--model", m, "--lr", sel[m], "--epochs", epochs(ds, m), "--seed", s,
                             "--split", "test", "--frac", frac, "--min-steps", steps],
                            a.root / "low" / f"{ds}_f{frac}_{tag(m)}_s{s}", log)
    print(time.strftime("%H:%M"), "DONE", file=log, flush=True)


if __name__ == "__main__":
    main()

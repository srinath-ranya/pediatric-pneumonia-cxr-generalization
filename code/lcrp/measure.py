"""Step 2c: measure model cost: parameters, FLOPs and CPU latency. Run from the repo root in AI-ML:

    python -m lcrp.measure                      # all three models
    python -m lcrp.measure --models alexnet --threads 1

- Parameters: all parameters (4-class head).
- FLOPs: fvcore count for one image at the model's input size. fvcore counts one fused multiply-add as one
  "flop", so its numbers are MACs (multiply-accumulates); we report them as GMACs and also 2x as GFLOPs.
- CPU latency: batch size 1, eval mode, torch.inference_mode, `--warmup` runs then the median and p90 of `--runs`
  timed runs. Thread count is recorded; latency depends on it and on what else the machine is doing.

Weights do not change cost, so models are built with random weights (nothing is downloaded).
Writes a new reports/model_cost_<timestamp>.csv and .md (never overwrites).
"""

from __future__ import annotations

import argparse
import csv
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch
from fvcore.nn import FlopCountAnalysis

from lcrp.models import INPUT_SIZE, build_model, check_model_name, count_params, input_size, is_wavelet


def cpu_latency_ms(model, size: int, warmup: int, runs: int) -> tuple[float, float]:
    x = torch.randn(1, 3, size, size)
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return statistics.median(times), times[int(0.9 * (len(times) - 1))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=None, type=check_model_name,
                    help="default: all lcrp models (or none if --models-file is given)")
    ap.add_argument("--models-file", type=Path, help="text file with one model name per line (added to --models if given)")
    ap.add_argument("--num-classes", type=int, default=4)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's default)")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = ap.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    threads = torch.get_num_threads()
    cpu = platform.processor() or platform.machine()

    names = list(args.models or ([] if args.models_file else sorted(INPUT_SIZE)))
    if args.models_file:
        names += [check_model_name(l.strip()) for l in args.models_file.read_text(encoding='utf-8').splitlines() if l.strip()]
    rows = []
    for name in names:
        model = build_model(name, args.num_classes, pretrained=False).eval()
        size = input_size(name)
        front = front_matrix = ""
        if is_wavelet(name):  # filter-bank front-end (analytic) + backbone (fvcore); see wavescreen/cost.py
            from wavescreen.cost import model_macs
            c = model_macs(model, size)
            macs = c["GMACs"] * 1e9
            front, front_matrix = round(c["frontend_MMACs"], 3), round(c["frontend_matrix_MMACs"], 1)
        else:
            flops = FlopCountAnalysis(model, torch.randn(1, 3, size, size))
            flops.unsupported_ops_warnings(False)
            flops.uncalled_modules_warnings(False)
            macs = flops.total()
        med, p90 = cpu_latency_ms(model, size, args.warmup, args.runs)
        rows.append({
            "model": name, "input": f"{size}x{size}", "params_M": round(count_params(model) / 1e6, 2),
            "GMACs": round(macs / 1e9, 3), "GFLOPs": round(2 * macs / 1e9, 3),
            "cpu_ms_median": round(med, 1), "cpu_ms_p90": round(p90, 1),
            "frontend_MMACs": front, "frontend_matrix_MMACs": front_matrix,
        })
        print(rows[-1])

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    csv_path = args.out_dir / f"model_cost_{stamp}.csv"
    md_path = args.out_dir / f"model_cost_{stamp}.md"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [
        f"# Model cost ({stamp})",
        "",
        f"CPU: {cpu}; torch {torch.__version__}; {threads} threads; batch 1; median and p90 of {args.runs} runs "
        f"after {args.warmup} warm-up runs. GMACs from fvcore; GFLOPs = 2 x GMACs. Wavelet models (wav:...): GMACs = "
        "front-end as a filter bank (analytic, column frontend_MMACs) + backbone (fvcore); frontend_matrix_MMACs is the dense-"
        "matrix implementation used in training (its time is included in the CPU latency).",
        "",
        "| Model | Input | Params (M) | GMACs | GFLOPs | CPU ms (median) | CPU ms (p90) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(f"| {r['model']} | {r['input']} | {r['params_M']} | {r['GMACs']} | {r['GFLOPs']} | "
                     f"{r['cpu_ms_median']} | {r['cpu_ms_p90']} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()

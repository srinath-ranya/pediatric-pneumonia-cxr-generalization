"""INT8 quantization of every fine-tuned pediatric CXR model (D-045).

Rules, fixed before any model in this script was scored:
  Method   CNNs (ResNet, DenseNet, EfficientNet, Inception, MobileNetV3, incl. wavelet and two-branch front-ends):
           post-training static INT8, exactly as D-043 (PyTorch FX graph mode, x86 backend, per-channel weights,
           256 calibration images from train, seed 0; affine-free front-end BatchNorm swapped for its identical affine
           version). Transformers (timm ViTs, Swin, MobileViT, TinyViT) and ConvNeXt-Tiny (whose pointwise layers are
           nn.Linear and whose LayerNorm/GELU are not supported by static FX INT8): dynamic INT8 quantization of every
           nn.Linear (weights INT8, activations quantized on the fly), the standard transformer recipe.
           A model whose quantization raises an error is recorded as failed with the error text.
  Amendment (2026-11-26, after the first pass and before any rerun was scored): static INT8 broke the wavelet
           ResNet-18 models (32-69% agreement: the four Haar bands share one INT8 scale, so the small detail bands are
           rounded away and the per-band standardisation then amplifies the error) and Inception-v3 (its antialiased
           resize has no INT8 kernel). Second pass, `--fe-float`: the input front-end module(s) (resize/normalisation or
           Haar + per-band standardisation; `fe`, or `fe_img`/`fe_det` in the two-branch model) stay FP32 and everything
           after them is INT8. Applied to every statically quantized model; results go to runs/pcxr/quant_fefloat/ and
           both passes are reported.
  Models   every configuration in scripts/pcxr_finetune.py EXPS with three finished seeds; all three seeds quantized.
  Scoring  on CPU: arg-max agreement with the FP32 checkpoint (test), test metrics of the 3-seed INT8 ensemble and the
           paired INT8-minus-FP32 difference (patient-group bootstrap, D-040), the D-041 two-tier screen with thresholds
           re-chosen on validation for the INT8 model, serialized state-dict size, and single-image CPU latency (median
           of 30 passes, 4 threads, seed 0, measured in a separate pass with nothing else running).

    python scripts/pcxr_quantize_all.py quantize   # runs/pcxr/quant/<exp>-s<seed>.json (skips finished)
    python scripts/pcxr_quantize_all.py latency    # runs/pcxr/quant/latency.json (seed 0, FP32 and INT8)
    python scripts/pcxr_quantize_all.py report     # reports/pcxr_quantize_<stamp>.md (+ .json)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcxr_distill as d  # noqa: E402
import pcxr_finetune as f  # noqa: E402
import torch  # noqa: E402

ROOT = f.ROOT
OUT = ROOT / "runs" / "pcxr" / "quant"
SEEDS = (0, 1, 2)


def method(exp):
    return "dynamic" if f.is_vit(exp) or f.EXPS[exp][0] == "convnext_tiny" else "static"


def done_exps():
    return [e for e in f.EXPS if all((f.RUNS / e / f"s{s}.json").exists() for s in SEEDS)]


FE_FLOAT = False


def make_int8(exp, fp, Xcal):
    if method(exp) == "dynamic":
        torch.backends.quantized.engine = "x86"
        return torch.ao.quantization.quantize_dynamic(fp, {torch.nn.Linear}, dtype=torch.qint8)
    fe = ("fe_img", "fe_det") if f.EXPS[exp][1] == "twobranch" else ("fe",)
    return d.quantize(fp, Xcal, float_modules=fe if FE_FLOAT else ())


def cmd_quantize(a):
    torch.set_num_threads(a.threads)
    exps = done_exps() if not FE_FLOAT else [e for e in done_exps() if method(e) == "static"]
    _, y, split, _, X = d.get_X()
    tr, va, te = (np.nonzero(split == s)[0] for s in ("train", "val", "test"))
    Xcal = X[np.random.default_rng(0).choice(tr, d.N_CALIB, replace=False)]
    OUT.mkdir(parents=True, exist_ok=True)
    for exp in exps:
        for s in SEEDS:
            out = OUT / f"{exp}-s{s}.json"
            if out.exists():
                continue
            t0 = time.time()
            rec = {"exp": exp, "seed": s, "method": method(exp) + ("-fe-fp32" if FE_FLOAT else "")}
            try:
                fp = d.load(exp, f.RUNS / exp / f"s{s}.pt", device="cpu")
                q = make_int8(exp, fp, Xcal)
                Pv_q, Pt_q, Pt_f = d.cpu_probs(q, X, va), d.cpu_probs(q, X, te), d.cpu_probs(fp, X, te)
                rec.update({"ok": True, "val_probs": Pv_q.tolist(), "test_probs": Pt_q.tolist(),
                            "fp32_test_probs": Pt_f.tolist(), "size_mb_fp32": d.size_mb(fp), "size_mb_int8": d.size_mb(q),
                            "argmax_agreement_with_fp32": float((Pt_q.argmax(1) == Pt_f.argmax(1)).mean())})
            except Exception as e:  # recorded, not hidden
                rec.update({"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]})
            rec["time_s"] = time.time() - t0
            out.write_text(json.dumps(rec))
            print(out.name, rec["method"], "agreement" if rec["ok"] else "FAILED",
                  round(rec.get("argmax_agreement_with_fp32", float("nan")), 3) if rec["ok"] else rec["error"][:120],
                  f"{rec['time_s']:.0f} s", flush=True)


def cmd_latency(a):
    path = OUT / "latency.json"
    L = json.loads(path.read_text()) if path.exists() else {}
    _, y, split, _, X = d.get_X()
    tr = np.nonzero(split == "train")[0]
    Xcal = X[np.random.default_rng(0).choice(tr, d.N_CALIB, replace=False)]
    for exp in done_exps():
        if exp in L:
            continue
        if not (OUT / f"{exp}-s0.json").exists():  # e.g. dynamic models have no front-end-FP32 pass
            continue
        rec = json.loads((OUT / f"{exp}-s0.json").read_text())
        if not rec["ok"]:
            continue
        fp = d.load(exp, f.RUNS / exp / "s0.pt", device="cpu")
        q = make_int8(exp, fp, Xcal)
        L[exp] = {"cpu_ms_fp32": d.latency(fp), "cpu_ms_int8": d.latency(q)}
        print(exp, L[exp], flush=True)
        path.write_text(json.dumps(L, indent=1))


def cmd_report(a):
    _, y, split, g = f.load_split()
    va, te = np.nonzero(split == "val")[0], np.nonzero(split == "test")[0]
    lat = json.loads((OUT / "latency.json").read_text()) if (OUT / "latency.json").exists() else {}
    R = {}
    for exp in done_exps():
        recs = [json.loads((OUT / f"{exp}-s{s}.json").read_text()) for s in SEEDS if (OUT / f"{exp}-s{s}.json").exists()]
        if len(recs) < 3:
            continue
        if not all(r["ok"] for r in recs):
            R[exp] = {"method": recs[0]["method"], "ok": False, "error": next(r["error"] for r in recs if not r["ok"])}
            continue
        Qv, Qt = np.mean([r["val_probs"] for r in recs], 0), np.mean([r["test_probs"] for r in recs], 0)
        Ft = np.mean([r["fp32_test_probs"] for r in recs], 0)
        R[exp] = {"method": recs[0]["method"], "ok": True, "fp32": f.metrics3(Ft, y[te]), "int8": f.metrics3(Qt, y[te]),
                  "int8_ci": f.ci3(Qt, y[te], g[te]), "int8_minus_fp32": d.paired(Qt, Ft, y[te], g[te]),
                  "argmax_agreement": float(np.mean([r["argmax_agreement_with_fp32"] for r in recs])),
                  "size_mb_fp32": float(np.mean([r["size_mb_fp32"] for r in recs])),
                  "size_mb_int8": float(np.mean([r["size_mb_int8"] for r in recs])),
                  "two_tier_int8": d.two_tier(Qv, Qt, y, va, te, g), **lat.get(exp, {})}
        print(exp, R[exp]["method"], round(R[exp]["argmax_agreement"], 3), flush=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (ROOT / "reports" / f"pcxr_quantize{'_fefloat' if FE_FLOAT else ''}_{stamp}.json").write_text(json.dumps(R, indent=1))
    pc = lambda x: f"{100 * x:.1f}"
    pdf = lambda v: f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"
    L = ["# Pediatric CXR: INT8 quantization of every fine-tuned model (D-045)"
         + (" -- second pass, input front-end kept FP32" if FE_FLOAT else ""), "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python scripts/pcxr_quantize_all.py report`. Rules: the "
         "script's docstring. Test n = 618; 3-seed ensembles; values in %. Static = post-training static INT8 (all "
         "layers); dynamic = INT8 weights for every Linear layer, activations quantized on the fly.", "",
         "| Model | Method | Size FP32 -> INT8 (MB) | CPU ms FP32 -> INT8 | Arg-max agreement | Bal. acc FP32 -> INT8 | "
         "A AUC FP32 -> INT8 | INT8 minus FP32: bal. acc / A AUC | INT8 triage: missed / not urgent / normal flagged |",
         "| " + " | ".join(["---"] * 9) + " |"]
    for exp, v in R.items():
        if not v["ok"]:
            L.append(f"| {exp} | {v['method']} | failed: {v['error'][:90]} | | | | | | |")
            continue
        t = v["two_tier_int8"]
        ms = f"{v['cpu_ms_fp32']:.1f} -> {v['cpu_ms_int8']:.1f}" if "cpu_ms_fp32" in v else "n/a"
        L.append(f"| {exp} | {v['method']} | {v['size_mb_fp32']:.1f} -> {v['size_mb_int8']:.1f} | {ms} | "
                 f"{pc(v['argmax_agreement'])} | {pc(v['fp32']['balanced_accuracy'])} -> {pc(v['int8']['balanced_accuracy'])} | "
                 f"{pc(v['fp32']['A_auc'])} -> {pc(v['int8']['A_auc'])} | {pdf(v['int8_minus_fp32']['bacc'])} / "
                 f"{pdf(v['int8_minus_fp32']['A_auc'])} | {t['flagged_any']['missed']} / "
                 f"{t['by_class_tier'][1][1] + t['by_class_tier'][1][2]} / {t['by_class_tier'][0][0] + t['by_class_tier'][0][1]} |")
    out = ROOT / "reports" / f"pcxr_quantize{'_fefloat' if FE_FLOAT else ''}_{stamp}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["quantize", "latency", "report"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--fe-float", action="store_true")
    a = ap.parse_args()
    global OUT, FE_FLOAT
    if a.fe_float:
        OUT, FE_FLOAT = ROOT / "runs" / "pcxr" / "quant_fefloat", True
    {"quantize": cmd_quantize, "latency": cmd_latency, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
